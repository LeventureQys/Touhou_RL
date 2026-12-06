"""D410-S1 reader for the WP04.0 student diagnostics.

WP03.1c produced the clean-train set **D410-S1**: 20 train shards, 66,143
decisions, real ``obs-v3`` planes (``play96x112`` 4x112x96, ``hud`` 56x160,
``act_hist`` 8x18) and calibrated teacher labels.  WP04.0 needs to *diagnose*
that set (fit a small student on 256 clear-preference samples, measure input
sensitivity, offline determinism and label signal) without training the formal
model, without collecting data and without launching the game.

This module is the minimal adapter between those artefacts and the diagnostics:

* :func:`load_shards` reads the WP03 audit and yields one :class:`ShardRef` per
  shard, **fail-closed on the seed policy** (train seeds only; any dev/confirm
  seed, any non-``train`` class, any missing plane or label file raises);
* :func:`read_label_rows` parses a ``labels_v410.jsonl`` file into
  :class:`LabelSample` records and validates the 18-candidate arrays;
* :class:`ShardPlanes` memory-maps the three planes and copies only the rows a
  diagnostic asks for (a full 20-shard load would be ~3.6 GB);
* :func:`select_small_fit` picks the fixed 256-sample "clear teacher
  preference" set, stratified by target action;
* the perturbation helpers (:func:`roll_plane`, :func:`occlude_patch`,
  :func:`translate_bullets`, :func:`shuffle_history`) and the label-variant
  builders (:func:`target_distribution`) are pure functions so the tests can
  pin them on synthetic arrays.

**Why the labels cannot be read as a plain 18-way soft target.**
``raw_geo_score`` is the teacher's ``geo_score`` *verbatim*, and the teacher
already subtracted :data:`UNVERIFIED_DISCOUNT` (5.0) from every unverified
candidate.  ``raw_geo_score`` is therefore the **discounted** array; adding the
discount back on the ``unknown`` candidates recovers the implied pre-discount
score.  Both variants are exposed (:func:`target_distribution`), because the
whole point of diagnostic 4 is to say how much of the KL comes from the
discount rather than from geometry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v400.student.teacher_bc import softmax_scores
from touhou_rl.v410.teacher_labels import UNVERIFIED_DISCOUNT

#: Candidates of the factorised policy head (obs-v1/v2/v3 all use 18).
N_ACTIONS: int = 18
#: ``play96x112`` stack shape, ``(frames, rows, cols)``.
PLAY_SHAPE: tuple[int, int, int] = (obs_spec_v3.FRAME_STACK, *obs_spec_v3.PLAY_SHAPE)
#: HUD strip shape.
HUD_SHAPE: tuple[int, int] = obs_spec_v3.HUD_SHAPE
#: Action-history shape, ``(decisions, candidates)``.
ACT_HIST_SHAPE: tuple[int, int] = obs_spec_v3.ACTION_HISTORY_SHAPE

#: The only seeds WP04.0 may read (the clean-train S1 set).
TRAIN_SEEDS: tuple[int, ...] = tuple(range(1, 21))
#: Seed ranges that must never appear in a WP04 input (fail-closed check).
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int, str], ...] = (
    (1000, 1099, "dev"),
    (60000, 60199, "confirm"),
)

#: obs-v3 plane file names inside a shard's ``obs/`` directory.
PLAY_FILE = "play96x112.npy"
HUD_FILE = "hud.npy"
ACT_HIST_FILE = "act_hist.npy"

#: ``query_status`` / ``survival_status`` vocabulary of a calibrated label row.
Q_UNKNOWN = "unknown"
Q_VERIFIED = "verified"
S_ALIVE = "verified_alive"
S_DEAD = "verified_dead"
S_UNKNOWN = "unknown"

#: The label variants diagnostic 4 compares (see :func:`target_distribution`).
LABEL_VARIANTS: tuple[str, ...] = (
    "raw",              # raw_geo_score as stored (unverified already discounted)
    "undiscounted",     # implied pre-discount scores (discount added back)
    "chosen",           # one-hot on chosen_plan.first_action
    "verified",         # scores renormalised over the verified support
    "verified_uniform",  # uniform over the verified support (sanity baseline)
)


class S1DataError(ValueError):
    """A WP04 input violates the D410-S1 reading contract."""


# ---------------------------------------------------------------------------
# shard inventory (from the WP03 audit)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShardRef:
    """One D410-S1 train shard: where its planes and its labels live."""

    shard: str
    seed: int
    stage: int
    decisions: int
    obs_dir: Path
    labels_path: Path

    def __post_init__(self) -> None:
        _check_seed_policy(self.seed, self.shard)


def _check_seed_policy(seed: int, shard: str) -> None:
    """Refuse a seed outside the clean-train band (dev/confirm are forbidden)."""

    if not isinstance(seed, int):
        raise S1DataError(f"{shard}: seed {seed!r} is not an int")
    for low, high, label in FORBIDDEN_SEED_RANGES:
        if low <= seed <= high:
            raise S1DataError(
                f"{shard}: seed {seed} is in the {label} range {low}-{high}; WP04.0 "
                "diagnostics may only read the clean train seeds "
                f"{TRAIN_SEEDS[0]}-{TRAIN_SEEDS[-1]}")
    if seed not in TRAIN_SEEDS:
        raise S1DataError(
            f"{shard}: seed {seed} is not one of the clean train seeds "
            f"{TRAIN_SEEDS[0]}-{TRAIN_SEEDS[-1]}")


def load_shards(
    audit_path: str | Path,
    *,
    repo_root: str | Path,
    seeds: Sequence[int] = TRAIN_SEEDS,
    require_files: bool = True,
    require_all: bool = True,
) -> list[ShardRef]:
    """Read ``s1c_full_audit.json`` and return its shards, seed-checked.

    The audit records, per shard, both the obs plane path and the calibrated
    label path, so WP04 never has to guess which shard lives in which temp
    directory (seeds 1-8 are under ``.tmp_v400_d1``, seeds 9-20 under
    ``.tmp_v410_s1c``).  ``require_files=False`` is for fixtures that only test
    the inventory logic; ``require_all=False`` lets a fixture shard set be a
    subset of the clean-train band (the real run keeps the default, so a missing
    train seed is a hard error).
    """

    audit_path = Path(audit_path)
    try:
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise S1DataError(f"missing WP03 audit: {audit_path}") from exc
    except json.JSONDecodeError as exc:
        raise S1DataError(f"{audit_path}: not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise S1DataError(f"{audit_path}: not a JSON object")
    if payload.get("passed") is not True:
        raise S1DataError(
            f"{audit_path}: audit passed={payload.get('passed')!r}; WP04 may only "
            "diagnose the merged S1 set once the WP03 audit has passed")
    raw_shards = payload.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise S1DataError(f"{audit_path}: no 'shards' list")
    root = Path(repo_root)
    wanted = set(int(seed) for seed in seeds)
    refs: list[ShardRef] = []
    for entry in raw_shards:
        if not isinstance(entry, Mapping):
            raise S1DataError(f"{audit_path}: a shard entry is not an object")
        shard = str(entry.get("shard"))
        seed = entry.get("seed")
        if entry.get("seed_class") != "train":
            raise S1DataError(
                f"{shard}: seed_class {entry.get('seed_class')!r} is not 'train'")
        # Validate the seed policy *before* the membership filter: a dev/confirm
        # shard must be refused, not silently skipped.
        if not isinstance(seed, int):
            raise S1DataError(f"{shard}: seed {seed!r} is not an int")
        _check_seed_policy(seed, shard)
        if seed not in wanted:
            continue
        decisions = entry.get("decisions")
        if not isinstance(decisions, int) or decisions <= 0:
            raise S1DataError(f"{shard}: decisions {decisions!r} is not positive")
        obs = entry.get("obs") or {}
        play = obs.get("play96x112") or {}
        obs_file = str(play.get("file") or "")
        if not obs_file:
            raise S1DataError(f"{shard}: no obs.play96x112.file recorded")
        labels = entry.get("calibrated_labels") or {}
        labels_file = str(labels.get("path") or "")
        if not labels_file:
            raise S1DataError(f"{shard}: no calibrated_labels.path recorded")
        if labels.get("rows") != decisions:
            raise S1DataError(
                f"{shard}: calibrated label rows {labels.get('rows')!r} != decisions "
                f"{decisions} (labels and pixels are not row-aligned)")
        obs_dir = (root / obs_file).parent
        labels_path = root / labels_file
        if require_files:
            for name in (PLAY_FILE, HUD_FILE, ACT_HIST_FILE):
                if not (obs_dir / name).is_file():
                    raise S1DataError(f"{shard}: missing obs plane {obs_dir / name}")
            if not labels_path.is_file():
                raise S1DataError(f"{shard}: missing calibrated labels {labels_path}")
        refs.append(ShardRef(shard=shard, seed=int(seed), stage=int(entry.get("stage", 0)),
                             decisions=int(decisions), obs_dir=obs_dir,
                             labels_path=labels_path))
    seen = {ref.seed for ref in refs}
    missing = sorted(wanted - seen)
    if require_all and missing:
        raise S1DataError(f"{audit_path}: no shard for seed(s) {missing}")
    duplicated = sorted(seed for seed in seen if sum(r.seed == seed for r in refs) > 1)
    if duplicated:
        raise S1DataError(f"{audit_path}: duplicate shard for seed(s) {duplicated}")
    refs.sort(key=lambda ref: (ref.seed, ref.stage))
    return refs


# ---------------------------------------------------------------------------
# label rows
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LabelSample:
    """One calibrated teacher label row, parsed and validated.

    The masks are *per candidate* (all length 18) and carry exactly the
    distinction diagnostic 4 is about: which candidates the teacher verified
    (``verified_mask``), which of those survived (``alive_mask``), and which are
    simply ``unknown`` and therefore carry the 5.0 discount.
    """

    shard: str
    seed: int
    row: int
    decision: int
    frame: int
    scores: np.ndarray          # (18,) raw_geo_score as stored = *discounted*
    query_status: tuple[str, ...]
    survival_status: tuple[str, ...]
    verified_mask: np.ndarray   # (18,) bool, query_status != unknown
    alive_mask: np.ndarray      # (18,) bool, survival_status == verified_alive
    dead_mask: np.ndarray       # (18,) bool, survival_status == verified_dead
    chosen: int                 # chosen_plan.first_action (-1 when absent)
    chosen_verified: bool
    bomb: int

    @property
    def unknown_mask(self) -> np.ndarray:
        return ~self.verified_mask

    @property
    def n_verified(self) -> int:
        return int(self.verified_mask.sum())

    @property
    def top1(self) -> int:
        """Argmax of the stored (discounted) scores."""

        return int(np.argmax(self.scores))

    @property
    def top1_undiscounted(self) -> int:
        return int(np.argmax(self.undiscounted_scores))

    @property
    def undiscounted_scores(self) -> np.ndarray:
        """The stored scores with the unverified discount added back."""

        return self.scores + UNVERIFIED_DISCOUNT * self.unknown_mask

    @property
    def raw_gap(self) -> float:
        """Top1-minus-top2 of the stored scores (the discount is included)."""

        ordered = np.sort(self.scores)[::-1]
        return float(ordered[0] - ordered[1]) if ordered.size > 1 else 0.0

    @property
    def geo_gap(self) -> float:
        """Top1-minus-top2 of the *undiscounted* scores.

        ``0.0`` means the teacher's geometric score does not distinguish the
        candidates at all: on those rows the preference is the discount and the
        tie-break, nothing else.
        """

        ordered = np.sort(self.undiscounted_scores)[::-1]
        return float(ordered[0] - ordered[1]) if ordered.size > 1 else 0.0

    @property
    def target(self) -> int:
        """The single action the small-fit protocol trains on.

        The chosen plan when it was verified, otherwise the verified argmax of
        the stored scores.  A row without a verified candidate has no target and
        is excluded from the fit (:func:`select_small_fit`).
        """

        if self.chosen_verified:
            return int(self.chosen)
        if self.n_verified:
            masked = np.where(self.verified_mask, self.scores, -np.inf)
            return int(np.argmax(masked))
        return -1

    def key(self) -> tuple[str, int]:
        return (self.shard, self.row)


def _strings(array: Any, name: str, *, shard: str, row: int) -> tuple[str, ...]:
    if not isinstance(array, list) or len(array) != N_ACTIONS:
        raise S1DataError(
            f"{shard}:{row}: {name} must be a {N_ACTIONS}-element list, got "
            f"{type(array).__name__} of length "
            f"{len(array) if isinstance(array, list) else 'n/a'}")
    return tuple(str(item) for item in array)


def parse_label_row(payload: Mapping[str, Any], *, shard: str, seed: int,
                    row: int) -> LabelSample:
    """Validate one ``labels_v410.jsonl`` row into a :class:`LabelSample`.

    ``query_status`` is per candidate (18 entries), but ``survival_status`` in a
    calibrated row is the *summary* list of the verified plans and the per-plan
    detail lives in the ``verified`` array (``first_action`` = candidate,
    ``survival_status`` = ``verified_alive``/``verified_dead``).  The per-candidate
    masks are rebuilt from that array and cross-checked two ways: the verified
    candidates must be exactly the ``verified`` entries, and the row's
    ``survival_counts`` must agree with the masks.
    """

    raw_scores = payload.get("raw_geo_score")
    if not isinstance(raw_scores, list) or len(raw_scores) != N_ACTIONS:
        raise S1DataError(
            f"{shard}:{row}: raw_geo_score must be a {N_ACTIONS}-element list")
    scores = np.asarray([float(value) for value in raw_scores], dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise S1DataError(f"{shard}:{row}: raw_geo_score contains non-finite values")
    query = _strings(payload.get("query_status"), "query_status", shard=shard, row=row)
    verified_mask = np.asarray([item != Q_UNKNOWN for item in query], dtype=bool)
    alive_mask = np.zeros(N_ACTIONS, dtype=bool)
    dead_mask = np.zeros(N_ACTIONS, dtype=bool)
    verified_entries = payload.get("verified")
    if isinstance(verified_entries, list):
        seen: set[int] = set()
        for entry in verified_entries:
            if not isinstance(entry, Mapping):
                raise S1DataError(f"{shard}:{row}: a 'verified' entry is not an object")
            action = int(entry.get("first_action", -1))
            if not 0 <= action < N_ACTIONS:
                raise S1DataError(
                    f"{shard}:{row}: verified first_action {action} out of range")
            if action in seen:
                raise S1DataError(
                    f"{shard}:{row}: verified first_action {action} appears twice")
            seen.add(action)
            if not verified_mask[action]:
                raise S1DataError(
                    f"{shard}:{row}: verified first_action {action} has query_status "
                    f"{query[action]!r}; the row contradicts itself")
            status = str(entry.get("survival_status"))
            if status == S_ALIVE:
                alive_mask[action] = True
            elif status == S_DEAD:
                dead_mask[action] = True
            elif status != S_UNKNOWN:
                raise S1DataError(
                    f"{shard}:{row}: unknown survival_status {status!r} for candidate "
                    f"{action}")
        covered = set(int(item) for item in np.nonzero(verified_mask)[0])
        if seen != covered:
            raise S1DataError(
                f"{shard}:{row}: the verified array covers {sorted(seen)} but "
                f"query_status marks {sorted(covered)} as verified")
    else:
        raw_survival = payload.get("survival_status")
        if not isinstance(raw_survival, list) or len(raw_survival) != N_ACTIONS:
            raise S1DataError(
                f"{shard}:{row}: no per-candidate 'verified' array and "
                "survival_status is not per candidate either")
        alive_mask = np.asarray([item == S_ALIVE for item in raw_survival], dtype=bool)
        dead_mask = np.asarray([item == S_DEAD for item in raw_survival], dtype=bool)
    if np.any(alive_mask & ~verified_mask) or np.any(dead_mask & ~verified_mask):
        raise S1DataError(
            f"{shard}:{row}: a survival_status is verified_* for a candidate whose "
            "query_status is unknown; the two arrays disagree")
    counts = payload.get("survival_counts")
    if isinstance(counts, Mapping):
        for key, mask in (("verified_alive", alive_mask), ("verified_dead", dead_mask)):
            recorded = counts.get(key)
            if recorded is not None and int(recorded) != int(mask.sum()):
                raise S1DataError(
                    f"{shard}:{row}: survival_counts[{key!r}]={recorded} but the "
                    f"rebuilt mask has {int(mask.sum())}")
    statuses = [S_UNKNOWN] * N_ACTIONS
    for action in np.nonzero(alive_mask)[0]:
        statuses[int(action)] = S_ALIVE
    for action in np.nonzero(dead_mask)[0]:
        statuses[int(action)] = S_DEAD
    survival = tuple(statuses)
    plan = payload.get("chosen_plan") or {}
    chosen = int(plan.get("first_action", -1)) if isinstance(plan, Mapping) else -1
    if chosen != -1 and not 0 <= chosen < N_ACTIONS:
        raise S1DataError(f"{shard}:{row}: chosen first_action {chosen} out of range")
    bomb = int(payload.get("bomb", 0))
    return LabelSample(
        shard=shard, seed=int(seed), row=int(row),
        decision=int(payload.get("decision", row)),
        frame=int(payload.get("frame", -1)),
        scores=scores, query_status=query, survival_status=survival,
        verified_mask=verified_mask, alive_mask=alive_mask, dead_mask=dead_mask,
        chosen=chosen,
        chosen_verified=bool(0 <= chosen < N_ACTIONS and verified_mask[chosen]),
        bomb=bomb,
    )


def read_label_rows(ref: ShardRef, *, limit: int | None = None) -> list[LabelSample]:
    """Read a calibrated label file into validated samples (streamed)."""

    samples: list[LabelSample] = []
    with open(ref.labels_path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            if limit is not None and len(samples) >= limit:
                break
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise S1DataError(f"{ref.labels_path}:{index + 1}: not JSON: {exc}") from exc
            if payload.get("kind") not in (None, "label"):
                raise S1DataError(
                    f"{ref.labels_path}:{index + 1}: kind {payload.get('kind')!r} is "
                    "not a calibrated label row")
            samples.append(parse_label_row(payload, shard=ref.shard, seed=ref.seed,
                                           row=len(samples)))
    if len(samples) != ref.decisions:
        raise S1DataError(
            f"{ref.labels_path}: read {len(samples)} rows but the WP03 audit records "
            f"{ref.decisions} decisions")
    return samples


# ---------------------------------------------------------------------------
# observation planes
# ---------------------------------------------------------------------------
class ShardPlanes:
    """Memory-mapped obs-v3 planes of one shard (read-only)."""

    def __init__(self, ref: ShardRef, *, mmap: bool = True) -> None:
        self.ref = ref
        self.play = self._open(ref.obs_dir / PLAY_FILE, (ref.decisions, *PLAY_SHAPE), mmap)
        self.hud = self._open(ref.obs_dir / HUD_FILE, (ref.decisions, *HUD_SHAPE), mmap)
        self.act_hist = self._open(ref.obs_dir / ACT_HIST_FILE,
                                   (ref.decisions, *ACT_HIST_SHAPE), mmap)

    @staticmethod
    def _open(path: Path, shape: tuple[int, ...], mmap: bool) -> np.ndarray:
        try:
            array = np.load(path, mmap_mode="r" if mmap else None)
        except (OSError, ValueError) as exc:
            raise S1DataError(f"{path}: not a readable npy ({exc})") from exc
        if array.dtype != np.uint8:
            raise S1DataError(f"{path}: dtype {array.dtype} is not uint8")
        if tuple(array.shape) != shape:
            raise S1DataError(f"{path}: shape {tuple(array.shape)} != {shape}")
        return array

    def take(self, rows: Sequence[int]) -> dict[str, np.ndarray]:
        """Copy the requested rows: ``play (N,4,112,96)``, ``hud (N,56,160)``,
        ``act_hist (N,8,18)``, all uint8."""

        indices = np.asarray([int(entry) for entry in rows], dtype=np.int64)
        if indices.size and (indices.min() < 0 or indices.max() >= self.ref.decisions):
            raise S1DataError(
                f"{self.ref.shard}: row indices out of range "
                f"[{int(indices.min())}, {int(indices.max())}] for "
                f"{self.ref.decisions} decisions")
        return {
            "play": np.asarray(self.play[indices], dtype=np.uint8),
            "hud": np.asarray(self.hud[indices], dtype=np.uint8),
            "act_hist": np.asarray(self.act_hist[indices], dtype=np.uint8),
        }


class S1Dataset:
    """The D410-S1 train set: seed-checked shards, labels and mem-mapped planes."""

    def __init__(self, shards: Sequence[ShardRef], *, mmap: bool = True) -> None:
        self.refs = list(shards)
        self._planes: dict[str, ShardPlanes] = {}
        self._labels: dict[str, list[LabelSample]] = {}
        self._mmap = mmap

    @classmethod
    def from_audit(cls, audit_path: str | Path, *, repo_root: str | Path,
                   mmap: bool = True, require_all: bool = True) -> "S1Dataset":
        return cls(load_shards(audit_path, repo_root=repo_root,
                               require_all=require_all), mmap=mmap)

    def __len__(self) -> int:
        return sum(ref.decisions for ref in self.refs)

    @property
    def total_decisions(self) -> int:
        return len(self)

    def planes(self, shard: str) -> ShardPlanes:
        if shard not in self._planes:
            ref = next((item for item in self.refs if item.shard == shard), None)
            if ref is None:
                raise S1DataError(f"unknown shard {shard!r}")
            self._planes[shard] = ShardPlanes(ref, mmap=self._mmap)
        return self._planes[shard]

    def labels(self, shard: str) -> list[LabelSample]:
        if shard not in self._labels:
            ref = next((item for item in self.refs if item.shard == shard), None)
            if ref is None:
                raise S1DataError(f"unknown shard {shard!r}")
            self._labels[shard] = read_label_rows(ref)
        return self._labels[shard]

    def iter_samples(self) -> Iterator[LabelSample]:
        for ref in self.refs:
            yield from self.labels(ref.shard)

    def take(self, keys: Sequence[tuple[str, int]]) -> dict[str, Any]:
        """Gather ``(shard, row)`` keys into stacked uint8 arrays + label list.

        Rows are grouped by shard so each plane is indexed once; the output order
        is exactly the input order.
        """

        order: dict[str, list[int]] = {}
        for index, (shard, row) in enumerate(keys):
            order.setdefault(shard, []).append(index)
        play = np.empty((len(keys), *PLAY_SHAPE), dtype=np.uint8)
        hud = np.empty((len(keys), *HUD_SHAPE), dtype=np.uint8)
        act_hist = np.empty((len(keys), *ACT_HIST_SHAPE), dtype=np.uint8)
        for shard, positions in order.items():
            rows = [keys[index][1] for index in positions]
            arrays = self.planes(shard).take(rows)
            play[positions] = arrays["play"]
            hud[positions] = arrays["hud"]
            act_hist[positions] = arrays["act_hist"]
        labels = [self.labels(keys[index][0])[keys[index][1]]
                  for index in range(len(keys))]
        return {"play": play, "hud": hud, "act_hist": act_hist, "labels": labels}

    def close(self) -> None:
        self._planes.clear()
        self._labels.clear()


# ---------------------------------------------------------------------------
# sample selection (diagnostic 1)
# ---------------------------------------------------------------------------
def select_small_fit(
    samples: Iterable[LabelSample],
    *,
    n: int = 256,
    per_action_cap: int = 32,
    raw_gap_min: float = 1.0,
    geo_gap_min: float = 0.1,
    seed: int = 0,
) -> tuple[list[LabelSample], dict[str, Any]]:
    """Pick the fixed ``n``-sample "clear teacher preference" set.

    A sample qualifies for **tier A** (geometric agreement) when

    * exactly one candidate is verified (the teacher expressed one preference),
    * that candidate is alive (never a ``verified_dead`` negative),
    * the stored (discounted) top-1 equals the chosen action and the top1-minus-
      top2 margin is at least ``raw_gap_min``, and
    * the **undiscounted** margin is at least ``geo_gap_min``, i.e. the teacher's
      geometry also prefers that action — not only the 5.0 discount.

    Tier B fills the remaining budget with rows whose undiscounted margin is 0
    (the preference there *is* the discount).  Tier B is reported separately so
    no reader can mistake the discount for a learned preference.  Selection is
    round-robin over target actions with a per-action cap, which keeps the
    18-way fit from being solvable by a majority vote.

    ``unknown`` candidates are never used as negatives: the target is the single
    verified action, and no loss term touches the other 17 logits.
    """

    pool = list(samples)
    tier_a = [s for s in pool
              if s.n_verified == 1 and s.target >= 0 and not bool(s.dead_mask.any())
              and s.chosen_verified and s.raw_gap >= raw_gap_min
              and s.geo_gap >= geo_gap_min]
    chosen_a = {id(s) for s in tier_a}
    tier_b = [s for s in pool
              if id(s) not in chosen_a and s.n_verified == 1 and s.target >= 0
              and not bool(s.dead_mask.any()) and s.chosen_verified
              and s.raw_gap >= raw_gap_min and s.geo_gap < geo_gap_min]
    tier_a.sort(key=lambda s: (s.seed, s.row))
    tier_b.sort(key=lambda s: (s.seed, s.row))

    def round_robin(pooled: Sequence[LabelSample], budget: int,
                    taken: list[LabelSample]) -> list[LabelSample]:
        by_action: dict[int, list[LabelSample]] = {}
        for sample in pooled:
            by_action.setdefault(sample.target, []).append(sample)
        used: dict[int, int] = {}
        for sample in taken:
            used[sample.target] = used.get(sample.target, 0) + 1
        picked: list[LabelSample] = []
        actions = sorted(by_action)
        cursor = {action: 0 for action in actions}
        while len(picked) < budget:
            progressed = False
            for action in actions:
                if len(picked) >= budget:
                    break
                if used.get(action, 0) >= per_action_cap:
                    continue
                index = cursor[action]
                rows = by_action[action]
                if index >= len(rows):
                    continue
                picked.append(rows[index])
                cursor[action] = index + 1
                used[action] = used.get(action, 0) + 1
                progressed = True
            if not progressed:
                break
        return picked

    picked = round_robin(tier_a, n, [])
    used_a = len(picked)
    if len(picked) < n:
        picked.extend(round_robin(tier_b, n - len(picked), picked))
    picked.sort(key=lambda s: (s.seed, s.row))
    counts: dict[str, int] = {}
    for sample in picked:
        counts[str(sample.target)] = counts.get(str(sample.target), 0) + 1
    majority = max(counts.values()) / len(picked) if picked else 0.0
    return picked, {
        "requested": int(n),
        "selected": len(picked),
        "per_action_cap": int(per_action_cap),
        "raw_gap_min": float(raw_gap_min),
        "geo_gap_min": float(geo_gap_min),
        "selection_seed": int(seed),
        "tier_a_geometric_agreement": int(used_a),
        "tier_b_discount_only": int(len(picked) - used_a),
        "pool_tier_a": len(tier_a),
        "pool_tier_b": len(tier_b),
        "pool_total": len(pool),
        "target_action_counts": dict(sorted(counts.items(), key=lambda kv: int(kv[0]))),
        "distinct_target_actions": len(counts),
        "majority_baseline_top1": float(majority),
        "distinct_seeds": len({s.seed for s in picked}),
        "distinct_shards": len({s.shard for s in picked}),
        "label_rule": (
            "tier A = exactly one verified candidate, alive, chosen==discounted "
            "top1, discounted margin >= raw_gap_min, undiscounted margin >= "
            "geo_gap_min; tier B = the same with undiscounted margin 0 (the "
            "preference is the 5.0 discount). unknown candidates are never "
            "negatives: the target is the single verified action."),
    }


def input_duplicate_conflicts(samples: Sequence[LabelSample], dataset: S1Dataset,
                              *, max_report: int = 5) -> dict[str, Any]:
    """Count exact-input samples that carry *different* targets.

    If two byte-identical observations have different labels, no model can fit
    both and a <100 % train accuracy is a data property, not a bug.  This is the
    check diagnostic 1 falls back on when the small fit misses 95 %.
    """

    keys = [sample.key() for sample in samples]
    batch = dataset.take(keys)
    digests: dict[str, int] = {}
    conflicts: dict[str, set[int]] = {}
    for index, sample in enumerate(batch["labels"]):
        fingerprint = (
            batch["play"][index].tobytes() + batch["hud"][index].tobytes()
            + batch["act_hist"][index].tobytes())
        digest = hashlib.sha1(fingerprint).hexdigest()
        digests.setdefault(digest, 0)
        digests[digest] += 1
        conflicts.setdefault(digest, set()).add(int(sample.target))
    duplicated = {digest: count for digest, count in digests.items() if count > 1}
    conflicted = {digest: sorted(targets) for digest, targets in conflicts.items()
                  if len(targets) > 1}
    return {
        "samples": len(samples),
        "distinct_inputs": len(digests),
        "duplicate_input_groups": len(duplicated),
        "duplicate_samples": int(sum(count - 1 for count in duplicated.values())),
        "conflicting_input_groups": len(conflicted),
        "conflicting_samples": int(sum(digests[digest] for digest in conflicted)),
        "examples": [{"targets": targets} for targets in list(conflicted.values())[:max_report]],
        "note": ("identical (play, hud, act_hist) bytes with different targets; "
                 "such samples bound the achievable train accuracy below 100 %"),
    }


# ---------------------------------------------------------------------------
# label variants (diagnostic 4)
# ---------------------------------------------------------------------------
def target_distribution(sample: LabelSample, *, variant: str = "raw",
                        tau: float = 1.0) -> np.ndarray:
    """One teacher target distribution, ``(18,)`` summing to 1.

    * ``raw`` — ``softmax(raw_geo_score / tau)``: the stored scores, i.e. the
      unverified candidates already carry the teacher's -5.0 discount.
    * ``undiscounted`` — the discount added back on ``unknown`` candidates: the
      implied pre-discount geometry.  Isolates *how much of the target shape is
      the discount*.
    * ``chosen`` — one-hot on ``chosen_plan.first_action``.
    * ``verified`` — the stored scores renormalised over the verified support
      (uniform over that support when they tie, and a one-hot fallback when the
      support is empty).
    * ``verified_uniform`` — uniform over the verified support.
    """

    if variant not in LABEL_VARIANTS:
        raise S1DataError(f"unknown label variant {variant!r}; expected one of "
                          f"{LABEL_VARIANTS}")
    scores = sample.scores
    if variant == "raw":
        return softmax_scores(scores.reshape(1, -1), tau)[0]
    if variant == "undiscounted":
        return softmax_scores(sample.undiscounted_scores.reshape(1, -1), tau)[0]
    if variant == "chosen":
        probs = np.zeros(N_ACTIONS, dtype=np.float64)
        action = sample.target if sample.target >= 0 else 0
        probs[action] = 1.0
        return probs
    support = np.asarray(sample.verified_mask, dtype=bool)
    if not support.any():
        probs = np.zeros(N_ACTIONS, dtype=np.float64)
        probs[sample.target if sample.target >= 0 else 0] = 1.0
        return probs
    if variant == "verified_uniform":
        probs = support.astype(np.float64)
        return probs / probs.sum()
    masked = np.where(support, scores, -np.inf)
    shifted = (masked - masked.max()) / float(tau)
    exponent = np.exp(shifted)          # exp(-inf) == 0, so unsupported -> exact 0
    return exponent / exponent.sum()


# ---------------------------------------------------------------------------
# perturbations (diagnostic 2)
# ---------------------------------------------------------------------------
def _check_plane(plane: np.ndarray) -> np.ndarray:
    array = np.asarray(plane)
    if array.dtype != np.uint8:
        raise S1DataError(f"play plane dtype {array.dtype} is not uint8")
    if array.shape != PLAY_SHAPE:
        raise S1DataError(f"play plane shape {array.shape} != {PLAY_SHAPE}")
    return array


def background_value(plane: np.ndarray) -> int:
    """The modal pixel value of a play stack (the empty-playfield level)."""

    array = _check_plane(plane)
    values, counts = np.unique(array, return_counts=True)
    return int(values[int(np.argmax(counts))])


def marker_centre(plane: np.ndarray) -> tuple[int, int]:
    """``(row, col)`` of the player marker: the centroid of the brightest pixels.

    obs-v3 keeps the playfield at 1/4 resolution and the self marker is the
    brightest object on it; the centroid of the global-maximum pixels is a
    stable, cheap locator (it is *not* a state estimate and is only used to
    place the occlusion patch).
    """

    array = _check_plane(plane)
    brightest = array.max(axis=0)
    rows, cols = np.nonzero(brightest == brightest.max())
    if rows.size == 0:  # pragma: no cover - a plane always has pixels
        return PLAY_SHAPE[1] // 2, PLAY_SHAPE[2] // 2
    return int(round(float(rows.mean()))), int(round(float(cols.mean())))


def roll_plane(plane: np.ndarray, *, dy: int = 3, dx: int = 8) -> np.ndarray:
    """Torus-shift the whole stack (the "same state, shifted image" probe)."""

    array = _check_plane(plane)
    shifted = np.roll(np.roll(array, dy, axis=1), dx, axis=2)
    return np.ascontiguousarray(shifted)


def occlude_patch(plane: np.ndarray, *, height: int = 16, width: int = 12,
                  centre: tuple[int, int] | None = None) -> np.ndarray:
    """Fill the patch around the self marker with the background level."""

    array = _check_plane(plane).copy()
    value = background_value(array)
    row, col = centre if centre is not None else marker_centre(array)
    rows, cols = array.shape[1:]
    r0 = max(0, min(rows, row - height // 2))
    c0 = max(0, min(cols, col - width // 2))
    array[:, r0:min(rows, r0 + height), c0:min(cols, c0 + width)] = np.uint8(value)
    return array


def bullet_mask(plane: np.ndarray, *, delta: int = 10) -> np.ndarray:
    """Pixels at least ``delta`` above the background: the bullet/target layer."""

    array = _check_plane(plane)
    threshold = background_value(array) + int(delta)
    return array > threshold


def translate_bullets(plane: np.ndarray, *, dy: int = 4, dx: int = 6,
                      delta: int = 10) -> np.ndarray:
    """Move only the bright (bullet) layer, leaving the background in place."""

    array = _check_plane(plane)
    mask = bullet_mask(array, delta=delta)
    background = np.uint8(background_value(array))
    out = array.copy()
    out[mask] = background
    moved = np.zeros_like(array)
    moved[mask] = array[mask]
    shifted = np.roll(np.roll(moved, dy, axis=1), dx, axis=2)
    target = shifted > 0
    out[target] = shifted[target]
    return out


def shuffle_history(history: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Permute the 8 action-history rows (order is the only thing it encodes)."""

    array = np.asarray(history)
    if array.shape != ACT_HIST_SHAPE:
        raise S1DataError(f"act_hist shape {array.shape} != {ACT_HIST_SHAPE}")
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(array[rng.permutation(array.shape[0])])


def zero_history(history: np.ndarray) -> np.ndarray:
    array = np.asarray(history)
    if array.shape != ACT_HIST_SHAPE:
        raise S1DataError(f"act_hist shape {array.shape} != {ACT_HIST_SHAPE}")
    return np.zeros_like(array)


def changed_fraction(before: np.ndarray, after: np.ndarray) -> float:
    """Fraction of values that differ between two same-shaped uint8 arrays."""

    left = np.asarray(before)
    right = np.asarray(after)
    if left.shape != right.shape:
        raise S1DataError(f"shape mismatch {left.shape} != {right.shape}")
    return float(np.mean(left != right))


# ---------------------------------------------------------------------------
# batch packing
# ---------------------------------------------------------------------------
def pack_batch(play: np.ndarray, hud: np.ndarray, act_hist: np.ndarray) -> dict[str, np.ndarray]:
    """uint8 ``(N,...)`` planes -> the obs-v3 normalised float32 arrays."""

    play = np.asarray(play, dtype=np.uint8)
    hud = np.asarray(hud, dtype=np.uint8)
    act_hist = np.asarray(act_hist, dtype=np.uint8)
    if play.ndim != 4 or tuple(play.shape[1:]) != PLAY_SHAPE:
        raise S1DataError(f"play batch shape {play.shape} != (N,{PLAY_SHAPE})")
    if hud.ndim != 3 or tuple(hud.shape[1:]) != HUD_SHAPE:
        raise S1DataError(f"hud batch shape {hud.shape} != (N,{HUD_SHAPE})")
    if act_hist.ndim != 3 or tuple(act_hist.shape[1:]) != ACT_HIST_SHAPE:
        raise S1DataError(
            f"act_hist batch shape {act_hist.shape} != (N,{ACT_HIST_SHAPE})")
    return {
        "play": np.stack([obs_spec_v3.normalize_play(row) for row in play]),
        "hud": np.stack([obs_spec_v3.normalize_hud(row) for row in hud]),
        "act_hist": np.stack([obs_spec_v3.normalize_action_history(row)
                              for row in act_hist]),
    }


__all__ = [
    "ACT_HIST_FILE",
    "ACT_HIST_SHAPE",
    "HUD_FILE",
    "HUD_SHAPE",
    "LABEL_VARIANTS",
    "LabelSample",
    "N_ACTIONS",
    "PLAY_FILE",
    "PLAY_SHAPE",
    "S1DataError",
    "S1Dataset",
    "ShardPlanes",
    "ShardRef",
    "TRAIN_SEEDS",
    "UNVERIFIED_DISCOUNT",
    "background_value",
    "bullet_mask",
    "changed_fraction",
    "input_duplicate_conflicts",
    "load_shards",
    "marker_centre",
    "occlude_patch",
    "pack_batch",
    "parse_label_row",
    "read_label_rows",
    "roll_plane",
    "select_small_fit",
    "shuffle_history",
    "target_distribution",
    "translate_bullets",
    "zero_history",
]
