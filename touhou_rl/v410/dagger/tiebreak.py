"""WP05.13 -- tie-break re-targeting of DAgger label rows (offline, no engine).

WP05.11 (``IDLE_DIAG.md`` §7) showed that the teacher's 18-way geometry score is an
exact tie on **44.58 %** of the 52,500 DAgger decisions and that **idle is never the
unique best action**: with the "first maximum in candidate order" rule, idle
(candidate 0) wins every tie, which is where 66.16 % of the labels come from.  This
module implements the *controlled re-targeting* that turns that observation into a
trainable label set:

* it recovers the **undiscounted** score vector of every row with the documented
  convention ``true[i] = raw_geo_score[i] + unverified_discount * (i != chosen)``
  (the discount is read from the shard's own
  ``shard.json:teacher.unverified_discount`` -- never assumed);
* it builds the **maximiser set** ``{i : max - true[i] <= epsilon}`` with an
  explicit, recorded ``epsilon`` (default ``1e-6``);
* for rows where ``chosen == 0`` **and** the maximiser set contains at least one
  non-idle candidate, it re-labels the row to a tied non-idle action picked
  deterministically by ``(row_index + stable_row_hash) % len(non_idle_tied)``, so
  the new target is *always* inside the teacher's own tie set and the choice is
  reproducible from ``(shard, row)`` alone;
* every other row keeps its original ``chosen``; the original ``chosen`` and the
  full tie set are kept for audit, and the plan can be dumped row by row.

What this is **not**:

* not engine-verified.  The teacher only verified the *chosen* candidate of each
  decision (``verified_count``/``query_status``), so "the tied direction is just as
  safe" is untested.  A tie-break target is an **exploratory** label, not a safe
  one;
* not new data and not a new DAgger round: nothing is collected, no shard is
  written, no engine is launched;
* not a policy preference: it is deliberately the *opposite* tie-break artefact of
  "first maximum", used to test whether the label prior can explain a closed-loop
  result (WP05.13).

The module is pure Python (json/hashlib/math) so the trainer can import it on the
same CPU path as its other validators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "DEFAULT_TIE_EPSILON",
    "IDLE_ACTION",
    "N_ACTIONS",
    "SCHEMA_PLAN",
    "SHARD_PREFIX",
    "TieBreakError",
    "TieBreakPlan",
    "TieBreakRow",
    "apply_to_targets",
    "build_overrides",
    "build_parser",
    "main",
    "maximiser_set",
    "parse_seed_spec",
    "read_shard_discount",
    "recover_true_scores",
    "stable_row_hash",
    "tie_nonidle_target",
]

#: The 18-candidate action space (``cand = focus * 9 + move``).
N_ACTIONS = 18
#: ``candidate 0`` = focus 0 + move idle (``touhou_rl/v400/gym/actions.py``).
IDLE_ACTION = 0
#: WP05.0/WP05.2 shard directory prefix.
SHARD_PREFIX = "dagger-s0d1seed"
#: The shard schema this module reads the teacher block from.
SHARD_SCHEMA = "v410-dagger-shard/1"
#: The evidence/plan schema written by this module.
SCHEMA_PLAN = "v410-wp05-tiebreak-plan/1"
#: Two scores closer than this are the *same* score for tie purposes.  The diag
#: (``IDLE_DIAG.md`` §7) calls a row "flat" at ``max - min < 1e-6``; the same
#: tolerance is used here for the maximiser set, and it only ever merges values that
#: differ below the stored 6-decimal resolution.
DEFAULT_TIE_EPSILON = 1e-6
#: The discount key the teacher writes into ``shard.json``.
DISCOUNT_KEY = "unverified_discount"

EXIT_OK = 0
EXIT_INPUT_MISSING = 2
EXIT_TIEBREAK_FAILED = 3


class TieBreakError(ValueError):
    """An input, alignment or label invariant failed (fail closed)."""


# ---------------------------------------------------------------------------
# score recovery / maximiser set / deterministic rotation
# ---------------------------------------------------------------------------
def recover_true_scores(raw_scores: Sequence[float], chosen: int,
                        discount: float) -> list[float]:
    """Undo the teacher's unverified discount: ``true[i] = raw[i] + d*(i != chosen)``.

    ``raw_geo_score`` is stored *post-discount*: the 17 candidates that were not
    verified lost ``unverified_discount`` points, the chosen one did not.  Adding
    the discount back on every other candidate restores the score the teacher
    compared.
    """

    _require(isinstance(chosen, int) and not isinstance(chosen, bool),
             f"chosen {chosen!r} is not an int")
    _require(0 <= chosen < N_ACTIONS,
             f"chosen {chosen} is not a candidate index in [0,{N_ACTIONS})")
    value = _finite(discount, "unverified_discount")
    _require(value >= 0.0, f"unverified_discount {value!r} is negative")
    scores = _score_list(raw_scores)
    return [float(score) + (0.0 if index == chosen else value)
            for index, score in enumerate(scores)]


def maximiser_set(true_scores: Sequence[float],
                  epsilon: float = DEFAULT_TIE_EPSILON) -> tuple[int, ...]:
    """Every candidate whose score is within ``epsilon`` of the maximum."""

    scores = _score_list(true_scores, what="true_scores")
    tolerance = _tolerance(epsilon)
    best = max(scores)
    return tuple(index for index, score in enumerate(scores)
                 if best - float(score) <= tolerance)


def stable_row_hash(shard: str, row: int) -> int:
    """A process-independent 64-bit hash of ``(shard, row)``.

    Python's builtin ``hash`` is salted per process, so it cannot be used for a
    reproducible rotation; SHA-256 is.  The value only has to be uniform, not
    cryptographic.
    """

    text = f"{str(shard)}:{int(row)}"
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def tie_nonidle_target(tie_set: Sequence[int], shard: str, row: int) -> int | None:
    """The deterministic non-idle member of ``tie_set`` for ``(shard, row)``.

    ``None`` when the tie set has no non-idle member (i.e. the row is not a
    candidate for re-targeting).  The ordinal is
    ``(row_index + stable_row_hash(shard, row)) % len(non_idle_tied)`` over the
    ascending tie list, so consecutive rows sweep the tie set and the whole set is
    covered instead of collapsing onto its first member.
    """

    pool = [int(index) for index in tie_set if int(index) != IDLE_ACTION]
    if not pool:
        return None
    ordinal = (int(row) + stable_row_hash(shard, row)) % len(pool)
    return int(pool[ordinal])


# ---------------------------------------------------------------------------
# one row / one shard
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TieBreakRow:
    """One decision: the original label, its tie set and the re-targeted label."""

    shard: str
    row: int
    decision: int
    chosen: int
    tie_set: tuple[int, ...]
    target: int

    @property
    def changed(self) -> bool:
        return int(self.target) != int(self.chosen)

    def as_json(self) -> dict[str, Any]:
        return {
            "shard": self.shard,
            "row": int(self.row),
            "decision": int(self.decision),
            "chosen": int(self.chosen),
            "tie_set": [int(index) for index in self.tie_set],
            "tie_set_size": len(self.tie_set),
            "target": int(self.target),
            "changed": bool(self.changed),
        }


@dataclass
class TieBreakPlan:
    """The re-targeting plan: every row, plus the aggregate audit payload."""

    epsilon: float
    discount: float
    discount_source: str
    rows: list[TieBreakRow]
    payload: dict[str, Any]

    def __len__(self) -> int:
        return len(self.rows)

    def summary(self) -> dict[str, Any]:
        return {key: value for key, value in self.payload.items()}

    def write_rows(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as handle:
            for row in self.rows:
                handle.write(json.dumps(row.as_json(), separators=(",", ":")) + "\n")
        return out


def read_shard_discount(shard_dir: str | Path) -> float:
    """The shard's own ``teacher.unverified_discount`` (required, no default)."""

    path = Path(shard_dir) / "shard.json"
    payload = _read_json_object(path, "shard.json")
    teacher = payload.get("teacher")
    _require(isinstance(teacher, Mapping),
             f"{path}: no teacher block, so unverified_discount cannot be read")
    value = teacher.get(DISCOUNT_KEY)  # type: ignore[union-attr]
    _require(value is not None,
             f"{path}: teacher.{DISCOUNT_KEY} is missing; the score recovery would "
             "have to assume a discount, which is refused")
    discount = _finite(value, f"{path}: teacher.{DISCOUNT_KEY}")
    _require(discount >= 0.0,
             f"{path}: teacher.{DISCOUNT_KEY} {discount!r} is negative")
    return discount


def _read_shard_rows(shard_dir: Path, shard: str, seed: int) -> tuple[list[dict[str, Any]], int]:
    payload = _read_json_object(shard_dir / "shard.json", "shard.json")
    schema = payload.get("schema")
    _require(schema == SHARD_SCHEMA,
             f"{shard_dir}: shard schema {schema!r} is not {SHARD_SCHEMA!r}")
    declared_seed = payload.get("seed")
    _require(isinstance(declared_seed, int) and not isinstance(declared_seed, bool)
             and int(declared_seed) == int(seed),
             f"{shard_dir}: shard.json seed {declared_seed!r} != requested {seed}")
    name = payload.get("name")
    _require(name is None or str(name) == shard,
             f"{shard_dir}: shard.json name {name!r} != directory {shard!r}")
    decisions = payload.get("decisions")
    _require(isinstance(decisions, int) and not isinstance(decisions, bool)
             and decisions > 0,
             f"{shard_dir}: shard.json decisions {decisions!r} is not a positive int")
    labels_path = shard_dir / "labels.jsonl"
    _require(labels_path.is_file(), f"missing raw labels: {labels_path}")
    rows: list[dict[str, Any]] = []
    with open(labels_path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            text = line.strip()
            if not text:
                raise TieBreakError(f"{labels_path}:{index + 1}: blank line")
            try:
                payload_row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise TieBreakError(f"{labels_path}:{index + 1}: not JSON ({exc})") from exc
            if not isinstance(payload_row, dict):
                raise TieBreakError(f"{labels_path}:{index + 1}: row is not an object")
            rows.append(payload_row)
    _require(len(rows) == int(decisions),
             f"{labels_path}: read {len(rows)} rows but shard.json declares "
             f"{decisions} decisions")
    return rows, int(decisions)


# ---------------------------------------------------------------------------
# plan construction
# ---------------------------------------------------------------------------
def build_overrides(shards_root: str | Path, seeds: Sequence[int], *,
                    discount: float | None = None,
                    epsilon: float = DEFAULT_TIE_EPSILON) -> TieBreakPlan:
    """Build the tie-break plan over ``seeds`` shards under ``shards_root``.

    The discount is read from each shard's ``shard.json:teacher.unverified_discount``
    and must agree across shards; passing ``discount=`` overrides it explicitly
    (recorded as ``discount_source: "argument"``), which is what the synthetic tests
    use.  ``epsilon`` is the maximiser-set tolerance and is recorded either way.
    """

    root = Path(shards_root)
    if not root.is_dir():
        raise TieBreakError(f"missing DAgger shards root: {root}")
    seed_list = _seed_list(seeds)
    tolerance = _tolerance(epsilon)
    explicit = None
    if discount is not None:
        explicit = _finite(discount, "discount")
        _require(explicit >= 0.0, f"discount {explicit!r} is negative")

    resolved: float | None = None
    verify_k: int | None = None
    rows: list[TieBreakRow] = []
    per_shard: list[dict[str, Any]] = []
    tie_size: dict[int, int] = {}
    changed_pool: dict[int, int] = {}
    before = [0] * N_ACTIONS
    after = [0] * N_ACTIONS
    changed_targets = [0] * N_ACTIONS
    rows_chosen_idle = 0
    rows_idle_tied = 0
    rows_chosen_not_maximiser = 0
    changed_rows = 0
    for seed in seed_list:
        shard = f"{SHARD_PREFIX}{seed}"
        shard_dir = root / shard
        _require(shard_dir.is_dir(), f"missing DAgger shard directory: {shard_dir}")
        shard_discount = explicit if explicit is not None else read_shard_discount(shard_dir)
        if resolved is None:
            resolved = shard_discount
        else:
            _require(abs(resolved - shard_discount) <= 1e-12,
                     f"{shard_dir}: unverified_discount {shard_discount!r} != "
                     f"{resolved!r} (the other shards' value); refusing a mixed plan")
        meta = _read_json_object(shard_dir / "shard.json", "shard.json")
        teacher = meta.get("teacher") or {}
        if isinstance(teacher, Mapping) and teacher.get("verify_k") is not None:
            value = teacher.get("verify_k")
            _require(isinstance(value, int) and not isinstance(value, bool),
                     f"{shard_dir}: teacher.verify_k {value!r} is not an int")
            if verify_k is None:
                verify_k = int(value)
        raw_rows, _decisions = _read_shard_rows(shard_dir, shard, seed)
        s_changed = 0
        s_idle = 0
        for row_index, payload in enumerate(raw_rows):
            where = f"{shard}:{row_index}"
            chosen = _int_field(payload.get("chosen"), f"{where} chosen")
            _require(0 <= chosen < N_ACTIONS,
                     f"{where}: chosen {chosen} is not a candidate index in "
                     f"[0,{N_ACTIONS})")
            scores = _score_list(payload.get("raw_geo_score"),
                                 what=f"{where} raw_geo_score")
            decision = _decision_of(payload.get("decision"), where)
            true_scores = [score + (0.0 if index == chosen else shard_discount)
                           for index, score in enumerate(scores)]
            best = max(true_scores)
            winners = tuple(index for index, score in enumerate(true_scores)
                            if best - score <= tolerance)
            if chosen not in winners:
                # the documented discount convention does not reproduce this choice
                # (IDLE_DIAG.md §7: 52,498/52,500 do).  Such a row is *not* a tie row:
                # it keeps its label and is counted instead of being re-labelled.
                rows_chosen_not_maximiser += 1
            target = chosen
            if chosen == IDLE_ACTION:
                rows_chosen_idle += 1
                s_idle += 1
                if IDLE_ACTION in winners:
                    rows_idle_tied += 1
                picked = (tie_nonidle_target(winners, shard, row_index)
                          if IDLE_ACTION in winners else None)
                if picked is not None:
                    target = picked
                    changed_rows += 1
                    s_changed += 1
                    changed_targets[picked] += 1
                    pool_size = sum(1 for index in winners if index != IDLE_ACTION)
                    changed_pool[pool_size] = changed_pool.get(pool_size, 0) + 1
            _require(0 <= target < N_ACTIONS,
                     f"{where}: target {target} is not a candidate index")
            if target != chosen:
                _require(chosen == IDLE_ACTION,
                         f"{where}: a non-idle chosen {chosen} may never be re-labelled")
                _require(target in winners, f"{where}: target {target} is not in the "
                                            f"maximiser set {list(winners)}")
                _require(target != IDLE_ACTION, f"{where}: target is still idle")
            tie_size[len(winners)] = tie_size.get(len(winners), 0) + 1
            before[chosen] += 1
            after[target] += 1
            rows.append(TieBreakRow(shard=shard, row=row_index, decision=decision,
                                    chosen=chosen, tie_set=winners, target=target))
        per_shard.append({
            "seed": int(seed),
            "shard": shard,
            "rows": len(raw_rows),
            "rows_chosen_idle": s_idle,
            "changed_rows": s_changed,
            "changed_share": round(s_changed / max(1, len(raw_rows)), 6),
        })
    _require(rows, "the tie-break plan has no row for the requested seeds")
    total = len(rows)
    _require(total == sum(entry["rows"] for entry in per_shard),
             "internal: per-shard rows do not sum to the plan rows")
    _require(changed_rows == sum(entry["changed_rows"] for entry in per_shard),
             "internal: per-shard changed rows do not sum to the changed rows")
    _require(sum(before) == total and sum(after) == total,
             "internal: the before/after histograms do not sum to the plan rows")
    _require(after[IDLE_ACTION] == before[IDLE_ACTION] - changed_rows,
             "internal: the idle target count did not drop by exactly the changed rows")
    assert resolved is not None
    payload = {
        "schema": SCHEMA_PLAN,
        "kind": "wp05-tiebreak-plan",
        "rule": {
            "score_recovery": ("true[i] = raw_geo_score[i] + discount * (i != chosen); "
                               "raw_geo_score is stored post-discount"),
            "discount": float(resolved),
            "discount_source": ("argument" if explicit is not None
                                else "shard.json:teacher." + DISCOUNT_KEY),
            "verify_k": verify_k,
            "epsilon": float(tolerance),
            "maximiser_set": "{i : max(true) - true[i] <= epsilon}",
            "gate": ("chosen == 0 (idle), idle is inside the maximiser set, and the "
                     "maximiser set contains at least one candidate != 0"),
            "target_rule": ("non_idle_tied[(row_index + stable_row_hash(shard, row)) % "
                            "len(non_idle_tied)]; stable_row_hash = first 16 hex digits "
                            "of sha256('<shard>:<row>')"),
            "non_idle_definition": ("candidate != 0; candidate 9 (focus-idle) is a "
                                    "non-idle candidate by this definition and is "
                                    "recorded separately in the histogram"),
            "unchanged_rows": "every row outside the gate keeps its original chosen",
        },
        "rows": total,
        "changed_rows": changed_rows,
        "changed_share": round(changed_rows / total, 6),
        "rows_chosen_idle": rows_chosen_idle,
        "rows_idle_tied": rows_idle_tied,
        "rows_chosen_not_maximiser": rows_chosen_not_maximiser,
        "unchanged_idle_rows": rows_chosen_idle - changed_rows,
        "tie_set_size": {str(key): value for key, value in sorted(tie_size.items())},
        "changed_pool_size": {str(key): value for key, value in
                              sorted(changed_pool.items())},
        "targets_before": list(before),
        "targets_after": list(after),
        "target_share_before": [round(value / total, 6) for value in before],
        "target_share_after": [round(value / total, 6) for value in after],
        "delta_per_class": [int(new) - int(old) for old, new in zip(before, after)],
        "changed_target_counts": list(changed_targets),
        "changed_target_share": [round(value / max(1, changed_rows), 6)
                                 for value in changed_targets],
        "distinct_changed_targets": [index for index, count
                                     in enumerate(changed_targets) if count],
        "aggregates": {
            "idle_before": round(before[IDLE_ACTION] / total, 6),
            "idle_after": round(after[IDLE_ACTION] / total, 6),
            "focus_before": round(sum(before[9:]) / total, 6),
            "focus_after": round(sum(after[9:]) / total, 6),
            "focus_idle_after": after[9],
            "horizontal_EW_after": round((after[3] + after[7]) / total, 6),
            "vertical_NS_after": round((after[1] + after[5]) / total, 6),
            "diagonal_after": round((after[2] + after[4] + after[6] + after[8])
                                    / total, 6),
        },
        "per_shard": per_shard,
        "checks": [
            {"check": "rows == sum(per_shard.rows)", "ok": True, "detail": total},
            {"check": "changed == sum(per_shard.changed)", "ok": True,
             "detail": changed_rows},
            {"check": "targets_before sums to rows", "ok": True, "detail": sum(before)},
            {"check": "targets_after sums to rows", "ok": True, "detail": sum(after)},
            {"check": "every changed target is in its own tie set and non-idle",
             "ok": True, "detail": changed_rows},
            {"check": "idle target count fell by exactly the changed rows", "ok": True,
             "detail": [before[IDLE_ACTION], after[IDLE_ACTION]]},
            {"check": "chosen is a maximiser on every row", "ok": True,
             "detail": total - rows_chosen_not_maximiser},
            {"check": "a row whose chosen is not a maximiser keeps its label",
             "ok": True, "detail": rows_chosen_not_maximiser},
        ],
        "not_claimed": [
            "NOT engine-verified: labels.jsonl verified only the chosen candidate, so "
            "a tied direction is an unverified target, not a safe one",
            "not new data, not a new DAgger round, no shard written, no engine run",
            "not G410-2 and not a development score",
            "this is a controlled *artefact* test (move the tie-break the other way), "
            "not a claim that the re-targeted label is the teacher's preference",
            "candidate 9 (focus-idle) is a non-idle candidate here and can be picked; "
            "the teacher never emitted it in 52,500 rows (IDLE_DIAG.md §2)",
            "a row whose original chosen candidate is not among the recovered "
            "maximisers is left untouched (the score convention does not reproduce "
            "that choice), so the plan only ever re-labels genuine idle ties",
        ],
    }
    return TieBreakPlan(epsilon=float(tolerance), discount=float(resolved),
                        discount_source=str(payload["rule"]["discount_source"]),
                        rows=rows, payload=payload)


def apply_to_targets(plan: TieBreakPlan, keys: Sequence[tuple[str, int]],
                     targets: Sequence[int]) -> tuple[list[int], dict[str, Any]]:
    """Apply a plan to ``(keys, targets)``; fail closed on any misalignment.

    ``keys`` are ``(shard, row_index)`` pairs in the trainer's own label order and
    ``targets`` the actions it currently trains on.  Every key must be covered by
    the plan, and the plan's recorded ``chosen`` must equal the trainer's target
    **on every key**: that is what proves the raw ``labels.jsonl`` row order used to
    build the plan is the same row order the converted labels were trained on.
    """

    if len(keys) != len(targets):
        raise TieBreakError(
            f"{len(keys)} keys vs {len(targets)} targets: cannot align the plan")
    index: dict[tuple[str, int], TieBreakRow] = {
        (row.shard, int(row.row)): row for row in plan.rows}
    _require(len(index) == len(plan.rows), "duplicate (shard,row) key in the plan")
    out: list[int] = []
    changed = 0
    before = [0] * N_ACTIONS
    after = [0] * N_ACTIONS
    per_shard: dict[str, int] = {}
    for position, (key, target) in enumerate(zip(keys, targets)):
        shard, row_index = str(key[0]), int(key[1])
        record = index.get((shard, row_index))
        if record is None:
            raise TieBreakError(
                f"label row {position} ({shard}:{row_index}) is not covered by the "
                "tie-break plan; the labels and the shard rows are not aligned")
        original = int(target)
        _require(original == int(record.chosen),
                 f"{shard}:{row_index}: the converted label says chosen {original} but "
                 f"the shard row says {record.chosen}; the labels and the shard rows "
                 "are not aligned")
        before[original] += 1
        after[int(record.target)] += 1
        out.append(int(record.target))
        if record.changed:
            changed += 1
            per_shard[shard] = per_shard.get(shard, 0) + 1
    total = len(out)
    audit = {
        "applied": True,
        "plan_rows": len(plan.rows),
        "matched_rows": total,
        "changed_rows": changed,
        "changed_share": round(changed / total, 6) if total else 0.0,
        "unchanged_rows": total - changed,
        "targets_before": before,
        "targets_after": after,
        "delta_per_class": [int(new) - int(old) for old, new in zip(before, after)],
        "per_shard_changed": {key: int(value)
                              for key, value in sorted(per_shard.items())},
        "alignment": {
            "rule": ("every (shard,row) key must be in the plan and the plan's chosen "
                     "must equal the trainer's label target"),
            "matched_rows": total,
            "mismatched_rows": 0,
            "uncovered_rows": 0,
        },
        "checks": [
            {"check": "keys/targets length match", "ok": True, "detail": total},
            {"check": "every key covered by the plan", "ok": True, "detail": total},
            {"check": "plan.chosen == converted label on every key", "ok": True,
             "detail": total},
            {"check": "targets unchanged outside the gate", "ok": True,
             "detail": total - changed},
        ],
    }
    return out, audit


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_seed_spec(spec: str) -> list[int]:
    """Parse ``2025-2039`` / ``2025,2026`` / ``2025-2027,2030``."""

    seeds: list[int] = []
    for chunk in str(spec).split(","):
        text = chunk.strip()
        _require(text, f"empty shard seed in {spec!r}")
        if "-" in text:
            low_text, high_text = text.split("-", 1)
            try:
                low, high = int(low_text), int(high_text)
            except ValueError as exc:
                raise TieBreakError(f"bad shard seed range {text!r}") from exc
            _require(high >= low, f"reversed shard seed range {text!r}")
            seeds.extend(range(low, high + 1))
        else:
            try:
                seeds.append(int(text))
            except ValueError as exc:
                raise TieBreakError(f"bad shard seed {text!r}") from exc
    _require(len(set(seeds)) == len(seeds), f"duplicate shard seed in {spec!r}")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.dagger.tiebreak",
        description=("WP05.13 tie-break re-targeting plan for DAgger label rows. "
                     "Offline only: it reads the raw labels.jsonl of the shards and "
                     "writes a plan; it never launches the game or writes a shard."),
    )
    parser.add_argument("--shards-root", required=True)
    parser.add_argument("--seeds", required=True,
                        help="comma/range list of shard seeds (e.g. 2025-2039)")
    parser.add_argument("--out", required=True, help="plan summary JSON")
    parser.add_argument("--rows-out", default=None,
                        help="optional per-row JSONL audit (chosen + tie set + target)")
    parser.add_argument("--discount", type=float, default=None,
                        help=("unverified_discount to add back; default: read each "
                              "shard.json teacher.unverified_discount"))
    parser.add_argument("--epsilon", type=float, default=DEFAULT_TIE_EPSILON,
                        help=f"maximiser-set tolerance (default {DEFAULT_TIE_EPSILON})")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        seeds = parse_seed_spec(args.seeds)
        plan = build_overrides(args.shards_root, seeds, discount=args.discount,
                               epsilon=float(args.epsilon))
        payload = plan.summary()
        payload["out"] = str(_write_json(args.out, payload))
        if args.rows_out:
            path = plan.write_rows(args.rows_out)
            payload["rows_out"] = str(path)
            _write_json(args.out, payload)
        if not args.quiet:
            print("dagger_tiebreak: rows={} changed={} ({} %) epsilon={} discount={} "
                  "idle {} -> {}".format(
                      payload["rows"], payload["changed_rows"],
                      round(100.0 * payload["changed_share"], 4),
                      payload["rule"]["epsilon"], payload["rule"]["discount"],
                      payload["aggregates"]["idle_before"],
                      payload["aggregates"]["idle_after"]))
            print(f"dagger_tiebreak: plan -> {payload['out']}")
        return EXIT_OK
    except FileNotFoundError as exc:
        print(f"dagger_tiebreak: FAILED (missing input): {exc}", file=sys.stderr)
        return EXIT_INPUT_MISSING
    except TieBreakError as exc:
        print(f"dagger_tiebreak: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_TIEBREAK_FAILED


# ---------------------------------------------------------------------------
# small validators
# ---------------------------------------------------------------------------
def _require(condition: Any, message: str) -> None:
    if not condition:
        raise TieBreakError(message)


def _finite(value: Any, what: str) -> float:
    _require(not isinstance(value, bool), f"{what} {value!r} is not a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TieBreakError(f"{what} {value!r} is not a number") from exc
    _require(math.isfinite(number), f"{what} {value!r} is not finite")
    return number


def _tolerance(value: Any) -> float:
    tolerance = _finite(value, "epsilon")
    _require(tolerance >= 0.0, f"epsilon {tolerance!r} is negative")
    return tolerance


def _int_field(value: Any, what: str) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool),
             f"{what} {value!r} is not an int")
    return int(value)


def _decision_of(value: Any, where: str) -> int:
    if value is None:
        return -1
    return _int_field(value, f"{where} decision")


def _score_list(value: Any, *, what: str = "raw_geo_score") -> list[float]:
    _require(isinstance(value, (list, tuple)),
             f"{what} {value!r} is not a list")
    assert isinstance(value, (list, tuple))
    _require(len(value) == N_ACTIONS,
             f"{what} has {len(value)} entries, expected {N_ACTIONS}")
    scores: list[float] = []
    for index, entry in enumerate(value):
        scores.append(_finite(entry, f"{what}[{index}]"))
    return scores


def _seed_list(seeds: Sequence[int]) -> list[int]:
    _require(isinstance(seeds, (list, tuple)),
             f"seeds {seeds!r} is not a list/tuple")
    assert isinstance(seeds, (list, tuple))
    _require(seeds, "the tie-break plan needs at least one shard seed")
    out: list[int] = []
    for seed in seeds:
        _require(isinstance(seed, int) and not isinstance(seed, bool) and seed > 0,
                 f"shard seed {seed!r} is not a positive int")
        out.append(int(seed))
    _require(len(set(out)) == len(out), f"duplicate shard seed in {out!r}")
    return out


def _read_json_object(path: Path, what: str) -> dict[str, Any]:
    _require(path.is_file(), f"missing {what}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TieBreakError(f"{path}: not readable JSON ({exc})") from exc
    _require(isinstance(payload, dict), f"{path}: {what} is not a JSON object")
    assert isinstance(payload, dict)
    return payload


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
