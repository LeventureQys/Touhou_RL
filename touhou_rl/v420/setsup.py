"""T08 / WP420-02 continuation: **set supervision** on the A1 safe sets.

What this module is
-------------------
The A1 label pass (:file:`evidence/T08/A1_SAFE_SET_FULL.md`) produced, for 200
frozen states on A0's own TRAIN trajectories, the set ``S(s)`` of first actions
that survived a 120-frame continuation under the frozen A0 student.  178 of
those 200 states are **proper** (``0 < |S| < 18``, all 18 arms valid); they are
the first corpus this project owns that carries a *set* rather than a single
action: the existing two-frame corpus has ``|S| ≡ 1`` everywhere because its
teacher profile ran with ``verify_k = 1`` (T04 ``VERIFIED_SET_IDLE.md`` §3.1).

This module turns those 178 states into a training set and defines the
**set-supervision loss**:

.. math::

    L_{set}(s) = -\\log \\sum_{a \\in S(s)} \\pi(a \\mid s)

i.e. "put all of the safe set's probability mass on the safe set, and stay
indifferent inside it".  That is a different objective from
``-log π(a* | s)`` on one chosen action (what A0/A0v do): it keeps the choice
inside ``S`` free instead of forcing the model to reproduce one arbitrary
member of it, and it says nothing about *which* member.

The **diagnostic** ``L_unsafe`` is recorded and never optimised::

    L_unsafe(s) = -\\log (1 - \\sum_{a \\notin S(s)} \\pi(a \\mid s))

It is computed under ``torch.no_grad`` from the same logits; algebraically
``1 - Σ_{a∉S} π = Σ_{a∈S} π``, so it must reproduce ``L_set`` up to float
rounding.  That identity is the point of keeping it: it is a numerical
cross-check of the main loss through its complement, not a second objective.
(The diagnostic saturates at ``ln(1e6)`` if the safe mass underflows float32;
the optimised ``L_set`` is computed in log space and does not saturate.)

Loss forms (round 2: one factor only)
-------------------------------------
``--loss {set_mass, uniform_in_set, hinge}`` selects the **form** of the
supervised term and nothing else; ``set_mass`` is the default and keeps the
round-1 arithmetic byte for byte.  The other two modes exist to test whether
the round-1 failure (see ``SETLOSS_FORM.md``) is specific to the form:

* ``uniform_in_set`` — ``L = -Σ_{a∈S} (1/|S|)·log π(a|s)``: the target inside
  ``S`` is the uniform distribution, which is the direct counter to a
  single-action collapse (a policy that puts all of ``S``'s mass on one member
  pays ``(1/|S|)·Σ_{a≠a*} -log π(a)`` instead of ``0``);
* ``hinge`` — ``L = max(0, m - log Σ_{a∈S} π(a) + log Σ_{a∉S} π(a))`` with the
  margin ``m`` frozen before the run (``ln 2`` by default, written into the
  config): a row that already separates the safe from the unsafe mass by a
  factor ``e^m`` contributes no gradient at all.

Note that ``L_unsafe ≡ L_set`` is an identity of the ``set_mass`` form only; in
the other two modes the diagnostic is still the set-mass complement, so it is
kept as a diagnostic and is no longer expected to equal the optimised loss.

The selector is the config key ``loss.mode`` (equivalently ``--loss`` on
``.tmp_v420_setloss/run_setsup.py``): ``tools/rl/v420.py`` is read-only this
round, so the mode travels in the config the unmodified CLI already reads.

The states
----------
Only ``2 <= |S| <= 17`` states are used.  The three excluded buckets and the
reason each is excluded (written before the run, see :data:`EXCLUSION_REASONS`):

* ``|S| = 0`` — no candidate survived ``H``; there is no safe set to put mass
  on (and no non-empty complement-free loss to compute).
* ``|S| = 1`` — no set structure at all: ``-log Σ_{a∈S} π`` degenerates to the
  single-action CE this project already has, so the state cannot distinguish
  set supervision from A0/A0v.
* ``|S| = 18`` — no constraint: every candidate survived the 120-frame horizon
  only because ``H`` is a truncation and the state sits 30-120 frames before
  the recorded death (A1 §0.10), so the loss would be identically zero for any
  policy.

The observations
----------------
An A1 state is a ``(seed, decision_frame)`` on A0's recorded TRAIN trace.  The
obs-v3 tensors the frozen student consumes there are **not** in the A1 evidence
JSON (it stores verdicts, not pixels), so they are captured once by replaying
the recorded prefix in the engine and snapshotting exactly the three planes the
frozen ``_StudentSession.student_forward`` builds
(``play (4,112,96)``, ``hud (56,160)``, ``act_hist (8,18)``, all ``uint8``,
pre-normalisation).  The capture re-derives the student's argmax at every state
and refuses the state unless it reproduces the A1 record's
``student_cand_at_state`` — that is the end-to-end proof that the captured
tensor *is* the state the label was measured on.

What this module does not do
----------------------------
It does not touch the existing trainer's defaults: ``touhou_rl/v420/train.py``
is imported for its determinism/device/JSON helpers and is **not modified**, so
the A0/A0v path is byte-for-byte what T04 ran.  It does not evaluate: the
capability measurement is the separate new instrument
``tools/rl/v420_eval_shoot.py`` (T08 ``EVAL_SHOOT_PULSE.md``), whose SHOOT pulse
is what makes ``stage_clear`` reportable at all.  An offline ``L_set`` curve is
fitting, not capability, and **this is not R1**: R1 is the retrospective
projection of the v4.1.0 WP02 curve that this project never ran.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from touhou_rl.v420 import batch_2f as B2F
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import train as T

SCHEMA_CORPUS = "v420-a1-setsup-corpus/1"
SCHEMA_DATASET = "v420-a1-setsup-dataset/1"
SCHEMA_TRAIN = "v420-a1-setsup-train/1"
SCHEMA_CONFIG = "v420-a1-setsup-train/1"

#: The A1 pass this module consumes (read-only input).
A1_SCHEMA = "v420-a1-safe-set-full/1"
A1_EVIDENCE = ("Document/Update/Alpha/v4.2.0/evidence/T08/"
               "a1_safe_set_full.json")

#: ``|S|`` bounds of a usable state.  Both ends are exclusions, not errors.
SET_MIN = 2
SET_MAX = 17
N_ACTIONS = C.N_MOVE_FOCUS
CANDIDATES = C.N_MOVE_FOCUS

#: The set-loss **forms** this module can optimise.  ``set_mass`` is the round-1
#: form and stays the default; the other two change the form and nothing else.
DEFAULT_LOSS_MODE = "set_mass"
LOSS_MODES = ("set_mass", "uniform_in_set", "hinge")

#: Human-readable form of each mode (what the report and the checkpoint carry).
LOSS_MODE_TEXT: dict[str, str] = {
    "set_mass": "-log sum_{a in S} pi(a|s)",
    "uniform_in_set": "-sum_{a in S} (1/|S|) * log pi(a|s)",
    "hinge": ("max(0, m - log sum_{a in S} pi(a) + "
              "log sum_{a not in S} pi(a))"),
}

#: The diagnostic is the same in every mode: it is the set-mass complement,
#: computed under ``no_grad`` and never optimised.
LOSS_DIAGNOSTIC_TEXT = "-log (1 - sum_{a not in S} pi(a|s))"

#: The hinge margin is frozen **before** the run.  ``ln 2`` is one e-fold of
#: odds between the safe and the unsafe mass: the constraint is satisfied once
#: the safe mass is twice the unsafe mass.
DEFAULT_HINGE_MARGIN = math.log(2.0)

#: The screening budget this pass is pre-registered on.  A 1M/5M run is outside
#: the T08 scope (it is a separate conditional decision, not a knob), so a config
#: asking for one is refused instead of silently trained.
MAX_STEPS = 20_000

#: Why each excluded bucket is excluded.  Frozen before the run; the report
#: carries this table next to the counts so the filter cannot be re-read as a
#: post-hoc selection.
EXCLUSION_REASONS: dict[str, str] = {
    "empty_safe_set": (
        "|S| = 0: no candidate survived the 120-frame horizon, so there is no "
        "safe set to put probability mass on; filling it with a candidate is "
        "explicitly forbidden by the A1 config"),
    "singleton_safe_set": (
        "|S| = 1: the set has no structure - '-log sum_{a in S} pi(a|s)' is "
        "exactly the single-action cross entropy A0/A0v already train on, so "
        "the state cannot test set supervision"),
    "unconstrained_safe_set": (
        "|S| = 18: every candidate survived only because H=120 is a truncation "
        "window ending 30-120 frames before the recorded death (A1 section "
        "0.10); the loss would be identically 0 for any policy"),
}

#: Which ``|S|`` bucket a state belongs to (``kept`` for 2..17).
BUCKET_KEPT = "kept_2_to_17"
BUCKET_EMPTY = "empty_safe_set"
BUCKET_SINGLETON = "singleton_safe_set"
BUCKET_UNCONSTRAINED = "unconstrained_safe_set"
BUCKET_INVALID = "invalid_state"

LIMITS = [
    "this is not R1 and it is not a capability claim: the training run itself "
    "produces no game metric",
    "the training set is 178 states on 50 A0 TRAIN trajectories, one training "
    "seed (0), and it is not a generalisation corpus",
    "the holdout is a split of those same 178 states; it is not a development or "
    "confirmation split and it shares the A1 labelling horizon H=120",
    "|S| is the set of first actions that survived 120 frames under A0's own "
    "continuation; it is not 'the set of safe actions' in general",
    "a low L_set is fitting, not competence; the only capability measurement is "
    "the 40-episode development measurement of the new instrument",
]


class SetsupError(RuntimeError):
    """The corpus, the captures or the protocol cannot be trusted."""


# ---------------------------------------------------------------------------
# the A1 corpus -> the training states
# ---------------------------------------------------------------------------
def state_key(seed: int, decision_frame: int) -> str:
    """Stable key of one A1 state (the split and the file names use it)."""

    return f"s{int(seed):04d}f{int(decision_frame):05d}"


@dataclasses.dataclass(frozen=True)
class A1State:
    """One proper A1 state: where it sits, and its safe set."""

    index: int
    seed: int
    decision_frame: int
    safe_set: tuple[int, ...]
    expected_hash: str
    student_cand_at_state: int | None
    student_argmax_matches_recorded: bool | None
    offset: int
    stratum: str
    ancestor: str
    recorded_action: int | None

    @property
    def size(self) -> int:
        return len(self.safe_set)

    @property
    def key(self) -> str:
        return state_key(self.seed, self.decision_frame)

    def as_json(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "key": self.key,
            "seed": int(self.seed),
            "ancestor": self.ancestor,
            "decision_frame": int(self.decision_frame),
            "offset": int(self.offset),
            "stratum": self.stratum,
            "safe_set": list(self.safe_set),
            "safe_size": self.size,
            "expected_hash": self.expected_hash,
            "recorded_action": self.recorded_action,
            "student_cand_at_state": self.student_cand_at_state,
            "student_argmax_matches_recorded": self.student_argmax_matches_recorded,
        }


def sha256_file(path: str | Path) -> str | None:
    resolved = Path(path)
    if not resolved.is_file():
        return None
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bucket_of(record: Mapping[str, Any]) -> str:
    """Which of the four buckets one A1 state record falls into (fail-closed).

    A state whose 18 arms are not all valid is ``invalid_state`` regardless of
    its ``|S|``: the A1 config's ``unknown_policy`` says an unknown arm never
    becomes a survival, so an incomplete record cannot be a usable label.

    ``outcomes`` is the per-state verdict map the A1 merge writes
    (``{"0": "engine_death", ..., "17": "engine_alive"}``); a list of 18 verdict
    strings is accepted as well so the filter does not depend on the merge's
    container choice.
    """

    outcomes = record.get("outcomes")
    if isinstance(outcomes, Mapping):
        keys = sorted(str(key) for key in outcomes)
        verdicts = [outcomes[key] for key in keys]
    elif isinstance(outcomes, Sequence) and not isinstance(outcomes, (str, bytes)):
        verdicts = [row.get("outcome") if isinstance(row, Mapping) else row
                    for row in outcomes]
    else:
        return BUCKET_INVALID
    if len(verdicts) != CANDIDATES:
        return BUCKET_INVALID
    if any(value not in ("engine_alive", "engine_death", "executed")
           for value in verdicts):
        return BUCKET_INVALID
    if record.get("unknown_candidates"):
        return BUCKET_INVALID
    if record.get("prefix_hash_mismatches"):
        return BUCKET_INVALID
    if record.get("complete") is False:
        return BUCKET_INVALID
    safe = record.get("safe_set")
    size = record.get("safe_size")
    if not isinstance(safe, list) or size != len(safe):
        return BUCKET_INVALID
    if any(isinstance(value, bool) or not isinstance(value, int)
           or not 0 <= value < CANDIDATES for value in safe):
        return BUCKET_INVALID
    if len(set(safe)) != len(safe):
        return BUCKET_INVALID
    if not isinstance(size, int) or isinstance(size, bool):
        return BUCKET_INVALID
    if size == 0:
        return BUCKET_EMPTY
    if size == 1:
        return BUCKET_SINGLETON
    if size == CANDIDATES:
        return BUCKET_UNCONSTRAINED
    if SET_MIN <= size <= SET_MAX:
        return BUCKET_KEPT
    return BUCKET_INVALID


@dataclasses.dataclass(frozen=True)
class A1Corpus:
    """The A1 evidence JSON, filtered to the states set supervision can use."""

    path: str
    sha256: str | None
    schema: str
    states: tuple[A1State, ...]
    excluded: dict[str, list[dict[str, Any]]]
    counts: dict[str, int]
    states_total: int
    ancestors: tuple[int, ...]
    size_histogram: dict[str, int]

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_CORPUS,
            "source": self.path,
            "source_sha256": self.sha256,
            "source_schema": self.schema,
            "states_total_in_source": int(self.states_total),
            "proper_states_kept": len(self.states),
            "proper_definition": f"{SET_MIN} <= |S| <= {SET_MAX} and all 18 arms valid",
            "counts": dict(self.counts),
            "excluded_states": {name: rows for name, rows in self.excluded.items()},
            "exclusion_reasons": {name: EXCLUSION_REASONS.get(name, reason)
                                  for name, reason in (
                                      (BUCKET_EMPTY, ""),
                                      (BUCKET_SINGLETON, ""),
                                      (BUCKET_UNCONSTRAINED, ""),
                                      (BUCKET_INVALID,
                                       "the record is incomplete: an unknown arm, a "
                                       "prefix HASH mismatch, a missing verdict, or a "
                                       "safe_set that does not match its own size"))},
            "size_histogram_kept": dict(self.size_histogram),
            "ancestors": list(self.ancestors),
            "ancestor_count": len(self.ancestors),
            "all_ages_are_train": True,
            "states": [state.as_json() for state in self.states],
        }


def load_a1_corpus(path: str | Path, *,
                   expected_sha256: str | None = None) -> A1Corpus:
    """Read the A1 evidence JSON and keep only the usable states (fail closed)."""

    resolved = Path(path)
    if not resolved.is_file():
        raise SetsupError(f"the A1 evidence JSON does not exist: {resolved}")
    digest = sha256_file(resolved)
    if expected_sha256 and digest != expected_sha256.strip().lower():
        raise SetsupError(
            f"{resolved} has sha256 {digest}, the config pins {expected_sha256}")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise SetsupError(f"{resolved} must hold a JSON object")
    schema = str(payload.get("schema"))
    if schema != A1_SCHEMA:
        raise SetsupError(f"{resolved} has schema {schema!r}, expected {A1_SCHEMA!r}")
    records = payload.get("states")
    if not isinstance(records, list) or not records:
        raise SetsupError(f"{resolved} carries no states")
    if int(payload.get("states_total", len(records))) != len(records):
        raise SetsupError(
            f"{resolved} claims {payload.get('states_total')} states but carries "
            f"{len(records)}")
    threshold = payload.get("horizon_frames")
    if threshold is not None and int(threshold) != 120:
        raise SetsupError(
            f"{resolved} was labelled at H={threshold}; this module is pre-registered "
            f"on the H=120 A1 pass")

    kept: list[A1State] = []
    excluded: dict[str, list[dict[str, Any]]] = {
        BUCKET_EMPTY: [], BUCKET_SINGLETON: [], BUCKET_UNCONSTRAINED: [],
        BUCKET_INVALID: [],
    }
    seen: set[tuple[int, int]] = set()
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise SetsupError(f"{resolved}: state {position} is not an object")
        seed = record.get("seed")
        frame = record.get("decision_frame")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SetsupError(f"{resolved}: state {position} has seed {seed!r}")
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise SetsupError(f"{resolved}: state {position} has frame {frame!r}")
        if frame < 0 or frame % C.DECISION_FRAMES:
            raise SetsupError(
                f"{resolved}: state {position} frame {frame} is not on the "
                f"{C.DECISION_FRAMES}-frame decision grid")
        try:
            C.assert_seed_allowed(int(seed), "train")
        except C.ContractError as exc:
            raise SetsupError(f"{resolved}: state {position}: {exc}") from exc
        key = (int(seed), int(frame))
        if key in seen:
            raise SetsupError(f"{resolved}: duplicate state {key}")
        seen.add(key)
        bucket = bucket_of(record)
        if bucket != BUCKET_KEPT:
            excluded[bucket].append({
                "index": int(record.get("index", position)),
                "seed": int(seed),
                "decision_frame": int(frame),
                "safe_size": record.get("safe_size"),
                "reason": EXCLUSION_REASONS.get(bucket, "incomplete record"),
            })
            continue
        safe = tuple(sorted(int(value) for value in record["safe_set"]))
        banner = record.get("student_cand_at_state")
        kept.append(A1State(
            index=int(record.get("index", position)),
            seed=int(seed),
            decision_frame=int(frame),
            safe_set=safe,
            expected_hash=str(record.get("expected_hash") or "").strip().lower(),
            student_cand_at_state=(None if banner is None else int(banner)),
            student_argmax_matches_recorded=record.get(
                "student_argmax_matches_recorded"),
            offset=int(record.get("offset") or 0),
            stratum=str(record.get("stratum") or ""),
            ancestor=str(record.get("ancestor") or f"student:seed{int(seed)}"),
            recorded_action=(None if record.get("recorded_action") is None
                             else int(record["recorded_action"])),
        ))
    if not kept:
        raise SetsupError(f"{resolved}: no state survived the |S| filter")

    counts = {BUCKET_KEPT: len(kept)}
    for name, rows in excluded.items():
        counts[name] = len(rows)
    histogram: dict[str, int] = {}
    for state in kept:
        key = str(state.size)
        histogram[key] = histogram.get(key, 0) + 1
    seeds = tuple(sorted({state.seed for state in kept}))
    return A1Corpus(
        path=str(resolved),
        sha256=digest,
        schema=schema,
        states=tuple(kept),
        excluded=excluded,
        counts=counts,
        states_total=len(records),
        ancestors=seeds,
        size_histogram=dict(sorted(histogram.items(), key=lambda item: int(item[0]))),
    )


# ---------------------------------------------------------------------------
# the split (state level, ancestor disjoint)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class SetsupSplit:
    """A state-level split that never puts one state on both sides."""

    rule: str
    holdout_modulus: int
    holdout_remainder: int
    train: tuple[A1State, ...]
    holdout: tuple[A1State, ...]
    train_ancestors: tuple[int, ...]
    holdout_ancestors: tuple[int, ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "by": "state (each state is a whole sample; no state is split)",
            "ancestor_policy": "ancestor-disjoint (a holdout state's seed never trains)",
            "rule": self.rule,
            "holdout_modulus": int(self.holdout_modulus),
            "holdout_remainder": int(self.holdout_remainder),
            "train_states": len(self.train),
            "holdout_states": len(self.holdout),
            "train_ancestors": len(self.train_ancestors),
            "holdout_ancestors": len(self.holdout_ancestors),
            "train_seeds": list(self.train_ancestors),
            "holdout_seeds": list(self.holdout_ancestors),
            "train_keys": [state.key for state in self.train],
            "holdout_keys": [state.key for state in self.holdout],
            "holdout_fraction_realised": (len(self.holdout)
                                          / max(1, len(self.train) + len(self.holdout))),
            "leakage": check_split_leakage(self.train, self.holdout),
        }


def check_split_leakage(train: Sequence[A1State],
                        holdout: Sequence[A1State]) -> dict[str, Any]:
    """The split invariants, recomputed from the two sides (never trusted)."""

    train_keys = {state.key for state in train}
    holdout_keys = {state.key for state in holdout}
    shared_keys = sorted(train_keys & holdout_keys)
    train_seeds = {state.seed for state in train}
    holdout_seeds = {state.seed for state in holdout}
    shared_seeds = sorted(train_seeds & holdout_seeds)
    return {
        "states_in_both": shared_keys,
        "state_overlap_count": len(shared_keys),
        "seeds_in_both": shared_seeds,
        "seed_overlap_count": len(shared_seeds),
        "train_states": len(train_keys),
        "holdout_states": len(holdout_keys),
        "covers_every_state_exactly_once": (
            len(train_keys) + len(holdout_keys) == len(train) + len(holdout)
            and not shared_keys),
    }


def split_states(states: Sequence[A1State], *, holdout_modulus: int = 5,
                 holdout_remainder: int = 4) -> SetsupSplit:
    """Split by **ancestor** so a holdout trajectory is never trained on.

    Every state of a seed goes to the same side, which makes "a state appears on
    both sides" impossible by construction (and is verified by
    :func:`check_split_leakage` rather than assumed).  The rule is
    ``seed % holdout_modulus == holdout_remainder``; it is deterministic, needs
    no RNG, and is written into the report before the run.
    """

    if not states:
        raise SetsupError("cannot split an empty state set")
    if holdout_modulus < 2:
        raise SetsupError(f"holdout_modulus must be >= 2, got {holdout_modulus}")
    if not 0 <= holdout_remainder < holdout_modulus:
        raise SetsupError(
            f"holdout_remainder must be in [0,{holdout_modulus}), got "
            f"{holdout_remainder}")
    train: list[A1State] = []
    holdout: list[A1State] = []
    rule = (f"ancestor split: every state of seed s goes to holdout iff "
            f"s % {holdout_modulus} == {holdout_remainder}, else to train")
    for state in states:
        (holdout if state.seed % holdout_modulus == holdout_remainder
         else train).append(state)
    if not train or not holdout:
        raise SetsupError(
            f"the ancestor rule left {len(train)} train / {len(holdout)} holdout "
            f"states; a one-sided split measures nothing")
    split = SetsupSplit(
        rule=rule,
        holdout_modulus=int(holdout_modulus),
        holdout_remainder=int(holdout_remainder),
        train=tuple(train),
        holdout=tuple(holdout),
        train_ancestors=tuple(sorted({state.seed for state in train})),
        holdout_ancestors=tuple(sorted({state.seed for state in holdout})),
    )
    leakage = check_split_leakage(split.train, split.holdout)
    if leakage["state_overlap_count"] or leakage["seed_overlap_count"]:
        raise SetsupError(f"the split leaks: {leakage}")
    return split


# ---------------------------------------------------------------------------
# the captured observations
# ---------------------------------------------------------------------------
CAPTURE_SUFFIX = ".npz"
CAPTURE_INDEX = "capture_index.json"


def capture_filename(state: A1State) -> str:
    return f"{state.key}{CAPTURE_SUFFIX}"


def save_capture(path: str | Path, *, play: np.ndarray, hud: np.ndarray,
                 act_hist: np.ndarray, meta: Mapping[str, Any]) -> Path:
    """Write one state's three uint8 planes plus its JSON metadata."""

    play, hud, act_hist = B2F.check_planes(
        np.asarray(play)[None], np.asarray(hud)[None], np.asarray(act_hist)[None])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        play=play[0], hud=hud[0], act_hist=act_hist[0],
        meta=np.asarray(json.dumps(dict(meta), ensure_ascii=False, sort_keys=True)))
    return target


def load_capture(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read one capture back, checking the obs-v3 shapes and dtypes."""

    resolved = Path(path)
    if not resolved.is_file():
        raise SetsupError(f"missing capture: {resolved}")
    with np.load(resolved) as payload:
        play = np.asarray(payload["play"])
        hud = np.asarray(payload["hud"])
        act_hist = np.asarray(payload["act_hist"])
        raw_meta = payload["meta"]
    play, hud, act_hist = B2F.check_planes(play[None], hud[None], act_hist[None])
    meta_text = str(np.asarray(raw_meta).item())
    meta = json.loads(meta_text) if meta_text else {}
    if not isinstance(meta, dict):
        raise SetsupError(f"{resolved}: capture metadata is not a JSON object")
    return {"play": play[0], "hud": hud[0], "act_hist": act_hist[0]}, meta


@dataclasses.dataclass(frozen=True)
class SetsupDataset:
    """The in-memory training set: one row per proper A1 state."""

    states: tuple[A1State, ...]
    play: np.ndarray        # uint8 (N,4,112,96)
    hud: np.ndarray         # uint8 (N,56,160)
    act_hist: np.ndarray    # uint8 (N,8,18)
    mask: np.ndarray        # bool  (N,18)
    captures: dict[str, Any]

    def __len__(self) -> int:
        return len(self.states)

    def rows(self, indices: Sequence[int]) -> dict[str, np.ndarray]:
        index = np.asarray(indices, dtype=np.int64)
        return {
            "play": self.play[index],
            "hud": self.hud[index],
            "act_hist": self.act_hist[index],
            "mask": self.mask[index],
        }

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_DATASET,
            "states": len(self.states),
            "ancestors": len({state.seed for state in self.states}),
            "shapes": {
                "play": list(self.play.shape),
                "hud": list(self.hud.shape),
                "act_hist": list(self.act_hist.shape),
                "mask": list(self.mask.shape),
            },
            "dtypes": {
                "play": str(self.play.dtype),
                "hud": str(self.hud.dtype),
                "act_hist": str(self.act_hist.dtype),
                "mask": str(self.mask.dtype),
            },
            "set_size_min": int(self.mask.sum(axis=1).min()),
            "set_size_max": int(self.mask.sum(axis=1).max()),
            "set_size_mean": float(self.mask.sum(axis=1).mean()),
            "captures": dict(self.captures),
        }


def build_dataset(states: Sequence[A1State], capture_dir: str | Path) -> SetsupDataset:
    """Load every state's capture; refuse a missing or mismatched one."""

    directory = Path(capture_dir)
    plays: list[np.ndarray] = []
    huds: list[np.ndarray] = []
    hists: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    verified = 0
    mismatched = 0
    hashes_checked = 0
    for state in states:
        arrays, meta = load_capture(directory / capture_filename(state))
        if int(meta.get("seed", -1)) != state.seed or int(
                meta.get("decision_frame", -1)) != state.decision_frame:
            raise SetsupError(
                f"{state.key}: the capture describes seed/frame "
                f"{meta.get('seed')}/{meta.get('decision_frame')}")
        if meta.get("safe_set") is not None and tuple(
                int(value) for value in meta["safe_set"]) != state.safe_set:
            raise SetsupError(
                f"{state.key}: the capture was taken under a different safe set")
        if meta.get("a1_expected_hash") not in (None, state.expected_hash):
            raise SetsupError(f"{state.key}: the capture's expected_hash differs")
        if meta.get("state_hash") is not None:
            hashes_checked += 1
            if str(meta["state_hash"]) != state.expected_hash:
                raise SetsupError(
                    f"{state.key}: the replayed state hash {meta['state_hash']} != "
                    f"the A1 record's {state.expected_hash}")
        if meta.get("student_cand") is not None:
            verified += 1
            if state.student_cand_at_state is not None and int(
                    meta["student_cand"]) != state.student_cand_at_state:
                mismatched += 1
                raise SetsupError(
                    f"{state.key}: the captured obs re-derives argmax "
                    f"{meta['student_cand']}, the A1 record says "
                    f"{state.student_cand_at_state}")
        plays.append(arrays["play"])
        huds.append(arrays["hud"])
        hists.append(arrays["act_hist"])
        row = np.zeros(CANDIDATES, dtype=bool)
        row[list(state.safe_set)] = True
        masks.append(row)
    dataset = SetsupDataset(
        states=tuple(states),
        play=np.stack(plays),
        hud=np.stack(huds),
        act_hist=np.stack(hists),
        mask=np.stack(masks),
        captures={
            "dir": str(directory),
            "files": len(states),
            "state_hash_checked": hashes_checked,
            "student_argmax_reproduced": verified,
            "student_argmax_mismatched": mismatched,
        },
    )
    B2F.check_planes(dataset.play, dataset.hud, dataset.act_hist)
    return dataset


# ---------------------------------------------------------------------------
# the losses
# ---------------------------------------------------------------------------
def safe_mask_array(safe_set: Sequence[int], *,
                    candidates: int = CANDIDATES) -> np.ndarray:
    """``(18,)`` bool mask of one safe set, refusing an empty or full set."""

    mask = np.zeros(int(candidates), dtype=bool)
    values = [int(value) for value in safe_set]
    if len(set(values)) != len(values):
        raise SetsupError(f"safe set has duplicates: {values}")
    for value in values:
        if not 0 <= value < int(candidates):
            raise SetsupError(f"safe set value {value} outside [0,{candidates})")
        mask[value] = True
    size = int(mask.sum())
    if size < SET_MIN or size > SET_MAX:
        raise SetsupError(
            f"safe set of size {size} is outside the supervised range "
            f"[{SET_MIN},{SET_MAX}]; it must have been filtered out")
    return mask


def resolve_loss_mode(mode: Any = None) -> str:
    """One of :data:`LOSS_MODES`; ``set_mass`` when nothing is given."""

    text = DEFAULT_LOSS_MODE if mode is None else str(mode).strip().lower()
    if text not in LOSS_MODES:
        raise SetsupError(
            f"loss mode {text!r} is not one of {list(LOSS_MODES)}; the form is a "
            f"pre-registered choice, not a free knob")
    return text


def resolve_hinge_margin(margin: Any = None) -> float:
    """The frozen hinge margin (``ln 2`` unless the config pins another one)."""

    value = DEFAULT_HINGE_MARGIN if margin is None else margin
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SetsupError(f"the hinge margin must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise SetsupError(
            f"the hinge margin must be finite and > 0, got {number!r}")
    return number


def set_supervision_loss(logits: Any, safe_mask: Any, *,
                         mode: str = DEFAULT_LOSS_MODE,
                         margin: float | None = None
                         ) -> tuple[Any, dict[str, Any]]:
    """The batch-mean set-supervision loss plus the detached diagnostics.

    ``mode`` selects the **form only** (see :data:`LOSS_MODE_TEXT`):

    * ``set_mass`` (default): ``-log Σ_{a∈S} π(a|s)``.  Round 1's arithmetic,
      unchanged: ``∂L/∂z_a = p_a - p_a/P·1[a∈S]`` with ``P = Σ_{a∈S} p_a``, so
      the target inside ``S`` is the softmax renormalised inside the set.
    * ``uniform_in_set``: ``-Σ_{a∈S} (1/|S|)·log π(a|s)``.  The target inside
      ``S`` is ``1/|S|``: ``∂L/∂z_a = p_a - 1[a∈S]/|S|``, so a single-action
      collapse inside the set cannot drive the loss to zero.
    * ``hinge``: ``max(0, m - log Σ_{a∈S} π(a) + log Σ_{a∉S} π(a))`` with the
      margin frozen before the run.  A row that already satisfies the margin
      contributes exactly zero gradient; the loss is clipped at 0, not shifted.

    The returned tensor is the batch mean and it is the **only** quantity that
    reaches ``backward()``.  ``L_unsafe`` is computed under ``torch.no_grad``
    from the same logits and never enters the optimiser; it reproduces
    ``L_set`` up to float rounding in ``set_mass`` mode only (in the other two
    modes the optimised loss is a different function of the same probabilities).
    """

    import torch

    mode = resolve_loss_mode(mode)
    if not torch.is_tensor(logits):
        raise SetsupError(f"logits must be a tensor, got {type(logits).__name__}")
    if logits.ndim != 2 or int(logits.shape[1]) != CANDIDATES:
        raise SetsupError(f"logits must be (N,{CANDIDATES}), got {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits).all()):
        raise SetsupError(
            "logits carry a non-finite value; the loss form cannot be evaluated "
            "and a silent nan would be reported as a number")
    mask = safe_mask
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(np.asarray(mask), dtype=torch.bool, device=logits.device)
    else:
        mask = mask.to(device=logits.device, dtype=torch.bool)
    if mask.shape != logits.shape:
        raise SetsupError(
            f"safe mask shape {tuple(mask.shape)} != logits {tuple(logits.shape)}")
    sizes = mask.sum(dim=1)
    if int(sizes.min()) < SET_MIN or int(sizes.max()) > SET_MAX:
        raise SetsupError(
            f"a safe mask of size {int(sizes.min())}..{int(sizes.max())} is outside "
            f"[{SET_MIN},{SET_MAX}]; the filter did not run")
    log_probs = torch.log_softmax(logits, dim=-1)
    if mode == "uniform_in_set":
        # sum of log pi over S, divided by |S|: the target inside S is uniform
        inside = log_probs.masked_fill(~mask, 0.0).sum(dim=-1)
        per_state = -(inside / sizes.to(log_probs.dtype))
        hinge_margin = None
    else:
        masked = log_probs.masked_fill(~mask, float("-inf"))
        log_p_set = torch.logsumexp(masked, dim=-1)
        if mode == "hinge":
            hinge_margin = resolve_hinge_margin(margin)
            unsafe = log_probs.masked_fill(mask, float("-inf"))
            log_p_unsafe = torch.logsumexp(unsafe, dim=-1)
            per_state = (hinge_margin - log_p_set + log_p_unsafe).clamp_min(0.0)
        else:
            hinge_margin = None
            per_state = -log_p_set
    loss = per_state.mean()
    with torch.no_grad():
        probs = torch.softmax(logits, dim=-1)
        p_set = (probs * mask.to(probs.dtype)).sum(dim=1).clamp_min(1e-12)
        p_unsafe = (probs * (~mask).to(probs.dtype)).sum(dim=1)
        # the clamp keeps the diagnostic finite when the safe mass underflows
        # float32 (1 - 1e-12 is exactly 1.0 in float32, so it must be wider);
        # the value saturates at ln(1e6) = 13.8155 instead of reporting inf.
        l_unsafe = -torch.log1p(-p_unsafe.clamp(max=1.0 - 1e-6))
        predicted = logits.argmax(dim=1)
        set_hit = mask.gather(1, predicted.unsqueeze(1)).squeeze(1)
        diagnostics = {
            "l_set_mean": float(loss.detach()),
            "l_unsafe_mean": float(l_unsafe.mean()),
            "p_set_mean": float(p_set.mean()),
            "p_unsafe_mean": float(p_unsafe.mean()),
            "set_hit_rate": float(set_hit.to(torch.float64).mean()),
            "sample_count": int(logits.shape[0]),
            "l_unsafe_is_a_diagnostic": True,
        }
        if mode == "hinge" and hinge_margin is not None:
            diagnostics["hinge_margin"] = float(hinge_margin)
            diagnostics["hinge_active_fraction"] = float(
                (per_state > 0).to(torch.float64).mean())
        elif mode == "uniform_in_set":
            diagnostics["uniform_set_size_mean"] = float(
                sizes.to(torch.float64).mean())
    return loss, diagnostics


def loss_semantics(mode: str = DEFAULT_LOSS_MODE,
                   margin: float | None = None) -> dict[str, Any]:
    """The report block: which form was optimised, and what that implies.

    Every claim here is form-specific, so it is generated from ``mode`` instead
    of being copied into the report by hand.
    """

    mode = resolve_loss_mode(mode)
    payload: dict[str, Any] = {
        "mode": mode,
        "main": LOSS_MODE_TEXT[mode],
        "diagnostic": LOSS_DIAGNOSTIC_TEXT,
        "optimised_term": "the main loss only",
        "form_differs_from_round1": mode != "set_mass",
    }
    if mode == "set_mass":
        payload["algebraic_note"] = (
            "1 - sum_{a not in S} pi = sum_{a in S} pi, so L_unsafe must equal "
            "L_set up to float rounding; it is kept as a numerical cross-check "
            "through the complement and never enters backward()")
        payload["differs_from_a0_how"] = (
            "A0/A0v minimise -log pi(a*|s) on one chosen action per slot; this "
            "minimises -log sum_{a in S} pi(a|s), which leaves every choice "
            "inside S at full probability")
        payload["gradient"] = (
            "dL/dz_a = p_a - p_a/P * 1[a in S] with P = sum_{a in S} p_a: the "
            "target is the softmax renormalised inside S, so the model is pushed "
            "onto the set and stays indifferent inside it")
    elif mode == "uniform_in_set":
        payload["algebraic_note"] = (
            "the diagnostic is still the set-mass complement, so in this form it "
            "is NOT expected to equal the optimised loss; it stays a no_grad "
            "diagnostic and is reported next to the loss, never added to it")
        payload["differs_from_a0_how"] = (
            "A0/A0v minimise -log pi(a*|s) on one chosen action; set_mass "
            "maximises the set's total mass and is indifferent inside it, while "
            "uniform_in_set maximises the mean log-probability inside the set, "
            "which also demands that no member of the set is starved")
        payload["gradient"] = (
            "dL/dz_a = p_a - 1[a in S]/|S|: inside S the target logits are "
            "uniform, so putting all of the set's mass on one member leaves a "
            "residual loss of (1/|S|) * sum_{a in S, a != a*} -log pi(a)")
        payload["why_this_form"] = (
            "the round-1 fingerprint named single-action collapse (NE on 20/20 "
            "DIAG episodes, one length for all 20); the uniform-in-set target is "
            "the direct counter to exactly that mechanism, and it changes the "
            "loss form and nothing else")
    else:
        margin_value = resolve_hinge_margin(margin)
        payload["main"] = (
            f"max(0, {margin_value} - log sum_{{a in S}} pi(a) + "
            f"log sum_{{a not in S}} pi(a))")
        payload["margin"] = margin_value
        payload["margin_frozen_before_run"] = True
        payload["margin_note"] = (
            "m = ln 2 (one e-fold of odds): the constraint is satisfied once the "
            "safe mass is at least twice the unsafe mass")
        payload["algebraic_note"] = (
            "the diagnostic is still the set-mass complement; it is related to "
            "the hinge argument but is not the optimised loss and never enters "
            "backward()")
        payload["differs_from_a0_how"] = (
            "A0/A0v minimise -log pi(a*|s) on one chosen action; the hinge asks "
            "only for a margin between the safe and the unsafe mass and stops "
            "pushing (zero gradient) once that margin is met")
        payload["gradient"] = (
            "dL/dz_a = 0 while log (P / (1-P)) >= m; otherwise "
            "dL/dz_a = -1[a in S] * p_a/P + 1[a not in S] * p_a/(1-P), i.e. "
            "mass is pulled from outside the set into the set until the margin "
            "is met and then the row stops contributing")
        payload["why_this_form"] = (
            "the hinge is the form that stops optimising a state once it is "
            "already classified correctly at the margin; it is the second of the "
            "two forms and is NOT run in this round")
    return payload


def evaluate_setsup(model: Any, batch: Mapping[str, np.ndarray], *,
                    device: Any = None, mode: str = DEFAULT_LOSS_MODE,
                    margin: float | None = None) -> dict[str, Any]:
    """``L_set`` / ``L_unsafe`` / set hit rate over one row set (no gradients).

    ``mode``/``margin`` select the same form :func:`set_supervision_loss` takes.
    ``l_set_uniform_reference`` is the value the *same* form would give a policy
    that puts uniform mass on all 18 candidates, i.e. the "no information"
    reference of that form (it differs per form and is reported next to the
    measured loss so the two are never compared across forms).
    """

    import torch

    mode = resolve_loss_mode(mode)
    bc = T._bc()
    play = batch["play"]
    hud = batch["hud"]
    act_hist = batch["act_hist"]
    mask = batch["mask"]
    model.eval()
    with torch.no_grad():
        logits, _bomb = bc.forward_logits(model, {
            "play": torch.from_numpy(play).to(device),
            "hud": torch.from_numpy(hud).to(device),
            "act_hist": torch.from_numpy(act_hist).to(device),
        })
        loss, diagnostics = set_supervision_loss(
            logits, torch.from_numpy(np.asarray(mask)).to(device),
            mode=mode, margin=margin)
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
    sizes = np.asarray(mask).sum(axis=1)
    predicted = probabilities.argmax(axis=1)
    hits = np.asarray(mask)[np.arange(len(predicted)), predicted]
    if mode == "set_mass":
        uniform_reference = float(np.mean(np.log(CANDIDATES / sizes)))
    elif mode == "uniform_in_set":
        uniform_reference = float(math.log(CANDIDATES))
    else:
        margin_value = resolve_hinge_margin(margin)
        ratios = (CANDIDATES - sizes) / sizes
        uniform_reference = float(np.mean(
            np.maximum(0.0, margin_value + np.log(ratios))))
    return {
        "samples": int(len(predicted)),
        "loss_mode": mode,
        "l_set": float(loss.detach()),
        "l_set_uniform_reference": uniform_reference,
        "l_unsafe": diagnostics["l_unsafe_mean"],
        "p_set": diagnostics["p_set_mean"],
        "p_unsafe": diagnostics["p_unsafe_mean"],
        "set_hit_rate": float(hits.mean()),
        "mean_set_size": float(sizes.mean()),
        "argmax_histogram": {str(int(value)): int(count) for value, count in
                             zip(*np.unique(predicted, return_counts=True))},
    }


# ---------------------------------------------------------------------------
# the deterministic batch stream
# ---------------------------------------------------------------------------
def steps_per_epoch(samples: int, batch_size: int) -> int:
    if samples <= 0:
        raise SetsupError("the training row set is empty")
    if batch_size <= 0:
        raise SetsupError(f"batch_size must be positive, got {batch_size}")
    return int(math.ceil(samples / batch_size))


def batch_indices(step: int, *, samples: int, batch_size: int, seed: int
                  ) -> np.ndarray:
    """The row indices of one step, reproducible from ``(seed, step, batch)``.

    Same epoch permutation formula as :class:`touhou_rl.v420.train.SlotStream`
    (``seed * 1_000_003 + epoch * 7919`` into ``numpy.random.default_rng``), so
    the two trainers share one notion of "a deterministic step".
    """

    if step < 0:
        raise SetsupError(f"step must be >= 0, got {step}")
    per_epoch = steps_per_epoch(samples, batch_size)
    epoch, offset = divmod(int(step), per_epoch)
    rng = np.random.default_rng((int(seed) * 1_000_003 + int(epoch) * 7919)
                                % (2 ** 31 - 1))
    order = rng.permutation(int(samples))
    return order[offset * batch_size:offset * batch_size + batch_size]


# ---------------------------------------------------------------------------
# protocol / context
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class SetsupProtocol:
    """The A0 protocol, unchanged, with the A1 target in place of a column."""

    seed: int
    steps: int
    batch_size: int
    optimiser: str
    lr: float
    weight_decay: float
    grad_clip: float
    device: str
    deterministic: bool
    curve_every: int
    eval_batch_size: int
    loss_mode: str = DEFAULT_LOSS_MODE
    loss_margin: float = DEFAULT_HINGE_MARGIN

    def as_json(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["main_loss"] = LOSS_MODE_TEXT[self.loss_mode]
        payload["diagnostic"] = LOSS_DIAGNOSTIC_TEXT
        payload["loss_mode"] = self.loss_mode
        payload["hinge_margin"] = (self.loss_margin
                                   if self.loss_mode == "hinge" else None)
        payload["optimised_term"] = "main_loss only"
        payload["target"] = "the engine-verified A1 safe set S (2..17 members)"
        payload["protocol_source"] = ("the T04 A0 protocol (seed 0 / 5,000 steps / "
                                      "batch 128 / Adam lr 1e-4 / wd 0 / clip 0.5 / "
                                      "cuda / strict determinism), unchanged")
        return payload


def _require_int(config: Mapping[str, Any], key: str, *, minimum: int) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SetsupError(f"protocol[{key!r}] must be an int >= {minimum}, "
                          f"got {value!r}")
    return int(value)


def _require_float(config: Mapping[str, Any], key: str, *, minimum: float) -> float:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SetsupError(f"protocol[{key!r}] must be a number, got {value!r}")
    if float(value) < minimum:
        raise SetsupError(f"protocol[{key!r}] must be >= {minimum}, got {value!r}")
    return float(value)


def resolve_protocol(block: Mapping[str, Any], *,
                     loss_block: Mapping[str, Any] | None = None
                     ) -> SetsupProtocol:
    """The A0 protocol plus the one factor this round may change: the loss form.

    ``loss_block`` is the sibling ``loss`` object of the config.  Only
    ``mode`` (one of :data:`LOSS_MODES`) and, for ``hinge``, the frozen
    ``margin`` are read; a margin on a mode that does not use one is refused
    rather than silently ignored.
    """

    if not isinstance(block, Mapping):
        raise SetsupError("config.protocol must be an object")
    if loss_block is None:
        loss_block = {}
    if not isinstance(loss_block, Mapping):
        raise SetsupError("config.loss must be an object")
    loss_mode = resolve_loss_mode(loss_block.get("mode", DEFAULT_LOSS_MODE))
    if loss_mode == "hinge":
        loss_margin = resolve_hinge_margin(loss_block.get("margin",
                                                         DEFAULT_HINGE_MARGIN))
    else:
        if "margin" in loss_block:
            raise SetsupError(
                f"config.loss.margin is set but loss.mode is {loss_mode!r}; the "
                f"margin is a hinge-only, pre-registered constant and must not "
                f"travel with another form")
        loss_margin = DEFAULT_HINGE_MARGIN
    merged = dict(T.DEFAULT_PROTOCOL)
    merged.update({key: value for key, value in block.items() if key in T.DEFAULT_PROTOCOL})
    optimiser = str(merged.get("optimiser") or "adam").strip().lower()
    if optimiser != "adam":
        raise SetsupError(f"the pre-registered optimiser is Adam, got {optimiser!r}")
    device = str(merged.get("device") or "auto").strip().lower()
    if device not in ("auto", "cpu", "cuda"):
        raise SetsupError(f"device must be auto/cpu/cuda, got {device!r}")
    seed = merged.get("seed", block.get("seed", 0))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise SetsupError(f"protocol seed must be a non-negative int, got {seed!r}")
    steps = _require_int(merged, "steps", minimum=1)
    if steps > MAX_STEPS:
        raise SetsupError(
            f"protocol.steps {steps} > {MAX_STEPS}: a 1M/5M run is outside the T08 "
            f"scope (the pre-registered budget is 5,000 steps)")
    return SetsupProtocol(
        seed=int(seed),
        steps=steps,
        batch_size=_require_int(merged, "batch_size", minimum=1),
        optimiser="adam",
        lr=_require_float(merged, "lr", minimum=0.0),
        weight_decay=_require_float(merged, "weight_decay", minimum=0.0),
        grad_clip=_require_float(merged, "grad_clip", minimum=0.0),
        device=device,
        deterministic=bool(merged.get("deterministic", True)),
        curve_every=_require_int(merged, "curve_every", minimum=1),
        eval_batch_size=_require_int(merged, "eval_batch_size", minimum=1),
        loss_mode=loss_mode,
        loss_margin=loss_margin,
    )


@dataclasses.dataclass(frozen=True)
class SetsupContext:
    repo_root: Path
    v420_data: Path
    corpus_path: Path
    corpus_sha256: str | None
    capture_dir: Path
    init_checkpoint: Path
    init_checkpoint_sha256: str
    checkpoint_dir: Path
    protocol: SetsupProtocol
    holdout_modulus: int
    holdout_remainder: int
    config: dict[str, Any]

    @property
    def loss_mode(self) -> str:
        return self.protocol.loss_mode

    @property
    def loss_margin(self) -> float:
        return self.protocol.loss_margin

    def as_json(self) -> dict[str, Any]:
        return {
            "repo_root": str(self.repo_root),
            "v420_data": str(self.v420_data),
            "a1_corpus": str(self.corpus_path),
            "a1_corpus_sha256": self.corpus_sha256,
            "capture_dir": str(self.capture_dir),
            "init_checkpoint": str(self.init_checkpoint),
            "init_checkpoint_sha256": self.init_checkpoint_sha256,
            "checkpoint_dir": str(self.checkpoint_dir),
            "protocol": self.protocol.as_json(),
            "loss": {
                "mode": self.protocol.loss_mode,
                "main": LOSS_MODE_TEXT[self.protocol.loss_mode],
                "diagnostic": LOSS_DIAGNOSTIC_TEXT,
                "hinge_margin": (self.protocol.loss_margin
                                 if self.protocol.loss_mode == "hinge" else None),
                "one_factor": ("only the set-loss form may differ from round 1; "
                               "corpus, split, protocol, init checkpoint and "
                               "evaluation are the same"),
            },
            "split": {
                "by": "ancestor-disjoint state split",
                "holdout_modulus": int(self.holdout_modulus),
                "holdout_remainder": int(self.holdout_remainder),
                "rule": (f"seed % {self.holdout_modulus} == "
                         f"{self.holdout_remainder} -> holdout"),
            },
        }


def _resolve(path_value: str, root: Path) -> Path:
    path = Path(str(path_value))
    return path if path.is_absolute() else root / path


def build_context(config: Mapping[str, Any]) -> SetsupContext:
    """Validate the config, the corpus and the init checkpoint (fail closed)."""

    if not isinstance(config, Mapping):
        raise SetsupError(f"config must be a mapping, got {type(config).__name__}")
    schema = config.get("schema")
    if schema is not None and schema != SCHEMA_CONFIG:
        raise SetsupError(f"config schema {schema!r} != {SCHEMA_CONFIG!r}")
    root_text = config.get("root420")
    data_text = config.get("v420_data")
    if not isinstance(root_text, str) or not root_text.strip():
        raise SetsupError("config.root420 must be a non-empty path")
    if not isinstance(data_text, str) or not data_text.strip():
        raise SetsupError("config.v420_data must be a non-empty path")
    root = Path(root_text.strip())
    v420_data = Path(data_text.strip())
    corpus = _resolve(config.get("a1_corpus") or A1_EVIDENCE, root)
    captures = _resolve(config.get("captures") or
                        str(v420_data / "T08" / "setsup" / "obs"), root)
    init = _resolve(str(config.get("init_checkpoint") or ""), root)
    init_sha = str(config.get("init_checkpoint_sha256") or "").strip().lower()
    if not init_sha:
        raise SetsupError("config.init_checkpoint_sha256 is required (the A0 digest)")
    if not init.is_file():
        raise SetsupError(f"the A0 init checkpoint does not exist: {init}")
    actual = sha256_file(init)
    if actual != init_sha:
        raise SetsupError(
            f"{init} has sha256 {actual}, the config pins {init_sha}; the run must "
            f"start from A0, not from an unverified checkpoint")
    corpus_digest = sha256_file(corpus)
    pinned_corpus = str(config.get("a1_corpus_sha256") or "").strip().lower()
    if pinned_corpus and corpus_digest != pinned_corpus:
        raise SetsupError(
            f"{corpus} has sha256 {corpus_digest}, the config pins {pinned_corpus}; "
            f"the A1 label table must be the one the run was pre-registered on")
    checkpoints = _resolve(str(config.get("checkpoint_dir")
                               or v420_data / "T08" / "setsup" / "checkpoints"), root)
    protocol = resolve_protocol(config.get("protocol") or {},
                                loss_block=config.get("loss") or {})
    split_block = config.get("split") or {}
    if not isinstance(split_block, Mapping):
        raise SetsupError("config.split must be an object")
    modulus = int(split_block.get("holdout_modulus", 5))
    remainder = int(split_block.get("holdout_remainder", 4))
    if modulus < 2 or not 0 <= remainder < modulus:
        raise SetsupError(
            f"split holds {modulus}/{remainder}; need modulus >= 2 and "
            f"0 <= remainder < modulus")
    return SetsupContext(
        repo_root=root,
        v420_data=v420_data,
        corpus_path=corpus,
        corpus_sha256=corpus_digest,
        capture_dir=captures,
        init_checkpoint=init,
        init_checkpoint_sha256=init_sha,
        checkpoint_dir=checkpoints,
        protocol=protocol,
        holdout_modulus=modulus,
        holdout_remainder=remainder,
        config=dict(config),
    )


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def _grad_norm(model: Any) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        total += float(parameter.grad.detach().pow(2).sum().item())
    return float(total ** 0.5)


def build_checkpoint_payload(model: Any, context: SetsupContext, *,
                             epochs: int, metrics: Mapping[str, Any],
                             budget: Mapping[str, Any],
                             split_block: Mapping[str, Any],
                             dataset_block: Mapping[str, Any]) -> dict[str, Any]:
    """The ``v410-wp04-bc-arm-checkpoint/1`` payload the frozen loader reads.

    ``arm``/``family``/``model_class``/``model_config``/``parameters`` are the
    identities the frozen evaluator re-checks; the v4.2.0 facts travel in
    ``v420_*`` keys the loader ignores.
    """

    bc = T._bc()
    model_config = bc.model_config_of(model)
    parameters = int(bc.parameters_count(model))
    if parameters != T.B0_PARAMETERS:
        raise SetsupError(
            f"the built model has {parameters} parameters, the WP04.0 probe space "
            f"pins {T.B0_PARAMETERS}")
    protocol = context.protocol
    return {
        "schema": T.CHECKPOINT_SCHEMA,
        "wp": "WP04.2",
        "created_at": T.utc_now(),
        "arm": T.CHECKPOINT_ARM,
        "arm_spec": {
            "arm": T.CHECKPOINT_ARM,
            "base": T.CHECKPOINT_ARM,
            "model_class": T.PROBE_MODEL_CLASS,
            "parameters": T.B0_PARAMETERS,
            "bomb_head": False,
            "bomb_aux_weight": 0.0,
            "description": "v4.2.0 T08 A1 set-supervision arm on the A1 safe sets",
        },
        "family": T.CHECKPOINT_FAMILY,
        "seed": int(protocol.seed),
        "epochs": int(epochs),
        "last_epoch": int(epochs),
        "model_class": T.PROBE_MODEL_CLASS,
        "model_config": model_config,
        "parameters": parameters,
        "state_dict": {key: value.detach().cpu()
                       for key, value in model.state_dict().items()},
        "optimiser": {
            "name": protocol.optimiser,
            "lr": protocol.lr,
            "weight_decay": protocol.weight_decay,
            "grad_clip": protocol.grad_clip,
            "betas": [0.9, 0.999],
        },
        "budget": dict(budget),
        "metrics": dict(metrics),
        "split": dict(split_block),
        "dataset": dict(dataset_block),
        "v420_arm": "A1-set",
        "v420_target": "safe_set",
        "v420_loss_mode": protocol.loss_mode,
        "v420_main_loss": LOSS_MODE_TEXT[protocol.loss_mode],
        "v420_diagnostic": LOSS_DIAGNOSTIC_TEXT,
        "v420_hinge_margin": (protocol.loss_margin
                              if protocol.loss_mode == "hinge" else None),
        "v420_init_checkpoint": str(context.init_checkpoint),
        "v420_init_checkpoint_sha256": context.init_checkpoint_sha256,
        "v420_corpus": str(context.corpus_path),
        "v420_corpus_sha256": context.corpus_sha256,
        "v420_contract": C.CONTRACT_VERSION,
        "v420_source": "touhou_rl/v420/setsup.py",
    }


def load_a0_into_model(context: SetsupContext) -> tuple[Any, dict[str, Any]]:
    """Build B0 and load A0's weights through the **frozen** evaluator loader."""

    evaluator = T._frozen_evaluator()
    info, reference = evaluator.load_v410_checkpoint(
        str(context.init_checkpoint), device="cpu")
    if info.sha256 != context.init_checkpoint_sha256:
        raise SetsupError(
            f"the frozen loader read {info.sha256} from {context.init_checkpoint}, "
            f"the config pins {context.init_checkpoint_sha256}")
    bc = T._bc()
    model = bc.build_model(T.CHECKPOINT_ARM)
    state = {key: value.detach().clone()
             for key, value in reference.state_dict().items()}
    model.load_state_dict(state, strict=True)
    identity = {
        "path": str(context.init_checkpoint),
        "sha256": info.sha256,
        "loader": T.FROZEN_EVALUATOR,
        "arm": info.arm,
        "family": info.family,
        "model_class": info.model_class,
        "parameters": int(info.parameters),
        "parameters_pinned": int(info.parameters_pinned),
        "seed": int(info.seed),
        "epochs": int(info.epochs),
        "weights_transferred_strict": True,
    }
    return model, identity


def train_setsup(config: Mapping[str, Any], *,
                 log: Callable[[str], None] | None = None
                 ) -> dict[str, Any]:
    """Train A1-set from A0 on the A1 safe sets and measure it; writes nothing.

    The report is returned; the caller writes it (the CLI writes one JSON).
    """

    import torch

    emit = log or (lambda message: None)
    started = time.perf_counter()
    context = build_context(config)
    corpus = load_a1_corpus(context.corpus_path, expected_sha256=None)
    if context.corpus_sha256 and corpus.sha256 != context.corpus_sha256:
        raise SetsupError(
            f"the A1 corpus changed mid-run: {corpus.sha256} != "
            f"{context.corpus_sha256}")
    split = split_states(corpus.states,
                         holdout_modulus=context.holdout_modulus,
                         holdout_remainder=context.holdout_remainder)
    emit(f"[setsup] corpus {len(corpus.states)} proper states on "
         f"{len(corpus.ancestors)} ancestors; split train {len(split.train)} / "
         f"holdout {len(split.holdout)}")
    dataset = build_dataset(split.train + split.holdout, context.capture_dir)
    # the dataset rows are ordered as train+holdout; index them back.
    position = {state.key: index for index, state in enumerate(dataset.states)}
    train_rows = np.asarray([position[state.key] for state in split.train],
                            dtype=np.int64)
    holdout_rows = np.asarray([position[state.key] for state in split.holdout],
                              dtype=np.int64)

    protocol = context.protocol
    device = T.resolve_device(protocol.device)
    determinism = T.set_determinism(protocol.seed, enabled=protocol.deterministic)
    model, initialisation = load_a0_into_model(context)
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimiser = torch.optim.Adam(model.parameters(), lr=float(protocol.lr),
                                 weight_decay=float(protocol.weight_decay))
    per_epoch = steps_per_epoch(len(train_rows), protocol.batch_size)
    emit(f"[setsup] device={device} steps={protocol.steps} "
         f"batch={protocol.batch_size} steps/epoch={per_epoch} "
         f"deterministic={determinism['deterministic_algorithms']}")

    # The frozen batch adapter is the only path from uint8 planes to tensors.  It
    # is applied to each split's own row set, so a later change of the split order
    # cannot silently index the wrong rows.
    packed_train = B2F.pack_planes(dataset.play[train_rows],
                                   dataset.hud[train_rows],
                                   dataset.act_hist[train_rows])
    packed_holdout = B2F.pack_planes(dataset.play[holdout_rows],
                                     dataset.hud[holdout_rows],
                                     dataset.act_hist[holdout_rows])
    train_mask = torch.from_numpy(dataset.mask[train_rows])

    def tensors_of(index: np.ndarray) -> tuple[dict[str, Any], Any]:
        picked = np.asarray(index, dtype=np.int64)
        tensors = {
            "play": torch.from_numpy(packed_train["play"][picked]).to(device),
            "hud": torch.from_numpy(packed_train["hud"][picked]).to(device),
            "act_hist": torch.from_numpy(packed_train["act_hist"][picked]).to(device),
        }
        return tensors, train_mask[torch.from_numpy(picked)]

    bc = T._bc()
    curve: list[dict[str, Any]] = []
    window = {"l_set": 0.0, "l_unsafe": 0.0, "hits": 0.0, "samples": 0,
              "grad_pre": 0.0, "grad_post": 0.0, "steps": 0}
    samples_seen = 0
    steps_done = 0
    step_started = time.perf_counter()
    for step in range(int(protocol.steps)):
        index = batch_indices(step, samples=len(train_rows),
                              batch_size=protocol.batch_size,
                              seed=protocol.seed)
        tensors, mask_batch = tensors_of(index)
        logits, _bomb = bc.forward_logits(model, tensors)
        loss, diagnostics = set_supervision_loss(
            logits, mask_batch, mode=protocol.loss_mode,
            margin=protocol.loss_margin)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm_before = _grad_norm(model)
        norm_after = (bc.clip_gradients(model, protocol.grad_clip)
                      if protocol.grad_clip > 0 else norm_before)
        optimiser.step()
        count = len(index)
        window["l_set"] += diagnostics["l_set_mean"] * count
        window["l_unsafe"] += diagnostics["l_unsafe_mean"] * count
        window["hits"] += diagnostics["set_hit_rate"] * count
        window["samples"] += count
        window["grad_pre"] += norm_before
        window["grad_post"] += norm_after
        window["steps"] += 1
        samples_seen += count
        steps_done += 1
        if steps_done % protocol.curve_every == 0 or steps_done == protocol.steps:
            elapsed = time.perf_counter() - started
            window_samples = max(1, window["samples"])
            curve.append({
                "step": int(steps_done),
                "l_set": round(window["l_set"] / window_samples, 6),
                "l_unsafe": round(window["l_unsafe"] / window_samples, 6),
                "set_hit_rate": round(window["hits"] / window_samples, 6),
                "samples": int(window["samples"]),
                "grad_norm_preclip_mean": round(window["grad_pre"]
                                                / max(1, window["steps"]), 6),
                "grad_norm_postclip_mean": round(window["grad_post"]
                                                 / max(1, window["steps"]), 6),
                "cumulative_samples_per_second": round(samples_seen / elapsed, 3),
                "elapsed_s": round(elapsed, 3),
            })
            emit(f"[setsup] step {steps_done:5d}/{protocol.steps} "
                 f"L_set={curve[-1]['l_set']:.6f} "
                 f"L_unsafe={curve[-1]['l_unsafe']:.6f} "
                 f"hit={curve[-1]['set_hit_rate']:.4f} "
                 f"grad_pre={curve[-1]['grad_norm_preclip_mean']:.3f}")
            window = {"l_set": 0.0, "l_unsafe": 0.0, "hits": 0.0, "samples": 0,
                      "grad_pre": 0.0, "grad_post": 0.0, "steps": 0}
    train_seconds = time.perf_counter() - step_started

    evaluations = {
        "train": evaluate_setsup(model, {
            "play": packed_train["play"],
            "hud": packed_train["hud"],
            "act_hist": packed_train["act_hist"],
            "mask": dataset.mask[train_rows],
        }, device=device, mode=protocol.loss_mode, margin=protocol.loss_margin),
        "holdout": evaluate_setsup(model, {
            "play": packed_holdout["play"],
            "hud": packed_holdout["hud"],
            "act_hist": packed_holdout["act_hist"],
            "mask": dataset.mask[holdout_rows],
        }, device=device, mode=protocol.loss_mode, margin=protocol.loss_margin),
    }

    epochs = int(math.ceil(protocol.steps / per_epoch))
    metrics = {
        "train": {key: evaluations["train"].get(key) for key in
                  ("l_set", "l_unsafe", "set_hit_rate", "p_set", "samples")},
        "val": {key: evaluations["holdout"].get(key) for key in
                ("l_set", "l_unsafe", "set_hit_rate", "p_set", "samples")},
        "target_kind": "safe_set",
        "loss_mode": protocol.loss_mode,
        "steps": int(protocol.steps),
        "note": ("train = the 80 % ancestor-disjoint train split, val = the "
                 "holdout; both are in-corpus measurements of the 178 A1 states"),
    }
    payload = build_checkpoint_payload(
        model, context, epochs=epochs, metrics=metrics,
        budget={"epochs": epochs, "batch_size": protocol.batch_size,
                "steps_per_epoch": per_epoch, "steps": protocol.steps,
                "samples_seen": samples_seen, "optimiser": protocol.optimiser,
                "lr": protocol.lr, "weight_decay": protocol.weight_decay,
                "grad_clip": protocol.grad_clip, "seed": protocol.seed},
        split_block={"rule": split.rule,
                     "train_states": len(split.train),
                     "holdout_states": len(split.holdout),
                     "by": "ancestor (state level, no state split)"},
        dataset_block={"dataset_version": SCHEMA_DATASET,
                       "states": len(dataset),
                       "ancestors": len(corpus.ancestors),
                       "a1_corpus_sha256": corpus.sha256})
    context.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = context.checkpoint_dir / (
        f"a1set_seed{protocol.seed}_step{protocol.steps}.pt")
    torch.save(payload, checkpoint_path)
    checkpoint = {
        "path": str(checkpoint_path),
        "bytes": int(checkpoint_path.stat().st_size),
        "sha256": sha256_file(checkpoint_path),
        "schema": T.CHECKPOINT_SCHEMA,
        "arm": T.CHECKPOINT_ARM,
        "family": T.CHECKPOINT_FAMILY,
        "model_class": T.PROBE_MODEL_CLASS,
        "parameters": T.B0_PARAMETERS,
        "v420_arm": "A1-set",
        "v420_target": "safe_set",
        "epochs": epochs,
        "last_epoch": epochs,
    }

    load_back = load_back_check(model, checkpoint_path, packed_holdout,
                                dataset.mask[holdout_rows], protocol=protocol)
    model.to("cpu")
    del model
    report: dict[str, Any] = {
        "schema": SCHEMA_TRAIN,
        "kind": "a1-safe-set-supervision",
        "wp": "WP420-02",
        "task": "T08",
        "version": "4.2.0",
        "generated_at": T.utc_now(),
        "tool": "tools/rl/v420.py setsup",
        "config": context.config,
        "context": context.as_json(),
        "corpus": corpus.as_json(),
        "dataset": dataset.as_json(),
        "split": split.as_json(),
        "initialisation": initialisation,
        "protocol": protocol.as_json(),
        "determinism": determinism,
        "device": T.device_report(device),
        "parameters": T.B0_PARAMETERS,
        "model_class": T.PROBE_MODEL_CLASS,
        "epochs": epochs,
        "steps_per_epoch": per_epoch,
        "curve": curve,
        "throughput": {
            "train_seconds": round(train_seconds, 3),
            "steps": int(steps_done),
            "samples_seen": int(samples_seen),
            "samples_per_second": (samples_seen / train_seconds
                                   if train_seconds > 0 else 0.0),
            "steps_per_second": (steps_done / train_seconds
                                 if train_seconds > 0 else 0.0),
            "batch_size": int(protocol.batch_size),
            "steps_per_epoch": int(per_epoch),
        },
        "final": evaluations,
        "loss_semantics": loss_semantics(protocol.loss_mode, protocol.loss_margin),
        "checkpoint": checkpoint,
        "load_back": load_back,
        "limits": list(LIMITS),
        "wall_s": round(time.perf_counter() - started, 3),
    }
    return report


def load_back_check(model: Any, checkpoint_path: Path, packed: Mapping[str, Any],
                    mask: np.ndarray, *,
                    protocol: SetsupProtocol) -> dict[str, Any]:
    """Read the checkpoint with the frozen loader and compare its logits exactly."""

    import torch

    bc = T._bc()
    rows = int(np.asarray(packed["play"]).shape[0])
    probe_rows = np.arange(min(8, rows), dtype=np.int64)
    if probe_rows.size == 0:
        raise SetsupError("no holdout rows to use for the load-back proof")
    tensors = {
        "play": torch.from_numpy(packed["play"][probe_rows]),
        "hud": torch.from_numpy(packed["hud"][probe_rows]),
        "act_hist": torch.from_numpy(packed["act_hist"][probe_rows]),
    }
    model.to("cpu")
    model.eval()
    with torch.no_grad():
        reference, _ = bc.forward_logits(model, tensors)
    reference = reference.detach().cpu().numpy()
    evaluator = T._frozen_evaluator()
    info, loaded = evaluator.load_v410_checkpoint(str(checkpoint_path), device="cpu")
    loaded.eval()
    with torch.no_grad():
        compared, _ = bc.forward_logits(loaded, tensors)
    compared = compared.detach().cpu().numpy()
    if compared.shape != reference.shape:
        raise SetsupError(
            f"load-back logits shape {compared.shape} != {reference.shape}")
    difference = float(np.max(np.abs(reference - compared)))
    if difference != 0.0:
        raise SetsupError(
            f"the reloaded checkpoint does not reproduce the trained model's logits "
            f"on CPU: max abs difference {difference}")
    return {
        "loader": T.FROZEN_EVALUATOR,
        "loaded": True,
        "arm": info.arm,
        "family": info.family,
        "model_class": info.model_class,
        "parameters": int(info.parameters),
        "parameters_pinned": int(info.parameters_pinned),
        "seed": int(info.seed),
        "epochs": int(info.epochs),
        "checkpoint_sha256": info.sha256,
        "logit_max_abs_diff": difference,
        "rows_compared": int(probe_rows.size),
        "device": "cpu (both sides)",
        "loss_on_reloaded_model": evaluate_setsup(loaded, {
            "play": packed["play"][probe_rows],
            "hud": packed["hud"][probe_rows],
            "act_hist": packed["act_hist"][probe_rows],
            "mask": np.asarray(mask)[probe_rows],
        }, device="cpu", mode=protocol.loss_mode,
            margin=protocol.loss_margin),
    }


def dry_run_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the planned run without touching the captures or the model."""

    context = build_context(config)
    corpus = load_a1_corpus(context.corpus_path)
    split = split_states(corpus.states,
                         holdout_modulus=context.holdout_modulus,
                         holdout_remainder=context.holdout_remainder)
    return {
        "schema": SCHEMA_TRAIN + "/dry-run",
        "mode": "dry-run",
        "executed": False,
        "tool": "tools/rl/v420.py setsup",
        "context": context.as_json(),
        "corpus": {
            "source": corpus.path,
            "source_sha256": corpus.sha256,
            "states_total_in_source": corpus.states_total,
            "proper_states_kept": len(corpus.states),
            "counts": dict(corpus.counts),
            "size_histogram_kept": dict(corpus.size_histogram),
            "ancestors": len(corpus.ancestors),
        },
        "split": split.as_json(),
        "planned": {
            "steps": context.protocol.steps,
            "batch_size": context.protocol.batch_size,
            "lr": context.protocol.lr,
            "weight_decay": context.protocol.weight_decay,
            "grad_clip": context.protocol.grad_clip,
            "seed": context.protocol.seed,
            "device": context.protocol.device,
            "loss_mode": context.protocol.loss_mode,
            "main_loss": LOSS_MODE_TEXT[context.protocol.loss_mode],
            "diagnostic": LOSS_DIAGNOSTIC_TEXT,
            "hinge_margin": (context.protocol.loss_margin
                             if context.protocol.loss_mode == "hinge" else None),
            "init_checkpoint": str(context.init_checkpoint),
            "would_write": str(context.checkpoint_dir / (
                f"a1set_seed{context.protocol.seed}"
                f"_step{context.protocol.steps}.pt")),
        },
        "exit_code": 0,
        "notes": [
            "dry run: no capture is read, no model is built, no checkpoint written",
            "--execute performs the real A1 set-supervision training",
        ],
    }


__all__ = [
    "A1Corpus",
    "A1State",
    "A1_EVIDENCE",
    "A1_SCHEMA",
    "BUCKET_EMPTY",
    "BUCKET_INVALID",
    "BUCKET_KEPT",
    "BUCKET_SINGLETON",
    "BUCKET_UNCONSTRAINED",
    "CAPTURE_INDEX",
    "DEFAULT_HINGE_MARGIN",
    "DEFAULT_LOSS_MODE",
    "EXCLUSION_REASONS",
    "LIMITS",
    "LOSS_DIAGNOSTIC_TEXT",
    "LOSS_MODES",
    "LOSS_MODE_TEXT",
    "N_ACTIONS",
    "SCHEMA_CONFIG",
    "SCHEMA_CORPUS",
    "SCHEMA_DATASET",
    "SCHEMA_TRAIN",
    "SET_MAX",
    "SET_MIN",
    "SetsupContext",
    "SetsupDataset",
    "SetsupError",
    "SetsupProtocol",
    "SetsupSplit",
    "batch_indices",
    "bucket_of",
    "build_checkpoint_payload",
    "build_context",
    "build_dataset",
    "capture_filename",
    "check_split_leakage",
    "dry_run_payload",
    "evaluate_setsup",
    "load_a0_into_model",
    "load_a1_corpus",
    "load_back_check",
    "load_capture",
    "loss_semantics",
    "resolve_hinge_margin",
    "resolve_loss_mode",
    "resolve_protocol",
    "safe_mask_array",
    "save_capture",
    "set_supervision_loss",
    "sha256_file",
    "split_states",
    "state_key",
    "steps_per_epoch",
    "train_setsup",
]
