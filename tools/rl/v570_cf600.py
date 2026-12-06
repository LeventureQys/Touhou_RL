#!/usr/bin/env python3
"""v5.7.0 CF600-001 — extend the counterfactual label coverage from 0-300 to 0-600 decisions.

What this is
------------
The executor for `Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md`
(FROZEN 2026-11-21).  v4.5.0 taught the policy what each of the 18 candidates does in
the **first 300 decisions** of a segment (labels at H = 120, 5,166 states, DAgger 3
rounds).  That arm (`S`) is still the leader at every budget, and its >=300 rate holds
at 14 % even when it has never been supervised past decision 300.  This round labels
the **250-600 decision window** as well and trains the same model on the union.

Modes
-----
=================================  ===============================================
``--mode selfcheck``                prereg S-label: H = 600 on the 18 candidates at
                                    frame 8663 must reproduce R24's 18
                                    ``first_death_offset`` values bit for bit.
``--mode collect``                  one behaviour seed x the four training windows:
                                    ``RESET -> 2,165-hash prefix walk -> PARK-free
                                    rollout`` with `S` (v4.5.0 ``round2.pt``,
                                    stochastic) to **600 decisions**, labelling the
                                    18 candidates at **H = 240** for every decision
                                    >= 250; a state is kept only if its episode
                                    **crossed decision 300**; per (window, seed) cap
                                    **200 states**.
``--mode train``                    BCE over the 18 sigmoids; the v4.5.0 base rows
                                    (5,166 states, H = 120) and the new rows
                                    (H = 240) are mixed **1:1 per epoch**; Adam
                                    lr 1e-3, batch 256, 200 epochs, one seeded
                                    permutation per epoch.  ``--pools base`` /
                                    ``--pools new`` are the two prereg internal
                                    controls (1 seed each, train only).
``--mode eval``                     delegates **verbatim** to
                                    ``v450_cf_label.mode_eval`` (start_parent +
                                    run_episode + policy_action, dev windows
                                    11/12/17/18, ``--decisions 600``,
                                    ``--episodes 300``, greedy and stochastic), so the
                                    protocol cannot drift from v5.2.0's `S`.
``--mode merge``                    pool the per-seed collections/evaluations into the
                                    published single files + label statistics.
``--mode diagnostics``              offline descriptive statistics of the eval rows,
                                    side by side with v5.2.0's `S` (recounted from its
                                    rows).  **No hypothesis test, no interval.**
``--mode audit``                    decode every ``th08.cfg`` this run created and
                                    count this run's own engine processes
                                    (AGENTS.md §9.3); never writes a shared audit file.
``--mode publish``                  copy the artifacts into
                                    ``Document/Update/Alpha/v5.7.0/evidence/CF600/``
                                    and write ``manifest.json`` + ``controls.json``.

Reused, never re-implemented (imported by path, sha256 pinned, mismatch = refuse)
--------------------------------------------------------------------------------
* ``tools/rl/v450_cf_label.py`` — ``label_child``/``label_state`` (the labeller the
  S-label gate validates), ``compact_observation``/``features_of`` (the exact
  106-dim rebuild), ``load_policy``/``policy_action`` (greedy + stochastic sampling,
  T = 1.0), ``start_parent`` (HELLO + prefix + PARK + DEBUG), ``mode_eval`` (the
  frozen evaluation episode);
* ``tools/rl/v432_fork_arm.py`` — ``ForkParent`` (warm RESET, SPAWN/CHILD/QUIT,
  ``walk_prefix`` with its 2,165 recorded hashes), ``build_private_data_dir``
  (muted ``th08.cfg`` regenerated + inspected before every engine start);
* ``tools/rl/v431_arm_a.py`` — the observation ``build_features`` and ``Policy``;
* ``tools/rl/v431_dense_driver.py`` — the recorded prefix masks/hashes;
* ``touhou_rl/v420/counterfactual._terminal_of`` — the death rule of R24/C4.

The two horizons, never mixed (prereg §1)
-----------------------------------------
``H_BASE  = 120``  the v4.5.0 rows, read-only, ``safe = alive_frames == 120``.
``H_NEW   = 240``  this round's rows, ``safe = alive_frames == 240``.
``H_SELFCHECK = 600`` only ``--mode selfcheck`` (the R24 comparison).
Because the two label pools disagree about what "safe" means, ``--mode train``
samples them 1:1 per epoch and the two internal controls (``--pools base`` /
``--pools new``) exist to tell "coverage" from "horizon".  This is recorded in every
train report as ``mixed_horizon``.

One episode is not enough per cell
----------------------------------
`s` crosses decision 300 on ~14 % of its stochastic episodes, so a single 600-decision
rollout per (window, seed) would usually contribute **nothing**.  A cell therefore
keeps rolling fresh episodes (each one a warm ``RESET`` + the 2,165-checkpoint prefix
walk inside the same parent, rlharness.cpp T7.1) until its 200-state cap is filled or
``--max-episodes-per-cell`` / ``--max-seconds`` is reached.  Only episodes that
completed **300 decisions without dying** contribute states, and they contribute the
decisions 250..min(599, their last decision) in order.

Failure policy (fail closed)
----------------------------
* a pinned import whose sha256 moved -> exit 2, nothing runs;
* selfcheck != 18/18 -> exit 2 (S-label: the round is void);
* a prefix hash mismatch, a PARK frame != the read state, a spawn/quit shortfall, a
  feature hash mismatch or a label with ``safe`` inconsistent with ``alive_frames``
  -> the run aborts (rc 4) and the partial label file stays ``*.partial``;
* nothing is retried into a plausible-looking number.

Not in this file
----------------
* No statistics: counts, means, medians, maxima and rates only.  P1's Fisher test and
  Clopper-Pearson bound belong to the independent analysis pass.
* No pixel arm, no parameter search, no dev reading during collection or training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import sys
import time
from typing import Any, Iterable, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v570_cf600"
V450_WORK = REPO / ".tmp_v450_cf"
BASE_EVIDENCE = REPO / "Document" / "Update" / "Alpha" / "v4.5.0" / "evidence" / "CF"
BASELINE_V520 = REPO / ".tmp_v520_x"
PUBLISH = REPO / "Document" / "Update" / "Alpha" / "v5.7.0" / "evidence" / "CF600"
PY = "/root/v400-venv/bin/python"

# -- pinned imports: the whole round is void if any of these moved ------------
PINNED = {
    "tools/rl/v450_cf_label.py":
        "978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420",
    "tools/rl/v432_fork_arm.py":
        "c018758b0ecdb8510067bcedb2d0dd543d0e89cf19476d560dfbd3fedb1fb10d",
    "tools/rl/v431_arm_a.py":
        "96923930fed5d1df6ea398e858aa9fb123ed39a455c3ad7e2706230432445503",
    "tools/rl/v431_dense_driver.py":
        "1079d93a46ed77c72c9d684112da9ed8d6810797f8e16fc9e789c2fed3fb4f25",
}

# -- the three behaviour checkpoints (v4.5.0 RUN.md §7), used read-only ------
BEHAVIOUR_CKPT_SHA = {
    0: "4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc",
    1: "a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4",
    2: "c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01",
}

# -- the v4.5.0 base labels (H = 120), read-only, sha256 from its manifest ---
BASE_LABELS_SHA = {
    0: "0d8ef33e35ace45a2b7275f455d8d696ee28ce2e99088c2e7b74729ac478118f",
    1: "56580bc363ca1d8d13d5b8ab03b2cb30a53c5540cb6d97ee7fd5fb6cb15c51f7",
    2: "857daa116f5697d5543b1d09c61061164ec049fca5ccc7a4e08ac5db2ecd438f",
}
BASE_ROWS_EXPECTED = 5166

SCHEMA_LABEL = "v570-cf600-label/1"
SCHEMA_SELFCHECK = "v570-cf600-labeller-selfcheck/1"
SCHEMA_COLLECT = "v570-cf600-collect/1"
SCHEMA_TRAIN = "v570-cf600-train/1"
SCHEMA_EVAL_DELEGATE = "v570-cf600-eval-delegate/1"
SCHEMA_MERGE = "v570-cf600-merge/1"
SCHEMA_LABEL_STATS = "v570-cf600-label-stats/1"
SCHEMA_DIAG = "v570-cf600-diagnostics/1"
SCHEMA_CONTROLS = "v570-cf600-controls/1"
SCHEMA_MANIFEST = "v570-cf600-manifest/1"
SCHEMA_AUDIT = "v570-cf600-audio-audit/1"
PRODUCER = "tools/rl/v570_cf600.py (live engine, HarnessClient role=shadow)"

# -- frozen geometry (unchanged from v4.5.0/v5.2.0) --------------------------
PREFIX_FRAMES = 8663            # engine frame the parent PARKs at
CHECKPOINTS_IN_PREFIX = 2165    # recorded hashes checked by every prefix walk
R24_SEED = 12                   # the fidelity/selfcheck window
R24_OFFSETS: tuple[int, ...] = (
    195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520,
    391, 304,
)
R24_SOURCE = "Document/Update/Alpha/v4.3.1/evidence/R24/c4_dense.json"

TRAIN_WINDOWS: tuple[int, ...] = (13, 14, 15, 16)
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)
N_CAND = 18
DECISION_FRAMES = 2
DECISIONS_CAP = 600             # this round's rollout / evaluation budget
LABEL_FROM = 250                # first decision that can be labelled
CROSSED_DECISIONS = 300         # an episode must have completed this many decisions
STATES_PER_CELL = 200           # prereg §1 cap per (window, seed)
H_NEW = 240                     # prereg §1: proportional to the 600-decision segment
H_BASE = 120                    # v4.5.0's horizon, read-only
H_SELFCHECK = 600
HIDDEN = 64
TRAIN_SEEDS = (0, 1, 2)
LR = 1e-3
BATCH = 256
EPOCHS = 200
TEMPERATURE = 1.0
MAX_CHILD_SLOTS = 32
DECISIONS_PER_EPOCH_POOL = "max(n_base, n_new)"   # 1:1 sampling, documented

DEFAULT_TIMEOUT = 300.0
_LOG_FH: Any = None


# --------------------------------------------------------------------------- #
# errors / logging / imports
# --------------------------------------------------------------------------- #
class CfError(RuntimeError):
    """The run cannot continue as specified."""


def log(message: str) -> None:
    line = f"[v570] {message}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name: str, path: pathlib.Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CfError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_M450: Any = None
_M432: Any = None


def v450():
    """``tools/rl/v450_cf_label.py`` — imported, pinned, never modified."""

    global _M450
    if _M450 is None:
        _M450 = load_module("v450_cf_label", REPO / "tools" / "rl" / "v450_cf_label.py")
        _M450._LOG_FH = _LOG_FH
        _M450.m432()._LOG_FH = _LOG_FH
    return _M450


def m432():
    global _M432
    if _M432 is None:
        _M432 = load_module("v432_fork_arm", REPO / "tools" / "rl" / "v432_fork_arm.py")
        _M432._LOG_FH = _LOG_FH
    return _M432


def check_pins() -> dict[str, Any]:
    """Every imported file must still hash to the pinned value (fail closed)."""

    out: dict[str, Any] = {"pinned": {}, "all_match": True}
    for rel, expected in PINNED.items():
        path = REPO / rel
        got = sha256_file(path) if path.is_file() else None
        out["pinned"][rel] = {"sha256": got, "expected": expected,
                              "match": got == expected}
        if got != expected:
            out["all_match"] = False
    if not out["all_match"]:
        raise CfError("a pinned import changed; refusing to run: "
                      + json.dumps(out["pinned"], ensure_ascii=False)[:1200])
    return out


def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def write_jsonl_line(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    data = sorted(float(v) for v in values)
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4),
            "min": round(data[0], 4), "max": round(data[-1], 4)}


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def read_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def labels_path(root: pathlib.Path, seed: int) -> pathlib.Path:
    return root / "labels" / f"seed{int(seed)}" / "labels_extension.jsonl"


def collect_summary_path(root: pathlib.Path, seed: int) -> pathlib.Path:
    return root / "collect" / f"seed{int(seed)}.json"


def pooled_labels_path(root: pathlib.Path) -> pathlib.Path:
    return root / "labels_extension.jsonl"


def ckpt_path(root: pathlib.Path, seed: int) -> pathlib.Path:
    return root / "ckpt" / f"seed{int(seed)}" / "round_extension.pt"


def train_report_path(root: pathlib.Path, seed: int) -> pathlib.Path:
    return root / "train" / f"seed{int(seed)}.json"


def eval_path(root: pathlib.Path, seed: int, kind: str) -> pathlib.Path:
    return root / "eval" / f"eval_{kind}_seed{int(seed)}.jsonl"


def pooled_eval_path(root: pathlib.Path, kind: str) -> pathlib.Path:
    return root / f"eval_{kind}.jsonl"


# --------------------------------------------------------------------------- #
# mode: selfcheck (prereg S-label, H = 600)
# --------------------------------------------------------------------------- #
def mode_selfcheck(args: argparse.Namespace) -> int:
    """H = 600 on window 12 at frame 8663; the 18 offsets must equal R24's."""

    v = v450()
    out_path = pathlib.Path(args.out) if args.out else WORK / "labeller_selfcheck.json"
    tag = args.tag or f"v570-selfcheck-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    engine = v.check_engine(args.engine)
    data_dir, data_info = v.prepare_data_dir(data_root, R24_SEED, args.data_source)
    log(f"selfcheck: data dir {data_dir} cfg muted="
        f"{data_info['cfg']['muted_four_zero']}")

    rec: dict[str, Any] = {
        "schema": SCHEMA_SELFCHECK, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md §1/§2.1",
        "requirement": ("H = 600 on the 18 candidates at frame 8663 must reproduce "
                        "R24's first_death_offset bit for bit (S-label)"),
        "pins": check_pins(), "engine": engine,
        "data": data_info, "launch_env": v.prepare_env(),
        "window": R24_SEED, "park_frame_expected": PREFIX_FRAMES,
        "H": H_SELFCHECK, "reference": list(R24_OFFSETS),
        "reference_source": R24_SOURCE,
        "rows": [], "matched": 0, "all_pass": False, "error": None,
        "wall_s": None, "deviations": [],
    }
    started = time.perf_counter()
    parent = None
    try:
        parent, gate = v.start_parent(slot=0, window=R24_SEED, engine=args.engine,
                                     data_dir=data_dir, log_dir=run_dir)
        rec["gate"] = gate
        state, state_reply = parent.state()
        rec["parent_state"] = state
        rec["parent_state_reply"] = state_reply
        if int(state["frame"]) != PREFIX_FRAMES:
            raise CfError(f"parked parent reports frame {state['frame']}, "
                          f"expected {PREFIX_FRAMES}")
        block, children = v.label_state(parent, state=state, horizon=H_SELFCHECK,
                                       park_reply=gate["park_reply"])
        rec["block"] = {key: block[key] for key in (
            "park_reply", "frame", "horizon", "child_replies_digest",
            "child_reply_lines", "safe", "alive_frames", "label_wall_s",
            "max_concurrent_children", "child_slots_used", "child_slots_cap")}
        rows = []
        for row in children:
            offset = row["alive_frames"] if row["safe"] == 0 else None
            rows.append({
                "cand": row["cand"], "mask": row["mask"], "handle": row["handle"],
                "first_death_offset": offset, "r24_offset": R24_OFFSETS[row["cand"]],
                "match": offset == R24_OFFSETS[row["cand"]],
                "alive_frames": row["alive_frames"], "safe": row["safe"],
                "frames_executed": row["frames_executed"],
                "terminal": row["terminal"], "baseline_frame": row["baseline_frame"],
                "baseline_state_equal_parent": row["baseline_state_equal_parent"],
                "spawn_reply": row["spawn_reply"], "quit_reply": row["quit_reply"],
                "error": row["error"], "wall_s": row["wall_s"]})
        rec["rows"] = rows
        rec["children_block"] = block["children"]
        rec["matched"] = sum(1 for row in rows if row["match"])
        rec["all_pass"] = bool(rec["matched"] == N_CAND
                               and all(row["error"] is None for row in children))
        for row in rows:
            log(f"  selfcheck cand {row['cand']:2d}: offset="
                f"{row['first_death_offset']} r24={row['r24_offset']} "
                f"match={row['match']}")
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["all_pass"] = False
    finally:
        if parent is not None:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
    rec["verdict"] = (f"PASS: labeller reproduces R24 {N_CAND}/{N_CAND} at H="
                      f"{H_SELFCHECK}" if rec["all_pass"] else
                      f"FAIL: {rec['matched']}/{N_CAND} offsets match; "
                      f"{rec['error'] or 'mismatch'}")
    write_json(out_path, rec)
    log(f"selfcheck {rec['matched']}/{N_CAND} -> {out_path} ({rec['wall_s']}s)")
    log(rec["verdict"])
    return 0 if rec["all_pass"] else 2


# --------------------------------------------------------------------------- #
# mode: collect (roll with `S`, label decisions >= 250, keep episodes that
#                crossed decision 300)
# --------------------------------------------------------------------------- #
def _label_row(*, seed: int, window: int, episode: int, decision: int,
               state: dict[str, Any], hazards: Any, features_sha: str,
               action: int, mask: int, block: dict[str, Any],
               state_reply: str | None, prefix: dict[str, Any]) -> dict[str, Any]:
    v = v450()
    return {
        "schema": SCHEMA_LABEL, "seed": int(seed), "window": int(window),
        "episode": int(episode), "decision": int(decision),
        "frame": int(state["frame"]), "features_sha256": features_sha,
        "safe": block["safe"], "alive_frames": block["alive_frames"],
        "H": H_NEW, "behavior": "stochastic",
        "behavior_action": int(action), "behavior_mask": int(mask),
        "park_reply": block["park_reply"],
        "child_replies_digest": block["child_replies_digest"],
        "child_reply_lines": block["child_reply_lines"],
        "children": block["children"],
        "child_slots_used": block["child_slots_used"],
        "max_concurrent_children": block["max_concurrent_children"],
        "obs": v.compact_observation(state, hazards),
        "state_reply": state_reply,
        "label_wall_s": block["label_wall_s"],
        "labels_from_decision": LABEL_FROM,
        "decisions_cap": DECISIONS_CAP,
        "crossed_decisions_required": CROSSED_DECISIONS,
        "prefix_checks": int(prefix["hash_checks"]),
        "prefix_mismatches": int(prefix["hash_mismatches"]),
    }


def rollout_and_label(parent: Any, *, policy: Any, generator: Any, window: int,
                      masks: Sequence[int], hashes: dict[int, str], seed: int,
                      episode: int, horizon: int, budget: dict[str, Any]) -> dict[str, Any]:
    """One stochastic rollout from frame 8663: label decisions >= 250 on the way.

    The parent *is* the trajectory (as in v4.5.0's collect): every decision is
    ``HAZARDS -> features -> stochastic action -> (label if due) -> 2 frames``.
    Labels are buffered, because whether an episode "crossed decision 300" is only
    known when it ends; the caller keeps the buffer only for episodes that did.
    """

    from touhou_rl.v400.gym import protocol as P
    from touhou_rl.v420 import contracts as C
    from touhou_rl.v420 import counterfactual as cf

    v = v450()
    m = m432()
    started = time.perf_counter()
    prefix = parent.walk_prefix(masks, hashes, window)
    state, state_reply = parent.state()
    if int(state["frame"]) != PREFIX_FRAMES:
        raise CfError(f"window {window} episode {episode}: parent at frame "
                      f"{state['frame']} after the prefix walk, expected "
                      f"{PREFIX_FRAMES}")
    deaths0 = float(state["deaths"] or 0.0)
    stage0 = int(state["stage"] or 0)
    buffered: list[dict[str, Any]] = []
    skipped_after_cap = 0
    decisions_completed = 0
    died_at_decision: int | None = None
    terminal: str | None = None
    frames = 0
    label_wall = 0.0
    for decision in range(DECISIONS_CAP):
        hazards = P.parse_hazards_reply(parent.ask("HAZARDS"))
        feats, _detail = v.arm_a().build_features(
            state=state, hazards=hazards, decision_index=decision)
        fsha = v.features_sha256(feats)
        action = v.policy_action(policy, feats, "stochastic", generator)
        mask = int(C.cand_to_mask(action))
        # label now unless the cell cap is already met AND this episode provably
        # crossed decision 300 (then the extra labels could only be discarded)
        due = decision >= LABEL_FROM
        need = budget["remaining"] - len(buffered) > 0
        if due and (need or decisions_completed < CROSSED_DECISIONS):
            park_reply = parent.park()
            got_frame = m.fields(park_reply).get("frame")
            if got_frame != str(int(state["frame"])):
                raise CfError(f"window {window} episode {episode} decision "
                              f"{decision}: PARK reports frame {got_frame}, the "
                              f"read state is at {state['frame']}")
            block, _children = v.label_state(parent, state=state, horizon=horizon,
                                             park_reply=park_reply)
            for cand, safe in enumerate(block["safe"]):
                alive = int(block["alive_frames"][cand])
                if (int(safe) == 1) != (alive == int(horizon)):
                    raise CfError(
                        f"window {window} episode {episode} decision {decision} "
                        f"cand {cand}: safe={safe} but alive_frames={alive} at "
                        f"H={horizon}; the label is inconsistent, refusing to keep it")
            label_wall += float(block["label_wall_s"])
            buffered.append(_label_row(
                seed=seed, window=window, episode=episode, decision=decision,
                state=state, hazards=hazards, features_sha=fsha, action=action,
                mask=mask, block=block,
                state_reply=(state_reply if decision == 0 else None),
                prefix=prefix))
        elif due:
            skipped_after_cap += 1
        died_here = False
        for _frame in range(DECISION_FRAMES):
            step = parent.step(mask)
            if step["advanced"] == 1:
                frames += 1
            reading, reply = parent.state()
            term = cf._terminal_of(
                reading, deaths_start=deaths0, stage0=stage0,
                hash_hex=(step["hash"] or ""), frame=int(reading["frame"]),
                exited=step["exited"], game_over=step["game_over"])
            state = reading
            if term is not None:
                terminal = str(term.get("terminal"))
                died_here = True
                break
        if died_here:
            died_at_decision = decision
            break
        decisions_completed = decision + 1
        if (decision + 1) % 100 == 0:
            log(f"    w{window} e{episode} d{decision + 1}: decisions={decisions_completed} "
                f"frames={frames} buffered={len(buffered)} label_s={label_wall:.1f}")
    return {
        "episode": int(episode), "window": int(window),
        "prefix": {key: prefix[key] for key in (
            "hash_checks", "hash_mismatches", "final_frame", "wall_s")},
        "decisions_completed": int(decisions_completed),
        "died_at_decision": died_at_decision,
        "terminal": terminal, "frames": int(frames),
        "crossed_300": bool(decisions_completed >= CROSSED_DECISIONS),
        "labelled": len(buffered), "skipped_after_cap": skipped_after_cap,
        "label_wall_s": round(label_wall, 3),
        "wall_s": round(time.perf_counter() - started, 3),
        "buffered": buffered,
    }


def mode_collect(args: argparse.Namespace) -> int:
    import torch

    v = v450()
    seed = int(args.seed)
    windows = tuple(int(part) for part in str(args.windows).split(",") if part.strip())
    states_cap = int(args.states_per_cell)
    max_episodes = int(args.max_episodes_per_cell)
    horizon = int(args.horizon)
    max_seconds = float(args.max_seconds)
    if horizon != H_NEW:
        raise CfError(f"prereg §1 fixes H = {H_NEW} for the extension labels; "
                      f"got {horizon}")
    if seed not in BEHAVIOUR_CKPT_SHA:
        raise CfError(f"--seed must be 0/1/2 (the three v4.5.0 behaviour ckpts)")
    for window in windows:
        if window not in TRAIN_WINDOWS:
            raise CfError(f"prereg §1 fixes the collection windows to "
                          f"{TRAIN_WINDOWS}, got {window}")
    if args.limit_states and not args.labels_out:
        raise CfError("--limit-states is a diagnostic; it needs an explicit "
                      "--labels-out so it can never write into a production file")
    if args.limit_states:
        states_cap = int(args.limit_states)

    pins = check_pins()
    engine = v.check_engine(args.engine)
    ckpt = (pathlib.Path(args.policy_ckpt) if args.policy_ckpt
            else V450_WORK / "ckpt" / f"seed{seed}" / "round2.pt")
    ckpt_sha = sha256_file(ckpt)
    if ckpt_sha != BEHAVIOUR_CKPT_SHA[seed]:
        raise CfError(f"behaviour ckpt {ckpt} sha256 {ckpt_sha} != the v4.5.0 "
                      f"recorded {BEHAVIOUR_CKPT_SHA[seed]}")
    policy = v.load_policy(ckpt, seed=seed)
    generator = torch.Generator()
    generator.manual_seed(seed * 1000 + 7)

    tag = args.tag or f"v570-collect-s{seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    labels = (pathlib.Path(args.labels_out) if args.labels_out
              else labels_path(pathlib.Path(args.work_dir), seed))
    labels.parent.mkdir(parents=True, exist_ok=True)
    partial = labels.with_suffix(labels.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    summary_path = (pathlib.Path(args.summary_out) if args.summary_out
                    else collect_summary_path(pathlib.Path(args.work_dir), seed))

    started = time.perf_counter()
    rec: dict[str, Any] = {
        "schema": SCHEMA_COLLECT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md §1",
        "seed": seed, "windows": list(windows),
        "behaviour": {"policy": str(ckpt), "sha256": ckpt_sha,
                      "source_prereg": "v4.5.0 round2.pt (arm `S`)",
                      "action": "stochastic, softmax(z / T), T = 1.0",
                      "sampler": {"kind": "torch.multinomial",
                                  "generator_seed": seed * 1000 + 7,
                                  "consumed": "sequentially over windows and episodes"}},
        "H": horizon, "H_base_readonly": H_BASE,
        "decisions_cap": DECISIONS_CAP, "label_from_decision": LABEL_FROM,
        "crossed_decisions_required": CROSSED_DECISIONS,
        "states_per_cell_cap": states_cap,
        "max_episodes_per_cell": max_episodes,
        "max_seconds": max_seconds,
        "decision_frames": DECISION_FRAMES,
        "pins": pins, "engine": engine, "launch_env": v.prepare_env(),
        "labels_path": str(labels), "status": "failed", "error": None,
        "cells": [], "rows_written": 0, "episodes_total": 0,
        "episodes_crossing_300": 0, "episodes_short_of_300": 0,
        "labels_buffered_total": 0, "labels_discarded_total": 0,
        "labels_skipped_after_cap": 0,
        "state_costs_s": [], "budget_stop": False, "wall_s": None,
    }
    handle = partial.open("w", encoding="utf-8")
    parents: list[Any] = []
    try:
        for window in windows:
            if time.perf_counter() - started > max_seconds:
                rec["budget_stop"] = True
                log(f"collect: --max-seconds {max_seconds}s reached before "
                    f"window {window}; stopping")
                break
            data_dir, data_info = v.prepare_data_dir(data_root, window, args.data_source)
            log(f"collect seed {seed} window {window}: data dir {data_dir} "
                f"cfg muted={data_info['cfg']['muted_four_zero']}")
            parent, gate = v.start_parent(slot=len(parents), window=window,
                                          engine=args.engine, data_dir=data_dir,
                                          log_dir=run_dir)
            parents.append(parent)
            masks, hashes, mask_meta = v.masks_for(window)
            cell: dict[str, Any] = {
                "window": int(window), "cfg": data_info["cfg"],
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
                "gate_prefix": gate["prefix"], "masks": mask_meta,
                "episodes": [], "states": 0, "crossed_episodes": 0,
                "short_episodes": 0, "discarded": 0, "skipped_after_cap": 0,
                "stop_reason": None, "decisions_completed": [], "costs_s": [],
            }
            budget = {"remaining": int(states_cap)}
            episode = 0
            while True:
                if cell["states"] >= states_cap:
                    cell["stop_reason"] = "states_cap"
                    break
                if episode >= max_episodes:
                    cell["stop_reason"] = "max_episodes"
                    break
                if time.perf_counter() - started > max_seconds:
                    cell["stop_reason"] = "max_seconds"
                    rec["budget_stop"] = True
                    break
                budget["remaining"] = int(states_cap) - int(cell["states"])
                run = rollout_and_label(
                    parent, policy=policy, generator=generator, window=window,
                    masks=masks, hashes=hashes, seed=seed, episode=episode,
                    horizon=horizon, budget=budget)
                buffered = run.pop("buffered")
                keep: list[dict[str, Any]] = []
                if run["crossed_300"]:
                    room = max(0, int(states_cap) - int(cell["states"]))
                    keep = buffered[:room]
                    discarded = len(buffered) - len(keep)
                    cell["crossed_episodes"] += 1
                    for row in keep:
                        row["episode_decisions_completed"] = int(run["decisions_completed"])
                        row["episode_died_at_decision"] = run["died_at_decision"]
                        row["episode_terminal"] = run["terminal"]
                        row["cell_states_before"] = int(cell["states"])
                        write_jsonl_line(handle, row)
                        cell["states"] += 1
                        rec["rows_written"] += 1
                        rec["state_costs_s"].append(float(row["label_wall_s"]))
                        cell["costs_s"].append(float(row["label_wall_s"]))
                else:
                    discarded = len(buffered)
                    cell["short_episodes"] += 1
                cell["discarded"] += int(discarded)
                cell["skipped_after_cap"] += int(run["skipped_after_cap"])
                run["accepted"] = len(keep)
                run["discarded"] = int(discarded)
                cell["episodes"].append(run)
                cell["decisions_completed"].append(int(run["decisions_completed"]))
                rec["episodes_total"] += 1
                rec["episodes_crossing_300"] += int(bool(run["crossed_300"]))
                rec["episodes_short_of_300"] += int(not run["crossed_300"])
                rec["labels_buffered_total"] += len(keep) + int(discarded)
                rec["labels_discarded_total"] += int(discarded)
                rec["labels_skipped_after_cap"] += int(run["skipped_after_cap"])
                log(f"  collect s{seed} w{window} episode {episode}: "
                    f"decisions={run['decisions_completed']} "
                    f"crossed300={run['crossed_300']} labelled={len(keep) + discarded} "
                    f"accepted={len(keep)} cell_states={cell['states']} "
                    f"wall={run['wall_s']}s")
                episode += 1
            cell["state_cost_s"] = quantiles(cell["costs_s"])
            del cell["costs_s"]
            cell["episode_count"] = len(cell["episodes"])
            cell["mean_states_per_crossed_episode"] = (
                round(cell["states"] / cell["crossed_episodes"], 4)
                if cell["crossed_episodes"] else None)
            cell["decisions_completed_max"] = (max(cell["decisions_completed"])
                                              if cell["decisions_completed"] else None)
            cell["decisions_completed_mean"] = (
                round(statistics.fmean(cell["decisions_completed"]), 4)
                if cell["decisions_completed"] else None)
            rec["cells"].append(cell)
            log(f"collect seed {seed} window {window}: states={cell['states']} "
                f"episodes={cell['episode_count']} crossed={cell['crossed_episodes']} "
                f"stop={cell['stop_reason']}")
            parent.close()
            parents.remove(parent)
        rec["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["status"] = "failed"
        log(f"COLLECT FAILED seed {seed}: {rec['error']}")
    finally:
        handle.close()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
        rec["state_cost"] = quantiles(rec["state_costs_s"])
        del rec["state_costs_s"]
        if rec["status"] == "complete":
            if labels.exists():
                labels.unlink()
            partial.rename(labels)
            rec["labels_sha256"] = sha256_file(labels)
            rec["labels_bytes"] = labels.stat().st_size
        write_json(summary_path, rec)
    log(f"collect seed {seed}: status={rec['status']} rows={rec['rows_written']} "
        f"episodes={rec['episodes_total']} wall={rec['wall_s']}s")
    return 0 if rec["status"] == "complete" else 4


# --------------------------------------------------------------------------- #
# mode: train (1:1 mixed horizons, plus the two single-pool controls)
# --------------------------------------------------------------------------- #
def load_base_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rnd in (0, 1, 2):
        path = BASE_EVIDENCE / f"labels_round{rnd}.jsonl"
        if not path.is_file():
            raise CfError(f"v4.5.0 base labels missing: {path}")
        digest = sha256_file(path)
        if digest != BASE_LABELS_SHA[rnd]:
            raise CfError(f"{path}: sha256 {digest} != the v4.5.0 manifest "
                          f"{BASE_LABELS_SHA[rnd]}")
        got = read_jsonl(path)
        for row in got:
            if int(row["H"]) != H_BASE:
                raise CfError(f"{path}: horizon {row['H']} != {H_BASE}")
            row["_pool"] = "base"
            row["_source"] = f"v4.5.0/labels_round{rnd}.jsonl"
            row["_round"] = rnd
        rows.extend(got)
        log(f"train: base round {rnd} -> {len(got)} rows ({path.name} "
            f"sha256={digest[:16]}…)")
    if len(rows) != BASE_ROWS_EXPECTED:
        raise CfError(f"base pool has {len(rows)} rows, expected "
                      f"{BASE_ROWS_EXPECTED}")
    return rows


def load_new_rows(path: pathlib.Path, expected_sha: str | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CfError(f"extension labels missing: {path}")
    digest = sha256_file(path)
    if expected_sha and digest != expected_sha:
        raise CfError(f"{path}: sha256 {digest} != the recorded {expected_sha}")
    rows = read_jsonl(path)
    for row in rows:
        if int(row["H"]) != H_NEW:
            raise CfError(f"{path}: horizon {row['H']} != {H_NEW}")
        row["_pool"] = "new"
        row["_source"] = path.name
    log(f"train: extension -> {len(rows)} rows ({path.name} "
        f"sha256={digest[:16]}…)")
    return rows


def build_arrays(rows: Sequence[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
    import numpy as np

    v = v450()
    arm = v.arm_a()
    feats = np.zeros((len(rows), arm.feature_dim()), dtype=np.float32)
    labels = np.zeros((len(rows), N_CAND), dtype=np.float32)
    mismatched: list[int] = []
    for index, row in enumerate(rows):
        vector = v.features_of(row["obs"], int(row["decision"]))
        feats[index] = vector
        if v.features_sha256(vector) != row["features_sha256"]:
            mismatched.append(index)
        labels[index] = np.asarray(row["safe"], dtype=np.float32)
    if mismatched:
        raise CfError(f"{len(mismatched)} of {len(rows)} rows do not reproduce "
                      f"their recorded features_sha256 (first {mismatched[0]}); "
                      f"refusing to train")
    info = {"rows": len(rows),
            "feature_sha256_reproduced": len(rows) - len(mismatched),
            "feature_dim": int(arm.feature_dim()),
            "positive_rate": round(float(labels.mean()), 6)}
    return feats, labels, info


def _epoch_indices(pool: str, n_base: int, n_new: int, rng: Any) -> Any:
    """One epoch's row selection, exactly as reported in the train JSON.

    ``mixed``: each epoch takes ``K = max(n_base, n_new)`` rows from **each** pool
    (1:1).  A pool larger than ``K`` contributes one seeded permutation prefix; a
    smaller pool is sampled with replacement.  ``base``/``new``: one seeded
    permutation of that pool only (v4.5.0's own schedule).
    """

    import numpy as np

    if pool == "base":
        return rng.permutation(n_base)
    if pool == "new":
        return rng.permutation(n_new)
    k = max(int(n_base), int(n_new))
    if n_base >= k:
        idx_base = rng.permutation(n_base)[:k]
    else:
        idx_base = rng.choice(n_base, size=k, replace=True)
    if n_new >= k:
        idx_new = rng.permutation(n_new)[:k]
    else:
        idx_new = rng.choice(n_new, size=k, replace=True)
    idx = np.concatenate([idx_base, n_base + idx_new])
    rng.shuffle(idx)
    return idx


def mode_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    v = v450()
    seed = int(args.seed)
    pool = str(args.pools)
    if pool not in ("mixed", "base", "new"):
        raise CfError("--pools must be mixed|base|new")
    root = pathlib.Path(args.work_dir)
    new_labels = (pathlib.Path(args.new_labels) if args.new_labels
                  else pooled_labels_path(root))
    pins = check_pins()
    base_rows = load_base_rows() if pool in ("mixed", "base") else []
    new_rows = (load_new_rows(new_labels, args.new_labels_sha256)
                if pool in ("mixed", "new") else [])
    rows = base_rows + new_rows
    if not rows:
        raise CfError("no training rows")
    feats, labels, info = build_arrays(rows)
    n_base = len(base_rows)
    n_new = len(new_rows)
    x = torch.from_numpy(feats)
    y = torch.from_numpy(labels)

    torch.manual_seed(seed)
    arm = v.arm_a()
    policy = arm.Policy(arm.feature_dim(), HIDDEN)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    epoch_losses: list[float] = []
    steps_per_epoch: list[int] = []
    started = time.perf_counter()
    for _epoch in range(int(EPOCHS)):
        index = torch.from_numpy(_epoch_indices(pool, n_base, n_new, rng)
                                 .astype(np.int64))
        total = 0.0
        steps = 0
        policy.train()
        for start in range(0, int(index.numel()), int(args.batch)):
            take = index[start:start + int(args.batch)]
            logits = policy(x.index_select(0, take))
            loss = loss_fn(logits, y.index_select(0, take))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * int(take.numel())
            steps += 1
        epoch_losses.append(total / int(index.numel()))
        steps_per_epoch.append(steps)
    wall = round(time.perf_counter() - started, 3)

    policy.eval()
    with torch.no_grad():
        logits = policy(x)
        final_bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y))
        predicted = (torch.sigmoid(logits) >= 0.5).float()
        overall_acc = float((predicted == y).float().mean())
        per_candidate_acc = [float((predicted[:, cand] == y[:, cand]).float().mean())
                             for cand in range(N_CAND)]
        per_pool: dict[str, Any] = {}
        offset = 0
        for name, count in (("base", n_base), ("new", n_new)):
            if count == 0:
                continue
            sl = slice(offset, offset + count)
            per_pool[name] = {
                "rows": int(count),
                "bce": round(float(torch.nn.functional.binary_cross_entropy_with_logits(
                    logits[sl], y[sl])), 6),
                "accuracy": round(float((predicted[sl] == y[sl]).float().mean()), 6),
                "positive_rate": round(float(y[sl].mean()), 6),
            }
            offset += count

    if pool == "mixed":
        ckpt = (pathlib.Path(args.ckpt) if args.ckpt
                else ckpt_path(root, seed))
        report_path = (pathlib.Path(args.out) if args.out
                       else train_report_path(root, seed))
    else:
        ckpt = (pathlib.Path(args.ckpt) if args.ckpt
                else root / "ckpt" / f"control_{pool}" / "round_extension.pt")
        report_path = (pathlib.Path(args.out) if args.out
                       else root / "train" / f"control_{pool}.json")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), str(ckpt))
    report: dict[str, Any] = {
        "schema": SCHEMA_TRAIN, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md §1",
        "arm": ("main (mixed 1:1)" if pool == "mixed"
                else f"internal control (pools={pool}, train only, not in P1-P4)"),
        "seed": seed, "pools": pool,
        "pins": pins,
        "mixed_horizon": {
            "base": {"H": H_BASE, "rows": n_base,
                     "source": "v4.5.0 labels_round{0,1,2}.jsonl (read-only)",
                     "sha256": {str(k): v_ for k, v_ in BASE_LABELS_SHA.items()}},
            "new": {"H": H_NEW, "rows": n_new,
                    "source": str(new_labels),
                    "sha256": sha256_file(new_labels) if new_labels.is_file() else None},
            "note": ("the two pools define `safe` at different horizons; they are "
                     "sampled 1:1 per epoch, never relabelled, and the two "
                     "single-pool controls are the only way to separate coverage "
                     "from horizon in this round"),
        },
        "states": len(rows), "labels": int(len(rows) * N_CAND),
        "rows_by_pool": {"base": n_base, "new": n_new},
        "features": info,
        "optimizer": {"name": "Adam", "lr": LR, "batch": int(args.batch),
                      "epochs": EPOCHS, "early_stopping": None},
        "sampling": {
            "kind": ("1:1 per epoch over base and new" if pool == "mixed"
                     else f"single pool ({pool})"),
            "per_epoch_per_pool": (DECISIONS_PER_EPOCH_POOL if pool == "mixed"
                                   else None),
            "replacement": ("the smaller pool is sampled with replacement to the "
                            "size of the larger one; the larger pool uses one "
                            "seeded permutation prefix" if pool == "mixed" else None),
            "rng": "numpy default_rng(seed), consumed sequentially",
            "rows_per_epoch": (2 * max(n_base, n_new) if pool == "mixed" else len(rows)),
            "steps_per_epoch": steps_per_epoch[0] if steps_per_epoch else None,
        },
        "init": {"torch_manual_seed": seed, "hidden": HIDDEN,
                 "feature_dim": int(arm.feature_dim())},
        "epoch_losses": [round(value, 6) for value in epoch_losses],
        "loss_first_epoch": round(epoch_losses[0], 6),
        "loss_last_epoch": round(epoch_losses[-1], 6),
        "final_train_bce": round(final_bce, 6),
        "train_accuracy": round(overall_acc, 6),
        "train_accuracy_per_candidate": [round(v_, 6) for v_ in per_candidate_acc],
        "per_pool_metrics": per_pool,
        "ckpt": {"path": str(ckpt), "sha256": sha256_file(ckpt),
                 "bytes": ckpt.stat().st_size},
        "wall_s": wall, "deviations": [],
    }
    write_json(report_path, report)
    log(f"train seed {seed} pools={pool}: states={len(rows)} "
        f"loss {report['loss_first_epoch']:.4f} -> {report['loss_last_epoch']:.4f} "
        f"(BCE {report['final_train_bce']:.4f}, acc {overall_acc:.3f}) "
        f"wall={wall}s -> {ckpt} sha256={report['ckpt']['sha256'][:16]}…")
    return 0


# --------------------------------------------------------------------------- #
# mode: eval (delegates to the frozen v4.5.0 evaluation episode)
# --------------------------------------------------------------------------- #
def mode_eval(args: argparse.Namespace) -> int:
    import argparse as ap

    v = v450()
    seed = int(args.seed)
    kind = str(args.mode_kind)
    root = pathlib.Path(args.work_dir)
    pins = check_pins()
    ckpt = (pathlib.Path(args.ckpt) if args.ckpt
            else ckpt_path(root, seed))
    if not ckpt.is_file():
        raise CfError(f"checkpoint not found: {ckpt}")
    ckpt_sha = sha256_file(ckpt)
    out = (pathlib.Path(args.out) if args.out
           else eval_path(root, seed, kind))
    tag = args.tag or f"v570-eval-{kind}-s{seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    log(f"eval delegate: seed={seed} kind={kind} decisions={int(args.decisions)} "
        f"episodes={int(args.episodes)} ckpt={ckpt} sha256={ckpt_sha[:16]}…")
    ns = ap.Namespace(seed=seed, mode_kind=kind, split=str(args.split),
                      episodes=int(args.episodes), decisions=int(args.decisions),
                      ckpt=str(ckpt), out=str(out), work_dir=str(root), tag=tag,
                      engine=args.engine, data_source=args.data_source,
                      policy_ckpt="", round=0, horizon=H_BASE, behavior="policy",
                      limit_states=0, labels_out="", summary_out="")
    started = time.perf_counter()
    rc = v.mode_eval(ns)
    wall = round(time.perf_counter() - started, 3)
    summary_path = out.with_suffix(".summary.json")
    summary = read_json(summary_path) if summary_path.is_file() else {}
    checks = {
        "rc_zero": rc == 0,
        "status_complete": summary.get("status") == "complete",
        "decisions_cap_600": int(summary.get("decisions_cap") or 0) == DECISIONS_CAP,
        "episodes_per_window": int(summary.get("episodes_per_window") or 0),
        "windows": summary.get("windows"),
        "ckpt_sha256_matches": (summary.get("ckpt") or {}).get("sha256") == ckpt_sha,
        "episodes_total": summary.get("episodes_total"),
    }
    checks["all_pass"] = bool(
        checks["rc_zero"] and checks["status_complete"]
        and checks["decisions_cap_600"]
        and checks["windows"] == list(DEV_WINDOWS)
        and checks["ckpt_sha256_matches"])
    rec = {"schema": SCHEMA_EVAL_DELEGATE, "producer": PRODUCER,
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "prereg": ("Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md "
                      "§1/§2 (same protocol as v5.2.0)"),
           "delegated_to": "tools/rl/v450_cf_label.py --mode eval",
           "delegated_sha256": PINNED["tools/rl/v450_cf_label.py"],
           "pins": pins, "seed": seed, "mode_kind": kind, "split": str(args.split),
           "windows": list(DEV_WINDOWS), "episodes_per_window": int(args.episodes),
           "decisions_cap": int(args.decisions), "temperature": (
               TEMPERATURE if kind == "stochastic" else None),
           "sampler": ({"kind": "torch.multinomial",
                        "generator_seed": seed * 1000 + 7}
                       if kind == "stochastic" else {"kind": "argmax"}),
           "ckpt": {"path": str(ckpt), "sha256": ckpt_sha},
           "out": str(out),
           "out_sha256": sha256_file(out) if out.is_file() else None,
           "summary_path": str(summary_path),
           "summary_sha256": (sha256_file(summary_path)
                              if summary_path.is_file() else None),
           "checks": checks, "rc": rc, "wall_s": wall}
    write_json(out.parent / f"delegate_{kind}_seed{seed}.json", rec)
    log(f"eval delegate seed {seed} {kind}: rc={rc} checks={json.dumps(checks)} "
        f"wall={wall}s")
    return 0 if checks["all_pass"] else 4


# --------------------------------------------------------------------------- #
# mode: merge (pool per-seed files, label statistics)
# --------------------------------------------------------------------------- #
def _concat_jsonl(sources: Iterable[pathlib.Path], dest: pathlib.Path) -> dict[str, Any]:
    rows = 0
    entries = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as out:
        for path in sources:
            if not path.is_file():
                raise CfError(f"cannot merge: {path} is missing")
            entries.append({"path": str(path), "sha256": sha256_file(path),
                            "bytes": path.stat().st_size})
            count = 0
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.write(line + "\n")
                    count += 1
            rows += count
            entries[-1]["rows"] = count
    if dest.exists():
        dest.unlink()
    tmp.rename(dest)
    return {"rows": rows, "sources": entries, "path": str(dest),
            "sha256": sha256_file(dest), "bytes": dest.stat().st_size}


def collect_outcomes(root: pathlib.Path) -> dict[str, Any]:
    """Per (seed, window) collection outcomes, without the label rows."""

    out: dict[str, Any] = {"schema": "v570-cf600-collect-outcomes/1", "seeds": {}}
    for seed in TRAIN_SEEDS:
        path = collect_summary_path(root, seed)
        if not path.is_file():
            raise CfError(f"collect summary missing: {path}")
        summary = read_json(path)
        if summary.get("status") != "complete":
            raise CfError(f"seed {seed}: collection did not complete "
                          f"({summary.get('status')}, {summary.get('error')})")
        cells = []
        for cell in summary["cells"]:
            cells.append({
                "window": cell["window"], "states": cell["states"],
                "episodes": cell["episode_count"],
                "crossed_episodes": cell["crossed_episodes"],
                "short_episodes": cell["short_episodes"],
                "discarded_labels": cell["discarded"],
                "skipped_after_cap": cell["skipped_after_cap"],
                "stop_reason": cell["stop_reason"],
                "decisions_completed_max": cell["decisions_completed_max"],
                "decisions_completed_mean": cell["decisions_completed_mean"],
                "crossed_rate": (round(cell["crossed_episodes"]
                                       / cell["episode_count"], 6)
                                 if cell["episode_count"] else None),
                "episodes_detail": cell["episodes"],
            })
        out["seeds"][str(seed)] = {
            "summary_path": str(path), "summary_sha256": sha256_file(path),
            "labels_sha256": summary.get("labels_sha256"),
            "rows_written": summary["rows_written"],
            "episodes_total": summary["episodes_total"],
            "episodes_crossing_300": summary["episodes_crossing_300"],
            "labels_discarded_total": summary["labels_discarded_total"],
            "labels_skipped_after_cap": summary["labels_skipped_after_cap"],
            "state_cost": summary.get("state_cost"),
            "wall_s": summary["wall_s"], "budget_stop": summary["budget_stop"],
            "cells": cells,
        }
    return out


def label_stats(pooled: pathlib.Path) -> dict[str, Any]:
    rows = read_jsonl(pooled)
    per_cell: dict[str, Any] = {}
    for row in rows:
        key = f"s{int(row['seed'])}_w{int(row['window'])}"
        cell = per_cell.setdefault(key, {
            "seed": int(row["seed"]), "window": int(row["window"]),
            "states": 0, "safe": 0, "labels": 0, "alive_frames": [],
            "decisions": [], "label_wall_s": [], "frames": [],
            "episodes": set(), "all_unsafe": 0, "all_safe": 0, "H": set()})
        cell["states"] += 1
        cell["labels"] += len(row["safe"])
        cell["safe"] += int(sum(int(v) for v in row["safe"]))
        cell["alive_frames"].extend(int(v) for v in row["alive_frames"])
        cell["decisions"].append(int(row["decision"]))
        cell["frames"].append(int(row["frame"]))
        cell["label_wall_s"].append(float(row["label_wall_s"]))
        cell["episodes"].add(int(row["episode"]))
        cell["H"].add(int(row["H"]))
        if all(int(v) for v in row["safe"]):
            cell["all_safe"] += 1
        if not any(int(v) for v in row["safe"]):
            cell["all_unsafe"] += 1
    for cell in per_cell.values():
        cell["episodes"] = len(cell["episodes"])
        cell["H"] = sorted(cell["H"])
        cell["safe_rate"] = round(cell["safe"] / cell["labels"], 6)
        cell["decision_min"] = min(cell["decisions"])
        cell["decision_max"] = max(cell["decisions"])
        cell["frame_min"] = min(cell["frames"])
        cell["frame_max"] = max(cell["frames"])
        cell["alive_frames"] = quantiles(cell["alive_frames"])
        cell["label_wall_s"] = quantiles(cell["label_wall_s"])
        cell["mean_cost_per_state_s"] = cell["label_wall_s"]["mean"]
        del cell["decisions"], cell["frames"]
    by_window: dict[str, Any] = {}
    by_seed: dict[str, Any] = {}
    for cell in per_cell.values():
        for bucket, key in ((by_window, cell["window"]), (by_seed, cell["seed"])):
            entry = bucket.setdefault(str(key), {"states": 0, "labels": 0,
                                                 "safe": 0, "cost_s": []})
            entry["states"] += cell["states"]
            entry["labels"] += cell["labels"]
            entry["safe"] += cell["safe"]
            entry["cost_s"].append(cell["mean_cost_per_state_s"] or 0.0)
    for bucket in (by_window, by_seed):
        for entry in bucket.values():
            entry["safe_rate"] = round(entry["safe"] / entry["labels"], 6)
            entry["mean_cost_per_state_s"] = round(
                statistics.fmean(entry["cost_s"]), 4)
            del entry["cost_s"]
    all_alive = [int(v) for row in rows for v in row["alive_frames"]]
    decisions = [int(row["decision"]) for row in rows]
    return {
        "schema": SCHEMA_LABEL_STATS, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "labels_path": str(pooled), "sha256": sha256_file(pooled),
        "states": len(rows), "labels": len(rows) * N_CAND,
        "H": sorted({int(row["H"]) for row in rows}),
        "safe_candidates": sum(int(v) for row in rows for v in row["safe"]),
        "safe_rate": round(sum(int(v) for row in rows for v in row["safe"])
                           / (len(rows) * N_CAND), 6),
        "states_all_safe": sum(1 for row in rows if all(int(v) for v in row["safe"])),
        "states_all_unsafe": sum(1 for row in rows
                                 if not any(int(v) for v in row["safe"])),
        "decision_range": [min(decisions), max(decisions)],
        "decision_min": min(decisions), "decision_max": max(decisions),
        "frame_range": [min(int(r["frame"]) for r in rows),
                        max(int(r["frame"]) for r in rows)],
        "alive_frames": quantiles(all_alive),
        "label_wall_s": quantiles([float(r["label_wall_s"]) for r in rows]),
        "safe_count_histogram": [sum(1 for row in rows
                                     if sum(int(v) for v in row["safe"]) == k)
                                 for k in range(N_CAND + 1)],
        "per_cell": {key: per_cell[key] for key in sorted(per_cell)},
        "by_window": {key: by_window[key] for key in sorted(by_window)},
        "by_seed": {key: by_seed[key] for key in sorted(by_seed)},
        "crossed_300_all": all(int(row["episode_decisions_completed"]) >= 300
                              for row in rows),
        "min_episode_decisions_completed": min(
            int(row["episode_decisions_completed"]) for row in rows),
    }


def mode_merge(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    outcomes = collect_outcomes(root)
    pooled = pooled_labels_path(root)
    merged = _concat_jsonl([labels_path(root, seed) for seed in TRAIN_SEEDS], pooled)
    for seed in TRAIN_SEEDS:
        got = sha256_file(labels_path(root, seed))
        want = outcomes["seeds"][str(seed)]["labels_sha256"]
        if got != want:
            raise CfError(f"seed {seed}: label file sha256 {got} != the recorded "
                          f"{want}")
    outcomes["pooled_labels"] = merged
    write_json(root / "collect_outcomes.json", outcomes)
    stats = label_stats(pooled)
    write_json(root / "labels_stats.json", stats)

    evals: dict[str, Any] = {}
    for kind in ("greedy", "stochastic"):
        sources = [eval_path(root, seed, kind) for seed in TRAIN_SEEDS]
        if not all(path.is_file() for path in sources):
            continue
        evals[kind] = _concat_jsonl(sources, pooled_eval_path(root, kind))
    merge_rec = {"schema": SCHEMA_MERGE, "producer": PRODUCER,
                 "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "pooled_labels": merged, "pooled_eval": evals,
                 "collect_outcomes": str(root / "collect_outcomes.json"),
                 "labels_stats": str(root / "labels_stats.json")}
    write_json(root / "merge.json", merge_rec)
    log(f"merge: labels {merged['rows']} rows -> {pooled} "
        f"sha256={merged['sha256'][:16]}…")
    for kind, entry in evals.items():
        log(f"merge: eval {kind} {entry['rows']} rows -> {entry['path']} "
            f"sha256={entry['sha256'][:16]}…")
    log(f"merge: label stats states={stats['states']} safe_rate={stats['safe_rate']} "
        f"decisions {stats['decision_range']}")
    return 0


# --------------------------------------------------------------------------- #
# mode: diagnostics (descriptive only; no test, no interval)
# --------------------------------------------------------------------------- #
def _return_stats(returns: Sequence[float], *, cap: int) -> dict[str, Any]:
    data = [float(v) for v in returns]
    if not data:
        return {"n": 0}
    return {
        "n": len(data),
        "mean": round(statistics.fmean(data), 4),
        "median": round(statistics.median(data), 4),
        "min": round(min(data), 4),
        "max": round(max(data), 4),
        "ge_300": sum(1 for v in data if v >= 300),
        "ge_300_rate": round(sum(1 for v in data if v >= 300) / len(data), 6),
        "ge_600": sum(1 for v in data if v >= 600),
        "ge_600_rate": round(sum(1 for v in data if v >= 600) / len(data), 6),
        "ge_cap": sum(1 for v in data if v >= cap),
        "distinct_values": len(set(data)),
        "round_mean": round(statistics.fmean(data), 1),
    }


def _eval_block(rows: Sequence[dict[str, Any]],
                per_seed_rows: Sequence[Sequence[dict[str, Any]]],
                cap: int) -> dict[str, Any]:
    block: dict[str, Any] = {
        "rows": len(rows), "pooled": _return_stats(
            [float(r["return_decisions"]) for r in rows], cap=cap),
        "invalid_rows": sum(1 for r in rows if r.get("invalid")),
        "decisions_cap": sorted({int(r["decisions_cap"]) for r in rows}),
        "mode_kind": sorted({str(r["mode_kind"]) for r in rows}),
        "split": sorted({str(r["split"]) for r in rows}),
        "ckpt_sha256": sorted({str(r["ckpt_sha256"]) for r in rows}),
        "per_seed": {}, "cells": {},
    }
    for seed, seed_rows in zip(TRAIN_SEEDS, per_seed_rows):
        block["per_seed"][str(seed)] = _return_stats(
            [float(r["return_decisions"]) for r in seed_rows], cap=cap)
        windows: dict[str, Any] = {}
        for row in seed_rows:
            windows.setdefault(str(int(row["window"])), []).append(
                float(row["return_decisions"]))
        for window, values in sorted(windows.items(), key=lambda kv: int(kv[0])):
            block["cells"][f"s{seed}_w{window}"] = {
                "seed": seed, "window": int(window),
                "stats": _return_stats(values, cap=cap),
                "distinct_outcomes": len(set(values)),
            }
    return block


def mode_diagnostics(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    cap = int(args.decisions)
    rec: dict[str, Any] = {
        "schema": SCHEMA_DIAG, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": ("Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md §2 "
                   "(P1-P4 endpoints, reported descriptively)"),
        "note": ("descriptive raw statistics only: no hypothesis test, no interval, "
                 "no p-value; P1's one-sided Fisher and CP95 belong to the "
                 "independent analysis pass"),
        "decisions_cap": cap, "windows": list(DEV_WINDOWS),
        "episodes_per_cell": int(args.episodes),
        "arms": {},
    }
    base_dir = pathlib.Path(args.baseline_work_dir)
    for name, directory in (("v570_cf600", root), ("v520_S", base_dir)):
        if name == "v520_S" and not directory.is_dir():
            continue
        rec["arms"][name] = {}
        for kind in ("greedy", "stochastic"):
            per_seed_rows: list[list[dict[str, Any]]] = []
            sources: list[str] = []
            for seed in TRAIN_SEEDS:
                if name == "v570_cf600":
                    path = eval_path(root, seed, kind)
                else:
                    path = directory / f"eval_S_{kind}_seed{seed}.jsonl"
                if not path.is_file():
                    break
                per_seed_rows.append(read_jsonl(path))
                sources.append(str(path))
            else:
                rows = [row for group in per_seed_rows for row in group]
                block = _eval_block(rows, per_seed_rows, cap)
                block["sources"] = sources
                rec["arms"][name][kind] = block
    # the frozen reference numbers, recounted from the v5.2.0 rows
    s_stoch = (rec["arms"].get("v520_S", {}).get("stochastic") or {}).get("pooled")
    rec["frozen_reference"] = {
        "arm": "v5.2.0 `S` (counterfactual, H = 120, coverage 0-300), 600-decision "
               "budget, dev windows 11/12/17/18, 300 episodes per cell",
        "recounted_from_rows": s_stoch,
        "prereg_values": {"mean": 127.8628, "ge_300_rate": 0.14, "ge_600": 5,
                          "n": 3600},
        "prereg_values_source": "Document/Update/Alpha/v5.7.0/"
                                "PREREGISTRATION_CF600_001.md §0/§2",
    }
    write_json(pathlib.Path(args.out) if args.out
               else root / "diagnostics.json", rec)
    for name, block in rec["arms"].items():
        for kind, entry in block.items():
            if isinstance(entry, dict) and "pooled" in entry:
                pooled = entry["pooled"]
                log(f"diagnostics {name} {kind}: n={pooled['n']} "
                    f"mean={pooled['mean']} median={pooled['median']} "
                    f"max={pooled['max']} ge300={pooled['ge_300']} "
                    f"({100.0 * pooled['ge_300_rate']:.4f}%) "
                    f"ge600={pooled['ge_600']} distinct={pooled['distinct_values']}")
    return 0


# --------------------------------------------------------------------------- #
# mode: audit (AGENTS.md §9.3, this run's own data dirs and processes only)
# --------------------------------------------------------------------------- #
def _run_processes(needle: str) -> dict[str, Any]:
    import subprocess

    try:
        out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True)
    except OSError as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "matching": 0}
    lines = [line for line in out.stdout.splitlines()
             if "th08-modern" in line and needle in line and "ps -eo" not in line]
    return {"needle": needle, "matching": len(lines), "lines": lines,
            "all_engine_processes": sum(1 for line in out.stdout.splitlines()
                                        if "th08-modern" in line)}


def mode_audit(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    module = load_module("v431_audio_cfg_audit",
                         REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    cfgs = sorted((root / "data").rglob("th08.cfg")) if (root / "data").is_dir() else []
    rows = []
    for path in cfgs:
        try:
            decoded = module.decode(path)
        except OSError as exc:
            decoded = {"path": str(path), "error": str(exc)}
        if decoded:
            decoded["root"] = str(path.parent.parent.name)
            rows.append(decoded)
    ok = [row for row in rows if "error" not in row]
    muted = [row for row in ok if row["muted"]]
    audible = [row for row in ok if not row["muted"]]
    proc = _run_processes(str(root))
    payload = {
        "schema": SCHEMA_AUDIT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md §9.3: every private data dir of this run must "
                        "carry musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0, "
                        "and no engine process of this run may survive"),
        "scope": str(root / "data"),
        "shared_audit_untouched":
            "Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json",
        "counts": {"cfg_files": len(rows), "decoded": len(ok),
                   "errors": len(rows) - len(ok), "muted": len(muted),
                   "audible": len(audible)},
        "audible": audible,
        "by_root": {},
        "processes": proc,
        "all_muted": bool(ok and not audible and len(ok) == len(rows)),
        "own_processes_zero": proc.get("matching") == 0,
    }
    for row in ok:
        bucket = payload["by_root"].setdefault(row["root"], {"muted": 0, "audible": 0})
        bucket["muted" if row["muted"] else "audible"] += 1
    out = pathlib.Path(args.out) if args.out else root / "audio_audit.json"
    write_json(out, payload)
    log(f"audit: {payload['counts']} processes(own)={proc.get('matching')} "
        f"-> {out}")
    return 0 if (payload["all_muted"] and payload["own_processes_zero"]) else 5


# --------------------------------------------------------------------------- #
# mode: publish (evidence copy + manifest + controls)
# --------------------------------------------------------------------------- #
def mode_publish(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    dest = pathlib.Path(args.dest) if args.dest else PUBLISH
    dest.mkdir(parents=True, exist_ok=True)
    files: list[tuple[pathlib.Path, str]] = [
        (pooled_labels_path(root), "labels_extension.jsonl"),
        (root / "labeller_selfcheck.json", "labeller_selfcheck.json"),
        (root / "labels_stats.json", "labels_stats.json"),
        (root / "collect_outcomes.json", "collect_outcomes.json"),
        (root / "merge.json", "merge.json"),
        (root / "fidelity_d3.json", "fidelity_d3.json"),
        (root / "audio_audit.json", "audio_audit.json"),
        (root / "preflight.json", "preflight.json"),
        (root / "diagnostics.json", "diagnostics.json"),
        (root / "control_eval.json", "control_eval.json"),
        (root / "RUN.md", "RUN.md"),
        (root / "commands.tsv", "commands.tsv"),
        (root / "exec.sh", "exec.sh"),
    ]
    for seed in TRAIN_SEEDS:
        files.append((train_report_path(root, seed), f"train_seed{seed}.json"))
        files.append((root / "eval" / f"delegate_stochastic_seed{seed}.json",
                      f"eval_delegate_stochastic_seed{seed}.json"))
        files.append((root / "eval" / f"eval_stochastic_seed{seed}.summary.json",
                      f"eval_stochastic_seed{seed}.summary.json"))
        files.append((root / "eval" / f"eval_greedy_seed{seed}.summary.json",
                      f"eval_greedy_seed{seed}.summary.json"))
    for pool in ("base", "new"):
        files.append((root / "train" / f"control_{pool}.json",
                      f"train_control_{pool}.json"))
        files.append((root / "ckpt" / f"control_{pool}" / "round_extension.pt",
                      f"ckpt_control_{pool}.pt"))
    for kind in ("greedy", "stochastic"):
        files.append((pooled_eval_path(root, kind), f"eval_{kind}.jsonl"))
    for seed in TRAIN_SEEDS:
        files.append((ckpt_path(root, seed), f"ckpt_seed{seed}.pt"))

    manifest: dict[str, Any] = {
        "schema": SCHEMA_MANIFEST, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md",
        "pins": check_pins(), "files": {}, "missing": [],
        "source_root": str(root), "dest": str(dest),
    }
    controls: dict[str, Any] = {
        "schema": SCHEMA_CONTROLS, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": ("Document/Update/Alpha/v5.7.0/PREREGISTRATION_CF600_001.md §1 "
                   "('两条内部对照 … 不进主判据')"),
        "purpose": ("separate 'coverage expanded to 600 decisions' from 'the label "
                    "horizon changed 120 -> 240': both controls see one pool only"),
        "train_only": True,
        "controls": {}, "main": {},
    }
    for path, name in files:
        if not path.is_file():
            manifest["missing"].append(name)
            continue
        target = dest / name
        target.write_bytes(path.read_bytes())
        manifest["files"][name] = {
            "bytes": target.stat().st_size, "sha256": sha256_file(target),
            "source": str(path), "source_sha256": sha256_file(path)}
    for pool in ("base", "new"):
        path = root / "train" / f"control_{pool}.json"
        if path.is_file():
            report = read_json(path)
            controls["controls"][pool] = {
                "report": f"train_control_{pool}.json",
                "rows_by_pool": report["rows_by_pool"],
                "loss_first_epoch": report["loss_first_epoch"],
                "loss_last_epoch": report["loss_last_epoch"],
                "final_train_bce": report["final_train_bce"],
                "train_accuracy": report["train_accuracy"],
                "per_pool_metrics": report["per_pool_metrics"],
                "ckpt_sha256": report["ckpt"]["sha256"],
                "evaluated": False,
                "why_not_evaluated": ("the checklist fixes the evaluation to the "
                                      "three main seeds x greedy/stochastic; the "
                                      "controls are train-only and therefore cannot "
                                      "separate coverage from horizon on the "
                                      "P1-P3 endpoints"),
            }
    control_eval_path = root / "control_eval.json"
    if control_eval_path.is_file():
        controls["descriptive_eval"] = read_json(control_eval_path)
        controls["descriptive_eval_source"] = {
            "path": str(control_eval_path),
            "sha256": sha256_file(control_eval_path)}
        for pool in ("base", "new"):
            if pool in controls["controls"]:
                controls["controls"][pool]["evaluated"] = "descriptive only"
                controls["controls"][pool]["evaluation"] = (
                    "same protocol as the main arm (dev 11/12/17/18, 300 episodes "
                    "per cell, 600-decision cap, greedy + stochastic); added after "
                    "the main evaluation, NOT part of P1-P4")
    for seed in TRAIN_SEEDS:
        path = train_report_path(root, seed)
        if path.is_file():
            report = read_json(path)
            controls["main"][str(seed)] = {
                "report": f"train_seed{seed}.json",
                "rows_by_pool": report["rows_by_pool"],
                "loss_first_epoch": report["loss_first_epoch"],
                "loss_last_epoch": report["loss_last_epoch"],
                "final_train_bce": report["final_train_bce"],
                "train_accuracy": report["train_accuracy"],
                "ckpt_sha256": report["ckpt"]["sha256"]}
    write_json(dest / "controls.json", controls)
    manifest["files"]["controls.json"] = {
        "bytes": (dest / "controls.json").stat().st_size,
        "sha256": sha256_file(dest / "controls.json"), "source": "generated"}
    write_json(dest / "manifest.json", manifest)
    log(f"publish: {len(manifest['files'])} files -> {dest}, "
        f"missing={manifest['missing']}")
    return 0 if not manifest["missing"] else 6


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v5.7.0 CF600-001: counterfactual labels out to 600 decisions")
    parser.add_argument("--mode", required=True,
                        choices=("selfcheck", "collect", "train", "eval", "merge",
                                 "diagnostics", "audit", "publish"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--windows", default="13,14,15,16",
                        help="collect: the four training windows (prereg §1)")
    parser.add_argument("--states-per-cell", type=int, default=STATES_PER_CELL)
    parser.add_argument("--max-episodes-per-cell", type=int, default=400)
    parser.add_argument("--max-seconds", type=float, default=5400.0,
                        help="collect: soft per-process wall budget")
    parser.add_argument("--limit-states", type=int, default=0,
                        help="collect diagnostic only: per-cell state cap, needs "
                             "--labels-out")
    parser.add_argument("--horizon", type=int, default=H_NEW)
    parser.add_argument("--pools", default="mixed", choices=("mixed", "base", "new"))
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--new-labels", default="")
    parser.add_argument("--new-labels-sha256", default=None)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--policy-ckpt", default="")
    parser.add_argument("--mode-kind", default="stochastic",
                        choices=("greedy", "stochastic"))
    parser.add_argument("--split", default="dev", choices=("dev", "train"))
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--decisions", type=int, default=DECISIONS_CAP)
    parser.add_argument("--out", default="")
    parser.add_argument("--labels-out", default="")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--dest", default="")
    parser.add_argument("--baseline-work-dir", default=str(BASELINE_V520))
    parser.add_argument("--engine", default="/root/Touhou_RL/third_party/th08-rl/"
                                            "build/rl_v3/th08-modern")
    parser.add_argument("--data-source", default="/root/v400-data/game")
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    engine_modes = ("selfcheck", "collect", "eval")
    if args.mode in engine_modes:
        v450().prepare_env()
    if args.mode in engine_modes:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tag = args.tag or f"{args.mode}-{stamp}"
        args.tag = tag
        log_dir = pathlib.Path(args.work_dir) / "runs" / tag
        log_dir.mkdir(parents=True, exist_ok=True)
        _LOG_FH = (log_dir / "run.log").open("a", encoding="utf-8")
        _v = v450()
        _v._LOG_FH = _LOG_FH
        _v.m432()._LOG_FH = _LOG_FH

    try:
        if args.mode == "selfcheck":
            return mode_selfcheck(args)
        if args.mode == "collect":
            return mode_collect(args)
        if args.mode == "train":
            return mode_train(args)
        if args.mode == "eval":
            return mode_eval(args)
        if args.mode == "merge":
            return mode_merge(args)
        if args.mode == "diagnostics":
            return mode_diagnostics(args)
        if args.mode == "audit":
            return mode_audit(args)
        return mode_publish(args)
    except CfError as exc:
        log(f"FAILED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
