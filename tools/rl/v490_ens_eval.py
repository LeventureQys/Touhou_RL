#!/usr/bin/env python3
"""v4.9.0 ENS-001 — the evaluation-only ensemble of v4.5.0's three seeds.

What this is
------------
The executor for ``Document/Update/Alpha/v4.9.0/PREREGISTRATION_ENS_001.md``
(FROZEN 2026-11-21).  **Nothing is trained here.**  The three supervised
checkpoints that v4.5.0 already froze — ``.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt``
— are turned into one *execution* rule:

    z_ens(c) = (z_0(c) + z_1(c) + z_2(c)) / 3        (same 106-dim feature vector)
    greedy     : argmax_c z_ens(c), ties to the smallest c
    stochastic : sample from softmax(z_ens / 1.0)

and evaluated on the four dev windows §1 of the preregistration fixes (11, 12, 17,
18; PARK at frame 8,663; 600 frames; 300 decisions; 300 episodes per window) for
both kinds — 1,200 + 1,200 episodes, exactly as many as the prereg's §2 endpoints
count.

Everything is imported, nothing is re-implemented
-------------------------------------------------
* ``tools/rl/v450_cf_label.py`` — imported as a module and used for
  ``load_policy`` (``v431_arm_a.Policy(106, 64)``), ``arm_a().build_features``
  (the frozen 106-dim observation), ``start_parent`` (parked shadow parent,
  HELLO/prefix/PARK/DEBUG gates), ``prepare_data_dir`` (muted private data dir),
  ``check_engine`` (engine sha256), ``prepare_env``, ``policy_action``,
  ``features_sha256``, ``quantiles``, ``DEV_WINDOWS``/``DECISIONS``/``N_CAND``.
* ``tools/rl/v432_fork_arm.py::run_episode`` — the evaluation episode itself
  (SPAWN -> decisions x 2 frames -> QUIT, R24's death rule, always quit), reached
  through ``v450_cf_label.m432()`` so it is the *same object* v4.5.0 used.
* ``v432_fork_arm.py --mode fidelity --seeds 12`` — the D3 gate, run as a
  separate command before any evaluation; this script only *verifies its report*
  (``assert_d3``) and refuses to evaluate without a 5/5 PASS (prereg S-fork).

Modes
-----
====================  ===========================================================
``--mode control``   4 episodes (dev windows) with seed0 alone, greedy, compared
                     with the frozen v4.5.0 §5.1 numbers.  A harness check, not an
                     endpoint: if this cannot reproduce v4.5.0 bit for bit, the
                     ensemble numbers would not be comparable either.
``--mode eval``      ``--mode-kind greedy|stochastic``: 4 windows x 300 episodes,
                     the ensemble decision rule, per-episode rows in v4.5.0's
                     schema, plus the per-window disagreement tally.
``--mode assemble``  merge the two evaluation summaries + disagreement partials into
                     ``disagreement.json`` and ``ensemble_weights.json``; recounts
                     every count from the raw ``.jsonl`` before trusting a summary.
``--mode audit``     decode every ``th08.cfg`` **this run** created (AGENTS.md
                     §9.3); never writes a shared audit path.
``--mode publish``   copy the artifacts into
                     ``Document/Update/Alpha/v4.9.0/evidence/ENS/`` and write
                     ``manifest.json`` (sha256 + bytes + source sha256).
====================  ===========================================================

Hard rules kept
---------------
* **ckpt sha256 assertion first** (:func:`assert_ckpts`): the three files must hash
  to the values ``v4.5.0/evidence/CF/train_index.json`` registered, else exit 2 and
  nothing is evaluated.
* **D3 first** (:func:`assert_d3`): a missing or failing ``--mode fidelity --seeds
  12`` report exits 2 (prereg S-fork voids the round).
* **audio off** (AGENTS.md §9.3): every engine start goes through v4.5.0's
  ``build_private_data_dir`` (generated + inspected muted ``th08.cfg``, refuses
  otherwise) with ``SDL_AUDIODRIVER=dummy`` and no ``DISPLAY``/``WAYLAND_DISPLAY``;
  ``--mode audit`` then decodes this run's own cfgs.
* **fail closed**: a gate/assertion failure stops the run with a non-zero code; a
  failed eval leaves ``status: failed`` in its summary and writes no published file.
* **no statistics**: counts, rates and raw rows only.  No interval, no p-value, no
  verdict beyond "the counts are these" (prereg §4).
* **no writes outside** ``tools/rl/v490_ens_eval.py``,
  ``Document/Update/Alpha/v4.9.0/**`` and ``.tmp_v490_ens/**``.  The three v4.5.0
  checkpoints and ``.tmp_v450_cf/**`` are read, never written.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import shutil
import sys
import time
from typing import Any, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v490_ens"
V450_PATH = REPO / "tools" / "rl" / "v450_cf_label.py"
V450_WORK = REPO / ".tmp_v450_cf"
TRAIN_INDEX = REPO / "Document/Update/Alpha/v4.5.0/evidence/CF/train_index.json"
V450_RUN_MD = REPO / "Document/Update/Alpha/v4.5.0/evidence/CF/RUN.md"
EVIDENCE_DIR = (REPO / "Document" / "Update" / "Alpha" / "v4.9.0"
                / "evidence" / "ENS")
D3_REPORT = WORK / "d3" / "fidelity.json"

SCHEMA_WEIGHTS = "v490-ens-weights/1"
SCHEMA_DISAGREE = "v490-ens-disagreement/1"
SCHEMA_SUMMARY = "v490-ens-eval-summary/1"
SCHEMA_CONTROL = "v490-ens-control/1"
SCHEMA_AUDIT = "v490-ens-audio-audit/1"
SCHEMA_MANIFEST = "v490-ens-manifest/1"
PRODUCER = "tools/rl/v490_ens_eval.py (live engine, HarnessClient role=shadow)"

# -- the ensemble (§1 of the preregistration) -------------------------------
MEMBERS: tuple[int, ...] = (0, 1, 2)
MEMBER_ROUND = 2
ENSEMBLE_SEED = -1            # "no single training seed": the row-level sentinel
TEMPERATURE = 1.0             # §1: softmax(z_ens / 1.0)
GENERATOR_SEED = ENSEMBLE_SEED * 1000 + 7   # v4.5.0's rule `seed * 1000 + 7`
CKPT_RELPATH = "ckpt/seed{seed}/round2.pt"  # under .tmp_v450_cf/


def train_index_key(seed: int) -> str:
    """The ``train_index.json`` key of one member's round-2 checkpoint."""

    return f"seed{int(seed)}_round{MEMBER_ROUND}"

# -- the evaluation protocol (§1: unchanged from v4.5.0 CF-001) -------------
EPISODES = 300                # per (window, kind)
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)
D3_ASSERTIONS = ("1_hello_role_shadow", "2_debug_threads_1",
                 "3_prefix_2165_checkpoints", "4_r24_18_constants",
                 "5_park_frame_8663")

# -- the harness control (v4.5.0 CF RUN.md §5.1: seed0, greedy, mean return) -
CONTROL_EXPECTED: dict[int, dict[str, Any]] = {
    11: {"return_decisions": 102.0, "survived": False},
    12: {"return_decisions": 300.0, "survived": True},
    17: {"return_decisions": 300.0, "survived": True},
    18: {"return_decisions": 32.0, "survived": False},
}
CONTROL_SOURCE = ("Document/Update/Alpha/v4.5.0/evidence/CF/RUN.md §5.1 "
                  "(seed0 greedy: 0/300 mean 102.0, 300/300, 300/300, 0/300 mean 32.0)")

_LOG_FH: Any = None


# --------------------------------------------------------------------------- #
# errors / logging
# --------------------------------------------------------------------------- #
class EnsError(RuntimeError):
    """The run cannot continue as specified (fail closed)."""


def log(message: str) -> None:
    line = f"[v490] {message}"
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


def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise EnsError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_M450: Any = None


def v450():
    """``tools/rl/v450_cf_label.py`` — imported, never modified."""

    global _M450
    if _M450 is None:
        _M450 = load_module("v450_cf_label", V450_PATH)
    return _M450


def arm_a():
    """``tools/rl/v431_arm_a.py`` — the frozen 106-dim observation and Policy."""

    return v450().arm_a()


# --------------------------------------------------------------------------- #
# path layout under .tmp_v490_ens
# --------------------------------------------------------------------------- #
def eval_dir(work: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(work) / "eval" / "ens"


def eval_out(work: pathlib.Path, kind: str) -> pathlib.Path:
    return eval_dir(work) / f"eval_{kind}_dev.jsonl"


def eval_summary_path(work: pathlib.Path, kind: str) -> pathlib.Path:
    return eval_dir(work) / f"eval_{kind}_dev.summary.json"


def disagreement_partial_path(work: pathlib.Path, kind: str) -> pathlib.Path:
    return pathlib.Path(work) / "disagreement" / f"disagreement_{kind}.json"


def disagreement_path(work: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(work) / "disagreement.json"


def weights_path(work: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(work) / "ensemble_weights.json"


def audit_path(work: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(work) / "audio_audit.json"


def control_path(work: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(work) / "control" / "control.json"


# --------------------------------------------------------------------------- #
# gates 1 and 2: D3 fidelity report, then the three checkpoint hashes
# --------------------------------------------------------------------------- #
def assert_d3(path: pathlib.Path) -> dict[str, Any]:
    """prereg S-fork: no evaluation without a 5/5 ``--mode fidelity --seeds 12``."""

    path = pathlib.Path(path)
    if not path.is_file():
        raise EnsError(
            f"D3 fidelity report missing: {path}.  Run `python tools/rl/"
            f"v432_fork_arm.py --mode fidelity --seeds 12 --work-dir <work>/d3 "
            f"--out <work>/d3/fidelity.json` first (prereg S-fork: a failed or "
            f"missing gate voids the round)")
    report = json.loads(path.read_text(encoding="utf-8"))
    assertions = report.get("assertions") or {}
    seen = {name: bool((assertions.get(name) or {}).get("passed"))
            for name in D3_ASSERTIONS}
    if report.get("all_pass") is not True or not all(seen.values()):
        raise EnsError(f"D3 fidelity gate did not pass: all_pass="
                       f"{report.get('all_pass')} assertions={seen} "
                       f"error={report.get('error')}")
    return {"path": str(path), "sha256": sha256_file(path),
            "created_at": report.get("created_at"),
            "all_pass": True, "assertions": seen,
            "verdict": report.get("verdict"),
            "mode": report.get("mode")}


def assert_ckpts() -> list[dict[str, Any]]:
    """The three round-2 checkpoints must hash to train_index.json's values.

    The checkpoints are v4.5.0's own artifacts under ``.tmp_v450_cf/ckpt``; they are
    **read only** by this script and never copied, moved or rewritten.
    """

    if not TRAIN_INDEX.is_file():
        raise EnsError(f"missing v4.5.0 train index: {TRAIN_INDEX}")
    index = json.loads(TRAIN_INDEX.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for seed in MEMBERS:
        key = train_index_key(seed)
        entry = (index.get("runs") or {}).get(key)
        if not entry or not entry.get("ckpt"):
            raise EnsError(f"{TRAIN_INDEX} has no runs['{key}'].ckpt entry")
        registered = str(entry["ckpt"]["sha256"])
        path = V450_WORK / CKPT_RELPATH.format(seed=seed)
        if not path.is_file():
            raise EnsError(f"checkpoint missing: {path}")
        got = sha256_file(path)
        row = {"seed": int(seed), "round": MEMBER_ROUND, "path": str(path),
               "bytes": path.stat().st_size, "sha256": got,
               "registered_sha256": registered,
               "registered_key": f"runs.{key}.ckpt.sha256",
               "registered_in": str(TRAIN_INDEX), "match": got == registered}
        log(f"ckpt seed{seed} {path.name}: sha256={got[:16]}… registered="
            f"{registered[:16]}… match={row['match']}")
        rows.append(row)
    bad = [row for row in rows if not row["match"]]
    if bad:
        raise EnsError(
            f"{len(bad)} of {len(rows)} checkpoints do not match "
            f"v4.5.0/evidence/CF/train_index.json: "
            + ", ".join(f"seed{row['seed']} {row['sha256'][:16]}… != "
                        f"{row['registered_sha256'][:16]}…" for row in bad))
    return rows


def ckpt_assertion_block(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "requirement": ("the three round-2 checkpoints must hash to the values "
                        "v4.5.0/evidence/CF/train_index.json registered"),
        "registered_in": str(TRAIN_INDEX),
        "registered_in_sha256": sha256_file(TRAIN_INDEX),
        "members": [{"seed": row["seed"], "round": row["round"],
                     "path": row["path"], "bytes": row["bytes"],
                     "sha256": row["sha256"],
                     "registered_sha256": row["registered_sha256"],
                     "registered_key": row["registered_key"],
                     "match": row["match"]} for row in rows],
        "checked": len(rows),
        "all_match": all(row["match"] for row in rows),
    }


# --------------------------------------------------------------------------- #
# the ensemble decision rule
# --------------------------------------------------------------------------- #
def argmax_smallest(values: Any) -> int:
    """``argmax`` with **exact** ties resolved to the smallest candidate index.

    ``torch.argmax`` does not promise which of several equal maxima it returns, so
    the prereg's "ties take the smallest c" is implemented explicitly on Python
    floats converted from the float32 logits (a lossless widening).
    """

    seq = [float(value) for value in values.tolist()]
    top = max(seq)
    return int(seq.index(top))


class Ensemble:
    """Three frozen policies, one arithmetic mean of their 18 logits."""

    def __init__(self, members: Sequence[dict[str, Any]]) -> None:
        self.members = list(members)
        self.policies = [v450().load_policy(pathlib.Path(row["path"]),
                                            seed=int(row["seed"]))
                         for row in self.members]
        self.feature_dim = arm_a().feature_dim()

    def logits(self, feats: Any) -> list[Any]:
        import torch

        if tuple(feats.shape) != (self.feature_dim,):
            raise EnsError(f"feature vector has shape {tuple(feats.shape)}, "
                           f"expected ({self.feature_dim},)")
        x = torch.from_numpy(feats).unsqueeze(0)
        with torch.no_grad():
            parts = [policy(x)[0] for policy in self.policies]
        return parts

    def act(self, feats: Any, kind: str, generator: Any = None) -> tuple[int, list[int], list[float]]:
        """Return ``(action, member_argmax, z_ens)`` for one decision."""

        import torch

        parts = self.logits(feats)
        with torch.no_grad():
            # §1: arithmetic mean of the three 18-d logit vectors, in seed order
            z_ens = (parts[0] + parts[1] + parts[2]) / 3.0
            member_argmax = [argmax_smallest(part) for part in parts]
            if kind == "greedy":
                action = argmax_smallest(z_ens)
            elif kind == "stochastic":
                probs = torch.softmax(z_ens / TEMPERATURE, dim=-1)
                action = int(torch.multinomial(probs, 1, generator=generator).item())
            else:                                                     # pragma: no cover
                raise EnsError(f"unknown action kind {kind!r}")
            z_list = [float(value) for value in z_ens.tolist()]
        return action, member_argmax, z_list


# --------------------------------------------------------------------------- #
# disagreement tally (explanatory diagnostic, not a criterion)
# --------------------------------------------------------------------------- #
class Disagreement:
    """How often the three members' argmax agree, per window and kind.

    ``all_three_agree`` counts decisions where ``argmax z_0 == argmax z_1 ==
    argmax z_2`` (each model's own argmax, ties to the smallest index).  This is
    *not* a prereg criterion (§2 has none); it explains the endpoint counts.
    """

    PAIRS = ((0, 1), (0, 2), (1, 2))

    def __init__(self, *, window: int, kind: str) -> None:
        self.window = int(window)
        self.kind = str(kind)
        self.decisions = 0
        self.all_agree = 0
        self.pair_agree = {f"{a}{b}": 0 for a, b in self.PAIRS}
        self.distinct_hist = {str(k): 0 for k in (1, 2, 3)}
        self.member_argmax_hist = {f"seed{seed}": [0] * v450().N_CAND
                                   for seed in MEMBERS}
        self.episode_rows: list[dict[str, Any]] = []
        self._ep = {"decisions": 0, "all_agree": 0,
                    "distinct_hist": {str(k): 0 for k in (1, 2, 3)}}

    def add(self, member_argmax: Sequence[int]) -> None:
        distinct = len(set(int(value) for value in member_argmax))
        self.decisions += 1
        self.distinct_hist[str(distinct)] += 1
        for a, b in self.PAIRS:
            if member_argmax[a] == member_argmax[b]:
                self.pair_agree[f"{a}{b}"] += 1
        if distinct == 1:
            self.all_agree += 1
        for index, cand in enumerate(member_argmax):
            self.member_argmax_hist[f"seed{MEMBERS[index]}"][int(cand)] += 1
        self._ep["decisions"] += 1
        self._ep["distinct_hist"][str(distinct)] += 1
        if distinct == 1:
            self._ep["all_agree"] += 1

    def end_episode(self, episode: int) -> None:
        self.episode_rows.append({
            "episode": int(episode), "decisions": self._ep["decisions"],
            "all_three_agree": self._ep["all_agree"],
            "distinct_argmax_histogram": dict(self._ep["distinct_hist"])})
        self._ep = {"decisions": 0, "all_agree": 0,
                    "distinct_hist": {str(k): 0 for k in (1, 2, 3)}}

    def summary(self) -> dict[str, Any]:
        def rate(count: int) -> float | None:
            return round(count / self.decisions, 6) if self.decisions else None

        return {
            "window": self.window, "mode_kind": self.kind,
            "episodes": len(self.episode_rows), "decisions": self.decisions,
            "all_three_agree": self.all_agree,
            "all_three_agree_rate": rate(self.all_agree),
            "pairwise_agree": {pair: {"count": count, "rate": rate(count)}
                               for pair, count in self.pair_agree.items()},
            "distinct_argmax_histogram": dict(self.distinct_hist),
            "distinct_argmax_rates": {key: rate(value) for key, value
                                      in self.distinct_hist.items()},
            "member_argmax_histogram": {key: list(value) for key, value
                                        in self.member_argmax_hist.items()},
            "per_episode": list(self.episode_rows),
        }


# --------------------------------------------------------------------------- #
# mode: control (harness fidelity against v4.5.0 §5.1)
# --------------------------------------------------------------------------- #
def mode_control(args: argparse.Namespace) -> int:
    """Four episodes with seed0 alone: must reproduce v4.5.0's greedy returns."""

    work = pathlib.Path(args.work_dir)
    started = time.perf_counter()
    launch_env = v450().prepare_env()
    d3 = assert_d3(pathlib.Path(args.d3_report))
    members = assert_ckpts()
    member = members[0]
    engine = v450().check_engine(args.engine)
    policy = v450().load_policy(pathlib.Path(member["path"]),
                                seed=int(member["seed"]))
    tag = args.tag or f"control-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = work / "runs" / tag
    data_root = work / "data" / tag
    rec: dict[str, Any] = {
        "schema": SCHEMA_CONTROL, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": ("harness check, not an endpoint: seed0's greedy returns on the "
                    "four dev windows must equal the frozen v4.5.0 §5.1 numbers, "
                    "otherwise this harness is not comparable with v4.5.0"),
        "source": CONTROL_SOURCE, "expected": {str(k): v for k, v
                                               in CONTROL_EXPECTED.items()},
        "member": member, "d3_gate": d3, "engine": engine,
        "launch_env": launch_env, "windows": list(DEV_WINDOWS),
        "episodes_per_window": 1, "per_window": {}, "all_match": False,
        "error": None, "wall_s": None,
    }
    parents: list[Any] = []
    try:
        for slot, window in enumerate(DEV_WINDOWS):
            from touhou_rl.v420 import contracts as C

            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = v450().prepare_data_dir(data_root, window,
                                                         args.data_source)
            parent, gate = v450().start_parent(slot=slot, window=window,
                                              engine=args.engine, data_dir=data_dir,
                                              log_dir=run_dir)
            parents.append(parent)

            def decide(state: dict[str, Any], hazards: Any, decision: int,
                       _policy: Any = policy) -> tuple[int, Any]:
                feats, _detail = arm_a().build_features(
                    state=state, hazards=hazards, decision_index=decision)
                return v450().policy_action(_policy, feats, "greedy"), None

            record = v450().m432().run_episode(
                parent, mode="eval", episode=0, policy_seed=int(member["seed"]),
                decisions=v450().DECISIONS, decide=decide, learn=None)
            if record.get("invalid"):
                raise EnsError(f"control window {window}: invalid episode: "
                               f"{record.get('error')}")
            expected = CONTROL_EXPECTED[int(window)]
            match = (float(record["return_decisions"]) == expected["return_decisions"]
                     and bool(record["survived"]) == expected["survived"])
            rec["per_window"][str(window)] = {
                "window": int(window), "return_decisions": record["return_decisions"],
                "survived": bool(record["survived"]),
                "first_death_offset": record["first_death_offset"],
                "first_death_frame": record["first_death_frame"],
                "terminal": record["terminal"], "frames": record["frames"],
                "expected": expected, "match": match,
                "cfg_muted": data_info["cfg"]["muted_four_zero"],
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
            }
            log(f"control w{window}: return={record['return_decisions']} "
                f"survived={record['survived']} expected={expected} match={match}")
        rec["all_match"] = all(cell["match"] for cell in rec["per_window"].values())
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
        write_json(control_path(work), rec)
    log(f"control all_match={rec['all_match']} error={rec['error']} "
        f"wall={rec['wall_s']}s -> {control_path(work)}")
    return 0 if (rec["all_match"] and rec["error"] is None) else 6


# --------------------------------------------------------------------------- #
# mode: eval (300 episodes per dev window, greedy or stochastic)
# --------------------------------------------------------------------------- #
def mode_eval(args: argparse.Namespace) -> int:
    import torch

    kind = str(args.mode_kind)
    if kind not in ("greedy", "stochastic"):
        raise EnsError(f"--mode-kind must be greedy or stochastic, got {kind!r}")
    work = pathlib.Path(args.work_dir)
    started = time.perf_counter()
    launch_env = v450().prepare_env()

    # ---- gate 1: D3 (prereg S-fork), gate 2: the three ckpt hashes ----------
    d3 = assert_d3(pathlib.Path(args.d3_report))
    members = assert_ckpts()
    weights = {"combination": ("z_ens(c) = (z_0(c) + z_1(c) + z_2(c)) / 3, the "
                               "arithmetic mean of the three 18-d logit vectors "
                               "computed on the same 106-d feature vector"),
               "members": [{"seed": row["seed"], "round": row["round"],
                            "path": row["path"], "sha256": row["sha256"]}
                           for row in members]}
    ensemble = Ensemble(members)
    engine = v450().check_engine(args.engine)
    arms = {"arm_a.build_features": str(REPO / "tools" / "rl" / "v431_arm_a.py"),
            "Policy": "v431_arm_a.Policy(106, 64)", "temperature": TEMPERATURE}

    tag = args.tag or f"eval-{kind}-ens-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = work / "runs" / tag
    data_root = work / "data" / tag
    out_path = (pathlib.Path(args.out) if args.out
                else eval_out(work, kind))
    summary_path = out_path.with_suffix(".summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    generator = None
    if kind == "stochastic":
        generator = torch.Generator()
        generator.manual_seed(GENERATOR_SEED)

    summary: dict[str, Any] = {
        "schema": SCHEMA_SUMMARY, "producer": PRODUCER,
        "script_sha256": sha256_file(pathlib.Path(__file__)),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.9.0/PREREGISTRATION_ENS_001.md §1/§2",
        "ensemble": True, "policy_seed": ENSEMBLE_SEED,
        "policy_seed_meaning": ("-1 marks the ensemble: no single training seed "
                                "produced this row (documented in RUN.md)"),
        "mode_kind": kind, "split": "dev", "windows": list(DEV_WINDOWS),
        "episodes_per_window": int(args.episodes),
        "decisions_cap": v450().DECISIONS, "decision_frames": 2,
        "feature_dim": ensemble.feature_dim, "arms": arms,
        "ensemble_rule": weights,
        "ckpt_assertion": ckpt_assertion_block(members),
        "d3_gate": d3, "engine": engine, "launch_env": launch_env,
        "temperature": TEMPERATURE if kind == "stochastic" else None,
        "sampler": ({"kind": "torch.multinomial", "distribution":
                     "softmax(z_ens / 1.0)", "generator_seed": GENERATOR_SEED,
                     "generator_seed_rule": ("v4.5.0's `seed * 1000 + 7` with the "
                                             "ensemble sentinel seed -1"),
                     "scope": "one generator, sequential over windows and episodes"}
                    if kind == "stochastic" else
                    {"kind": "argmax", "ties": "smallest candidate index"}),
        "out": str(out_path), "per_window": {}, "status": "failed",
        "error": None, "wall_s": None,
    }
    parents: list[Any] = []
    handle = out_path.open("w", encoding="utf-8")
    windows_block: dict[str, Any] = {}
    try:
        for slot, window in enumerate(DEV_WINDOWS):
            from touhou_rl.v420 import contracts as C

            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = v450().prepare_data_dir(data_root, window,
                                                         args.data_source)
            parent, gate = v450().start_parent(slot=slot, window=window,
                                              engine=args.engine, data_dir=data_dir,
                                              log_dir=run_dir)
            parents.append(parent)

            tally = Disagreement(window=window, kind=kind)

            def decide(state: dict[str, Any], hazards: Any, decision: int,
                       _tally: Disagreement = tally) -> tuple[int, Any]:
                feats, _detail = arm_a().build_features(
                    state=state, hazards=hazards, decision_index=decision)
                action, member_argmax, _z = ensemble.act(feats, kind, generator)
                _tally.add(member_argmax)
                return action, None

            rows: list[dict[str, Any]] = []
            for episode in range(int(args.episodes)):
                record = v450().m432().run_episode(
                    parent, mode="eval", episode=episode,
                    policy_seed=ENSEMBLE_SEED, decisions=v450().DECISIONS,
                    decide=decide, learn=None)
                record.update({"schema": v450().SCHEMA_EVAL,
                               "seed": ENSEMBLE_SEED, "mode_kind": kind,
                               "split": "dev", "ckpt_sha256": None})
                record.pop("terminal_reply", None)
                v450().write_jsonl_line(handle, record)
                rows.append(record)
                tally.end_episode(episode)
                if record.get("invalid"):
                    raise EnsError(f"window {window} episode {episode} is invalid: "
                                   f"{record.get('error')}")
                if (episode + 1) % 50 == 0:
                    done = sum(1 for row in rows if row["survived"])
                    log(f"  eval {kind} ens w{window}: {episode + 1}/"
                        f"{args.episodes} episodes, survived={done}, "
                        f"disagree_all_agree={tally.all_agree}/{tally.decisions}")
            survived = sum(1 for row in rows if row["survived"])
            returns = [float(row["return_decisions"]) for row in rows]
            offsets = [int(row["first_death_offset"]) for row in rows
                       if row["first_death_offset"] is not None]
            summary["per_window"][str(window)] = {
                "window": int(window), "episodes": len(rows),
                "survived": survived,
                "success_rate": round(survived / len(rows), 6) if rows else None,
                "return_decisions": v450().quantiles(returns),
                "first_death_offset": v450().quantiles([float(v) for v in offsets]),
                "distinct_outcomes": len({(row["survived"],
                                           row["return_decisions"],
                                           row["first_death_offset"])
                                          for row in rows}),
                "cfg_muted": data_info["cfg"]["muted_four_zero"],
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
                "gate_prefix": gate["prefix"],
                "disagreement": tally.summary(),
            }
            log(f"eval {kind} ensemble window {window}: survived {survived}/"
                f"{len(rows)} mean_return="
                f"{summary['per_window'][str(window)]['return_decisions']['mean']} "
                f"all_three_agree={tally.all_agree}/{tally.decisions}")
            windows_block[str(window)] = tally.summary()
            write_json(disagreement_partial_path(work, kind), {
                "schema": SCHEMA_DISAGREE, "producer": PRODUCER,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "mode_kind": kind,
                "definition": DISAGREEMENT_DEFINITION,
                "windows": windows_block})
        summary["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["status"] = "failed"
        log(f"EVAL FAILED ensemble {kind}: {summary['error']}")
    finally:
        handle.close()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        summary["wall_s"] = round(time.perf_counter() - started, 3)
        episodes = sum(int(v["episodes"]) for v in summary["per_window"].values())
        survived = sum(int(v["survived"]) for v in summary["per_window"].values())
        summary["episodes_total"] = episodes
        summary["survived_total"] = survived
        summary["pooled_success_rate"] = (round(survived / episodes, 6)
                                          if episodes else None)
        if out_path.is_file():
            summary["out_sha256"] = sha256_file(out_path)
            summary["out_bytes"] = out_path.stat().st_size
        write_json(summary_path, summary)
    log(f"eval ensemble {kind}: status={summary['status']} "
        f"survived={summary.get('survived_total')}/{summary.get('episodes_total')} "
        f"wall={summary['wall_s']}s -> {out_path}")
    return 0 if summary["status"] == "complete" else 4


DISAGREEMENT_DEFINITION = (
    "For every decision of every episode the three members' own argmax candidates "
    "are compared (each member's argmax ties resolved to the smallest index, "
    "computed on the identical 106-d feature vector).  'all_three_agree' counts "
    "decisions where argmax(z_0) == argmax(z_1) == argmax(z_2).  Explanatory "
    "diagnostic only: PREREGISTRATION_ENS_001.md §2 defines no gate on it.")


# --------------------------------------------------------------------------- #
# mode: assemble (recount from the raw jsonl, then merge the diagnostics)
# --------------------------------------------------------------------------- #
def recount_rows(path: pathlib.Path) -> dict[str, Any]:
    """Recount one eval jsonl: lines, invalid rows, survived per window."""

    total = 0
    invalid = 0
    per_window: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        total += 1
        bucket = per_window.setdefault(str(int(row["window"])),
                                      {"episodes": 0, "survived": 0})
        bucket["episodes"] += 1
        if row.get("invalid"):
            invalid += 1
        if row.get("survived"):
            bucket["survived"] += 1
    return {"rows": total, "invalid": invalid, "per_window": per_window}


def complete_disagreement(*, summary: dict[str, Any], kind: str,
                          spath: pathlib.Path, ppath: pathlib.Path,
                          work: pathlib.Path) -> dict[str, Any]:
    """The four per-window tallies of one kind, plus a completeness cross-check.

    The **complete** record of a window's tally is the evaluation summary's
    ``per_window.<w>.disagreement`` block: it is computed from the same
    :class:`Disagreement` object that the incremental per-kind file is written
    from, and it is present for every window.  The incremental file is used as a
    cross-check for whichever windows it happens to hold (after the writer fix it
    holds all four; the first production run of this executor stored only the last
    window in it — see RUN.md's deviation list — which this function detects and
    records instead of silently trusting).
    """

    partial = json.loads(ppath.read_text(encoding="utf-8"))
    partial_windows = partial.get("windows") or {}
    windows: dict[str, Any] = {}
    mismatches: list[str] = []
    for window in sorted(summary["per_window"], key=int):
        cell = summary["per_window"][window]["disagreement"]
        if window in partial_windows:
            for key in ("episodes", "decisions", "all_three_agree"):
                if partial_windows[window].get(key) != cell.get(key):
                    mismatches.append(f"w{window}.{key}")
        windows[window] = cell
    if len(windows) != len(DEV_WINDOWS):
        raise EnsError(f"{kind}: the summary holds {len(windows)} windows, the "
                       f"preregistration has {len(DEV_WINDOWS)}")
    if mismatches:
        raise EnsError(f"{kind}: the incremental disagreement file disagrees with "
                       f"the summary on {mismatches}")
    rebuilt = {
        "schema": SCHEMA_DISAGREE, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode_kind": kind, "definition": DISAGREEMENT_DEFINITION,
        "windows": windows,
        "provenance": {
            "source": str(spath), "source_sha256": sha256_file(spath),
            "rule": ("per-window tallies copied from the evaluation summary's "
                     "per_window.<w>.disagreement block, which is written from the "
                     "same tally object as the decision stream"),
            "incremental_file": str(ppath),
            "incremental_file_sha256": sha256_file(ppath),
            "incremental_file_windows": sorted(partial_windows, key=int),
            "cross_check": "every window in both files agrees on episodes/decisions/"
                           "all_three_agree",
        },
    }
    out = pathlib.Path(work) / "disagreement" / f"disagreement_{kind}_complete.json"
    write_json(out, rebuilt)
    rebuilt["windows"] = windows
    rebuilt["_path"] = str(out)
    if sorted(partial_windows, key=int) != sorted(windows, key=int):
        log(f"assemble {kind}: the incremental disagreement file holds "
            f"{sorted(partial_windows, key=int)}; the complete record holds "
            f"{sorted(windows, key=int)} -> {out.name}")
    return rebuilt


def mode_assemble(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    started = time.perf_counter()
    members = assert_ckpts()
    summaries: dict[str, dict[str, Any]] = {}
    disagreements: dict[str, dict[str, Any]] = {}
    checks: dict[str, Any] = {}
    for kind in ("greedy", "stochastic"):
        spath = eval_summary_path(work, kind)
        jpath = eval_out(work, kind)
        ppath = disagreement_partial_path(work, kind)
        for path in (spath, jpath, ppath):
            if not path.is_file():
                raise EnsError(f"missing {kind} artifact: {path}")
        summary = json.loads(spath.read_text(encoding="utf-8"))
        if summary.get("status") != "complete":
            raise EnsError(f"{kind} evaluation did not complete: "
                           f"{summary.get('status')} {summary.get('error')}")
        counted = recount_rows(jpath)
        if counted["rows"] != int(summary["episodes_total"]):
            raise EnsError(f"{kind}: {counted['rows']} rows in {jpath} but the "
                           f"summary says {summary['episodes_total']}")
        if counted["invalid"] != 0:
            raise EnsError(f"{kind}: {counted['invalid']} invalid rows")
        for window, bucket in counted["per_window"].items():
            recorded = summary["per_window"][window]
            if bucket["survived"] != int(recorded["survived"]) or \
                    bucket["episodes"] != int(recorded["episodes"]):
                raise EnsError(f"{kind} w{window}: recount {bucket} != summary "
                               f"survived={recorded['survived']} "
                               f"episodes={recorded['episodes']}")
        if sha256_file(jpath) != summary.get("out_sha256"):
            raise EnsError(f"{kind}: {jpath} sha256 does not match the summary")
        summaries[kind] = summary
        disagreements[kind] = complete_disagreement(
            summary=summary, kind=kind, spath=spath, ppath=ppath, work=work)
        checks[kind] = {"out": str(jpath), "out_sha256": sha256_file(jpath),
                        "rows": counted["rows"], "invalid": counted["invalid"],
                        "recount_matches_summary": True,
                        "windows": counted["per_window"]}
        log(f"assemble {kind}: {counted['rows']} rows recount OK "
            f"(survived {sum(v['survived'] for v in counted['per_window'].values())})")

    # ---- disagreement.json -------------------------------------------------
    by_kind: dict[str, Any] = {}
    totals = {"decisions": 0, "all_three_agree": 0}
    per_window_all: dict[str, dict[str, int]] = {}
    for kind in ("greedy", "stochastic"):
        windows = disagreements[kind]["windows"]
        block: dict[str, Any] = {}
        for window in sorted(windows, key=int):
            cell = windows[window]
            block[window] = {key: cell[key] for key in (
                "episodes", "decisions", "all_three_agree",
                "all_three_agree_rate", "pairwise_agree",
                "distinct_argmax_histogram", "member_argmax_histogram")}
            totals["decisions"] += int(cell["decisions"])
            totals["all_three_agree"] += int(cell["all_three_agree"])
            bucket = per_window_all.setdefault(window, {"decisions": 0,
                                                       "all_three_agree": 0})
            bucket["decisions"] += int(cell["decisions"])
            bucket["all_three_agree"] += int(cell["all_three_agree"])
        pooled = {
            "decisions": sum(int(windows[w]["decisions"]) for w in windows),
            "all_three_agree": sum(int(windows[w]["all_three_agree"])
                                   for w in windows)}
        pooled["all_three_agree_rate"] = (
            round(pooled["all_three_agree"] / pooled["decisions"], 6)
            if pooled["decisions"] else None)
        by_kind[kind] = {"per_window": block, "pooled": pooled,
                         "per_episode_source": disagreements[kind]["_path"],
                         "provenance": disagreements[kind]["provenance"]}
    by_window: dict[str, Any] = {}
    for window in sorted(per_window_all, key=int):
        bucket = per_window_all[window]
        by_window[window] = {
            "decisions": bucket["decisions"],
            "all_three_agree": bucket["all_three_agree"],
            "all_three_agree_rate": (round(bucket["all_three_agree"]
                                           / bucket["decisions"], 6)
                                     if bucket["decisions"] else None)}
    disagreement = {
        "schema": SCHEMA_DISAGREE, "producer": PRODUCER,
        "script_sha256": sha256_file(pathlib.Path(__file__)),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.9.0/PREREGISTRATION_ENS_001.md",
        "status": "not a criterion",
        "meaning": ("explanatory diagnostic only: prereg §2 (P1/P2) defines no "
                    "gate, threshold or verdict on this file"),
        "definition": DISAGREEMENT_DEFINITION,
        "members": [{"seed": row["seed"], "sha256": row["sha256"]}
                    for row in members],
        "windows": list(DEV_WINDOWS),
        "by_kind": by_kind,
        "by_window_both_kinds": by_window,
        "pooled_both_kinds": {
            "decisions": totals["decisions"],
            "all_three_agree": totals["all_three_agree"],
            "all_three_agree_rate": (
                round(totals["all_three_agree"] / totals["decisions"], 6)
                if totals["decisions"] else None)},
        "caveat": ("the greedy rows are one deterministic trajectory repeated 300x "
                   "(distinct_outcomes is 1 in every window), so its decision "
                   "counts are not independent samples"),
    }
    write_json(disagreement_path(work), disagreement)

    # ---- ensemble_weights.json ---------------------------------------------
    weights = {
        "schema": SCHEMA_WEIGHTS, "producer": PRODUCER,
        "script_sha256": sha256_file(pathlib.Path(__file__)),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.9.0/PREREGISTRATION_ENS_001.md §1",
        "role": "evaluation-side execution rule; no parameter was trained or changed",
        "combination": ("z_ens(c) = (z_0(c) + z_1(c) + z_2(c)) / 3 — the arithmetic "
                        "mean, in seed order 0,1,2, of the three 18-d logit vectors "
                        "computed on the same 106-d feature vector from the same "
                        "observation"),
        "feature_source": "tools/rl/v431_arm_a.py::build_features (106 dims, frozen)",
        "members": [{"seed": row["seed"], "round": row["round"],
                     "path": row["path"], "bytes": row["bytes"],
                     "sha256": row["sha256"],
                     "registered_sha256": row["registered_sha256"],
                     "registered_key": row["registered_key"],
                     "match": row["match"]} for row in members],
        "ckpt_assertion": ckpt_assertion_block(members),
        "greedy": {"rule": "argmax_c z_ens(c)",
                   "ties": "smallest candidate index (exact float equality, "
                           "implemented explicitly; torch.argmax makes no such "
                           "promise)"},
        "stochastic": {"distribution": "softmax(z_ens / 1.0)",
                       "sampler": "torch.multinomial(probs, 1, generator=torch.Generator)",
                       "generator_seed": GENERATOR_SEED,
                       "generator_seed_rule": ("v4.5.0's `seed * 1000 + 7`, with "
                                               "the ensemble sentinel seed -1"),
                       "scope": "one generator per run, sequential over windows "
                                "and episodes"},
        "policy_seed_sentinel": ENSEMBLE_SEED,
        "policy_seed_note": ("eval rows keep v4.5.0's field names; `policy_seed = "
                             "-1` and `seed = -1` mark the ensemble and "
                             "`ckpt_sha256 = null` because no single checkpoint "
                             "produced the row — the three hashes are here and in "
                             "the per-run summaries"),
        "evaluations": {kind: {"out": checks[kind]["out"],
                               "out_sha256": checks[kind]["out_sha256"],
                               "episodes_total": summaries[kind]["episodes_total"],
                               "survived_total": summaries[kind]["survived_total"],
                               "pooled_success_rate":
                                   summaries[kind]["pooled_success_rate"]}
                        for kind in ("greedy", "stochastic")},
        "counts_verification": checks,
        "wall_s": round(time.perf_counter() - started, 3),
    }
    write_json(weights_path(work), weights)
    log(f"assemble: -> {disagreement_path(work)} and {weights_path(work)} "
        f"({weights['wall_s']}s)")
    log(f"assemble: disagreement all_three_agree="
        f"{disagreement['pooled_both_kinds']['all_three_agree']}/"
        f"{disagreement['pooled_both_kinds']['decisions']} "
        f"({disagreement['pooled_both_kinds']['all_three_agree_rate']})")
    return 0


# --------------------------------------------------------------------------- #
# mode: audit (AGENTS.md §9.3, this run's own data dirs only)
# --------------------------------------------------------------------------- #
def mode_audit(args: argparse.Namespace) -> int:
    """Decode every th08.cfg this run created.  Never touches a shared audit file."""

    work = pathlib.Path(args.work_dir)
    module = load_module("v431_audio_cfg_audit",
                         REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    cfgs = sorted(work.rglob("th08.cfg")) if work.is_dir() else []
    rows = []
    for path in cfgs:
        try:
            decoded = module.decode(path)
        except OSError as exc:
            decoded = {"path": str(path), "error": str(exc)}
        if decoded:
            decoded["root"] = str(path.parent.parent.relative_to(work))
            rows.append(decoded)
    ok = [row for row in rows if "error" not in row]
    muted = [row for row in ok if row["muted"]]
    audible = [row for row in ok if not row["muted"]]
    payload = {
        "schema": SCHEMA_AUDIT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md §9.3: every private data dir of this run must "
                        "carry musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0"),
        "scope": str(work),
        "shared_audit_untouched":
            "Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json",
        "counts": {"cfg_files": len(rows), "decoded": len(ok),
                   "errors": len(rows) - len(ok), "muted": len(muted),
                   "audible": len(audible)},
        "audible": audible, "muted_paths": [row["path"] for row in muted],
        "by_root": {}, "all_muted": bool(ok and not audible and len(ok) == len(rows)),
    }
    for row in ok:
        bucket = payload["by_root"].setdefault(row["root"], {"muted": 0, "audible": 0})
        bucket["muted" if row["muted"] else "audible"] += 1
    out = audit_path(work)
    write_json(out, payload)
    log(f"audit: {payload['counts']} -> {out}")
    return 0 if payload["all_muted"] else 5


# --------------------------------------------------------------------------- #
# mode: publish (copy of record + manifest)
# --------------------------------------------------------------------------- #
PUBLISH_FILES: tuple[tuple[str, str], ...] = (
    ("eval_greedy.jsonl", "eval/ens/eval_greedy_dev.jsonl"),
    ("eval_stochastic.jsonl", "eval/ens/eval_stochastic_dev.jsonl"),
    ("ensemble_weights.json", "ensemble_weights.json"),
    ("disagreement.json", "disagreement.json"),
    ("fidelity_d3.json", "d3/fidelity.json"),
    ("audio_audit.json", "audio_audit.json"),
    ("control.json", "control/control.json"),
)


def mode_publish(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    evidence = pathlib.Path(args.evidence_dir)
    run_md = evidence / "RUN.md"
    if not run_md.is_file():
        raise EnsError(f"cannot publish: {run_md} must exist before the manifest "
                       f"(it is the executor's record and is hashed here)")
    evidence.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for name, rel in PUBLISH_FILES:
        source = work / rel
        if not source.is_file():
            raise EnsError(f"cannot publish {name}: missing {source}")
        target = evidence / name
        shutil.copy2(source, target)
        files.append({"name": name, "bytes": target.stat().st_size,
                      "sha256": sha256_file(target),
                      "source": str(source), "source_sha256": sha256_file(source),
                      "source_equals_target": sha256_file(source) == sha256_file(target)})
    files.append({"name": "RUN.md", "bytes": run_md.stat().st_size,
                  "sha256": sha256_file(run_md), "source": str(run_md),
                  "source_sha256": sha256_file(run_md),
                  "source_equals_target": True})
    manifest = {
        "schema": SCHEMA_MANIFEST, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.9.0/PREREGISTRATION_ENS_001.md",
        "script": {"path": str(REPO / "tools" / "rl" / "v490_ens_eval.py"),
                   "sha256": sha256_file(REPO / "tools" / "rl" / "v490_ens_eval.py")},
        "evidence_dir": str(evidence),
        "files": files,
        "line_counts": {
            name: sum(1 for line in (evidence / name).read_text(
                encoding="utf-8").splitlines() if line.strip())
            for name in ("eval_greedy.jsonl", "eval_stochastic.jsonl")},
        "not_in_this_directory": [
            "analysis.json / ANALYSIS.md: statistics belong to the independent "
            "analysis pass (no test, interval or verdict is produced by this "
            "executor)"],
        "no_git_commit": True,
    }
    write_json(evidence / "manifest.json", manifest)
    log(f"publish: {len(files)} files + manifest.json -> {evidence}")
    for row in files:
        log(f"  {row['name']:22s} {row['bytes']:>10d} {row['sha256'][:16]}…")
    return 0


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v4.9.0 ENS-001: evaluation-only ensemble of v4.5.0's three "
                    "supervised seeds")
    parser.add_argument("--mode", required=True,
                        choices=("control", "eval", "assemble", "audit", "publish"))
    parser.add_argument("--mode-kind", default="greedy",
                        choices=("greedy", "stochastic"))
    parser.add_argument("--episodes", type=int, default=EPISODES,
                        help=f"episodes per (window, kind); the prereg fixes {EPISODES}")
    parser.add_argument("--out", default="",
                        help="eval: override the output jsonl path (smoke runs only; "
                             "the default layout is what --mode assemble reads)")
    parser.add_argument("--d3-report", default=str(D3_REPORT))
    parser.add_argument("--evidence-dir", default=str(EVIDENCE_DIR))
    parser.add_argument("--engine", default="")
    parser.add_argument("--data-source", default="")
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    if not args.engine:
        args.engine = v450().ENGINE_DEFAULT
    if not args.data_source:
        args.data_source = v450().DATA_SOURCE_DEFAULT

    work = pathlib.Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    stamp = args.tag or f"{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = work / "runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    _LOG_FH = (run_dir / "run.log").open("a", encoding="utf-8")
    v450()._LOG_FH = _LOG_FH
    v450().m432()._LOG_FH = _LOG_FH
    log(f"mode={args.mode} mode_kind={args.mode_kind} episodes={args.episodes} "
        f"work={work} tag={stamp}")
    log(f"script sha256={sha256_file(pathlib.Path(__file__))}")

    try:
        if args.mode == "control":
            return mode_control(args)
        if args.mode == "eval":
            return mode_eval(args)
        if args.mode == "assemble":
            return mode_assemble(args)
        if args.mode == "audit":
            return mode_audit(args)
        return mode_publish(args)
    except EnsError as exc:
        log(f"FAILED: {exc}")
        return 2
    except Exception as exc:                                          # noqa: BLE001
        log(f"FAILED (unexpected {type(exc).__name__}): {exc}")
        return 2
    finally:
        if _LOG_FH is not None:
            _LOG_FH.close()


if __name__ == "__main__":
    sys.exit(main())
