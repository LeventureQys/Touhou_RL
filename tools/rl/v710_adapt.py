#!/usr/bin/env python3
"""v7.1.0 ADAPT-001 — **label-free online adaptation on the four dev windows**.

Prereg: ``Document/Update/Alpha/v7.1.0/PREREGISTRATION_ADAPT_001.md`` (FROZEN
2026-11-22, before any v7.1.0 adaptation episode).

What this file is
-----------------
The executor for prereg §1's *three-block* protocol.  One cell is one
(training seed, dev window) pair, and every cell walks the same fixed order:

=======================  ============  =========================  ==============
block                    episodes      policy                     indices
=======================  ============  =========================  ==============
zero-sample evaluation   100           frozen v4.5.0 ``S``        ``[0, 100)``
online adaptation        200           the same ckpt, updated     ``[100, 300)``
post-adaptation eval     100           the adapted ckpt           ``[300, 400)``
=======================  ============  =========================  ==============

The blocks **never overlap** and that is enforced three ways, not asserted after
the fact:

1. the ``episode`` field of every episode is drawn from the block's own
   half-open index range above (so ``(stage, episode)`` is unique per cell);
2. every (seed, window, stage) triple owns its own ``torch.Generator`` stream,
   seeded by :func:`stream_seed` — the v4.5.0 rule's shape
   (``seed * 1000 + const``) widened by the window and the stage, so it can
   never collide with v4.5.0's ``seed * 1000 + 7``;
3. each block is a separate process: the post block loads the checkpoint the
   adaptation block wrote, so no in-memory state can carry over.

``--mode eval --stage zero|post``
--------------------------------
Loads ``--ckpt`` (zero: the frozen ``.tmp_v450_cf/ckpt/seed{k}/round2.pt``) or
``--ckpt-dir/w{window}.pt`` (post: what ``--mode adapt`` saved), then runs
100 episodes on each of the 4 dev windows, 300-decision cap, 2 frames per
decision, ``softmax(z / 1.0)`` sampling.  The action source is
``tools/rl/v450_cf_label.py::policy_action`` — the frozen v4.5.0 evaluation
call — with a per-(seed, window) ``torch.Generator``.

``--mode adapt``
----------------
Starts from ``.tmp_v450_cf/ckpt/seed{k}/round2.pt`` (its sha256 is asserted
against :data:`FROZEN_ROUND2_SHA256` and a mismatch stops the run), runs
200 episodes on each requested window, and updates online after **every**
episode with prereg §1's signal and only that signal:

    r_t = 1 for every decision that was walked (dense, "how long did this
    episode survive"), 0 on the decision that died;
    G_t = sum_{k>=t} gamma^(k-t) r_k, gamma = 0.99;
    per-episode standardisation (G - mean(G)) / (std(G) + 1e-8);
    loss = -(mean(logp_t * Gnorm_t)) - beta * mean(H(pi_t)), beta = 0.01;
    Adam, lr = 3e-3, grad clip 1.0.

That is ``tools/rl/v432_fork_arm.py::make_arm``'s ``--learner repair`` update,
line for line; the arithmetic is imported (:func:`returns_to_go`,
:func:`normalise_returns`) and its constants are read from that module, so a
change there would move this file too.  ``--mode selftest`` proves the
equivalence without an engine (same weights, same synthetic episode, same
parameter delta, bit for bit).

The adapted state dict is saved per (seed, window) to
``--ckpt-out-dir/seed{k}/w{window}.pt`` and its sha256 is recorded.

``--mode assert-ckpt``   engine + the three frozen ``round2.pt`` + protected
                         source hashes, one JSON for ``--phase start`` and
                         ``--phase final``.
``--mode diagnostics``   offline; reads the nine JSONL files and writes the raw
                         counts / means / medians, the weak-window group and the
                         adaptation curve.  **No inferential statistics**: no
                         p-value, no test statistic, no significance claim.
``--mode process-audit`` own engine processes still alive (``--data-dir``
                         filter); must be 0.
``--mode manifest``      sha256 + size of every published file.

Red lines this file keeps (imported, never re-implemented)
---------------------------------------------------------
* observation ``tools/rl/v431_arm_a.py::build_features`` (106 dims), model
  ``v431_arm_a.Policy`` (106 -> 64 -> 18) — imported;
* the parked parent, ``SPAWN``/``CHILD``/``QUIT`` transport, the muted private
  data dir, the 2,165-checkpoint prefix walk and PARK — ``v450_cf_label.py``'s
  ``prepare_env`` / ``prepare_data_dir`` / ``start_parent``, which use
  ``v432_fork_arm.py`` unchanged;
* the episode itself (spawn, 2 frames per decision, 300-decision cap, R24's
  death rule, always quit) — ``v432_fork_arm.run_episode`` verbatim;
* the reward builder (1 per surviving decision, 0 on the death decision) is
  ``run_episode``'s ``rewards`` list, unchanged;
* the stochastic action ``v450_cf_label.policy_action`` (``softmax(z/1.0)``).

Neither ``v432_fork_arm.py`` nor ``v450_cf_label.py`` is modified by this file;
``--mode assert-ckpt`` records their sha256 at the start *and* at the end.

Not in this file
----------------
* No statistics (prereg §2's P1-P3 live in the analysis pass, not here);
* no pixel arm (PARK refuses under the GL path), no hyper-parameter search, no
  early stopping, no model selection;
* no claim that the post-adaptation numbers are zero-shot generalisation:
  the dev windows of the post block are the *training* windows of the adapt
  block (prereg §1's explicit warning).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v710_adapt"
FROZEN_CKPT_ROOT = REPO / ".tmp_v450_cf" / "ckpt"

SCHEMA_EVAL = "v710-adapt-eval/1"
SCHEMA_EVAL_SUMMARY = "v710-adapt-eval-summary/1"
SCHEMA_ADAPT = "v710-adapt-adapt/1"
SCHEMA_ADAPT_SUMMARY = "v710-adapt-adapt-summary/1"
SCHEMA_ASSERT = "v710-adapt-assertions/1"
SCHEMA_DIAG = "v710-adapt-diagnostics/1"
SCHEMA_MANIFEST = "v710-adapt-manifest/1"
SCHEMA_PROC = "v710-adapt-process-audit/1"
SCHEMA_SELFTEST = "v710-adapt-selftest/1"
SCHEMA_CONTROL = "v710-adapt-control-checks/1"
PRODUCER = "tools/rl/v710_adapt.py (live engine run, HarnessClient role=shadow)"

ENGINE_DEFAULT = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
ENGINE_SHA256 = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"
DATA_SOURCE_DEFAULT = "/root/v400-data/game"

# -- frozen geometry / split (prereg §1: same 4 dev windows as v4.5.0)
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)
WEAK_WINDOWS: tuple[int, ...] = (11, 18)      # zero-sample 2.2-3.4% (prereg §0)
STRONG_WINDOWS: tuple[int, ...] = (12, 17)    # 15-30% (prereg §0)
N_CAND = 18
DECISIONS = 300
DECISION_FRAMES = 2
HIDDEN = 64
TEMPERATURE = 1.0                             # softmax(z / 1.0), v4.5.0 §2.3
DEFAULT_TIMEOUT = 300.0

# -- prereg §1's episode budget, per (seed, window)
ZERO_EPISODES = 100
ADAPT_EPISODES = 200
ADAPT_EPISODE_BUDGETS = (100, 200)            # 100 only if the 2 h cap forced it
POST_EPISODES = 100
BLOCK = 50                                    # "每 50 episode 报一次存活均值"

# -- prereg §1's adaptation arithmetic (values are read from v432, not copied)
ADAPT_LR = 3e-3
ADAPT_BETA = 0.01
ADAPT_GAMMA = 0.99
ADAPT_CLIP = 1.0

# -- RNG streams: v4.5.0's shape (seed * 1000 + const), widened by window+stage
STAGE_CODE = {"zero": 1, "adapt": 2, "post": 3}
STREAM_BASE = 700                             # 701/702/703; v4.5.0 uses 7

# -- the three frozen v4.5.0 checkpoints the adaptation starts from
FROZEN_ROUND2_SHA256: dict[int, str] = {
    0: "4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc",
    1: "a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4",
    2: "c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01",
}

PROTECTED_FILES = (
    "tools/rl/v432_fork_arm.py",
    "tools/rl/v450_cf_label.py",
    "tools/rl/v431_arm_a.py",
    "touhou_rl/v420/contracts.py",
)

_LOG_FH: Any = None


# --------------------------------------------------------------------------- #
# errors / logging / small helpers
# --------------------------------------------------------------------------- #
class AdaptError(RuntimeError):
    """The run cannot continue as specified (fail closed)."""


def log(message: str) -> None:
    line = f"[v710] {message}"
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


def write_line(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    data = sorted(float(v) for v in values)
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4),
            "min": round(data[0], 4), "max": round(data[-1], 4)}


_M432: Any = None
_V450: Any = None
_ARM: Any = None


def m450():
    """``tools/rl/v450_cf_label.py`` — imported, never modified."""

    global _V450
    if _V450 is None:
        import importlib.util

        path = REPO / "tools" / "rl" / "v450_cf_label.py"
        spec = importlib.util.spec_from_file_location("v450_cf_label", path)
        if spec is None or spec.loader is None:
            raise AdaptError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _V450 = module
    return _V450


def m432():
    """The single ``v432_fork_arm`` module instance v450 also uses."""

    global _M432
    if _M432 is None:
        _M432 = m450().m432()
        _M432._LOG_FH = _LOG_FH
    return _M432


def arm_a():
    """``tools/rl/v431_arm_a.py`` — the frozen observation and model."""

    global _ARM
    if _ARM is None:
        import importlib.util

        path = REPO / "tools" / "rl" / "v431_arm_a.py"
        spec = importlib.util.spec_from_file_location("v431_arm_a", path)
        if spec is None or spec.loader is None:
            raise AdaptError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ARM = module
    return _ARM


def stream_seed(seed: int, window: int, stage: str) -> int:
    """The (seed, window, stage) RNG stream id — v4.5.0's rule, made disjoint.

    v4.5.0 evaluates with ``torch.Generator().manual_seed(seed * 1000 + 7)``
    shared by all four windows.  This round keeps the same shape
    (``seed * 1000 + const``) but folds in the window (``* 1_000_000``) and the
    stage (``+ 701/702/703``), so:

    * different windows and different blocks can never share a stream;
    * no value can equal ``seed * 1000 + 7`` (max 2007 < 700 + 1 000 000).
    """

    return int(window) * 1_000_000 + int(seed) * 1_000 + STREAM_BASE + \
        STAGE_CODE[str(stage)]


def episode_offsets(adapt_budget: int = ADAPT_EPISODES) -> dict[str, tuple[int, int]]:
    """Half-open ``[start, stop)`` episode index ranges of the three blocks."""

    budget = int(adapt_budget)
    if budget not in ADAPT_EPISODE_BUDGETS:
        raise AdaptError(f"adaptation budget must be one of "
                         f"{list(ADAPT_EPISODE_BUDGETS)}, got {budget}")
    return {"zero": (0, ZERO_EPISODES),
            "adapt": (ZERO_EPISODES, ZERO_EPISODES + budget),
            "post": (ZERO_EPISODES + budget, ZERO_EPISODES + budget + POST_EPISODES)}


def parse_windows(text: str, *, allowed: Sequence[int] = DEV_WINDOWS) -> tuple[int, ...]:
    out = tuple(int(part) for part in str(text).split(",") if part.strip())
    if not out:
        raise AdaptError("no windows given (--windows)")
    if len(set(out)) != len(out):
        raise AdaptError(f"duplicate windows in {list(out)}")
    bad = [w for w in out if w not in allowed]
    if bad:
        raise AdaptError(f"windows {bad} are not dev windows {list(allowed)} "
                         f"(prereg §1 fixes the four dev windows)")
    return out


def engine_gate(path: str) -> dict[str, Any]:
    from touhou_rl.v400.teacher.engine import check_engine_binary

    gate = dict(check_engine_binary(path, expected=ENGINE_SHA256))
    if not gate.get("match"):
        raise AdaptError(f"engine sha256 mismatch: {gate}")
    return gate


def stats_of(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    returns = [float(row["return_decisions"]) for row in rows]
    offsets = [int(row["first_death_offset"]) for row in rows
               if row["first_death_offset"] is not None]
    survived = sum(1 for row in rows if row["survived"])
    walls = [float(row.get("wall_s") or 0.0) for row in rows]
    return {
        "n": len(rows), "survived": survived,
        "success_rate": round(survived / len(rows), 6) if rows else None,
        "return_decisions": quantiles(returns),
        "first_death_offset": quantiles([float(v) for v in offsets]),
        "distinct_outcomes": len({(row["survived"], row["return_decisions"],
                                  row["first_death_offset"]) for row in rows}),
        "mean_wall_s": round(statistics.fmean(walls), 4) if walls else None,
        "total_wall_s": round(sum(walls), 3),
        "invalid": sum(1 for row in rows if row.get("invalid")),
    }


# --------------------------------------------------------------------------- #
# the online update: v432's --learner repair, verbatim
# --------------------------------------------------------------------------- #
def make_adapt_update(policy: Any, optimizer: Any, stats: dict[str, Any],
                      entropies: list[Any]) -> Any:
    """Return the ``learn(logps, ret, decisions, episode, rewards)`` closure.

    Body copied **verbatim** from ``v432_fork_arm.make_arm``'s
    ``learn_repair`` (``--learner repair``, v4.3.3 REPAIR-001 §2); every
    constant and the two pure functions are read from that module
    (:data:`ADAPT_GAMMA` / :data:`ADAPT_BETA` are asserted equal to its
    ``GAMMA`` / ``ENTROPY_BETA`` in :func:`main`), so the arithmetic cannot
    drift from the frozen repair learner.  ``--mode selftest`` checks the
    equality bit for bit against ``make_arm``'s closure.
    """

    import torch

    m = m432()

    def learn(logps: list[Any], ret: float, decisions: int, episode: int,
              rewards: list[float]) -> None:
        n = len(logps)
        if n != len(rewards):
            raise AdaptError(f"adapt: {n} log-probs but {len(rewards)} rewards")
        if len(entropies) != n:
            raise AdaptError(f"adapt: {n} log-probs but {len(entropies)} entropies")
        g = m.returns_to_go(rewards)                       # gamma = 0.99
        norm = m.normalise_returns(g)                      # unbiased std + 1e-8
        gnorm = torch.tensor(norm["normed"], dtype=torch.float32)
        logp_t = torch.stack(logps)
        entropy_t = torch.stack(list(entropies))
        entropies.clear()
        h_mean = entropy_t.mean()
        loss = -(logp_t * gnorm).mean() - m.ENTROPY_BETA * h_mean
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), m.CLIP)
        optimizer.step()
        stats["updates"] = int(stats.get("updates", 0)) + 1
        stats["last"] = {
            "episode": int(episode), "decisions": int(n),
            "loss": float(loss.detach()),
            "policy_loss": float(-(logp_t * gnorm).mean().detach()),
            "entropy_mean": float(h_mean.detach()),
            "g_mean": float(norm["mean"]), "g_std": float(norm["std"]),
            "g_max": float(max(g)), "grad_norm": float(grad_norm),
            "return_decisions": float(ret)}

    return learn


# --------------------------------------------------------------------------- #
# mode: eval (zero-sample and post-adaptation, same protocol)
# --------------------------------------------------------------------------- #
def mode_eval(args: argparse.Namespace) -> int:
    import torch

    from touhou_rl.v420 import contracts as C

    V450 = m450()
    m = m432()
    A = arm_a()

    stage = str(args.stage)
    if stage not in ("zero", "post"):
        raise AdaptError(f"--stage must be zero or post, got {stage!r}")
    seed = int(args.seed)
    windows = parse_windows(args.windows)
    offsets = episode_offsets(int(args.adapt_budget))
    start, stop = offsets[stage]
    episodes = int(args.episodes)
    expected = ZERO_EPISODES if stage == "zero" else POST_EPISODES
    if episodes != expected:
        raise AdaptError(f"prereg §1 fixes {expected} episodes for the {stage} "
                         f"block, got --episodes {episodes}")
    if int(args.decisions) != DECISIONS:
        raise AdaptError(f"prereg §1 fixes a {DECISIONS}-decision cap, got "
                         f"--decisions {args.decisions}")
    if int(args.decision_frames) != DECISION_FRAMES:
        raise AdaptError(f"prereg §1 keeps {DECISION_FRAMES} frames per decision, "
                         f"got --decision-frames {args.decision_frames}")
    if bool(args.ckpt) == bool(args.ckpt_dir):
        raise AdaptError("exactly one of --ckpt (all windows) or --ckpt-dir "
                         "(per-window w{window}.pt) is required")

    engine = engine_gate(args.engine)
    launch_env = V450.prepare_env()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.tag or f"{stage}-s{seed}-{stamp}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    out_path = (pathlib.Path(args.out) if args.out
                else pathlib.Path(args.work_dir) / "eval"
                / f"eval_{stage}_seed{seed}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out_path.with_suffix(".summary.json")

    deviations: list[str] = []
    if args.ckpt:
        ckpt_paths = {w: pathlib.Path(args.ckpt) for w in windows}
        if stage == "post":
            deviations.append("post block with a single --ckpt instead of the "
                              "per-window adapted --ckpt-dir")
    else:
        root = pathlib.Path(args.ckpt_dir)
        ckpt_paths = {w: root / f"w{w}.pt" for w in windows}

    summary: dict[str, Any] = {
        "schema": SCHEMA_EVAL_SUMMARY, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v7.1.0/PREREGISTRATION_ADAPT_001.md §1/§2",
        "mode": f"eval", "stage": stage, "seed": seed,
        "windows": list(windows), "episodes_per_window": episodes,
        "episode_index_range": [start, stop],
        "decisions_cap": DECISIONS, "decision_frames": DECISION_FRAMES,
        "temperature": TEMPERATURE, "adapt_budget": int(args.adapt_budget),
        "episode_offsets": {k: list(v) for k, v in offsets.items()},
        "engine": engine, "launch_env": launch_env,
        "sampler": "torch.multinomial on softmax(z / 1.0) with one "
                   "torch.Generator per (seed, window); the action source is "
                   "v450_cf_label.policy_action",
        "rng_streams": {str(w): stream_seed(seed, w, stage) for w in windows},
        "out": str(out_path), "per_window": {}, "ckpt": {}, "ckpt_dir": args.ckpt_dir,
        "status": "failed", "error": None, "deviations": deviations,
        "wall_s": None,
    }
    parents: list[Any] = []
    handle = out_path.open("w", encoding="utf-8")
    started = time.perf_counter()
    try:
        for slot, window in enumerate(windows):
            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = V450.prepare_data_dir(data_root, window,
                                                        args.data_source)
            log(f"{stage} seed {seed} w{window}: cfg muted="
                f"{data_info['cfg']['muted_four_zero']} "
                f"sha256={data_info['cfg']['sha256'][:16]}…")
            parent, gate = V450.start_parent(slot=slot, window=window,
                                             engine=args.engine,
                                             data_dir=data_dir, log_dir=run_dir)
            parents.append(parent)

            ckpt = ckpt_paths[window]
            if not ckpt.is_file():
                raise AdaptError(f"checkpoint not found: {ckpt}")
            digest = sha256_file(ckpt)
            ckpt_info = {"path": str(ckpt), "sha256": digest,
                         "bytes": ckpt.stat().st_size}
            if stage == "zero":
                frozen = FROZEN_ROUND2_SHA256.get(seed)
                ckpt_info["frozen_round2_expected"] = frozen
                ckpt_info["frozen_round2_match"] = bool(frozen == digest)
                if ckpt.resolve() == (FROZEN_CKPT_ROOT / f"seed{seed}"
                                     / "round2.pt").resolve() and not ckpt_info[
                                         "frozen_round2_match"]:
                    raise AdaptError(
                        f"seed {seed}: {ckpt} sha256 {digest} != the frozen "
                        f"{frozen} (checklist item 2); refusing to continue")
            summary["ckpt"][str(window)] = ckpt_info

            policy = V450.load_policy(ckpt, seed=seed)
            generator = torch.Generator()
            generator.manual_seed(stream_seed(seed, window, stage))

            def decide(state: dict[str, Any], hazards: Any, decision: int,
                       _policy: Any = policy, _generator: Any = generator) -> tuple[int, Any]:
                feats, _detail = A.build_features(state=state, hazards=hazards,
                                                  decision_index=decision)
                return int(V450.policy_action(_policy, feats, "stochastic",
                                              _generator)), None

            rows: list[dict[str, Any]] = []
            for episode in range(start, stop):
                record = m.run_episode(
                    parent, mode="eval", episode=episode, policy_seed=seed,
                    decisions=DECISIONS, decide=decide, learn=None,
                    decision_frames=DECISION_FRAMES)
                record.update({
                    "schema": SCHEMA_EVAL, "kind": "episode", "stage": stage,
                    "seed": seed, "episode_block": [start, stop],
                    "ckpt_sha256": digest,
                    "rng_stream": {"kind": "torch.Generator",
                                   "seed": stream_seed(seed, window, stage)},
                    "temperature": TEMPERATURE})
                record.pop("terminal_reply", None)
                write_line(handle, record)
                rows.append(record)
                if record.get("invalid"):
                    raise AdaptError(f"{stage} seed {seed} window {window} "
                                     f"episode {episode} is invalid: "
                                     f"{record.get('error')}")
                if (episode - start + 1) % 50 == 0:
                    done = sum(1 for row in rows if row["survived"])
                    log(f"  {stage} s{seed} w{window}: {episode - start + 1}/"
                        f"{episodes} episodes, survived={done}")
            block = stats_of(rows)
            block.update({
                "window": int(window), "stage": stage, "seed": seed,
                "episodes": len(rows), "episode_index_range": [start, stop],
                "ckpt": ckpt_info,
                "cfg_muted": data_info["cfg"]["muted_four_zero"],
                "cfg_sha256": data_info["cfg"]["sha256"],
                "data_dir": str(data_dir),
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
                "gate_prefix": gate["prefix"],
            })
            summary["per_window"][str(window)] = block
            log(f"{stage} seed {seed} w{window}: survived {block['survived']}/"
                f"{block['n']} mean={block['return_decisions']['mean']} "
                f"median={block['return_decisions']['median']}")
        summary["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["status"] = "failed"
        log(f"EVAL FAILED stage={stage} seed={seed}: {summary['error']}")
    finally:
        handle.close()
        V450.prepare_env()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        summary["wall_s"] = round(time.perf_counter() - started, 3)
        episodes_total = sum(int(v["n"]) for v in summary["per_window"].values())
        survived_total = sum(int(v["survived"]) for v in summary["per_window"].values())
        summary["episodes_total"] = episodes_total
        summary["survived_total"] = survived_total
        summary["pooled_success_rate"] = (round(survived_total / episodes_total, 6)
                                          if episodes_total else None)
        if out_path.is_file():
            summary["out_sha256"] = sha256_file(out_path)
            summary["out_bytes"] = out_path.stat().st_size
        write_json(summary_path, summary)
    log(f"eval stage={stage} seed={seed}: status={summary['status']} "
        f"survived={summary.get('survived_total')}/{summary.get('episodes_total')} "
        f"wall={summary['wall_s']}s -> {out_path}")
    return 0 if summary["status"] == "complete" else 4


# --------------------------------------------------------------------------- #
# mode: adapt (200 episodes of label-free online adaptation per window)
# --------------------------------------------------------------------------- #
def mode_adapt(args: argparse.Namespace) -> int:
    import torch

    from touhou_rl.v420 import contracts as C

    V450 = m450()
    m = m432()
    A = arm_a()

    seed = int(args.seed)
    windows = parse_windows(args.windows)
    budget = int(args.episodes)
    if budget not in ADAPT_EPISODE_BUDGETS:
        raise AdaptError(f"prereg §1 fixes {ADAPT_EPISODES} adaptation episodes "
                         f"(100 only if the 2 h cap forced the halved budget); "
                         f"got --episodes {budget}")
    offsets = episode_offsets(budget)
    start, stop = offsets["adapt"]
    if int(args.decisions) != DECISIONS:
        raise AdaptError(f"adaptation episodes keep the {DECISIONS}-decision cap, "
                         f"got --decisions {args.decisions}")

    if abs(float(m.LR) - ADAPT_LR) > 1e-12:
        raise AdaptError(f"v432's repair Adam lr is {m.LR}, prereg §1 says {ADAPT_LR}")
    if abs(float(m.ENTROPY_BETA) - ADAPT_BETA) > 1e-12:
        raise AdaptError(f"v432's repair entropy beta is {m.ENTROPY_BETA}, "
                         f"prereg §1 says {ADAPT_BETA}")
    if abs(float(m.GAMMA) - ADAPT_GAMMA) > 1e-12:
        raise AdaptError(f"v432's repair gamma is {m.GAMMA}, prereg §1 says "
                         f"{ADAPT_GAMMA}")

    engine = engine_gate(args.engine)
    launch_env = V450.prepare_env()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.tag or f"adapt-s{seed}-{stamp}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    out_path = (pathlib.Path(args.out) if args.out
                else pathlib.Path(args.work_dir) / "adapt"
                / f"adapt_seed{seed}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out_path.with_suffix(".summary.json")
    ckpt_out_dir = pathlib.Path(args.ckpt_out_dir)

    deviations: list[str] = []
    if budget != ADAPT_EPISODES:
        deviations.append(f"adaptation budget halved to {budget} episodes "
                          f"(prereg §1: {ADAPT_EPISODES}); the judgement table "
                          f"must be read as 'adaptation budget halved'")

    summary: dict[str, Any] = {
        "schema": SCHEMA_ADAPT_SUMMARY, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v7.1.0/PREREGISTRATION_ADAPT_001.md §1/§2",
        "mode": "adapt", "seed": seed, "windows": list(windows),
        "episodes_per_window": budget, "episode_index_range": [start, stop],
        "episode_block_size": BLOCK,
        "decisions_cap": DECISIONS,
        "decision_frames": DECISION_FRAMES, "temperature": TEMPERATURE,
        "episode_offsets": {k: list(v) for k, v in offsets.items()},
        "reward": "r_t = 1 for every decision walked, 0 on the decision that "
                  "died (v432 run_episode's own reward list) -- label-free: "
                  "survival length only",
        "learner": m.learner_config("repair"),
        "update_factors": {"lr": float(m.LR), "entropy_beta": float(m.ENTROPY_BETA),
                           "gamma": float(m.GAMMA), "grad_clip": float(m.CLIP),
                           "gnorm_eps": float(m.GNORM_EPS),
                           "gnorm_std_unbiased": bool(m.GNORM_STD_UNBIASED)},
        "engine": engine, "launch_env": launch_env,
        "rng_streams": {str(w): stream_seed(seed, w, "adapt") for w in windows},
        "out": str(out_path), "ckpt_in": {}, "ckpt_out": {}, "per_window": {},
        "status": "failed", "error": None, "deviations": deviations,
        "wall_s": None,
    }
    parents: list[Any] = []
    handle = out_path.open("w", encoding="utf-8")
    started = time.perf_counter()
    try:
        for slot, window in enumerate(windows):
            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = V450.prepare_data_dir(data_root, window,
                                                        args.data_source)
            log(f"adapt seed {seed} w{window}: cfg muted="
                f"{data_info['cfg']['muted_four_zero']} "
                f"sha256={data_info['cfg']['sha256'][:16]}…")
            parent, gate = V450.start_parent(slot=slot, window=window,
                                             engine=args.engine,
                                             data_dir=data_dir, log_dir=run_dir)
            parents.append(parent)

            ckpt_in = (pathlib.Path(args.ckpt_in) if args.ckpt_in
                       else FROZEN_CKPT_ROOT / f"seed{seed}" / "round2.pt")
            if not ckpt_in.is_file():
                raise AdaptError(f"checkpoint not found: {ckpt_in}")
            digest_in = sha256_file(ckpt_in)
            expected_in = FROZEN_ROUND2_SHA256.get(seed)
            if expected_in is None:
                raise AdaptError(f"seed {seed} is not one of 0/1/2")
            if ckpt_in.resolve() == (FROZEN_CKPT_ROOT / f"seed{seed}"
                                     / "round2.pt").resolve() and digest_in != expected_in:
                raise AdaptError(
                    f"seed {seed}: {ckpt_in} sha256 {digest_in} != the frozen "
                    f"{expected_in} (checklist item 2); stopping")
            if digest_in != expected_in:
                deviations.append(
                    f"w{window}: adaptation started from {ckpt_in} "
                    f"(sha256 {digest_in[:16]}…), not the frozen round2.pt")
            summary["ckpt_in"][str(window)] = {"path": str(ckpt_in),
                                               "sha256": digest_in,
                                               "frozen_expected": expected_in,
                                               "frozen_match": bool(
                                                   digest_in == expected_in)}

            policy = V450.load_policy(ckpt_in, seed=seed)
            optimizer = torch.optim.Adam(policy.parameters(), lr=float(m.LR))
            generator = torch.Generator()
            generator.manual_seed(stream_seed(seed, window, "adapt"))
            entropies: list[Any] = []
            stats: dict[str, Any] = {"updates": 0, "last": None}
            learn = make_adapt_update(policy, optimizer, stats, entropies)

            def decide(state: dict[str, Any], hazards: Any, decision: int,
                       _policy: Any = policy, _generator: Any = generator,
                       _entropies: list[Any] = entropies) -> tuple[int, Any]:
                feats, _detail = A.build_features(state=state, hazards=hazards,
                                                  decision_index=decision)
                logits = _policy(torch.from_numpy(feats).unsqueeze(0))[0]
                dist = torch.distributions.Categorical(logits=logits)
                probs = torch.softmax(logits / TEMPERATURE, dim=-1)
                cand = int(torch.multinomial(probs, 1,
                                             generator=_generator).item())
                logp = dist.log_prob(torch.tensor(cand))
                if decision == 0:
                    _entropies.clear()
                _entropies.append(dist.entropy())
                return cand, logp

            rows: list[dict[str, Any]] = []
            for episode in range(start, stop):
                # ``mode="train"`` is run_episode's marker that HAZARDS must be
                # read (its only mode-dependent branch); nothing else moves.
                record = m.run_episode(
                    parent, mode="train", episode=episode, policy_seed=seed,
                    decisions=DECISIONS, decide=decide, learn=learn,
                    decision_frames=DECISION_FRAMES)
                record.update({
                    "schema": SCHEMA_ADAPT, "kind": "episode", "stage": "adapt",
                    "seed": seed, "episode_block": [start, stop],
                    "ckpt_in_sha256": digest_in,
                    "rng_stream": {"kind": "torch.Generator",
                                   "seed": stream_seed(seed, window, "adapt")},
                    "temperature": TEMPERATURE,
                    "update": dict(stats.get("last") or {}) if not record.get(
                        "invalid") else None,
                    "updates_before": int(stats.get("updates", 0))
                    - (0 if record.get("invalid") else 1)})
                record.pop("terminal_reply", None)
                write_line(handle, record)
                rows.append(record)
                if record.get("invalid"):
                    raise AdaptError(f"adapt seed {seed} window {window} "
                                     f"episode {episode} is invalid: "
                                     f"{record.get('error')}")
                done = episode - start + 1
                if done % BLOCK == 0:
                    block_rows = rows[done - BLOCK:done]
                    block = {
                        "schema": SCHEMA_ADAPT, "kind": "block",
                        "stage": "adapt", "seed": seed, "window": int(window),
                        "block": done // BLOCK - 1,
                        "episode_index_range": [episode - BLOCK + 1, episode + 1],
                        "n": len(block_rows),
                        "mean_return": round(statistics.fmean(
                            [float(r["return_decisions"]) for r in block_rows]), 4),
                        "median_return": round(statistics.median(
                            [float(r["return_decisions"]) for r in block_rows]), 4),
                        "survived": sum(1 for r in block_rows if r["survived"]),
                        "updates_total": int(stats.get("updates", 0)),
                    }
                    block["success_rate"] = round(block["survived"] / block["n"], 6)
                    write_line(handle, block)
                    log(f"  adapt s{seed} w{window} block {block['block']} "
                        f"({block['episode_index_range']}): "
                        f"mean_return={block['mean_return']} "
                        f"survived={block['survived']}/{block['n']} "
                        f"updates={block['updates_total']}")
                elif done % 10 == 0:
                    log(f"  adapt s{seed} w{window}: {done}/{budget} episodes, "
                        f"survived={sum(1 for r in rows if r['survived'])}")

            ckpt_out = ckpt_out_dir / f"seed{seed}" / f"w{window}.pt"
            ckpt_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(policy.state_dict(), str(ckpt_out))
            digest_out = sha256_file(ckpt_out)
            summary["ckpt_out"][str(window)] = {
                "path": str(ckpt_out), "sha256": digest_out,
                "bytes": ckpt_out.stat().st_size,
                "updates": int(stats.get("updates", 0)),
                "last_update": stats.get("last")}

            blocks = []
            for block_index in range(budget // BLOCK):
                block_rows = rows[block_index * BLOCK:(block_index + 1) * BLOCK]
                blocks.append({
                    "block": block_index,
                    "episode_index_range": [start + block_index * BLOCK,
                                            start + (block_index + 1) * BLOCK],
                    "n": len(block_rows),
                    "mean_return": round(statistics.fmean(
                        [float(r["return_decisions"]) for r in block_rows]), 4),
                    "median_return": round(statistics.median(
                        [float(r["return_decisions"]) for r in block_rows]), 4),
                    "survived": sum(1 for r in block_rows if r["survived"])})
                blocks[-1]["success_rate"] = round(
                    blocks[-1]["survived"] / blocks[-1]["n"], 6)
            block_stats = stats_of(rows)
            block_stats.update({
                "window": int(window), "stage": "adapt", "seed": seed,
                "episodes": len(rows), "episode_index_range": [start, stop],
                "blocks": blocks, "updates": int(stats.get("updates", 0)),
                "ckpt_out": summary["ckpt_out"][str(window)],
                "ckpt_in": summary["ckpt_in"][str(window)],
                "cfg_muted": data_info["cfg"]["muted_four_zero"],
                "cfg_sha256": data_info["cfg"]["sha256"],
                "data_dir": str(data_dir),
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
                "gate_prefix": gate["prefix"]})
            summary["per_window"][str(window)] = block_stats
            log(f"adapt seed {seed} w{window}: survived {block_stats['survived']}/"
                f"{block_stats['n']} mean={block_stats['return_decisions']['mean']} "
                f"updates={block_stats['updates']} -> {ckpt_out} "
                f"sha256={digest_out[:16]}…")
        summary["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["status"] = "failed"
        log(f"ADAPT FAILED seed={seed}: {summary['error']}")
    finally:
        handle.close()
        V450.prepare_env()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        summary["wall_s"] = round(time.perf_counter() - started, 3)
        episodes_total = sum(int(v["n"]) for v in summary["per_window"].values())
        survived_total = sum(int(v["survived"])
                             for v in summary["per_window"].values())
        summary["episodes_total"] = episodes_total
        summary["survived_total"] = survived_total
        summary["pooled_success_rate"] = (round(survived_total / episodes_total, 6)
                                          if episodes_total else None)
        summary["updates_total"] = sum(
            int(v.get("updates") or 0) for v in summary["per_window"].values())
        if out_path.is_file():
            summary["out_sha256"] = sha256_file(out_path)
            summary["out_bytes"] = out_path.stat().st_size
        write_json(summary_path, summary)
    log(f"adapt seed={seed}: status={summary['status']} "
        f"survived={summary.get('survived_total')}/{summary.get('episodes_total')} "
        f"updates={summary.get('updates_total')} wall={summary['wall_s']}s")
    return 0 if summary["status"] == "complete" else 4


# --------------------------------------------------------------------------- #
# mode: assert-ckpt (engine + the three frozen checkpoints + protected sources)
# --------------------------------------------------------------------------- #
def mode_assert(args: argparse.Namespace) -> int:
    phase = str(args.phase)
    if phase not in ("start", "final"):
        raise AdaptError(f"--phase must be start or final, got {phase!r}")
    out = pathlib.Path(args.out) if args.out else WORK / "ckpt_assertions.json"
    payload: dict[str, Any]
    if out.is_file():
        payload = json.loads(out.read_text(encoding="utf-8"))
    else:
        payload = {"schema": SCHEMA_ASSERT,
                   "prereg": ("Document/Update/Alpha/v7.1.0/"
                              "PREREGISTRATION_ADAPT_001.md §1"),
                   "producer": PRODUCER, "created_at": None, "phases": {}}

    engine: dict[str, Any] = {"path": args.engine}
    try:
        engine.update(engine_gate(args.engine))
    except Exception as exc:                                          # noqa: BLE001
        engine["error"] = f"{type(exc).__name__}: {exc}"
        engine["match"] = False
    engine["expected_sha256"] = ENGINE_SHA256

    ckpts: dict[str, Any] = {}
    for seed in (0, 1, 2):
        path = FROZEN_CKPT_ROOT / f"seed{seed}" / "round2.pt"
        row: dict[str, Any] = {"path": str(path), "exists": path.is_file(),
                               "expected_sha256": FROZEN_ROUND2_SHA256[seed]}
        if path.is_file():
            row["sha256"] = sha256_file(path)
            row["bytes"] = path.stat().st_size
            row["match"] = bool(row["sha256"] == FROZEN_ROUND2_SHA256[seed])
        else:
            row["sha256"] = None
            row["match"] = False
        ckpts[str(seed)] = row

    protected = {}
    for rel in PROTECTED_FILES:
        path = REPO / rel
        protected[rel] = {"sha256": sha256_file(path) if path.is_file() else None,
                          "exists": path.is_file()}

    runner = REPO / "tools" / "rl" / "v710_adapt.py"
    row = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine": engine, "ckpt_round2": ckpts, "protected": protected,
        "runner": {"path": str(runner), "sha256": sha256_file(runner)},
        "data_source": args.data_source,
        "data_source_exists": pathlib.Path(args.data_source).is_dir(),
        "launch_env": m450().prepare_env(),
        "git_head": _git_head(),
    }
    row["all_pass"] = bool(
        engine.get("match")
        and all(v["match"] for v in ckpts.values())
        and pathlib.Path(args.data_source).is_dir())
    payload["phases"][phase] = row
    if phase == "final" and "start" in payload["phases"]:
        start = payload["phases"]["start"]
        payload["unchanged_between_phases"] = {
            "engine": start["engine"].get("sha256") == row["engine"].get("sha256"),
            "ckpt_round2": {s: (start["ckpt_round2"][s].get("sha256")
                                == row["ckpt_round2"][s].get("sha256"))
                            for s in ("0", "1", "2")},
            "protected": {rel: (start["protected"][rel]["sha256"]
                                == row["protected"][rel]["sha256"])
                          for rel in PROTECTED_FILES},
        }
        payload["all_unchanged"] = bool(
            payload["unchanged_between_phases"]["engine"]
            and all(payload["unchanged_between_phases"]["ckpt_round2"].values())
            and all(payload["unchanged_between_phases"]["protected"].values()))
    payload["created_at"] = payload.get("created_at") or row["created_at"]
    payload["all_pass"] = bool(payload["phases"]["start"]["all_pass"]
                               and row["all_pass"])
    if phase == "final":
        payload["verdict"] = (
            "PASS: engine sha256, the three frozen round2.pt and every protected "
            "source are identical at the start and at the end of the round"
            if payload.get("all_unchanged") else
            "FAIL: something moved between the start and the end of the round")
    write_json(out, payload)
    for seed, info in ckpts.items():
        log(f"ckpt seed{seed}: match={info['match']} "
            f"sha256={str(info['sha256'])[:16]}…")
    log(f"assertions phase={phase} all_pass={row['all_pass']} -> {out}")
    return 0 if row["all_pass"] else 2


def _git_head() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:                                                 # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# mode: selftest (no engine: the online update must equal v432's repair)
# --------------------------------------------------------------------------- #
def mode_selftest(args: argparse.Namespace) -> int:
    import torch

    m = m432()
    A = arm_a()
    out = pathlib.Path(args.out) if args.out else WORK / "selftest_update.json"

    torch.manual_seed(7)
    reference = A.Policy(A.feature_dim(), HIDDEN)
    state = {key: value.clone() for key, value in reference.state_dict().items()}

    # ---- v432's own --learner repair closure -----------------------------
    namespace = argparse.Namespace(
        mode="train", learner="repair", policy_seed=0, load_policy="",
        lr=float(m.LR), eval_only=False, deterministic_constant=None)
    arm = m.make_arm(namespace)
    arm["policy"].load_state_dict(state)
    arm["optimizer"] = torch.optim.Adam(arm["policy"].parameters(), lr=float(m.LR))
    arm_stats: dict[str, Any] = {}

    # ---- this file's update ----------------------------------------------
    policy = A.Policy(A.feature_dim(), HIDDEN)
    policy.load_state_dict(state)
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(m.LR))
    entropies: list[Any] = []
    stats: dict[str, Any] = {}
    learn = make_adapt_update(policy, optimizer, stats, entropies)

    n = 37
    rewards = [1.0] * (n - 1) + [0.0]

    def build() -> tuple[list[Any], list[Any]]:
        generator = torch.Generator()
        generator.manual_seed(1234)
        logits = torch.randn(n, N_CAND, generator=generator).requires_grad_(True)
        dist = torch.distributions.Categorical(logits=logits)
        cand = torch.randint(0, N_CAND, (n,), generator=generator)
        logp = dist.log_prob(cand)
        entropy = dist.entropy()
        return [logp[i] for i in range(n)], [entropy[i] for i in range(n)]

    logps_a, entropies_a = build()
    logps_b, entropies_b = build()
    arm["entropies"].extend(entropies_a)
    arm["learn"](logps_a, float(sum(rewards)), n, 0, rewards)
    entropies.extend(entropies_b)
    learn(logps_b, float(sum(rewards)), n, 0, rewards)

    ref = arm["policy"].state_dict()
    mine = policy.state_dict()
    per_tensor: dict[str, Any] = {}
    max_abs = 0.0
    for key in ref:
        diff = float((ref[key].double() - mine[key].double()).abs().max())
        max_abs = max(max_abs, diff)
        per_tensor[key] = {"allclose": bool(torch.allclose(ref[key], mine[key],
                                                           atol=0.0, rtol=0.0)),
                           "bitwise_equal": bool(torch.equal(ref[key], mine[key])),
                           "max_abs_diff": diff}
    row = {
        "schema": SCHEMA_SELFTEST, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("--mode adapt must apply v432_fork_arm.make_arm's "
                        "--learner repair update verbatim: same weights, same "
                        "synthetic episode (37 decisions, 36 survived), same Adam"),
        "decisions": n, "rewards": "1 for decisions 0..35, 0 on decision 36",
        "reference": "v432_fork_arm.make_arm(learner='repair')['learn']",
        "candidate": "v710_adapt.make_adapt_update",
        "lr": float(m.LR), "entropy_beta": float(m.ENTROPY_BETA),
        "gamma": float(m.GAMMA), "clip": float(m.CLIP),
        "parameters": len(ref), "per_parameter": per_tensor,
        "max_abs_diff": max_abs,
        "bitwise_identical": bool(all(v["bitwise_equal"] for v in per_tensor.values())),
        "candidate_stats": {key: value for key, value in (stats.get("last") or {}).items()
                            if key != "return_decisions"},
    }
    row["all_pass"] = bool(row["max_abs_diff"] == 0.0)
    row["verdict"] = ("PASS: this file's update is bit-identical to v432's "
                      "--learner repair" if row["all_pass"] else
                      f"FAIL: max |delta| = {row['max_abs_diff']}")
    write_json(out, row)
    log(f"selftest: max_abs_diff={row['max_abs_diff']} "
        f"bitwise={row['bitwise_identical']} -> {out}")
    log(row["verdict"])
    return 0 if row["all_pass"] else 2


# --------------------------------------------------------------------------- #
# mode: diagnostics (offline; descriptive only, no inferential statistics)
# --------------------------------------------------------------------------- #
def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _cell(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive stats of one (stage, seed, window) block of episode rows."""

    return stats_of([row for row in rows if row.get("kind") == "episode"])


def mode_diagnostics(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    out = pathlib.Path(args.out) if args.out else root / "diagnostics.json"

    def find(sub: str, pattern: str) -> list[pathlib.Path]:
        return sorted(p for p in (root / sub).glob(pattern) if p.is_file())

    zero_files = find("zero", "eval_zero_seed*.jsonl")
    adapt_files = find("adapt", "adapt_seed*.jsonl")
    post_files = find("post", "eval_post_seed*.jsonl")
    if not (zero_files and adapt_files and post_files):
        raise AdaptError(f"missing evidence under {root}: zero={len(zero_files)} "
                         f"adapt={len(adapt_files)} post={len(post_files)}")

    def summary_of(path: pathlib.Path) -> dict[str, Any] | None:
        side = path.with_suffix(".summary.json")
        return json.loads(side.read_text(encoding="utf-8")) if side.is_file() else None

    zero = {p: load_jsonl(p) for p in zero_files}
    adapt = {p: load_jsonl(p) for p in adapt_files}
    post = {p: load_jsonl(p) for p in post_files}
    summary_zero = {p: summary_of(p) for p in zero_files}
    summary_adapt = {p: summary_of(p) for p in adapt_files}
    summary_post = {p: summary_of(p) for p in post_files}

    def seed_of(rows: Sequence[dict[str, Any]]) -> int:
        seeds = {int(row["seed"]) for row in rows}
        if len(seeds) != 1:
            raise AdaptError(f"a file mixes seeds {sorted(seeds)}")
        return seeds.pop()

    def by_window(rows: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
        buckets: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            if row.get("kind") == "episode":
                buckets.setdefault(int(row["window"]), []).append(row)
        return buckets

    cells: list[dict[str, Any]] = []
    curves: dict[str, Any] = {}
    for zero_p, zero_rows in zero.items():
        seed = seed_of(zero_rows)
        adapt_p = next(p for p in adapt if seed_of(adapt[p]) == seed)
        post_p = next(p for p in post if seed_of(post[p]) == seed)
        z_by_w = by_window(zero_rows)
        a_rows = adapt[adapt_p]
        a_by_w = by_window(a_rows)
        p_by_w = by_window(post[post_p])
        blocks_by_w: dict[int, list[dict[str, Any]]] = {}
        for row in a_rows:
            if row.get("kind") == "block":
                blocks_by_w.setdefault(int(row["window"]), []).append(row)
        for window in DEV_WINDOWS:
            z_rows = z_by_w.get(window, [])
            a_cell = a_by_w.get(window, [])
            p_rows = p_by_w.get(window, [])
            if not (z_rows and a_cell and p_rows):
                raise AdaptError(f"seed {seed} w{window}: a block is empty "
                                 f"(zero {len(z_rows)}, adapt {len(a_cell)}, "
                                 f"post {len(p_rows)})")
            z_idx = {int(row["episode"]) for row in z_rows}
            a_idx = {int(row["episode"]) for row in a_cell}
            p_idx = {int(row["episode"]) for row in p_rows}
            # the policy's own entropy at each adaptation episode (recorded by
            # the update closure): the per-block mean is the collapse diagnostic
            entropy_by_episode = {
                int(row["episode"]): (row.get("update") or {}).get("entropy_mean")
                for row in a_cell if row.get("update")}
            curve = []
            for block in blocks_by_w.get(window, []):
                lo, hi = block["episode_index_range"]
                values = [float(value) for episode, value
                          in entropy_by_episode.items()
                          if lo <= episode < hi and value is not None]
                entry = dict(block)
                entry["entropy_mean"] = (round(statistics.fmean(values), 6)
                                         if values else None)
                curve.append(entry)
            cell = {
                "seed": seed, "window": window,
                "split": "weak" if window in WEAK_WINDOWS else "strong",
                "zero": _cell(z_rows),
                "adapt": {
                    "n": len(a_cell),
                    "survived": sum(1 for row in a_cell if row["survived"]),
                    "return_decisions": quantiles(
                        [float(row["return_decisions"]) for row in a_cell]),
                    "updates": (summary_adapt[adapt_p] or {}).get("per_window",
                                                                  {}).get(str(window),
                                                                          {}).get("updates"),
                    "ckpt_out": ((summary_adapt[adapt_p] or {}).get("ckpt_out") or {})
                                .get(str(window)),
                    "curve": curve,
                    "episode_index_range": ((summary_adapt[adapt_p] or {}).get(
                        "per_window", {}).get(str(window), {}) or {}).get(
                            "episode_index_range"),
                },
                "post": _cell(p_rows),
                "episode_indices": {"zero": sorted(z_idx), "adapt": sorted(a_idx),
                                    "post": sorted(p_idx)},
                "episode_indices_pairwise_disjoint": bool(
                    not (z_idx & a_idx) and not (z_idx & p_idx) and not (a_idx & p_idx)),
                "episode_index_ranges": {
                    "zero": [min(z_idx), max(z_idx) + 1],
                    "adapt": [min(a_idx), max(a_idx) + 1],
                    "post": [min(p_idx), max(p_idx) + 1]},
                "ckpt_chain": {
                    "zero_ckpt_sha256": ((summary_zero[zero_p] or {}).get("ckpt") or {})
                                        .get(str(window), {}).get("sha256"),
                    "adapt_in_sha256": ((summary_adapt[adapt_p] or {}).get(
                        "ckpt_in") or {}).get(str(window), {}).get("sha256"),
                    "adapt_out_sha256": ((summary_adapt[adapt_p] or {}).get(
                        "ckpt_out") or {}).get(str(window), {}).get("sha256"),
                    "post_ckpt_sha256": ((summary_post[post_p] or {}).get("ckpt") or {})
                                        .get(str(window), {}).get("sha256")},
                "rng_streams": {
                    "zero": ((summary_zero[zero_p] or {}).get("rng_streams") or {})
                            .get(str(window)),
                    "adapt": ((summary_adapt[adapt_p] or {}).get("rng_streams") or {})
                             .get(str(window)),
                    "post": ((summary_post[post_p] or {}).get("rng_streams") or {})
                            .get(str(window))},
            }
            cell["ckpt_chain_ok"] = bool(
                cell["ckpt_chain"]["adapt_in_sha256"]
                == cell["ckpt_chain"]["zero_ckpt_sha256"]
                and cell["ckpt_chain"]["post_ckpt_sha256"]
                == cell["ckpt_chain"]["adapt_out_sha256"])
            cells.append(cell)
            curves[f"s{seed}_w{window}"] = curve

    zero_all = [row for rows in zero.values() for row in rows
                if row.get("kind") == "episode"]
    post_all = [row for rows in post.values() for row in rows
                if row.get("kind") == "episode"]
    adapt_all = [row for rows in adapt.values() for row in rows
                 if row.get("kind") == "episode"]

    def group(rows: Sequence[dict[str, Any]], windows: Sequence[int]) -> dict[str, Any]:
        chosen = [row for row in rows if int(row["window"]) in tuple(windows)]
        out = stats_of(chosen)
        out["windows"] = list(windows)
        return out

    zero_pooled = stats_of(zero_all)
    post_pooled = stats_of(post_all)
    zero_pooled["counts"] = {"survived": zero_pooled["survived"],
                             "failed": zero_pooled["n"] - zero_pooled["survived"]}
    post_pooled["counts"] = {"survived": post_pooled["survived"],
                             "failed": post_pooled["n"] - post_pooled["survived"]}

    pooled_curve = []
    for block_index in range(ADAPT_EPISODES // BLOCK):
        entries = [entry for curve in curves.values() for entry in curve
                   if int(entry["block"]) == block_index]
        if not entries:
            continue
        entropies = [float(entry["entropy_mean"]) for entry in entries
                     if entry.get("entropy_mean") is not None]
        pooled_curve.append({
            "block": block_index, "cells": len(entries),
            "episodes": sum(int(entry["n"]) for entry in entries),
            "mean_return": round(statistics.fmean(
                [float(entry["mean_return"]) for entry in entries]), 4),
            "mean_survived": round(statistics.fmean(
                [float(entry["survived"]) for entry in entries]), 4),
            "mean_success_rate": round(statistics.fmean(
                [float(entry["success_rate"]) for entry in entries]), 6),
            "mean_entropy": round(statistics.fmean(entropies), 6)
            if entropies else None})

    integrity = {"files": {}}
    for path in sorted(list(zero) + list(adapt) + list(post)):
        rows = (zero | adapt | post)[path]
        integrity["files"][str(path)] = {
            "sha256": sha256_file(path), "lines": len(rows),
            "episodes": sum(1 for row in rows if row.get("kind") == "episode"),
            "blocks": sum(1 for row in rows if row.get("kind") == "block"),
            "bytes": path.stat().st_size}
    integrity["episode_indices_all_disjoint"] = bool(
        all(cell["episode_indices_pairwise_disjoint"] for cell in cells))
    integrity["ckpt_chain_all_ok"] = bool(all(cell["ckpt_chain_ok"] for cell in cells))
    integrity["episodes"] = {"zero": len(zero_all), "adapt": len(adapt_all),
                             "post": len(post_all)}
    integrity["updates_total"] = sum(
        int((summary or {}).get("updates_total") or 0)
        for summary in summary_adapt.values())

    payload = {
        "schema": SCHEMA_DIAG, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v7.1.0/PREREGISTRATION_ADAPT_001.md §2",
        "analysis_scope": ("descriptive only: counts, rates, means, medians and "
                           "the adaptation curve.  No p-value, no test statistic, "
                           "no significance claim is computed here; prereg §2's "
                           "P1/P2/P3 tests belong to the analysis pass."),
        "protocol": {
            "windows": list(DEV_WINDOWS), "weak_windows": list(WEAK_WINDOWS),
            "strong_windows": list(STRONG_WINDOWS), "seeds": [0, 1, 2],
            "episodes_per_block": {"zero": ZERO_EPISODES, "adapt": ADAPT_EPISODES,
                                   "post": POST_EPISODES},
            "decisions_cap": DECISIONS, "decision_frames": DECISION_FRAMES,
            "temperature": TEMPERATURE,
            "episode_offsets": (
                (next(iter(summary_adapt.values())) or {}).get("episode_offsets")
                if summary_adapt else None)},
        "pooled": {
            "zero": zero_pooled, "post": post_pooled,
            "descriptive_difference": {
                "survived": post_pooled["survived"] - zero_pooled["survived"],
                "n": post_pooled["n"] - zero_pooled["n"],
                "success_rate_pp": (None if zero_pooled["success_rate"] is None
                                    or post_pooled["success_rate"] is None else
                                    round(100.0 * (post_pooled["success_rate"]
                                                   - zero_pooled["success_rate"]), 4)),
                "mean_return": (None if zero_pooled["return_decisions"]["mean"] is None
                                or post_pooled["return_decisions"]["mean"] is None
                                else round(post_pooled["return_decisions"]["mean"]
                                           - zero_pooled["return_decisions"]["mean"], 4)),
                "note": "arithmetic difference only, not a test"}},
        "weak_windows": {
            "zero": group(zero_all, WEAK_WINDOWS),
            "post": group(post_all, WEAK_WINDOWS),
            "adapt": group(adapt_all, WEAK_WINDOWS)},
        "strong_windows": {
            "zero": group(zero_all, STRONG_WINDOWS),
            "post": group(post_all, STRONG_WINDOWS),
            "adapt": group(adapt_all, STRONG_WINDOWS)},
        "per_cell": cells,
        "adapt_curves": {"per_cell": curves, "pooled_by_block": pooled_curve},
        "raw_counts_side_by_side": {
            "cells": [{
                "seed": cell["seed"], "window": cell["window"],
                "zero": {"survived": cell["zero"]["survived"],
                         "n": cell["zero"]["n"],
                         "success_rate": cell["zero"]["success_rate"]},
                "post": {"survived": cell["post"]["survived"],
                         "n": cell["post"]["n"],
                         "success_rate": cell["post"]["success_rate"]},
                "delta_survived": cell["post"]["survived"] - cell["zero"]["survived"],
                "delta_success_rate_pp": (None if cell["zero"]["success_rate"] is None
                                          or cell["post"]["success_rate"] is None
                                          else round(100.0 * (
                                              cell["post"]["success_rate"]
                                              - cell["zero"]["success_rate"]), 4)),
            } for cell in cells],
            "pooled": {"zero": zero_pooled["counts"],
                       "post": post_pooled["counts"],
                       "delta_survived": post_pooled["survived"]
                       - zero_pooled["survived"]}},
        "integrity": integrity,
        "deviations": [],
    }
    write_json(out, payload)
    log(f"diagnostics: zero {zero_pooled['survived']}/{zero_pooled['n']} "
        f"({zero_pooled['success_rate']}), post {post_pooled['survived']}/"
        f"{post_pooled['n']} ({post_pooled['success_rate']}) -> {out}")
    return 0


# --------------------------------------------------------------------------- #
# mode: control-report (two controls outside prereg §1's three blocks)
# --------------------------------------------------------------------------- #
_REPRO_FIELDS = ("window", "episode", "survived", "return_decisions",
                 "first_death_offset", "decisions_executed", "frames")


def _index_by_episode(rows: Sequence[dict[str, Any]]) -> dict[tuple[int, int],
                                                              dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        if row.get("kind") != "episode":
            continue
        out[(int(row["window"]), int(row["episode"]))] = row
    return out


def mode_control_report(args: argparse.Namespace) -> int:
    """Two controls that are **not** part of prereg §1's three blocks.

    ``repro``   the zero block re-run with byte-identical arguments (same ckpt,
                same stream, same episode indices).  Every episode's outcome
                must be identical, which shows the evaluation path itself is
                deterministic — so a difference between blocks cannot be an
                artefact of the harness.
    ``frozen``  the post block's protocol (its stream, its episode indices
                [300, 400)) run with the **frozen** round2.pt instead of the
                adapted checkpoint.  If this reproduces the zero block's level,
                the post block's drop cannot be blamed on the protocol.
    """

    root = pathlib.Path(args.work_dir)
    out = pathlib.Path(args.out) if args.out else root / "control_checks.json"

    def load(path: pathlib.Path) -> list[dict[str, Any]]:
        return load_jsonl(path) if path.is_file() else []

    payload: dict[str, Any] = {
        "schema": SCHEMA_CONTROL, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v7.1.0/PREREGISTRATION_ADAPT_001.md §1",
        "note": ("controls only: neither run belongs to prereg §1's three blocks, "
                 "so neither is pooled into any zero/post number"),
        "reproducibility": {}, "post_protocol_control": {}, "errors": []}

    for seed in (0, 1, 2):
        published = _index_by_episode(load(root / "zero" / f"eval_zero_seed{seed}.jsonl"))
        repeat = _index_by_episode(load(root / "repro" / f"eval_zero_seed{seed}.jsonl"))
        row: dict[str, Any] = {"episodes_published": len(published),
                               "episodes_repeated": len(repeat)}
        if not published or not repeat:
            row["status"] = "missing"
            payload["reproducibility"][str(seed)] = row
            payload["errors"].append(f"repro seed {seed}: a file is missing")
            continue
        if set(published) != set(repeat):
            row["status"] = "episode set differs"
            row["missing_in_repeat"] = sorted(set(published) - set(repeat))[:10]
            row["extra_in_repeat"] = sorted(set(repeat) - set(published))[:10]
            payload["errors"].append(f"repro seed {seed}: episode sets differ")
        else:
            differing = []
            for key in sorted(published):
                if any(published[key].get(field) != repeat[key].get(field)
                       for field in _REPRO_FIELDS):
                    differing.append({"cell": list(key),
                                      "published": {f: published[key].get(f)
                                                    for f in _REPRO_FIELDS},
                                      "repeat": {f: repeat[key].get(f)
                                                 for f in _REPRO_FIELDS}})
            row["episodes_compared"] = len(published)
            row["episodes_identical"] = len(published) - len(differing)
            row["episodes_differing"] = len(differing)
            row["first_differences"] = differing[:5]
            row["fields_compared"] = list(_REPRO_FIELDS)
            row["status"] = "identical" if not differing else "differs"
        payload["reproducibility"][str(seed)] = row

    for seed in (0, 1, 2):
        zero_rows = [row for row in load(root / "zero" / f"eval_zero_seed{seed}.jsonl")
                     if row.get("kind") == "episode"]
        post_rows = [row for row in load(root / "post" / f"eval_post_seed{seed}.jsonl")
                     if row.get("kind") == "episode"]
        control_rows = [row for row in
                        load(root / "control" / f"eval_postfrozen_seed{seed}.jsonl")
                        if row.get("kind") == "episode"]
        if not (zero_rows and post_rows and control_rows):
            payload["errors"].append(f"post-protocol control seed {seed}: missing")
            payload["post_protocol_control"][str(seed)] = {"status": "missing"}
            continue
        payload["post_protocol_control"][str(seed)] = {
            "status": "complete",
            "zero_block": stats_of(zero_rows),
            "post_block": stats_of(post_rows),
            "post_protocol_with_frozen_ckpt": stats_of(control_rows),
            "episode_index_range": [int(control_rows[0]["episode"]),
                                    int(control_rows[-1]["episode"]) + 1],
            "stream_seed": (control_rows[0].get("rng_stream") or {}).get("seed")}

    payload["all_reproducible"] = bool(
        all(payload["reproducibility"].get(str(seed), {}).get("status") == "identical"
            for seed in (0, 1, 2)))
    payload["version"] = args.tag or None
    payload["clean"] = not payload["errors"]
    write_json(out, payload)
    for seed in (0, 1, 2):
        row = payload["reproducibility"].get(str(seed), {})
        control = payload["post_protocol_control"].get(str(seed), {})
        log(f"control seed {seed}: repro={row.get('status')} "
            f"({row.get('episodes_identical')}/{row.get('episodes_compared')}) "
            f"frozen-post-protocol="
            f"{(control.get('post_protocol_with_frozen_ckpt') or {}).get('survived')}"
            f"/{(control.get('post_protocol_with_frozen_ckpt') or {}).get('n')} "
            f"vs adapt-post="
            f"{(control.get('post_block') or {}).get('survived')}"
            f"/{(control.get('post_block') or {}).get('n')}")
    log(f"control report -> {out}")
    return 0 if payload["clean"] and payload["all_reproducible"] else 7


# --------------------------------------------------------------------------- #
# mode: process-audit (own engine processes still alive)
# --------------------------------------------------------------------------- #
def mode_process_audit(args: argparse.Namespace) -> int:
    needle = str(args.data_dir_filter)
    out = pathlib.Path(args.out) if args.out else WORK / "process_residue.json"
    proc = subprocess.run(["pgrep", "-af", args.engine_name],
                          capture_output=True, text=True)
    lines = [line for line in proc.stdout.splitlines() if needle in line]
    payload = {
        "schema": SCHEMA_PROC, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md / this round's checklist: 0 engine processes of "
                        "this round may survive its own run"),
        "engine_name": args.engine_name, "data_dir_filter": needle,
        "pgrep_returncode": proc.returncode,
        "processes_total_by_engine_name":
            len([line for line in proc.stdout.splitlines() if line.strip()]),
        "matching": len(lines), "lines": lines,
    }
    payload["all_pass"] = bool(payload["matching"] == 0)
    write_json(out, payload)
    log(f"process-audit: {payload['matching']} own engine process(es) alive -> {out}")
    return 0 if payload["all_pass"] else 6


# --------------------------------------------------------------------------- #
# mode: manifest
# --------------------------------------------------------------------------- #
def mode_manifest(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.dir)
    if not root.is_dir():
        raise AdaptError(f"not a directory: {root}")
    out = pathlib.Path(args.out) if args.out else root / "manifest.json"
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root)).replace("\\", "/")
        if path.resolve() == out.resolve():
            continue                    # a manifest cannot contain its own hash
        files[rel] = {"sha256": sha256_file(path),
                      "bytes": path.stat().st_size}
    payload = {"schema": SCHEMA_MANIFEST, "producer": PRODUCER,
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "root": str(root), "file_count": len(files),
               "excludes": str(out.relative_to(root)).replace("\\", "/"),
               "total_bytes": sum(v["bytes"] for v in files.values()),
               "files": files}
    write_json(out, payload)
    log(f"manifest: {len(files)} files, {payload['total_bytes']} bytes -> {out}")
    return 0


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v7.1.0 ADAPT-001: label-free online adaptation on the four "
                    "dev windows (prereg ADAPT_001)")
    parser.add_argument("--mode", required=True,
                        choices=("eval", "adapt", "assert-ckpt", "diagnostics",
                                 "process-audit", "manifest", "selftest",
                                 "control-report"))
    parser.add_argument("--stage", default="zero", choices=("zero", "post"),
                        help="eval only: which block of prereg §1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--windows", default="11,12,17,18")
    parser.add_argument("--episodes", type=int, default=0,
                        help="eval/adapt: 0 picks the block's frozen budget")
    parser.add_argument("--adapt-budget", type=int, default=ADAPT_EPISODES,
                        help="the budget the adaptation block actually ran; it "
                             "fixes the three blocks' episode index ranges")
    parser.add_argument("--decisions", type=int, default=DECISIONS)
    parser.add_argument("--decision-frames", type=int, default=DECISION_FRAMES)
    parser.add_argument("--ckpt", default="", help="eval: one ckpt for every window")
    parser.add_argument("--ckpt-dir", default="",
                        help="eval post: <dir>/w{window}.pt")
    parser.add_argument("--ckpt-in", default="", help="adapt: the frozen round2.pt")
    parser.add_argument("--ckpt-out-dir", default="",
                        help="adapt: <dir>/seed{k}/w{window}.pt")
    parser.add_argument("--phase", default="start", choices=("start", "final"),
                        help="assert-ckpt only")
    parser.add_argument("--engine", default=ENGINE_DEFAULT)
    parser.add_argument("--engine-name", default="th08-modern")
    parser.add_argument("--data-source", default=DATA_SOURCE_DEFAULT)
    parser.add_argument("--data-dir-filter", default=str(WORK))
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--dir", default="", help="manifest only")
    parser.add_argument("--out", default="")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    engine_mode = args.mode in ("eval", "adapt")
    if engine_mode:
        m450().prepare_env()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tag = args.tag or f"{args.mode}-{stamp}"
        args.tag = tag
        log_dir = pathlib.Path(args.work_dir) / "logs" / tag
        log_dir.mkdir(parents=True, exist_ok=True)
        _LOG_FH = (log_dir / "run.log").open("a", encoding="utf-8")
        m450()._LOG_FH = _LOG_FH
        m432()._LOG_FH = _LOG_FH
        if args.episodes == 0:
            args.episodes = (ZERO_EPISODES if args.stage == "zero"
                             else POST_EPISODES) if args.mode == "eval" \
                else ADAPT_EPISODES
        if args.mode == "adapt" and not args.ckpt_out_dir:
            args.ckpt_out_dir = str(pathlib.Path(args.work_dir) / "ckpt")
        log(f"mode={args.mode} stage={args.stage} seed={args.seed} "
            f"windows={args.windows} episodes={args.episodes} "
            f"adapt_budget={args.adapt_budget}")
        log(f"engine={args.engine} data_source={args.data_source}")

    try:
        if args.mode == "eval":
            return mode_eval(args)
        if args.mode == "adapt":
            return mode_adapt(args)
        if args.mode == "assert-ckpt":
            return mode_assert(args)
        if args.mode == "diagnostics":
            return mode_diagnostics(args)
        if args.mode == "control-report":
            return mode_control_report(args)
        if args.mode == "process-audit":
            return mode_process_audit(args)
        if args.mode == "manifest":
            return mode_manifest(args)
        return mode_selftest(args)
    except AdaptError as exc:
        log(f"FAILED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
