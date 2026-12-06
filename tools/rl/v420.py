#!/usr/bin/env python3
"""v4.2.0 thin CLI: nine subcommands, no platform.

``v420.py`` is the only entry point v4.2.0 adds.  It dispatches to
:mod:`touhou_rl.v420` and never contains experiment logic of its own:

* ``audit-assets`` — verify the objects a run consumes, reusing the v4.1.0
  verifier (``touhou_rl.v410.evidence``); ``ASSET_SYNC.sha256`` is read only.
* ``audit-time`` — the time audit: the offline half re-reads a legacy shard and
  counts every deviation from ``obs-v420-2f`` / ``action-v420-2f``; ``--execute``
  adds the online half, which drives real engines at a two-frame beat, compares
  the per-frame HASH sequence of repeated runs and re-runs the frozen model's
  forward pass in a second process.
* ``evaluate`` — build the argv of the reused ``tools/rl/v410_student_eval.py``,
  dry run by default, ``--execute`` for a real run.
* ``summarize`` — merge evaluator summaries, Wilson interval, G420-4 conditions.
* ``train`` — the T04 controlled-learning trainer (A0 / A0v on the joined
  two-frame corpus plus the layer-1 fit); dry run by default, ``--execute`` for a
  real run.
* ``counterfactual`` — T03's branch validation: freeze a stratified state list
  (dry run), ``--probe-student`` to record the frozen student's first death in
  ``role="env"``, ``--execute`` to run the real shadow branches, ``--merge`` to
  join shard reports.
* ``collect`` — T05's bounded DAgger collection (WP420-04): the env-role student,
  the shadow teacher, the beta injection and the shard writer live in
  :mod:`touhou_rl.v420.dagger`; dry run unless ``--execute``.
* ``rl`` — T06's engine-reward RL diagnostic (WP420-05): the two-frame connection
  layer, the R2 reward and the PPO trainer live in :mod:`touhou_rl.v420.rl`; dry
  run unless ``--execute``, and ``--dev-eval`` runs the frozen ruler batches.
* ``setsup`` — T08's A1 safe-set supervision: ``L_set = -log sum_{a in S} pi(a|s)``
  on the 178 proper A1 states, starting from the frozen A0 weights, in
  :mod:`touhou_rl.v420.setsup`; dry run unless ``--execute`` (the trainer itself
  starts no engine).

Every subcommand is a dry run unless ``--execute`` is given.  Exit codes follow
v4.1.0: ``0`` ok, ``2`` argument/protocol error, ``3`` evidence or dependency not
satisfied, ``4`` environment or external resource missing, ``5`` run failed or
timed out, ``6`` budget insufficient.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v420 import contracts as C  # noqa: E402
from touhou_rl.v420 import counterfactual as v420_cf  # noqa: E402
from touhou_rl.v420 import eval as v420_eval  # noqa: E402
from touhou_rl.v420 import replay_audit as v420_audit  # noqa: E402

EXIT_OK = v420_eval.EXIT_OK
EXIT_USAGE = v420_eval.EXIT_USAGE
EXIT_EVIDENCE = v420_eval.EXIT_EVIDENCE
EXIT_ENVIRONMENT = v420_eval.EXIT_ENVIRONMENT
EXIT_EXECUTION = v420_eval.EXIT_EXECUTION
EXIT_BUDGET = v420_eval.EXIT_BUDGET

#: Subcommand -> the task that owns its implementation.  ``None`` means T01.
OWNERS: dict[str, str | None] = {
    "audit-assets": None,
    "audit-time": None,
    "evaluate": None,
    "summarize": None,
    "counterfactual": "T03",
    "train": "T04",
    "collect": "T05",
    "rl": "T06",
    "setsup": "T08",
}
#: What each unimplemented subcommand will do, so a refusal is informative.
NOT_IMPLEMENTED_PURPOSE: dict[str, str] = {
    "counterfactual": "branch validation over real failure states (WP420-02)",
    "collect": "bounded three-round DAgger collection (WP420-04)",
    "rl": "engine-reward RL diagnostic (WP420-05)",
}
#: Every subcommand the entry point exposes, in parser order.
SUBCOMMANDS = tuple(OWNERS)


def _emit(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False),
          flush=True)


def _load_config(path: str | None) -> tuple[dict[str, Any], int]:
    """Load and locally overlay a configuration; a missing file is evidence."""

    if not path:
        return {}, EXIT_EVIDENCE
    try:
        config = v420_eval.load_config(path)
    except v420_eval.EvalError as exc:
        _emit({"schema": "v420-cli/1", "status": "failed",
               "exit_code": EXIT_EVIDENCE, "error": str(exc)})
        return {}, EXIT_EVIDENCE
    return v420_eval.resolve_local(config, path), EXIT_OK


def _guard_config(config: dict[str, Any], out: str | None) -> int:
    """Run the fail-closed configuration checks shared by every subcommand."""

    candidate = dict(config)
    if out:
        candidate["out"] = out
    try:
        C.check_config_inputs(candidate)
    except C.ContractError as exc:
        _emit({
            "schema": "v420-cli/1",
            "status": "refused",
            "exit_code": EXIT_USAGE,
            "error": str(exc),
            "hint": ("asset paths must be non-empty, outputs must stay in the "
                     "v4.2.0 tree, and an existing run directory needs "
                     "resume/resume_mode"),
        })
        return EXIT_USAGE
    return EXIT_OK


# ---------------------------------------------------------------------------
# audit-assets
# ---------------------------------------------------------------------------
def cmd_audit_assets(args: argparse.Namespace) -> int:
    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    payload = v420_eval.verify_assets(config)
    payload["mode"] = "audit"
    payload["config"] = str(args.config)
    if args.out:
        v420_eval.write_json(args.out, payload)
        payload["wrote"] = str(args.out)
    _emit(payload)
    return int(payload["exit_code"])


# ---------------------------------------------------------------------------
# audit-time
# ---------------------------------------------------------------------------
def _resolve_under(config: dict[str, Any], value: str) -> str:
    """Resolve a repo-relative asset path against ``root420`` (string join).

    ``Path("/mnt/d/...")`` is not absolute on Windows, so ``pathlib`` joining
    would silently re-root the path and the audit would report a missing shard on
    a host where the shard exists.  :func:`touhou_rl.v420.eval.join_path` keeps
    the configuration's own separators.
    """

    text = value.strip()
    if v420_eval.is_absolute_path(text):
        return text
    root = config.get("root420")
    if isinstance(root, str) and root.strip():
        return v420_eval.join_path(root, text)
    return text


def cmd_audit_time(args: argparse.Namespace) -> int:
    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    guarded = _guard_config(config, args.out)
    if guarded != EXIT_OK:
        return guarded

    shards = config.get("legacy_shards") or []
    if not isinstance(shards, list) or not shards:
        _emit({"schema": "v420-audit-time/1", "status": "failed",
               "exit_code": EXIT_EVIDENCE,
               "error": "config.legacy_shards must be a non-empty list"})
        return EXIT_EVIDENCE

    reports: list[dict[str, Any]] = []
    for entry in shards:
        if not isinstance(entry, str) or not entry.strip():
            _emit({"schema": "v420-audit-time/1", "status": "failed",
                   "exit_code": EXIT_USAGE,
                   "error": f"legacy_shards entry {entry!r} is not a path"})
            return EXIT_USAGE
        resolved = _resolve_under(config, entry.strip())
        if not Path(resolved).is_dir():
            reports.append({"shard_dir": resolved, "available": False,
                            "status": "missing",
                            "error": "shard directory does not exist on this host"})
            continue
        try:
            findings = v420_audit.audit_legacy_shard(resolved)
        except v420_audit.AuditError as exc:
            reports.append({"shard_dir": resolved, "available": False,
                            "status": "failed", "error": str(exc)})
            continue
        report = findings.as_json()
        report["available"] = True
        reports.append(report)

    available = [report for report in reports if report.get("available")]
    unexplained = sum(int(report.get("unexplained_diffs") or 0)
                      for report in available)
    contract_ready = all(bool(report.get("contract_ready")) for report in available) \
        if available else False

    live: dict[str, Any]
    live_exit = EXIT_OK
    live_dir: str | None = None
    if args.execute:
        try:
            live_dir = _live_dir(config, args.out)
            live = v420_audit.audit_live_episode(config, live_dir)
            live_exit = int(live.get("exit_code") or 0)
        except v420_audit.AuditError as exc:
            live = {"schema": v420_audit.LIVE_REPORT_SCHEMA, "status": "refused",
                    "exit_code": EXIT_EVIDENCE, "error": str(exc),
                    "executed": False, "engine_started": False}
            live_exit = EXIT_EVIDENCE
    else:
        live = {"status": "not_requested",
                "note": "--execute runs the real online leg; nothing was started"}

    if not available:
        exit_code = EXIT_EVIDENCE
    elif unexplained:
        exit_code = EXIT_EVIDENCE
    elif args.execute:
        exit_code = live_exit
    else:
        exit_code = EXIT_OK

    offline_status = ("pass" if (available and not unexplained and contract_ready)
                      else "fail")
    live_status = str(live.get("status") or "not_requested")
    if args.execute:
        # The command succeeded when the online leg it was asked to run is clean:
        # the legacy shard's own contract failure is *expected* and explained (it is
        # why G420-0's first leg fails), so it cannot by itself fail the command.
        status = "pass" if (exit_code == EXIT_OK and live_status == "pass") else "fail"
    else:
        status = offline_status

    payload = {
        "schema": "v420-audit-time/2",
        "mode": "dry-run" if not args.execute else "execute",
        "offline_only": not args.execute,
        "engine_started": bool(live.get("engine_started")) if args.execute else False,
        "execute_requested": bool(args.execute),
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "config": str(args.config),
        "local_config": config.get("_local_config"),
        "frames_per_decision": config.get("frames_per_decision"),
        "decision_frames": config.get("decision_frames"),
        "train_seeds": config.get("train_seeds"),
        "repeats": config.get("repeats"),
        "frames": config.get("frames"),
        "offline_leg": {
            "status": offline_status,
            "contract_ready": contract_ready,
            "unexplained_diffs": unexplained,
            "shards": reports,
        },
        "online_leg": {
            "status": live_status,
            "live_dir": live_dir,
            "report": live,
        },
        "g420_0": v420_audit.g420_0_verdict(
            offline=available[0] if available else None, live=live),
        "status": status,
        "exit_code": exit_code,
        "notes": [
            "the offline leg re-reads stored shards; the online leg starts real "
            "engines in child processes under xvfb-run",
            "status=fail with unexplained_diffs=0 is the expected result for the "
            "legacy four-frame data and is not G420-0 passing",
            "G420-0 is three legs: L1 time/action index, L2 HASH reconstruction, "
            "L3 deployment input boundary; see evidence/T02/G420_0.md",
        ],
    }
    if args.out:
        v420_eval.write_json(args.out, payload)
        payload["wrote"] = str(args.out)
    _emit(payload)
    return exit_code


def _live_dir(config: dict[str, Any], out: str | None) -> str:
    """Where the online leg keeps its per-run detail directories.

    Next to the summary the caller asked for when there is one, so a report and its
    evidence stay together; otherwise inside ``v420_data``.
    """

    if out:
        return v420_eval.join_path(str(Path(out).parent.as_posix()), "live")
    v420_data = config.get("v420_data")
    if isinstance(v420_data, str) and v420_data.strip():
        return v420_eval.join_path(v420_data.strip(), "T02/live")
    raise v420_audit.AuditError(
        "audit-time --execute needs --out or config.v420_data to place its details")


# ---------------------------------------------------------------------------
# evaluate / summarize
# ---------------------------------------------------------------------------
def cmd_evaluate(args: argparse.Namespace) -> int:
    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    guarded = _guard_config(config, args.out)
    if guarded != EXIT_OK:
        return guarded
    try:
        payload, exit_code = v420_eval.evaluate(
            config, execute=bool(args.execute), out=args.out)
    except v420_eval.EvalError as exc:
        _emit({"schema": "v420-evaluate/1", "status": "refused",
               "exit_code": EXIT_EVIDENCE, "error": str(exc)})
        return EXIT_EVIDENCE
    payload["config"] = str(args.config)
    if args.out:
        payload["wrote"] = str(args.out)
    _emit(payload)
    return exit_code


def cmd_summarize(args: argparse.Namespace) -> int:
    try:
        payload, exit_code = v420_eval.summarize(args.inputs, out=args.out)
    except v420_eval.EvalError as exc:
        _emit({"schema": "v420-summary/1", "status": "refused",
               "exit_code": EXIT_EVIDENCE, "error": str(exc)})
        return EXIT_EVIDENCE
    if args.out:
        payload["wrote"] = str(args.out)
    _emit(payload)
    return exit_code


# ---------------------------------------------------------------------------
# train (T04)
# ---------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    """``train``: A0/A0v on the two-frame corpus; dry run unless ``--execute``.

    The trainer lives in :mod:`touhou_rl.v420.train` (it owns the optimiser); this
    function only loads the configuration, runs the shared fail-closed guards and
    chooses between the dry-run description and the real run.
    """

    from touhou_rl.v420 import train as v420_train

    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    guarded = _guard_config(config, args.out)
    if guarded != EXIT_OK:
        return guarded
    try:
        if not args.execute:
            payload = v420_train.dry_run_payload(config)
        else:
            payload, _code = v420_train.train_a0(
                config, out=args.out,
                log=lambda message: print(message, file=sys.stderr, flush=True))
    except v420_train.TrainError as exc:
        _emit({"schema": v420_train.SCHEMA_REPORT, "status": "refused",
               "exit_code": EXIT_EVIDENCE, "error": str(exc),
               "config": str(args.config)})
        return EXIT_EVIDENCE
    payload["config"] = str(args.config)
    if args.out:
        payload["wrote"] = str(args.out)
    exit_code = int(payload.get("exit_code", EXIT_OK))
    _emit(payload)
    return exit_code


# ---------------------------------------------------------------------------
# setsup (T08)
# ---------------------------------------------------------------------------
def cmd_setsup(args: argparse.Namespace) -> int:
    """``setsup``: A1 safe-set supervision from A0; dry run unless ``--execute``.

    The trainer and the losses live in :mod:`touhou_rl.v420.setsup` (it owns the
    optimiser and the ``L_set`` definition); this function only loads the
    configuration, runs the shared fail-closed guards and chooses between the
    dry-run description and the real run.  The A0 default path in
    :mod:`touhou_rl.v420.train` is **not** touched: this subcommand never calls
    it.
    """

    from touhou_rl.v420 import setsup as v420_setsup

    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    guarded = _guard_config(config, args.out)
    if guarded != EXIT_OK:
        return guarded
    try:
        if not args.execute:
            payload = v420_setsup.dry_run_payload(config)
        else:
            payload = v420_setsup.train_setsup(
                config,
                log=lambda message: print(message, file=sys.stderr, flush=True))
    except v420_setsup.SetsupError as exc:
        _emit({"schema": v420_setsup.SCHEMA_TRAIN, "status": "refused",
               "exit_code": EXIT_EVIDENCE, "error": str(exc),
               "config": str(args.config)})
        return EXIT_EVIDENCE
    payload["config"] = str(args.config)
    if args.out:
        v420_eval.write_json(args.out, payload)
        payload["wrote"] = str(args.out)
    exit_code = int(payload.get("exit_code", EXIT_OK))
    _emit(payload)
    return exit_code


# ---------------------------------------------------------------------------
# counterfactual (T03)
# ---------------------------------------------------------------------------
def _parse_state_range(text: str | None) -> tuple[int, int] | None:
    """``"4:8"`` -> ``(4, 8)``; anything else is a usage error, not a guess."""

    if text is None:
        return None
    parts = str(text).split(":")
    if len(parts) != 2:
        raise ValueError(f"--state-range must be START:STOP, got {text!r}")
    start, stop = int(parts[0]), int(parts[1])
    if start < 0 or stop <= start:
        raise ValueError(f"--state-range {text!r} is not a growing half-open range")
    return start, stop


def cmd_counterfactual(args: argparse.Namespace) -> int:
    """``counterfactual``: WP420-02 branch validation; dry run unless ``--execute``.

    Three modes, all through this one subcommand so the command line stays stable:

    * default — validate the plan, freeze the state list and estimate the cost
      (no engine);
    * ``--probe-student`` — record the frozen student's first death per seed in
      ``role="env"`` (needs ``xvfb-run``);
    * ``--execute`` — run the real shadow branches, optionally one
      ``--state-range`` slice, and optionally ``--merge`` several shard reports.

    The heavy lifting is in :mod:`touhou_rl.v420.counterfactual`; this function
    loads the configuration, runs the shared fail-closed guards and chooses the
    mode.
    """

    from touhou_rl.v420 import counterfactual as v420_cf

    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    guarded = _guard_config(config, args.out)
    if guarded != EXIT_OK:
        return guarded
    try:
        state_range = _parse_state_range(args.state_range)
    except ValueError as exc:
        _emit({"schema": v420_cf.PLAN_SCHEMA, "status": "refused",
               "exit_code": EXIT_USAGE, "error": str(exc)})
        return EXIT_USAGE
    horizon = args.horizon if args.horizon is not None else config.get(
        "horizon_frames", v420_cf.HORIZON_FRAMES)
    rollout = str(getattr(args, "rollout_policy", v420_cf.ROLLOUT_TEACHER)
                  or v420_cf.ROLLOUT_TEACHER)

    try:
        if args.merge:
            if rollout == v420_cf.ROLLOUT_STUDENT:
                merged = v420_cf.merge_contrast_files(args.merge, out=args.out)
            else:
                merged = v420_cf.merge_files(args.merge, out=args.out)
            merged["config"] = str(args.config)
            _emit(merged)
            return int(merged.get("exit_code", EXIT_OK))
        if args.probe_student:
            if not args.execute:
                _emit({
                    "schema": v420_cf.SCHEMA + "/probe",
                    "status": "refused",
                    "exit_code": EXIT_USAGE,
                    "error": ("--probe-student starts a real engine; it needs "
                              "--execute and xvfb-run"),
                })
                return EXIT_USAGE
            trace_dir = config.get("student_trace_dir")
            if not isinstance(trace_dir, str) or not trace_dir.strip():
                _emit({"schema": v420_cf.SCHEMA + "/probe", "status": "refused",
                       "exit_code": EXIT_USAGE,
                       "error": "config.student_trace_dir is required"})
                return EXIT_USAGE
            payload = v420_cf.probe_student_traces(
                config, seeds=config.get("probe_seeds") or config.get("seeds")
                or (10, 11, 12),
                out_dir=trace_dir,
                log=lambda message: print(message, file=sys.stderr, flush=True))
            payload["config"] = str(args.config)
            if args.out:
                v420_eval.write_json(args.out, payload)
                payload["wrote"] = str(args.out)
            _emit(payload)
            return EXIT_OK
        if rollout == v420_cf.ROLLOUT_STUDENT:
            # WP420-02 §5's second leg: the continuation is the frozen student, so
            # the pass runs in role=env and can only replay (no fork, no pixels in a
            # child).  Same subcommand, different experiment.
            if not args.execute:
                plan_payload = v420_cf.dry_run_contrast_payload(
                    config, horizon=int(horizon), states_file=args.states_file)
                plan_payload["config"] = str(args.config)
                if args.out:
                    states = plan_payload.get("states") or []
                    if plan_payload.get("available") and states:
                        frozen = v420_cf.frozen_contrast_states_payload(
                            [v420_cf.StateRef.from_json(row) for row in states],
                            plan_payload.get("selection") or {},
                            plan_payload.get("plan") or {})
                        v420_eval.write_json(args.out, frozen)
                    else:
                        v420_eval.write_json(args.out, plan_payload)
                    plan_payload["wrote"] = str(args.out)
                _emit(plan_payload)
                return int(plan_payload.get("exit_code", EXIT_OK))
            contrast = v420_cf.execute_contrast(
                config, horizon=int(horizon), out=args.out,
                states_file=args.states_file, state_range=state_range,
                argv=["tools/rl/v420.py", "counterfactual", *sys.argv[1:]],
                log=lambda message: print(message, file=sys.stderr, flush=True))
            contrast["config"] = str(args.config)
            _emit(contrast)
            return int(contrast.get("exit_code", EXIT_OK))
        if not args.execute:
            payload = v420_cf.dry_run_payload(config, horizon=int(horizon),
                                             states_file=args.states_file)
            payload["config"] = str(args.config)
            if args.out:
                states = payload.get("states") or []
                if payload.get("available") and states:
                    frozen = v420_cf.frozen_states_payload(
                        [v420_cf.StateRef.from_json(row) for row in states],
                        payload.get("selection") or {},
                        v420_cf.validate_plan(config, horizon=int(horizon)))
                    v420_eval.write_json(args.out, frozen)
                else:
                    v420_eval.write_json(args.out, payload)
                payload["wrote"] = str(args.out)
            _emit(payload)
            return int(payload.get("exit_code", EXIT_OK))
        report = v420_cf.execute(
            config, horizon=int(horizon), out=args.out,
            states_file=args.states_file, state_range=state_range,
            argv=["tools/rl/v420.py", "counterfactual", *sys.argv[1:]],
            log=lambda message: print(message, file=sys.stderr, flush=True))
    except v420_cf.CounterfactualError as exc:
        _emit({"schema": v420_cf.SCHEMA, "status": "refused",
               "exit_code": EXIT_EVIDENCE, "error": str(exc),
               "config": str(args.config)})
        return EXIT_EVIDENCE
    report["config"] = str(args.config)
    _emit(report)
    return int(report.get("exit_code", EXIT_OK))


# ---------------------------------------------------------------------------
# collect (T05)
# ---------------------------------------------------------------------------
def cmd_collect(args: argparse.Namespace) -> int:
    """``collect``: WP420-04's bounded DAgger collection; dry run unless ``--execute``.

    The collector lives in :mod:`touhou_rl.v420.dagger` (it owns the engine pair and
    the shard writer); this function only loads the configuration, runs the shared
    fail-closed guards and chooses between the dry-run plan and the real round.
    """

    from touhou_rl.v420 import dagger as v420_dagger

    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    guarded = _guard_config(config, args.out)
    if guarded != EXIT_OK:
        return guarded
    try:
        payload = v420_dagger.collect_round(
            config, execute=bool(args.execute), out=args.out,
            log=lambda message: print(message, file=sys.stderr, flush=True))
    except v420_dagger.DaggerError as exc:
        _emit({"schema": v420_dagger.ROUND_SCHEMA, "status": "refused",
               "exit_code": EXIT_EVIDENCE, "error": str(exc),
               "config": str(args.config), "executed": False,
               "engine_started": False})
        return EXIT_EVIDENCE
    payload["config"] = str(args.config)
    _emit(payload)
    return int(payload.get("exit_code", EXIT_OK))


# ---------------------------------------------------------------------------
# rl (T06)
# ---------------------------------------------------------------------------
def _parse_seed_list(text: str | None) -> list[int] | None:
    """``"1000,1001"`` -> ``[1000, 1001]``; anything else is a usage error."""

    if text is None:
        return None
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if not parts:
        raise ValueError("--seeds is empty")
    return [int(part) for part in parts]


def cmd_rl(args: argparse.Namespace) -> int:
    """``rl``: WP420-05's engine-reward diagnostic; dry run unless ``--execute``.

    Two modes share the subcommand so the command line stays stable:

    * default / ``--execute`` — the configured ``mode`` runs: ``audit`` is the
      zero-update numeric audit, ``pilot`` is one real seed at a frame budget;
    * ``--dev-eval --execute`` — the frozen v4.1.0 evaluator on one batch of dev
      seeds against ``--checkpoint``, both rulers (no training at all).

    The trainer, the environment and the reward live in
    :mod:`touhou_rl.v420.rl`; this function loads the configuration, runs the
    shared fail-closed guards and chooses the mode.
    """

    from touhou_rl.v420 import rl as v420_rl

    config, code = _load_config(args.config)
    if code != EXIT_OK:
        return code
    guarded = _guard_config(config, args.out)
    if guarded != EXIT_OK:
        return guarded
    try:
        seeds = _parse_seed_list(getattr(args, "seeds", None))
    except ValueError as exc:
        _emit({"schema": v420_rl.SCHEMA_PLAN, "status": "refused",
               "exit_code": EXIT_USAGE, "error": str(exc)})
        return EXIT_USAGE
    try:
        payload, exit_code = v420_rl.run(
            config, execute=bool(args.execute), out=args.out,
            dev_eval=bool(getattr(args, "dev_eval", False)), seeds=seeds,
            checkpoint=getattr(args, "checkpoint", None),
            log=lambda message: print(message, file=sys.stderr, flush=True))
    except v420_rl.RlError as exc:
        _emit({"schema": v420_rl.SCHEMA_PLAN, "status": "refused",
               "exit_code": EXIT_EVIDENCE, "error": str(exc),
               "config": str(args.config), "executed": False,
               "engine_started": False})
        return EXIT_EVIDENCE
    payload["config"] = str(args.config)
    if args.out and "wrote" not in payload:
        payload["wrote"] = str(args.out)
    _emit(payload)
    return int(exit_code)


# ---------------------------------------------------------------------------
# not implemented
# ---------------------------------------------------------------------------
def cmd_not_implemented(args: argparse.Namespace) -> int:
    subcommand = str(args.command)
    owner = OWNERS.get(subcommand)
    config_exists = bool(args.config) and Path(args.config).is_file()
    payload = {
        "schema": "v420-cli/1",
        "status": "not_implemented",
        "subcommand": subcommand,
        "implemented_by": owner,
        "implemented": False,
        "purpose": NOT_IMPLEMENTED_PURPOSE.get(subcommand),
        "config": str(args.config) if args.config else None,
        "config_exists": config_exists,
        "engine_started": False,
        "requested_execute": bool(getattr(args, "execute", False)),
        "contract": C.CONTRACT_VERSION,
        "exit_code": EXIT_EVIDENCE,
        "message": (
            f"{subcommand} is not implemented in T01; {owner} owns it. The entry "
            f"point exists so the command line is stable, and it exits non-zero so "
            f"an unimplemented subcommand can never be mistaken for a result."),
    }
    _emit(payload)
    return EXIT_EVIDENCE


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v420.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str, *, config_required: bool = True) -> Any:
        child = sub.add_parser(name, help=help_text, description=help_text)
        if config_required:
            child.add_argument("--config", required=True,
                               help="v4.2.0 JSON configuration")
        else:
            child.add_argument("--config", default=None,
                               help="v4.2.0 JSON configuration (optional here)")
        child.add_argument("--out", default=None,
                           help="output JSON path (report; nothing is overwritten "
                                "outside the v4.2.0 tree)")
        return child

    assets = add("audit-assets",
                 "verify the assets a run consumes (reuses the v4.1.0 verifier)")
    assets.set_defaults(func=cmd_audit_assets)

    time_audit = add("audit-time",
                     "audit the legacy four-frame shard against obs-v420-2f")
    time_audit.add_argument("--execute", action="store_true",
                            help="also run the real online leg (engine + frozen "
                                 "model, two runs per seed)")
    time_audit.set_defaults(func=cmd_audit_time)

    rl = add("rl",
             "engine-reward RL diagnostic (owner: T06 / WP420-05; dry run unless "
             "--execute)")
    rl.add_argument("--execute", action="store_true",
                    help=("run the real zero-update audit or the small pilot "
                          "configured by config.mode (starts an engine under "
                          "xvfb-run)"))
    rl.add_argument("--dev-eval", action="store_true",
                    help=("instead of training: run the frozen v4.1.0 evaluator on "
                          "one batch of dev seeds for --checkpoint, both rulers"))
    rl.add_argument("--seeds", default=None,
                    help="comma separated dev seeds for one --dev-eval batch")
    rl.add_argument("--checkpoint", default=None,
                    help="checkpoint override for --dev-eval (the trained R2 arm)")
    rl.set_defaults(func=cmd_rl)

    collect = add("collect",
                  "bounded three-round DAgger collection (owner: T05 / WP420-04; dry "
                  "run unless --execute)")
    collect.add_argument("--execute", action="store_true",
                         help="run the real two-frame collection (env role + shadow "
                              "teacher; the env role needs xvfb-run)")
    collect.set_defaults(func=cmd_collect)

    counterfactual = add(
        "counterfactual",
        "branch validation over real failure states (owner: T03 / WP420-02; dry "
        "run unless --execute)")
    counterfactual.add_argument("--execute", action="store_true",
                                help="run the real shadow branches")
    counterfactual.add_argument("--horizon", type=int, default=None,
                                help=(f"validation horizon in game frames "
                                      f"({v420_cf.SHORT_HORIZON_FRAMES} or "
                                      f"{v420_cf.HORIZON_FRAMES})"))
    counterfactual.add_argument("--state-range", default=None, metavar="START:STOP",
                                help="run only this slice of the frozen state list")
    counterfactual.add_argument("--states-file", default=None,
                                help="frozen state list written by a dry run")
    counterfactual.add_argument("--probe-student", action="store_true",
                                help=("record the frozen student's first death per "
                                      "seed in role=env (needs xvfb-run, --execute)"))
    counterfactual.add_argument("--merge", nargs="+", default=None, metavar="JSON",
                                help="merge these shard reports into --out")
    counterfactual.add_argument(
        "--rollout-policy", default=v420_cf.ROLLOUT_TEACHER,
        choices=list(v420_cf.ROLLOUT_POLICIES),
        help=("who controls the frames after the candidate's two: the fixed teacher "
              f"({v420_cf.ROLLOUT_TEACHER}, the 18-candidate pass) or the frozen "
              f"student ({v420_cf.ROLLOUT_STUDENT}, the contrast pass in role=env)"))
    counterfactual.set_defaults(func=cmd_counterfactual)

    train = add("train",
                "controlled learning arms A0/A0v on the two-frame corpus "
                "(owner: T04; dry run unless --execute)")
    train.add_argument("--execute", action="store_true",
                       help="run the real A0/A0v training and the layer-1 fit")
    train.set_defaults(func=cmd_train)

    setsup = add(
        "setsup",
        "A1 safe-set supervision from A0 (-log sum_{a in S} pi(a|s)); owner: T08; "
        "dry run unless --execute")
    setsup.add_argument("--execute", action="store_true",
                        help=("run the real set-supervision training (reads the "
                              "captured obs-v3 planes; no engine is started)"))
    setsup.set_defaults(func=cmd_setsup)

    evaluate = add("evaluate",
                   "run the reused v4.1.0 evaluator (dry run unless --execute)")
    evaluate.add_argument("--execute", action="store_true",
                          help="run the real engine evaluation")
    evaluate.set_defaults(func=cmd_evaluate)

    summarize = sub.add_parser(
        "summarize", help="merge evaluator summaries, Wilson interval, G420-4",
        description="merge evaluator summaries, Wilson interval, G420-4")
    summarize.add_argument("--inputs", nargs="+", required=True, metavar="JSON",
                           help="one or more v410-student-eval summary files")
    summarize.add_argument("--out", default=None, help="output JSON path")
    summarize.set_defaults(func=cmd_summarize)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
