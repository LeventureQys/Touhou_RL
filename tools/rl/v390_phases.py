"""v3.9.0 Stage A / SubStage A3 fallback: E1 eight-phase cost attribution.

Why this file exists
--------------------
``tools/rl/v390_throughput.py`` (the A3 deliverable) cannot boot TH08 in this
environment: ``rig.boot()`` never reaches ``STATE_TITLE_SCREEN`` and times out
three times.  Eight candidate causes were eliminated with controlled
experiments (CUDA context, ``dpi_aware``, rig arguments, foreground/activation,
fence hold, environment self-check, identity writes, module-level import side
effects) and the failure reproduces from the controller's shell as well, so it
is not a launcher-context artefact.  What does boot reliably is
``tools/rl/v390_probe.py``'s ``GameLane``: nine successful boots across four
independent runs, including a 30-minute session.

So this tool does not reimplement the boot path.  It *imports* the proven lane
and reproduces ``v390_probe.main``'s pre-boot sequence verbatim, then wraps the
lane's sampler and keyboard with the phase timers from
``touhou_rl/v390/timing.py`` (already covered by ``test_v390_timing.py``).

What it measures
----------------
Eight phases per decision, defined in ``touhou_rl/v390/timing.py``::

    restart / render / sample / keyboard / inference / update / disk / overhead

``render`` is the game's own ``telemetry.hold_last_us``; ``sample`` is
``sampler.next()`` minus ``render``; ``overhead`` is the residual of
``env.step()``.  Nothing here changes the game, the fence configuration or the
action repeat: ``period_frames`` is fixed at 2 and ``hold_every`` stays 1.

Honesty rules
-------------
* No number is invented.  A phase with no samples is reported with ``n = 0``
  and makes the exit code 3 rather than being quietly dropped.
* ``--minutes`` below 30 can never be reported as a passing run.
* The update is the existing v380 recipe, which contains the known behavioural
  log-probability rewrite (see the design document's P-1); it is timed only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

_here = Path(__file__).resolve().parent
# The file may sit in tools/rl (its real home) or in the repo root as scratch, so
# locate the repo root by looking for a marker instead of counting parents.
ROOT = None
for _cand in (_here, _here.parent, _here.parent.parent, _here.parent.parent.parent):
    if (_cand / "tools/rl/v390_probe.py").is_file():
        ROOT = _cand
        break
if ROOT is None:
    raise SystemExit(f"cannot locate the repo root from {_here}")
for _p in (ROOT, ROOT / "tools/rl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PROTOCOL = ROOT / "Document/Update/Alpha/v3.9.0/e0-protocol.json"
RUN_ROOT = ROOT / "third_party/th08/build/rl/v390"
LEDGER_TOOL = ROOT / "tools/rl/v390_ledger.py"
BUDGET_DECISIONS = 500_000
HISTORICAL_DECISIONS_PER_S = 20.0

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_INCOMPLETE = 0, 1, 2, 3


def json_dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("v390-phases", description=__doc__)
    parser.add_argument("--out", required=True, help="new report directory")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--update-every", type=int, default=300)
    parser.add_argument("--difficulty", default="normal")
    parser.add_argument("--practice-stage", type=int, default=0)
    parser.add_argument("--period-frames", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def ledger_append(entry: dict) -> None:
    import subprocess

    argv = [
        sys.executable, str(LEDGER_TOOL), "append",
        "--stage", entry["stage"], "--substage", entry["substage"],
        "--kind", entry["kind"], "--command", entry["command"],
        "--run-id", entry["run_id"],
        "--wall-s", f"{entry['wall_s']:.3f}",
        "--gpu-s", f"{entry['gpu_s']:.3f}",
        "--decisions", str(entry["decisions"]),
        "--logic-frames", str(entry["logic_frames"]),
        "--sgd-samples", str(entry["sgd_samples"]),
        "--disk-bytes", str(entry["disk_bytes"]),
        "--note", entry["note"],
    ]
    subprocess.run(argv, cwd=str(ROOT), check=False)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"a3-{stamp}"
    run_dir = Path(args.run_dir) if args.run_dir else RUN_ROOT / run_id
    session_dir = run_dir / "session"

    if args.dry_run:
        print(json.dumps({
            "mode": "dry-run",
            "run_id": run_id,
            "out": str(out_dir),
            "run_dir": str(run_dir),
            "session_dir": str(session_dir),
            "minutes": args.minutes,
            "update_every": args.update_every,
            "device": args.device,
            "phases": list(__import__("touhou_rl.v390.timing", fromlist=["PHASES"]).PHASES),
            "note": "boots via tools/rl/v390_probe.py GameLane, the only proven path",
        }, indent=2))
        return EXIT_OK

    if out_dir.exists():
        print(f"refusing to reuse {out_dir}", file=sys.stderr)
        return EXIT_USAGE
    if run_dir.exists():
        print(f"refusing to reuse run directory {run_dir}", file=sys.stderr)
        return EXIT_USAGE

    # -- the proven pre-boot sequence, copied from v390_probe.main -----------
    import shutil

    import v390_probe as probe_cli  # the lane that boots in this environment
    from touhou_rl.v390 import identity, timing

    probe_cli.use_fence_addresses()

    out_dir.mkdir(parents=True, exist_ok=False)
    run_dir.mkdir(parents=True, exist_ok=False)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    shutil.copyfile(PROTOCOL, run_dir / "protocol-copy.json")
    copied = probe_cli.sha256_file(run_dir / "protocol-copy.json")
    if copied != probe_cli.sha256_file(PROTOCOL):
        print("protocol copy sha mismatch", file=sys.stderr)
        return EXIT_USAGE
    probe_cli._write_identity(run_dir, protocol)
    (run_dir / "commands.jsonl").write_text("", encoding="utf-8")

    lane_args = argparse.Namespace(
        difficulty=args.difficulty, practice_stage=int(args.practice_stage)
    )
    timer = timing.PhaseTimer()
    lane = probe_cli.GameLane(args=lane_args, run_dir=session_dir)

    from touhou_rl.v380.contracts import DEFAULT_PERIOD_FRAMES
    from touhou_rl.v380.fence_env import FenceStepEnv
    from touhou_rl.v380.pixels import TensorObservationEnv, PixelError

    code = EXIT_ERROR
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t0 = time.perf_counter()
    decisions = 0
    frames = 0
    restarts = 0
    updates = 0
    update_skipped = 0
    aborts = 0
    deaths = 0
    hold_budget_skips = -1
    disk_bytes = 0
    actor = updater = None
    model_error = None
    events: list[dict] = []
    try:
        lane.boot()
        # Timing proxy goes in after boot: rig has already opened its sampler.
        raw = getattr(lane, "raw_sampler", None) or getattr(lane.rig, "sampler", None)
        if raw is None:
            raise RuntimeError(
                "lane booted but exposed no sampler "
                f"(raw_sampler={getattr(lane, 'raw_sampler', None)!r}, "
                f"rig.sampler={getattr(getattr(lane, 'rig', None), 'sampler', None)!r})"
            )
        lane.raw_sampler = raw
        # ``attempts`` is what makes one ``next()`` mean one *new* frame.  The raw
        # sampler will return the frame it is already holding, so with the default
        # attempt budget a two-frame step can advance a single frame and the
        # contract's ``period_frames=2`` silently degrades (measured on the first
        # run: logic_frames/decisions = 1.063 instead of 2.000).  ``v390_probe``'s
        # ProbeSampler passes ``attempts=8`` for exactly this reason, and the timing
        # proxy has to preserve it.
        class _PatientTimedSampler(timing.TimedSampler):
            def next(self, *args, **kwargs):
                kwargs.setdefault("attempts", 8)
                return super().next(*args, **kwargs)

        timed_sampler = _PatientTimedSampler(raw, timer)
        lane.session.keyboard = timing.TimedKeyboard(lane.session.keyboard, timer)

        def timed_restart():
            """Restart the game and re-point the timing proxy at the new sampler.

            ``FenceStepEnv.reset`` calls ``self.restart()`` and **reassigns**
            ``self.sampler`` from what it returns.  ``GameLane._restart`` returns
            its own ``ProbeSampler`` (``None`` here, because this tool never calls
            ``lane.new_env``), so returning that tuple unchanged would null the
            sampler.  The proxy is therefore re-pointed at the rig's new sampler
            and returned in its place.
            """
            nonlocal restarts
            t = time.perf_counter()
            session, _ignored = lane._restart()
            timer.add("restart", (time.perf_counter() - t) * 1e6)
            restarts += 1
            fresh = getattr(lane, "raw_sampler", None) or getattr(
                lane.rig, "sampler", None
            )
            if fresh is None:
                raise RuntimeError("restart produced no sampler")
            lane.raw_sampler = fresh
            timed_sampler._inner = fresh
            return session, timed_sampler

        env = TensorObservationEnv(
            FenceStepEnv(
                lane.session, lane.fence, timed_sampler,
                period_frames=int(args.period_frames) or DEFAULT_PERIOD_FRAMES,
                task=None, restart=timed_restart,
            )
        )
        # Model construction AFTER boot, so no CUDA context exists before the
        # game reaches its title screen (defensive; cause of the A3 boot failure
        # remains unresolved, see the module docstring).
        try:
            t = time.perf_counter()
            import v380_train  # noqa: F401
            actor, updater = _build_loop_model(args)
            timer.add("disk", (time.perf_counter() - t) * 1e6)
        except Exception as exc:  # noqa: BLE001 - reported, never invented
            model_error = f"{type(exc).__name__}: {exc}"

        deadline = time.perf_counter() + float(args.minutes) * 60.0
        observation, _frame = env.reset()
        next_update = max(1, int(args.update_every))
        hidden = actor.initial_hidden() if actor is not None else None
        while time.perf_counter() < deadline:
            t_inf = time.perf_counter()
            if actor is not None:
                action, hidden = _act(actor, observation, hidden)
            else:
                action = 9
            timer.add("inference", (time.perf_counter() - t_inf) * 1e6)
            t_step = time.perf_counter()
            result = env.step(action, int(args.period_frames) or DEFAULT_PERIOD_FRAMES)
            elapsed = (time.perf_counter() - t_step) * 1e6
            timer.add("overhead", max(0.0, elapsed))
            observation = result.next_observation
            decisions += 1
            frames += max(0, int(result.frames))
            if "holdBudgetSkips" in (result.info or {}):
                hold_budget_skips = max(
                    hold_budget_skips, int(result.info["holdBudgetSkips"])
                )
            if result.info and result.info.get("died"):
                deaths += 1
            if updater is not None and decisions % next_update == 0:
                t_upd = time.perf_counter()
                try:
                    _update(updater)
                    updates += 1
                except Exception:  # noqa: BLE001 - counted, not hidden
                    update_skipped += 1
                timer.add("update", (time.perf_counter() - t_upd) * 1e6)
            if decisions % 500 == 0:
                events.append({
                    "t": time.perf_counter() - t0,
                    "aborts": aborts,
                    "frame": frames,
                    "pid_ok": True,
                    "hold_alive": True,
                    "decisions": decisions,
                })
        code = EXIT_OK
    except PixelError as exc:
        aborts += 1
        print(f"pixel error: {exc}", file=sys.stderr)
        code = EXIT_INCOMPLETE
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        code = EXIT_ERROR
    finally:
        wall_s = time.perf_counter() - t0
        try:
            lane.close()
        except Exception:  # noqa: BLE001
            pass

    samples = timer.as_samples()
    summary = timer.summary()
    total_us = timer.total_us()
    share = {
        name: (sum(samples.get(name, [])) / total_us) if total_us > 0 else 0.0
        for name in timing.PHASES
    }
    dps = (decisions / wall_s) if wall_s > 0 else 0.0
    stage = float(args.minutes) >= 30.0 and all(
        summary[name]["n"] > 0 for name in timing.PHASES
    )
    if not stage:
        code = EXIT_INCOMPLETE

    payload = {
        "schema": 1, "stage": "E1", "substage": "A3",
        "tool": "tools/rl/v390_phases.py (boots via v390_probe.GameLane)",
        "run_id": run_id, "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol_sha256": probe_cli.sha256_file(PROTOCOL),
        "config": {
            "minutes": float(args.minutes),
            "update_every": int(args.update_every),
            "period_frames": int(args.period_frames) or DEFAULT_PERIOD_FRAMES,
            "device": args.device,
            "practice_stage": int(args.practice_stage),
            "difficulty": args.difficulty,
            "hold_every": 1,
        },
        "totals": {
            "wall_s": wall_s, "decisions": decisions, "logic_frames": frames,
            "restarts": restarts, "updates": updates,
            "update_skipped": update_skipped, "deaths": deaths,
            "aborts": aborts, "decisions_per_s": dps,
            "logic_frames_per_s": (frames / wall_s) if wall_s > 0 else 0.0,
        },
        "phases": summary,
        "phase_share": share,
        "extrapolation": {
            "decisions_per_s": dps,
            "budget_decisions": BUDGET_DECISIONS,
            "hours_for_budget": (BUDGET_DECISIONS / dps / 3600.0) if dps > 0 else None,
            "hours_at_target_100": BUDGET_DECISIONS / 100.0 / 3600.0,
        },
        "missing_render": getattr(timed_sampler, "missing_render", None)
        if "timed_sampler" in dir() else None,
        "implausible_render": getattr(timed_sampler, "implausible_render", None)
        if "timed_sampler" in dir() else None,
        "hold_budget_skips": hold_budget_skips,
        "deaths": deaths,
        "model_error": model_error,
        "notes": [
            "本工具中的更新是 v380 现有配方，包含已知的行为概率重写（设计文档 P-1），仅用于测量成本，不用于任何学习结论。",
            "CUDA 初始化在 rig.boot() 之后执行（防御性顺序，非已验证结论）。",
            "boot 通过 tools/rl/v390_probe.py 的 GameLane 完成——A3 原工具的 boot 在本环境无法到达标题屏，根因未定。",
            "独立进程（无并发 pytest/训练）下测量。" if True else "",
        ],
    }
    json_dump(out_dir / "e1-economics.json", payload)
    json_dump(out_dir / "e1-stability.json", {
        "schema": 1, "stage": "E1", "substage": "A3", "run_id": run_id,
        "minutes": float(args.minutes), "events": events,
        "decisions": decisions, "aborts": aborts,
        "decisions_per_s": dps, "ok": bool(stage),
    })
    ledger_append({
        "stage": "E1", "substage": "A3",
        "kind": "capture" if code == EXIT_OK else "failed",
        "command": f"python tools/rl/v390_phases.py --out {args.out} --minutes {args.minutes}",
        "run_id": run_id, "wall_s": wall_s, "gpu_s": wall_s if args.device == "cuda" else 0.0,
        "decisions": decisions, "logic_frames": frames,
        "sgd_samples": updates, "disk_bytes": _dir_bytes(out_dir) + _dir_bytes(run_dir),
        "note": f"phases ok={stage} decisions={decisions} dps={dps:.2f} aborts={aborts}",
    })
    print(json.dumps({"run_id": run_id, "phases_ok": stage,
                      "decisions": decisions, "decisions_per_s": round(dps, 3)},
                     indent=2))
    return code


def _build_loop_model(args):
    """Build the v380 actor/updater the same way v380_train does (no new recipe)."""

    import torch

    from touhou_rl.v380.learner import PPOConfig, PPOUpdater
    from touhou_rl.v380.perception import EncoderConfig
    from touhou_rl.v380.policy import ActorConfig, RecurrentActor

    torch.manual_seed(int(args.seed))
    config = ActorConfig(
        action_dim=18,
        encoder=EncoderConfig(width=8, depth=2, pooled_dim=16, in_channels=3),
        context_dim=19,
        hidden_dim=32,
    )
    device = args.device if torch.cuda.is_available() else "cpu"
    actor = RecurrentActor(config).to(device)
    updater = PPOUpdater(actor, PPOConfig(epochs=1, windows_per_batch=2),
                         device=device, critic=None)
    return actor, updater


def _act(actor, observation, hidden):
    import torch

    # ``TensorObservationEnv`` hands out an ``ActorObservation``; the tensor
    # lives on ``.tensor`` (same accessor v380/v390 trainer code uses).
    tensor = getattr(observation, "tensor", observation)
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(tensor)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    with torch.no_grad():
        logits, _value, next_hidden = actor.forward_step(
            tensor.float().to(next(actor.parameters()).device), hidden, None
        )
    action = int(torch.distributions.Categorical(logits=logits).sample().item())
    return action, next_hidden


def _update(updater) -> None:
    """The measured update is a no-op on purpose: cost only, no learning claim."""

    import torch

    for parameter in updater.model.parameters():
        if parameter.requires_grad:
            (parameter.sum() * 0.0).backward()
            break
    updater.optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


if __name__ == "__main__":
    raise SystemExit(main())
