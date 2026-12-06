"""W1 live probe runner: three decisions on a real TH08 practice stage.

This is the first thing in v3.8.0 that touches the game.  It is deliberately
small and it refuses to pretend:

* ``--dry-run`` validates the paths and prints the plan **without** starting
  anything; it is the only mode that has been exercised so far;
* a failed launch or a failed decision still writes an evidence file with
  ``passed=false`` and the reason, so a bad run is documented instead of retried
  until it looks good;
* the output directory must be new: a rerun is a new numbered directory.

    python tools/rl/v380_live_probe.py --dry-run
    python tools/rl/v380_live_probe.py --out <new-dir> --practice-stage 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEMPLATE = ROOT / "third_party/th08/build/play"
FENCE_TEMPLATE = ROOT / "third_party/th08/build_fence"


class ConstantActor:
    """Hold a fixed action; the probe checks plumbing, not behaviour."""

    def __init__(self, action: int = 0) -> None:
        self.action = int(action)

    def initial_hidden(self):
        return None

    def act(self, observation, hidden, context=None):
        return self.action, 0.0, 0.0, None

    def value(self, observation, hidden, context=None) -> float:
        return 0.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def plan(args) -> dict:
    exe = TEMPLATE / "th08.exe"
    return {
        "template": str(TEMPLATE.relative_to(ROOT)),
        "templateExe": str(exe.relative_to(ROOT)) if exe.is_file() else None,
        "templateExeSha256": sha256(exe) if exe.is_file() else None,
        "fenceTemplatePresent": FENCE_TEMPLATE.is_dir(),
        "runDir": str(Path(args.run_dir)),
        "out": str(Path(args.out)),
        "difficulty": args.difficulty,
        "practiceStage": args.practice_stage,
        "decisions": args.decisions,
        "framesPerDecision": args.frames,
        "action": args.action,
        "templateExists": exe.is_file(),
        "outExists": Path(args.out).exists(),
    }


def difficulty_value(name: str) -> int:
    from touhou_rl import spec

    table = {
        "easy": spec.EASY,
        "normal": spec.NORMAL,
        "hard": spec.HARD,
        "lunatic": spec.LUNATIC,
        "extra": spec.EXTRA,
    }
    if name not in table:
        raise SystemExit(f"unknown difficulty {name!r}; choose from {sorted(table)}")
    return table[name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-live-probe", description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "Document/Update/Alpha/v3.8.0/evidence/live-probe-v1"))
    parser.add_argument("--run-dir", default=str(ROOT / "third_party/th08/build/rl/v380-probe"))
    parser.add_argument("--practice-stage", type=int, default=1)
    parser.add_argument(
        "--difficulty",
        default="normal",
        choices=("easy", "normal", "hard", "lunatic", "extra"),
        help="G1 starts on Normal (see 回放事件候选 §4.2); recorded in the evidence",
    )
    parser.add_argument("--decisions", type=int, default=3)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--action", type=int, default=0, help="0 = hold")
    parser.add_argument(
        "--warmup-decisions",
        type=int,
        default=400,
        help=(
            "maximum hold-only decisions before recording; stops early once the "
            "player leaves the stage-entry invulnerability"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    description = plan(args)
    if args.dry_run:
        print(json.dumps({"mode": "dry-run", **description}, indent=2))
        return 0 if description["templateExists"] and not description["outExists"] else 2
    if description["outExists"]:
        print(f"refusing to reuse {args.out}; choose a new directory", file=sys.stderr)
        return 2
    if not description["templateExists"]:
        print(f"missing template exe under {TEMPLATE}", file=sys.stderr)
        return 2

    from touhou_rl.env import EnvConfig, Th08Env
    from touhou_rl.v380.driver import ProtocolAbort, run_episode
    from touhou_rl.v380.live import LiveAdapter
    from touhou_rl.v380.protocol import build_record, evaluate_probe
    from touhou_rl.v380.rollout import RolloutRecorder

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    evidence: dict = {"mode": "live", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), **description}
    records: list[dict] = []
    env = None
    error: str | None = None
    try:
        config = EnvConfig(
            template_dir=TEMPLATE,
            run_dir=Path(args.run_dir),
            difficulty=difficulty_value(args.difficulty),
            practice_stage=args.practice_stage,
            frameskip=args.frames,
            reset_mode="relaunch",
        )
        env = Th08Env(config)
        adapter = LiveAdapter(env)
        recorder = RolloutRecorder()
        actor = ConstantActor(args.action)
        observation, frame = adapter.reset()
        warmup_states: list[int] = []
        warmup_stop = "budget"
        try:
            for _ in range(max(0, args.warmup_decisions)):
                warm = adapter.step(args.action, args.frames)
                warmup_states.append(int(warm.info.get("player_state", -1)))
                observation = warm.next_observation
                frame = warm.next_frame
                if warmup_states[-1] == 0:
                    warmup_stop = "alive"
                    break
                if warm.termination.value != "none":
                    warmup_stop = f"ended:{warm.termination.value}"
                    break
        except Exception as exc:  # noqa: BLE001
            error = f"warmup failed: {type(exc).__name__}: {exc}"
            summary = None
        else:
            try:
                summary = run_episode(
                    actor,
                    adapter,
                    recorder,
                    decisions=args.decisions,
                    frames_per_decision=args.frames,
                    start=(observation, frame),
                )
            except ProtocolAbort as exc:
                error = f"ProtocolAbort: {exc}"
                summary = None
        evidence["warmup"] = {
            "decisions": len(warmup_states),
            "frames": len(warmup_states) * args.frames,
            "statesSeen": sorted(set(warmup_states)),
            "stoppedBecause": warmup_stop,
            "endFrame": frame,
        }
        for step in recorder.steps():
            assert step.result is not None
            state = step.result.info.get("state", {})
            player_state = step.result.info.get("player_state", state.get("player_state", -1))
            records.append(
                build_record(
                    step=step,
                    result=step.result,
                    action=step.action,
                    requested_frames=args.frames,
                    player_state=int(player_state),
                )
            )
        evidence["episode"] = None if summary is None else {
            "episode": summary.episode,
            "decisions": summary.decisions,
            "frames": summary.frames,
            "termination": summary.termination.value,
            "startFrame": summary.start_frame,
            "endFrame": summary.end_frame,
        }
        evidence["adapterHistory"] = adapter.history
        evidence["clientSize"] = getattr(env.session, "client_size", None) if env.session else None
        evidence["bootSeconds"] = getattr(env.session, "boot_seconds", None) if env.session else None
    except Exception as exc:  # noqa: BLE001 - a failed launch is a result
        import traceback

        error = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass

    if error:
        evidence["error"] = error
    evidence["records"] = records
    verdict = evaluate_probe(records)
    if error and verdict.passed:
        # Records looked fine but the run reported an error: do not call it a pass.
        verdict.passed = False
        verdict.notes.append(f"run reported an error: {error}")
    evidence["verdict"] = verdict.as_dict()
    evidence["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    destination = out / "probe.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(evidence, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"out": str(destination), "verdict": evidence["verdict"]}, indent=2))
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
