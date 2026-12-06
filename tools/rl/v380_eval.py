"""Evaluate fixed policies on the same live event, so a number finally compares.

Until this tool existed every live run was an engineering check: it proved a
frame arrived, not that anything played better than anything else.  This one runs
one declared event with one declared policy and records what happened.

    python tools/rl/v380_eval.py --out <new> --policy hold   --episodes 2 --decisions 200
    python tools/rl/v380_eval.py --out <new> --policy random --episodes 2 --decisions 200
    python tools/rl/v380_eval.py --out <new> --policy greedy --checkpoint <actor.pt>

The three arms are the *baseline* for any later claim.  A trained checkpoint that
does not beat "hold" on this event has not demonstrated anything, whatever its
offline numbers say.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FENCE_ADDRESSES = ROOT / "third_party/th08/build_fence/frame-fence-addresses.json"


def use_fence_addresses() -> None:
    """Point the reader at the fence build's table -- only for the fence path.

    ``touhou_rl.spec`` reads ``TH08_ADDRESS_FILE`` once, at import.  The
    deployment path runs the normal build, whose addresses are the canonical
    constants, so setting the table there would make every read land in the wrong
    place.  Hence this is a function called per mode, not module-level code.
    """
    if FENCE_ADDRESSES.is_file():
        os.environ.setdefault("TH08_ADDRESS_FILE", str(FENCE_ADDRESSES))


def _difficulty_value(name: str) -> int:
    from touhou_rl import spec

    table = {
        "easy": spec.EASY,
        "normal": spec.NORMAL,
        "hard": spec.HARD,
        "lunatic": spec.LUNATIC,
        "extra": spec.EXTRA,
    }
    if name not in table:
        raise SystemExit(f"unknown difficulty {name!r}")
    return table[name]


class HoldActor:
    """Never move; the game's own shooting does the rest."""

    def __init__(self, action: int = 0) -> None:
        self.action = int(action)

    def initial_hidden(self):
        return None

    def act(self, observation, hidden, context=None):
        return self.action, 0.0, 0.0, None

    def value(self, observation, hidden, context=None) -> float:
        return 0.0


class RandomActor:
    """Uniform over the 18 candidates; the ablation that must be beaten."""

    def __init__(self, seed: int = 0) -> None:
        import torch

        self.generator = torch.Generator().manual_seed(int(seed))

    def initial_hidden(self):
        return None

    def act(self, observation, hidden, context=None):
        import torch

        action = int(
            torch.randint(0, 18, (1,), generator=self.generator).item()
        )
        return action, 0.0, 0.0, None

    def value(self, observation, hidden, context=None) -> float:
        return 0.0


class GreedyActor:
    """Deterministic argmax readout of a recurrent actor checkpoint."""

    def __init__(self, model) -> None:
        self.model = model

    def initial_hidden(self):
        return self.model.initial_hidden()

    @staticmethod
    def _context(context, dtype):
        import torch

        if context is None:
            return None
        return torch.as_tensor(list(context), dtype=dtype).unsqueeze(0)

    def _batched(self, observation):
        device = next(self.model.parameters()).device
        if observation.ndim == 3:
            observation = observation.unsqueeze(0)
        return observation.to(device=device, dtype=__import__("torch").float32)

    def act(self, observation, hidden, context=None):
        import torch

        observation = self._batched(observation)
        with torch.no_grad():
            logits, value, next_hidden = self.model.forward_step(
                observation, hidden, self._context(context, observation.dtype)
            )
            action = int(logits.argmax(-1)[0])
            log_prob = float(torch.log_softmax(logits, -1)[0, action])
            return action, log_prob, float(value[0]), next_hidden

    def value(self, observation, hidden, context=None) -> float:
        import torch

        observation = self._batched(observation)
        with torch.no_grad():
            _logits, value, _next = self.model.forward_step(
                observation, hidden, self._context(context, observation.dtype)
            )
            return float(value[0])


def build_actor(args):
    if args.policy == "hold":
        return HoldActor(0)
    if args.policy == "random":
        return RandomActor(seed=args.seed)
    from touhou_rl.v380.checkpoint import load_actor

    model, metadata = load_actor(Path(args.checkpoint), map_location="cpu")
    print(json.dumps({"checkpointStateSha256": metadata.get("stateSha256")}))
    if args.policy == "sample":
        # The checkpoint's own sampling distribution.  Greedy argmax of a
        # near-uniform policy collapses to one constant action, which is *not*
        # the policy that was trained; this arm measures the policy itself.
        return model
    return GreedyActor(model)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-eval", description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--policy",
        required=True,
        choices=("hold", "random", "greedy", "sample"),
        help="sample = the checkpoint's own distribution, not argmax",
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--decisions", type=int, default=200)
    parser.add_argument("--period-frames", type=int, default=2)
    parser.add_argument("--difficulty", default="normal")
    parser.add_argument("--practice-stage", type=int, default=1)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="a death does not end the episode (same rule as --continuous training)",
    )
    parser.add_argument("--run-dir", default=str(ROOT / "third_party/th08/build/rl/v380-eval"))
    parser.add_argument("--hold-max-us", type=int, default=250_000)
    parser.add_argument("--min-stage-frames", type=int, default=400)
    parser.add_argument("--wait-alive", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-fence",
        action="store_true",
        help="deployment path: the normal build at normal speed, no frame fence "
        "(the plan's confirmation step for any fence-measured gain)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.policy in ("greedy", "sample") and not args.checkpoint:
        parser.error("--checkpoint is required for --policy greedy/sample")
    if not args.no_fence:
        # Only the fence build has a shifted address table; the deployment path
        # runs the canonical image and must read the canonical constants.
        use_fence_addresses()
    out = Path(args.out)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "out": str(out),
                    "outExists": out.exists(),
                    "policy": args.policy,
                    "episodes": args.episodes,
                    "decisions": args.decisions,
                    "event": {
                        "stage": args.practice_stage,
                        "difficulty": args.difficulty,
                        "logicalFrames": args.decisions * args.period_frames,
                    },
                },
                indent=2,
            )
        )
        return 0
    if out.exists():
        print(f"refusing to reuse {out}; choose a new directory", file=sys.stderr)
        return 2

    from touhou_rl.v380.driver import ProtocolAbort, run_episode
    from touhou_rl.v380.fence_env import FenceStepEnv
    from touhou_rl.v380.pixels import TensorObservationEnv
    from touhou_rl.v380.rig import LiveFenceRig
    from touhou_rl.v380.rollout import RolloutRecorder
    from touhou_rl.v380.task import EventSpec, EventTask, RewardSpec

    event = EventSpec(
        scenario_id=f"practice-stage{args.practice_stage}-{args.difficulty}",
        stage=args.practice_stage,
        difficulty=args.difficulty,
        decisions=args.decisions,
        period_frames=args.period_frames,
        reward=RewardSpec(),
        death_terminates=not args.continuous,
    )
    actor = build_actor(args)
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(
        json.dumps(
            {
                "schema": "v380-eval/1",
                "policy": args.policy,
                "checkpoint": args.checkpoint or None,
                "event": event.describe(),
                "episodes": args.episodes,
                "seed": args.seed,
                "continuous": bool(args.continuous),
                "noFence": bool(args.no_fence),
                "runDir": str(args.run_dir),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rig = None
    env = None
    recorder = RolloutRecorder()
    task = EventTask(event)
    rows: list[dict] = []
    episodes_path = out / "episodes.jsonl"
    episodes_path.write_text("", encoding="utf-8")
    error = None
    started = time.perf_counter()
    try:
        if args.no_fence:
            from touhou_rl.env import EnvConfig, Th08Env
            from touhou_rl.v380.deploy import DeployStepEnv
            from touhou_rl.v380.live import LiveAdapter

            base = Th08Env(
                EnvConfig(
                    template_dir=ROOT / "third_party/th08/build/play",
                    run_dir=Path(args.run_dir),
                    difficulty=_difficulty_value(args.difficulty),
                    practice_stage=args.practice_stage,
                    frameskip=args.period_frames,
                    reset_mode="relaunch",
                )
            )
            env = TensorObservationEnv(
                DeployStepEnv(
                    # extract_pixels crops the window grab down to the playfield;
                    # without it the adapter refuses to hand out pixels at all.
                    LiveAdapter(base, capture_pixels=True, extract_pixels=True),
                    task,
                ),
                # Deployment pixels cannot be proven to belong to a logic frame;
                # that is exactly the difference this arm measures.
                require_provenance=False,
            )
        else:
            rig = LiveFenceRig(
                run_dir=args.run_dir,
                difficulty=args.difficulty,
                practice_stage=args.practice_stage,
                hold_max_us=args.hold_max_us,
                min_stage_frames=args.min_stage_frames,
                wait_alive=args.wait_alive,
            )
            rig.boot()
            env = TensorObservationEnv(
                FenceStepEnv(
                    rig.session,
                    rig.fence,
                    rig.sampler,
                    period_frames=args.period_frames,
                    task=task,
                    restart=rig.restart,
                )
            )
        for index in range(args.episodes):
            try:
                summary = run_episode(
                    actor,
                    env,
                    recorder,
                    decisions=args.decisions,
                    frames_per_decision=args.period_frames,
                )
            except ProtocolAbort as exc:
                error = f"ProtocolAbort: {exc}"
                break
            episode_steps = recorder.episodes().get(summary.episode, [])
            total_reward = sum(
                float(step.result.reward)
                for step in episode_steps
                if step.result is not None
            )
            rows.append(
                {
                    "episode": index,
                    "decisions": summary.decisions,
                    "frames": summary.frames,
                    "termination": summary.termination.value,
                    "death": summary.termination.value == "terminal",
                    # In continuous mode the run continues after a death, so the
                    # task's own counter is the only record of what happened.
                    "deathsInRun": int(task.deaths),
                    "return": round(total_reward, 6),
                    "startFrame": summary.start_frame,
                    "endFrame": summary.end_frame,
                }
            )
            # One line per finished episode: an interrupted 12-episode arm still
            # leaves the episodes it actually ran.
            with episodes_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:  # noqa: BLE001 - the numbers are already recorded
            pass
        try:
            if rig is not None:
                rig.close()
        except Exception:  # noqa: BLE001
            pass

    deaths = sum(1 for row in rows if row["death"])
    payload = {
        "schema": "v380-eval/1",
        "policy": args.policy,
        "checkpoint": args.checkpoint or None,
        "event": event.describe(),
        "rows": rows,
        "aggregate": {
            "episodes": len(rows),
            "deaths": deaths,
            "deathsInRuns": sum(row.get("deathsInRun", 0) for row in rows),
            "deathRate": (deaths / len(rows)) if rows else None,
            "meanFrames": (sum(row["frames"] for row in rows) / len(rows)) if rows else None,
            "meanReturn": (sum(row["return"] for row in rows) / len(rows)) if rows else None,
        },
        "error": error,
        "elapsedSeconds": round(time.perf_counter() - started, 1),
    }
    (out / "eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: payload[k] for k in ("policy", "rows", "aggregate", "error")}, indent=2))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
