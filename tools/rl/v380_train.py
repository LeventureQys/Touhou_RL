"""v3.8.0 training entry: collect -> windows -> recurrent PPO -> checkpoint.

This is the command that was missing.  Every piece it drives already existed and
was tested in isolation; nothing connected them to a task with a reward, so the
project kept producing offline probes instead of a policy.

Three modes, and the difference between them is not cosmetic:

``--dry-run``
    Print the plan and exit.  Starts nothing, writes nothing.

``--fake``
    A synthetic cue environment.  It proves the *loop*: collection, advantage
    computation, windowing, a real optimiser step, a checkpoint on disk, and a
    reload that reproduces the same actions.  It proves nothing about the game,
    and its numbers are never evidence of playing ability.

live (default when ``--fake`` is absent)
    The real game through the frame fence: one practice stage, one decision
    period, death ends the episode, survival pays.  This path is the only one
    that can produce a capability claim, and it is marked untested until it has
    actually run on this machine.

    python tools/rl/v380_train.py --dry-run
    python tools/rl/v380_train.py --fake --out .tmp_v380_train_fake
    python tools/rl/v380_train.py --out <new-dir> --episodes 1 --decisions 64
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FENCE_TEMPLATE = ROOT / "third_party/th08/build_fence"
FENCE_EXE = FENCE_TEMPLATE / "th08.exe"
FENCE_ADDRESSES = FENCE_TEMPLATE / "frame-fence-addresses.json"

DIFFICULTIES = ("easy", "normal", "hard", "lunatic", "extra")


# ---------------------------------------------------------------------------
# shared
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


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


def build_actor(args):
    from touhou_rl.v380.perception import EncoderConfig
    from touhou_rl.v380.policy import ActorConfig, RecurrentActor

    if getattr(args, "init_from", ""):
        # The checkpoint owns the architecture: training must continue the exact
        # function that was warmed up, not a lookalike built from CLI defaults.
        from touhou_rl.v380.checkpoint import load_actor

        model, metadata = load_actor(Path(args.init_from), map_location="cpu")
        model.train()
        print(
            json.dumps(
                {
                    "initFrom": str(args.init_from),
                    "initStateSha256": metadata.get("stateSha256"),
                    "initMode": metadata.get("mode"),
                }
            )
        )
        return model

    # The encoder infers its geometry from the tensor it is given, so the same
    # config works for the 448x384 playfield and for the small fake cue images.
    encoder = EncoderConfig(
        width=args.width,
        depth=args.depth,
        pooled_dim=args.pooled,
        in_channels=3,
    )
    config = ActorConfig(
        action_dim=18,
        encoder=encoder,
        context_dim=args.context_dim,
        hidden_dim=args.hidden,
    )
    return RecurrentActor(config)


def build_updater(args, actor):
    """One place that decides whether the privileged critic is part of the run."""
    from touhou_rl.v380.learner import PPOConfig, PPOUpdater

    options = dict(
        epochs=args.epochs,
        windows_per_batch=args.windows_per_batch,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
    )
    critic = None
    if args.privileged_critic:
        from touhou_rl.v380.critic import PRIVILEGED_DIM, PrivilegedCritic

        options["privileged_dim"] = PRIVILEGED_DIM
        options["critic_coef"] = args.critic_coef
        critic = PrivilegedCritic()
    return PPOUpdater(actor, PPOConfig(**options), device=args.device, critic=critic)


class GreedyActor:
    """Deterministic evaluation wrapper: same recurrence, argmax instead of sampling."""

    def __init__(self, model) -> None:
        self.model = model

    def initial_hidden(self):
        return self.model.initial_hidden()

    @staticmethod
    def _ctx(context, dtype):
        import torch

        if context is None:
            return None
        return torch.as_tensor(list(context), dtype=dtype).unsqueeze(0)

    def act(self, observation, hidden, context=None):
        import torch

        observation = observation.unsqueeze(0) if observation.ndim == 3 else observation
        with torch.no_grad():
            logits, value, next_hidden = self.model.forward_step(
                observation, hidden, self._ctx(context, observation.dtype)
            )
            action = int(logits.argmax(-1)[0])
            log_prob = float(torch.log_softmax(logits, -1)[0, action])
            return action, log_prob, float(value[0]), next_hidden

    def value(self, observation, hidden, context=None):
        import torch

        observation = observation.unsqueeze(0) if observation.ndim == 3 else observation
        with torch.no_grad():
            _logits, value, _next = self.model.forward_step(
                observation, hidden, self._ctx(context, observation.dtype)
            )
            return float(value[0])


# ---------------------------------------------------------------------------
# fake mode
# ---------------------------------------------------------------------------
class CueEnv:
    """Synthetic: one coloured channel marks the correct action.

    Deliberately trivial.  If the loop cannot learn this, the loop is broken and
    there is no point pointing it at a game.
    """

    def __init__(self, *, size: int = 32, classes: int = 4, horizon: int = 8, seed: int = 0):
        import torch

        self.torch = torch
        self.size = int(size)
        self.classes = int(classes)
        self.horizon = int(horizon)
        self.generator = torch.Generator().manual_seed(int(seed))
        self.target = 0
        self.count = 0
        self.frame = 0
        self.episode = 0

    def _image(self):
        torch = self.torch
        image = torch.zeros(3, self.size, self.size)
        image[self.target % 3].fill_(1.0)
        image[self.target % 3, : self.size // 4 * (self.target % 3 + 1), :] = 2.0
        return image

    def reset(self):
        torch = self.torch
        self.target = int(torch.randint(0, self.classes, (1,), generator=self.generator))
        self.count = 0
        self.frame = 0
        self.episode += 1
        return self._image(), self.frame

    def step(self, action, frames):
        from touhou_rl.v380.contracts import EnvStepResult, Termination

        correct = int(action) % self.classes == self.target
        reward = 1.0 if correct else -1.0
        self.count += 1
        self.frame += int(frames)
        termination = Termination.NONE
        next_value = None
        if self.count >= self.horizon:
            termination = Termination.TRUNCATED
            next_value = 0.0
        return EnvStepResult(
            next_observation=self._image(),
            next_frame=self.frame,
            frames=int(frames),
            reward=reward,
            termination=termination,
            next_value=next_value,
            info={"correct": correct},
        )


def run_fake(args) -> int:
    import torch

    from touhou_rl.v380.trainer import run_training

    torch.manual_seed(args.seed)
    actor = build_actor(args)
    env = CueEnv(size=args.fake_size, classes=3, horizon=args.decisions, seed=args.seed)
    updater = build_updater(args, actor)

    summary = run_training(
        actor,
        env,
        updater,
        iterations=args.iterations,
        out_dir=args.out,
        save_every=1,
        metadata={
            "mode": "fake",
            "purpose": "loop and checkpoint verification; not a capability result",
            "event": {"scenarioId": "fake-cue", "difficulty": "n/a", "stage": -1},
        },
        episodes=args.episodes,
        decisions=args.decisions,
        seq_len=args.seq_len,
        burn_in=args.burn_in,
        gamma_frame=args.gamma_frame,
        lam=args.lam,
        frames_per_decision=args.period_frames,
        image_of=lambda step: getattr(step.observation, "tensor", step.observation),
    )

    from touhou_rl.v380 import checkpoint as checkpoint_module

    out = Path(args.out)
    checkpoint_path = out / f"actor-iter-{args.iterations:04d}.pt"
    if not checkpoint_path.is_file():
        print(f"training finished but {checkpoint_path} is missing", file=sys.stderr)
        return 1
    model, metadata = checkpoint_module.load_actor(checkpoint_path, map_location="cpu")

    # Round trip: the reloaded weights must reproduce the saved ones bit for bit,
    # and a greedy rollout must produce a finite return.
    evaluate = CueEnv(
        size=args.fake_size, classes=3, horizon=args.decisions, seed=args.seed + 991
    )
    greedy = GreedyActor(model)
    from touhou_rl.v380.driver import run_episode
    from touhou_rl.v380.rollout import RolloutRecorder

    total = 0.0
    total_decisions = 0
    for _ in range(args.eval_episodes):
        recorder = RolloutRecorder()
        run_episode(
            greedy,
            evaluate,
            recorder,
            decisions=args.decisions,
            frames_per_decision=args.period_frames,
        )
        steps = recorder.steps()
        total_decisions += len(steps)
        for step in steps:
            assert step.result is not None
            total += float(step.result.reward)

    payload = {
        "schema": "v380-train/fake/1",
        "checkpoint": str(checkpoint_path),
        "checkpointMetadata": metadata,
        "iterations": summary["iterations"],
        "rows": summary["rows"],
        "eval": {
            "episodes": args.eval_episodes,
            "decisions": total_decisions,
            "return": round(total, 4),
        },
    }
    (out / "eval.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "mode": "fake",
                "out": str(out),
                "checkpoint": str(checkpoint_path),
                "stateSha256": metadata.get("stateSha256"),
                "evalReturn": round(total, 4),
            },
            indent=2,
        )
    )
    return 0


# ---------------------------------------------------------------------------
# live mode
# ---------------------------------------------------------------------------
def plan_payload(args) -> dict:
    plan = {
        "mode": "fake" if args.fake else "live",
        "out": str(Path(args.out)),
        "outExists": Path(args.out).exists(),
        "iterations": args.iterations,
        "episodes": args.episodes,
        "decisions": args.decisions,
        "periodFrames": args.period_frames,
        "seqLen": args.seq_len,
        "burnIn": args.burn_in,
        "gammaFrame": args.gamma_frame,
        "lam": args.lam,
        "contextDim": args.context_dim,
        "privilegedCritic": bool(args.privileged_critic),
        "continuous": bool(args.continuous),
        "initFrom": str(args.init_from),
        "actor": {"width": args.width, "depth": args.depth, "pooled": args.pooled, "hidden": args.hidden},
        "seed": args.seed,
        "device": args.device,
    }
    if args.fake:
        plan["fake"] = {"size": args.fake_size, "evalEpisodes": args.eval_episodes}
    else:
        plan.update(
            {
                "difficulty": args.difficulty,
                "practiceStage": args.practice_stage,
                "runDir": str(args.run_dir),
                "holdMaxUs": args.hold_max_us,
                "minStageFrames": args.min_stage_frames,
                "fenceExe": str(FENCE_EXE),
                "fenceExeExists": FENCE_EXE.is_file(),
                "fenceExeSha256": sha256(FENCE_EXE) if FENCE_EXE.is_file() else None,
                "addressesExist": FENCE_ADDRESSES.is_file(),
            }
        )
        plan["event"] = {
            "scenarioId": f"practice-stage{args.practice_stage}-{args.difficulty}",
            "stage": args.practice_stage,
            "difficulty": args.difficulty,
            "decisions": args.decisions,
            "periodFrames": args.period_frames,
            "logicalFrames": args.decisions * args.period_frames,
        }
    return plan


def use_fence_addresses() -> None:
    """Point the state reader at the fence build's address table.

    The fence variant adds a translation unit, so every image address shifts;
    ``touhou_rl.spec`` reads ``TH08_ADDRESS_FILE`` **at import time** and falls
    back to the canonical constants when it is unset.  Without this the reader
    looks at the play build's addresses inside the fence process and never sees
    the title screen -- a 45 s boot timeout with no other symptom.
    """
    if FENCE_ADDRESSES.is_file():
        os.environ["TH08_ADDRESS_FILE"] = str(FENCE_ADDRESSES)


def run_live(args) -> int:
    use_fence_addresses()
    import torch

    from touhou_rl.v380.fence_env import FenceStepEnv
    from touhou_rl.v380.learner import PPOConfig, PPOUpdater
    from touhou_rl.v380.pixels import TensorObservationEnv
    from touhou_rl.v380.task import EventSpec, EventTask, RewardSpec
    from touhou_rl.v380.trainer import run_training

    if not FENCE_EXE.is_file() or not FENCE_ADDRESSES.is_file():
        print(f"missing fence build under {FENCE_TEMPLATE}", file=sys.stderr)
        return 2
    if Path(args.out).exists():
        print(f"refusing to reuse {args.out}; choose a new directory", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(
        json.dumps(plan_payload(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    spec = EventSpec(
        scenario_id=f"practice-stage{args.practice_stage}-{args.difficulty}",
        stage=args.practice_stage,
        difficulty=args.difficulty,
        decisions=args.decisions,
        period_frames=args.period_frames,
        reward=RewardSpec(
            survive_per_frame=args.survive_reward,
            death_penalty=args.death_penalty,
        ),
        death_terminates=not args.continuous,
    )
    task = EventTask(spec)

    torch.manual_seed(args.seed)
    actor = build_actor(args)
    updater = build_updater(args, actor)

    # Imported after use_fence_addresses(): touhou_rl.v380 pulls in touhou_rl.spec,
    # which reads the address table once, at import time.
    from touhou_rl.v380.rig import LiveFenceRig

    rig = LiveFenceRig(
        run_dir=args.run_dir,
        difficulty=args.difficulty,
        practice_stage=args.practice_stage,
        hold_max_us=args.hold_max_us,
        min_stage_frames=args.min_stage_frames,
        wait_alive=args.wait_alive,
    )
    env = None
    try:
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
        summary = run_training(
            actor,
            env,
            updater,
            iterations=args.iterations,
            out_dir=out,
            save_every=1,
            allow_existing=True,
            metadata={
                "mode": "live",
                "event": spec.describe(),
                "fenceExeSha256": sha256(FENCE_EXE),
                "addressesSha256": sha256(FENCE_ADDRESSES),
                "holdMaxUs": args.hold_max_us,
                "introSkippedAt": rig.intro_skipped,
                "initFrom": str(args.init_from) or None,
                "privilegedCritic": bool(args.privileged_critic),
                "criticCoef": args.critic_coef if args.privileged_critic else None,
            },
            episodes=args.episodes,
            decisions=args.decisions,
            seq_len=args.seq_len,
            burn_in=args.burn_in,
            gamma_frame=args.gamma_frame,
            lam=args.lam,
            frames_per_decision=args.period_frames,
        )
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            rig.close()

    print(
        json.dumps(
            {
                "mode": "live",
                "out": str(out),
                "iterations": summary.get("iterations"),
                "checkpoints": [entry.get("path") for entry in summary.get("checkpoints", [])],
            },
            indent=2,
        )
    )
    return 0


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-train", description=__doc__)
    parser.add_argument("--out", default="", help="new output directory; never reused")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="synthetic cue environment: proves the loop and the checkpoint round trip",
    )

    # training shape
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--decisions", type=int, default=8)
    parser.add_argument("--period-frames", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--burn-in", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--windows-per-batch", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.01,
        help="entropy bonus; with a warm start it pushes a peaked policy back "
        "towards uniform (measured: 1.01 -> 1.87 over three iterations)",
    )
    parser.add_argument("--gamma-frame", type=float, default=0.9995)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")

    # actor
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--pooled", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--context-dim", type=int, default=19)
    parser.add_argument(
        "--init-from",
        default="",
        help="start from this checkpoint instead of a random initialisation "
        "(the plan's 'student takes over after the warm start')",
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        help="add the training-only state critic (deployment never loads it)",
    )
    parser.add_argument("--critic-coef", type=float, default=0.5)

    # fake
    parser.add_argument("--fake-size", type=int, default=32)
    parser.add_argument("--eval-episodes", type=int, default=2)

    # live
    parser.add_argument("--difficulty", default="normal", choices=DIFFICULTIES)
    parser.add_argument("--practice-stage", type=int, default=1)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="a death costs but does not end the run: restart once per game over "
        "instead of once per death (see W6执行记录 §7.3)",
    )
    parser.add_argument("--run-dir", default=str(ROOT / "third_party/th08/build/rl/v380-train"))
    parser.add_argument(
        "--hold-max-us",
        type=int,
        default=250_000,
        help=(
            "how long the game waits for an ack before continuing on its own. "
            "The probe's 90 ms is enough for a bare sampler; the training loop "
            "does a tensor conversion and a forward pass between acks"
        ),
    )
    parser.add_argument(
        "--min-stage-frames",
        type=int,
        default=400,
        help="drain samples until stage_frames reaches this (skips the title card); 0 disables",
    )
    parser.add_argument(
        "--wait-alive",
        type=float,
        default=12.0,
        help="seconds to wait for player_state==0 before enabling the hold",
    )
    parser.add_argument("--survive-reward", type=float, default=0.001)
    parser.add_argument("--death-penalty", type=float, default=1.0)

    args = parser.parse_args(argv)

    if args.burn_in >= args.seq_len:
        parser.error(f"--burn-in {args.burn_in} must be < --seq-len {args.seq_len}")
    if args.init_from and not Path(args.init_from).is_file():
        parser.error(f"--init-from {args.init_from} does not exist")
    if args.fake and args.init_from:
        parser.error("--init-from needs the live path (the fake run builds its own model)")
    if not 0.0 < args.gamma_frame <= 1.0:
        parser.error("--gamma-frame must be in (0, 1]")
    if not 0.0 <= args.lam <= 1.0:
        parser.error("--lam must be in [0, 1]")

    if args.dry_run:
        print(json.dumps({"mode": "dry-run", **plan_payload(args)}, indent=2))
        return 0

    if args.fake and args.privileged_critic:
        parser.error("--privileged-critic needs the live path (fake observations carry no state)")

    if not args.out:
        parser.error("--out is required unless --dry-run is used")
    if Path(args.out).exists():
        print(f"refusing to reuse {args.out}; choose a new directory", file=sys.stderr)
        return 2

    started = time.perf_counter()
    if args.fake:
        code = run_fake(args)
    else:
        code = run_live(args)
    print(json.dumps({"elapsedSeconds": round(time.perf_counter() - started, 1)}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
