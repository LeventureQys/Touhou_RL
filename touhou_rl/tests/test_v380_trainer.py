"""Trainer tests: the whole loop on a synthetic cue environment.

The environment shows a coloured square; the correct action is the square's
index.  This proves the plumbing can *learn something*, not that the game is
learnable -- the docstrings and the report fields say so explicitly.
"""

from __future__ import annotations

import pytest
import torch

from touhou_rl.v380 import EnvStepResult, Termination
from touhou_rl.v380.learner import PPOConfig, PPOUpdater
from touhou_rl.v380.perception import EncoderConfig
from touhou_rl.v380.policy import ActorConfig, RecurrentActor
from touhou_rl.v380.trainer import collect, train_iteration

SHAPE = (3, 32, 32)
CLASSES = 3


@pytest.fixture()
def two_threads():
    """Pin the numeric environment for the learning test.

    ``torch.set_num_threads`` is process-global, and other modules in this repo
    set it to 1.  At one thread this cue task lands around 0.57, at two or more
    around 1.00, so an unpinned test would report a different verdict depending
    on which test ran before it -- a property of the process, not of the loop.
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class CueEnv:
    """Pick the action that matches the cue image; reward 1 only when correct."""

    def __init__(self, *, horizon: int = 4, seed: int = 0) -> None:
        self.horizon = horizon
        self.generator = torch.Generator().manual_seed(seed)
        self.target = 0
        self.count = 0
        self.frame = 0

    def _image(self) -> torch.Tensor:
        image = torch.zeros(*SHAPE)
        image[self.target] = 1.0  # one colour channel marks the class
        return image

    def reset(self):
        self.target = int(torch.randint(0, CLASSES, (1,), generator=self.generator))
        self.count = 0
        self.frame = 0
        return self._image(), self.frame

    def step(self, action, frames):
        correct = int(action) == self.target
        reward = 1.0 if correct else -1.0
        self.count += 1
        self.frame += frames
        termination = Termination.NONE
        if self.count >= self.horizon:
            termination = Termination.TRUNCATED
        return EnvStepResult(
            next_observation=self._image(),
            next_frame=self.frame,
            frames=frames,
            reward=reward,
            termination=termination,
            next_value=0.0 if termination is Termination.TRUNCATED else None,
        )


def small_actor(action_dim: int = 18) -> RecurrentActor:
    torch.manual_seed(5)
    return RecurrentActor(
        ActorConfig(
            action_dim=action_dim,
            encoder=EncoderConfig(width=8, depth=2, pooled_dim=16),
            context_dim=0,
            hidden_dim=32,
        )
    )


def test_collect_records_contiguous_transitions():
    actor = small_actor()
    env = CueEnv(horizon=3)
    recorder, summaries = collect(actor, env, episodes=2, decisions=5)
    episodes = recorder.episodes()
    assert set(episodes) == {0, 1}
    for steps in episodes.values():
        for previous, current in zip(steps, steps[1:]):
            assert previous.result.next_frame == current.frame
    assert all(item.decisions == 3 for item in summaries)


def test_iteration_reports_windows_and_rows():
    actor = small_actor()
    env = CueEnv(horizon=4)
    updater = PPOUpdater(actor, PPOConfig(learning_rate=1e-3, epochs=2))
    report = train_iteration(
        actor,
        env,
        updater,
        episodes=2,
        decisions=6,
        seq_len=3,
        burn_in=1,
        gamma_frame=0.99,
        lam=0.95,
    )
    assert report.windows >= 1
    assert report.supervised_rows > 0
    assert report.updates == (report.windows + 1) // 2
    assert report.strict_windows + report.replayed_windows == report.windows
    assert report.parameter_delta > 0.0


def test_loop_can_learn_the_cue(two_threads):
    """The plumbing learns a three-way cue. Not a claim about the game.

    The action space is narrowed to the three cue classes: this test is about the
    collect -> window -> update chain, not about the 18-way head (covered by the
    model tests).
    """
    actor = small_actor(action_dim=CLASSES)
    updater = PPOUpdater(
        actor, PPOConfig(learning_rate=5e-3, epochs=4, entropy_coef=0.0, clip=0.3)
    )
    env = CueEnv(horizon=2)

    def accuracy(rounds: int = 30) -> float:
        probe = CueEnv(horizon=2, seed=999)
        hits = 0
        for _ in range(rounds):
            observation, _frame = probe.reset()
            with torch.no_grad():
                hidden = actor.initial_hidden(1, (8, 8))
                logits, _value, _hidden = actor.forward_step(observation[None], hidden)
            if int(logits[0].argmax()) == probe.target:
                hits += 1
        return hits / rounds

    before = accuracy()
    for _ in range(40):
        train_iteration(
            actor,
            env,
            updater,
            episodes=8,
            decisions=2,
            seq_len=2,
            burn_in=0,
            gamma_frame=0.99,
            lam=0.95,
        )
    after = accuracy()
    assert after > before
    assert after >= 0.6, f"cue task not learned: before={before} after={after}"


def test_run_training_writes_checkpoints_and_refuses_to_overwrite(tmp_path):
    import json

    from touhou_rl.v380 import checkpoint
    from touhou_rl.v380.trainer import run_training

    actor = small_actor(action_dim=CLASSES)
    updater = PPOUpdater(actor, PPOConfig(learning_rate=1e-3, epochs=1))
    out = tmp_path / "run"

    summary = run_training(
        actor,
        CueEnv(horizon=2),
        updater,
        iterations=3,
        out_dir=out,
        save_every=1,
        metadata={"route": "trainer-test"},
        episodes=2,
        decisions=2,
        seq_len=2,
        burn_in=0,
        gamma_frame=0.99,
        lam=0.95,
    )

    assert [row["iteration"] for row in summary["rows"]] == [0, 1, 2]
    assert len(summary["checkpoints"]) == 3
    saved = sorted(out.glob("actor-iter-*.pt"))
    assert [path.name for path in saved] == [
        "actor-iter-0001.pt",
        "actor-iter-0002.pt",
        "actor-iter-0003.pt",
    ]
    lines = (out / "iterations.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["iteration"] == 0

    restored, metadata = checkpoint.load_actor(saved[-1])
    assert metadata["route"] == "trainer-test"
    probe = torch.rand(1, 1, 3, 32, 32)
    with torch.no_grad():
        expected = actor.sequence(probe)[0]
        actual = restored.sequence(probe)[0]
    assert torch.allclose(expected, actual, atol=1e-6)

    with pytest.raises(Exception):
        run_training(
            actor,
            CueEnv(horizon=2),
            updater,
            iterations=1,
            out_dir=out,
            episodes=2,
            decisions=2,
            seq_len=2,
            burn_in=0,
            gamma_frame=0.99,
            lam=0.95,
        )


def test_run_training_can_disable_checkpoints(tmp_path):
    from touhou_rl.v380.trainer import run_training

    actor = small_actor(action_dim=CLASSES)
    updater = PPOUpdater(actor, PPOConfig(learning_rate=1e-3, epochs=1))
    out = tmp_path / "nockpt"
    summary = run_training(
        actor,
        CueEnv(horizon=2),
        updater,
        iterations=2,
        out_dir=out,
        save_every=0,
        episodes=2,
        decisions=2,
        seq_len=2,
        burn_in=0,
        gamma_frame=0.99,
        lam=0.95,
    )
    assert summary["checkpoints"] == []
    assert list(out.glob("actor-iter-*.pt")) == []
