import numpy as np
import pytest

from touhou_rl.training_arena import Arena, Event, Task, geometry_action
from touhou_rl.training_arena.__main__ import replay, rollout
from touhou_rl.training_arena.approach import ApproachTask, HORIZONS


def test_full_stage_and_held_out_generator():
    a, repeat, crosswind = (Arena(pixels=False) for _ in range(3))
    for arena, family in ((a, "train"), (repeat, "train"), (crosswind, "crosswind")):
        arena.reset(5, ApproachTask(family=family))
    assert a.episode.duration == HORIZONS["full"] == 2936
    assert a.episode.seams == (960, 1952)
    np.testing.assert_array_equal(a.episode.waves, repeat.episode.waves)
    assert not np.array_equal(a.episode.waves, crosswind.episode.waves)


def test_sector_history_and_same_frame_death_priority():
    arena = Arena()
    arena.reset(1, ApproachTask(horizon="short"))
    seam = arena.episode.seams[0]
    arena.frame = seam - 1
    step = arena.step(9)
    assert step.events & Event.SECTOR
    assert arena.frame == seam + 1 and arena.progress == 1
    assert step.observation.act_hist[-1] == 9
    arena.frame, arena.progress = arena.episode.duration - 1, 2
    saved = arena.snapshot()
    arena.projectiles[0] = (*arena.position, 0, 0, 8, 2)
    hit = arena.step(0)
    assert hit.events == Event.HIT and hit.reward == -1
    arena.restore(saved)
    arrival = arena.step(0)
    assert arrival.events == Event.SUCCESS | Event.ENCOUNTER and arrival.reward == 1
    assert arrival.observation.play[-1, 12, 32] == 228


def test_approach_trace_preserves_extended_task():
    trace = rollout(107000, ApproachTask(family="crosswind", horizon="short"), "geometry")
    result = replay(trace)
    assert result["verified_decisions"] == len(trace["decisions"])
    if result["outcome"] == "success":
        assert trace["decisions"][-1]["events"] == ["success", "encounter"]


def test_batch_approach_parity_across_mixed_lanes():
    pytest.importorskip("torch")
    from touhou_rl.training_arena.tensor import TensorArena

    tasks = [ApproachTask(horizon="short"), ApproachTask(family="crosswind", horizon="medium"),
             ApproachTask(frame_limit=13), Task("edge")]
    seeds = list(range(107000, 107004))
    scalar = [Arena() for _ in seeds]
    for arena, seed, task in zip(scalar, seeds, tasks, strict=True):
        arena.reset(seed, task)
    tensor = TensorArena()
    tensor.reset(seeds, tasks)
    while not all(arena.done for arena in scalar):
        actions = [geometry_action(arena) if not arena.done else 0 for arena in scalar]
        outcomes = [arena.step(action) for arena, action in zip(scalar, actions, strict=True)]
        result = tensor.step(actions)
        assert result.events.tolist() == [int(row.events) for row in outcomes]
        assert result.terminated.tolist() == [row.terminated for row in outcomes]
        assert result.truncated.tolist() == [row.truncated for row in outcomes]
        for field in ("play", "hud", "act_hist"):
            np.testing.assert_array_equal(getattr(result.observation, field).numpy(),
                                          np.stack([getattr(row.observation, field) for row in outcomes]))
    assert tensor.frame.tolist() == [arena.frame for arena in scalar]
