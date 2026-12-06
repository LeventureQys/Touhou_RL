from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from touhou_rl.training_arena import Arena, Event, FAMILIES, TASKS, Task, geometry_action
from touhou_rl.training_arena.__main__ import replay, rollout
from touhou_rl.training_arena.scenarios import (
    HIGH, PLAYER_RADIUS, SCALE, VELOCITIES, X, Y, make_episode,
)


def test_reference_focus_boundary_and_requested_frame_limit():
    arena = Arena()
    obs = arena.reset(42, Task("gate", frame_limit=3))
    assert obs.play.shape == (4, 72, 64)
    assert obs.hud.shape == (1, 6, 64)
    np.testing.assert_array_equal(obs.act_hist, [-1] * 8)
    initial = arena.position.copy()
    first = arena.step(12)
    np.testing.assert_array_equal(arena.position, initial + 2 * VELOCITIES[12])
    assert arena.frame == 2
    assert not first.truncated
    second = arena.step(3)
    assert second.events == Event.TIMEOUT
    assert second.truncated and not second.terminated and second.reward == 0
    assert arena.frame == 3
    np.testing.assert_array_equal(arena.position, initial + 2 * VELOCITIES[12] + VELOCITIES[3])
    assert arena.step(4).events == Event.NONE
    assert arena.act_hist[-2:].tolist() == [12, 3]

    arena.reset(42, Task("gate"))
    arena.position[X] = HIGH[X] - 1
    arena.step(3)
    assert arena.position[X] == HIGH[X]


def test_inclusive_collision_and_death_priority_at_natural_endpoint():
    arena = Arena(pixels=False)
    arena.reset(3, Task("gate"))
    arena.frame = arena.episode.duration - 1
    radius = 2 * SCALE
    arena.projectiles[0] = (
        arena.position[X] + radius + PLAYER_RADIUS, arena.position[Y], 0, 0, radius, 3,
    )
    start = arena.snapshot()
    hit = arena.step(0)
    assert hit.events == Event.HIT
    assert hit.terminated and not hit.truncated and hit.reward == -1
    arena.restore(start)
    arena.projectiles[0, X] += 1
    safe = arena.step(0)
    assert safe.events == Event.SUCCESS
    assert safe.reward == 1


def test_window_consumes_shield_once_and_caps_target_progress():
    arena = Arena()
    arena.reset(7, Task("window"))
    arena.frame = 1
    radius = 2 * SCALE
    arena.projectiles[0] = (*arena.position, 0, 0, radius, 21)
    shield = arena.step(0)
    assert shield.events & Event.SHIELD
    assert not shield.terminated
    assert arena.shield == 0
    arena.frame = arena.episode.duration - 1
    arena.progress = arena.episode.quota
    assert arena.step(0).reward == 1

    arena.reset(7, Task("window", difficulty=3))
    arena.frame = arena.episode.duration - 1
    assert arena.step(0).events & Event.GOAL_MISSED


def test_procedural_families_have_distinct_dynamics_and_repeat_within_seed():
    for name in TASKS:
        a = make_episode(123, Task(name, 3, "train"))
        b = make_episode(123, Task(name, 3, "holdout"))
        c = make_episode(123, Task(name, 3, "train"))
        np.testing.assert_array_equal(a.waves, c.waves)
        assert not np.array_equal(a.waves, b.waves)
        assert not a.waves.flags.writeable


def test_snapshot_reconstructs_reference_suffix_and_replay_detects_tampering():
    arena = Arena()
    arena.reset(42, Task("edge", 2, "holdout"))
    for action in (3, 10, 12, 17):
        arena.step(action)
    snapshot = arena.snapshot()
    a = arena.step(14)
    original_position = arena.position.copy()
    arena.step(8)
    arena.restore(snapshot)
    b = arena.step(14)
    np.testing.assert_array_equal(arena.position, original_position)
    np.testing.assert_array_equal(a.observation.play, b.observation.play)
    trace = rollout(42, Task("gate", 2, "holdout"), "geometry")
    assert replay(trace)["outcome"] == "success"
    changed = deepcopy(trace)
    changed["decisions"][2]["sha256"] = "bad"
    with pytest.raises(ValueError, match="decision 3"):
        replay(changed)
    changed = deepcopy(trace)
    changed["decisions"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        replay(changed)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_batch_matches_reference_across_tasks_and_keeps_done_lanes_frozen(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from touhou_rl.training_arena.tensor import TensorArena

    tasks = [Task(name, difficulty, family) for name, difficulty, family
             in product(TASKS, (1, 2, 3), FAMILIES)]
    tasks.append(Task("edge", frame_limit=1))
    seeds = range(len(tasks))
    references = [Arena() for _ in tasks]
    for arena, seed, task in zip(references, seeds, tasks):
        arena.reset(seed, task)
    batch = TensorArena(device=device)
    batch.reset(seeds, tasks)
    rng = np.random.default_rng(82)
    for _ in range(124):
        actions = rng.integers(0, 18, size=len(tasks))
        for lane in range(0, len(tasks), 2):
            actions[lane] = geometry_action(references[lane])
        expected = [arena.step(action) for arena, action in zip(references, actions)]
        actual = batch.step(actions)
        for field in ("reward", "terminated", "truncated", "events"):
            assert getattr(actual, field).tolist() == [getattr(row, field) for row in expected]
        for field in ("play", "hud", "act_hist"):
            np.testing.assert_array_equal(
                getattr(actual.observation, field).cpu().numpy(),
                np.stack([getattr(row.observation, field) for row in expected]),
            )
        np.testing.assert_array_equal(batch.projectiles.cpu().numpy(),
                                      np.stack([arena.projectiles for arena in references]))
    assert any(arena.outcome == Event.SUCCESS for arena in references)
    assert any(arena.outcome == Event.HIT for arena in references)


def test_batched_snapshot_and_pixel_update_benchmark_cpu():
    torch = pytest.importorskip("torch")
    from touhou_rl.training_arena.benchmark import run_benchmark
    from touhou_rl.training_arena.tensor import TensorArena

    batch = TensorArena(pixels=False)
    batch.reset([9, 12], [Task("edge"), Task("lure")])
    batch.step([0, 11])
    start = batch.snapshot()
    a = batch.step([9, 4])
    end = batch.snapshot()
    batch.restore(start)
    b = batch.step([9, 4])
    torch.testing.assert_close(a.events, b.events, rtol=0, atol=0)
    for key, tensor in end["state"].items():
        torch.testing.assert_close(tensor, batch.snapshot()["state"][key], rtol=0, atol=0)
    result = run_benchmark(batch=4, steps=2, rounds=1, device="cpu", phase="train", seed=0)
    assert result["active_decisions"] == 8
    assert np.isfinite(result["measurements"][0]["last_loss"])
