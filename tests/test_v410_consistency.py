"""WP01.1b consistency-slice tests: comparison logic only, no engine, no game.

The fakes below implement exactly the duck-typed surface ``runtime`` uses
(``reset`` / ``advance`` / ``last_reset_hash`` / ``shm`` / context manager), so
every case here runs without WSL, without ``th08-modern`` and without numpy
pixel readback -- except the one pixel case, which feeds a synthetic RGBA
frame through the real ``encode_planes_v3``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from touhou_rl.v410 import runtime
from touhou_rl.v410.runtime import (
    PIXEL_EVERY,
    SCHEMA,
    ConsistencyError,
    action_mask,
    compare_sequence_pair,
    first_divergence,
    normalize_hash,
    run_consistency,
    sequence_sha256,
)


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
class FakeReply:
    def __init__(self, *, frame: int, advanced: int = 1, digest=None,
                 exit: bool = False, game_over: bool = False) -> None:
        self.frame = frame
        self.advanced = advanced
        self.hash = digest
        self.exit = exit
        self.game_over = game_over


class FakeShm:
    def __init__(self, value: int = 0) -> None:
        self._pixels = np.full((480, 640, 4), value, dtype=np.uint8)

    def pixels(self) -> np.ndarray:
        return self._pixels


class FakeEnv:
    """Deterministic scripted environment: hashes[i] is frame i+1's digest."""

    def __init__(
        self,
        hashes=None,
        *,
        reset_hash: str = "ab" * 32,
        advanced: int = 1,
        frame_jump_at: int | None = None,
        advance_error_at: int | None = None,
        reset_error: str | None = None,
        game_over_at: int | None = None,
        shm: FakeShm | None = None,
    ) -> None:
        self.hashes = list(hashes or [])
        self.reset_hash = reset_hash
        self.advanced = advanced
        self.frame_jump_at = frame_jump_at
        self.advance_error_at = advance_error_at
        self.reset_error = reset_error
        self.game_over_at = game_over_at
        self._shm = shm
        self.last_reset_hash: str | None = None
        self.closed = False
        self.reset_calls: list[object] = []
        self.masks: list[int] = []
        self._cursor = 0

    # -- context manager --------------------------------------------------
    def __enter__(self) -> "FakeEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed = True

    @property
    def shm(self):
        return self._shm

    # -- gym surface ------------------------------------------------------
    def reset(self, start):
        if self.reset_error is not None:
            raise RuntimeError(self.reset_error)
        self.reset_calls.append(start)
        self._cursor = 0
        self.last_reset_hash = self.reset_hash
        return None, None

    def advance(self, mask: int, frames: int = 1):
        self.masks.append(mask)
        index = self._cursor
        self._cursor += 1
        if self.advance_error_at == index:
            raise RuntimeError("scripted harness death")
        digest = self.hashes[index] if index < len(self.hashes) else f"{index + 1:064x}"
        frame = index + 1
        advanced = 1
        if self.advanced != 1:
            advanced = self.advanced
            frame = index + advanced
        if self.frame_jump_at == index:
            frame = index + 100
        return FakeReply(
            frame=frame,
            advanced=advanced,
            digest=digest,
            game_over=(self.game_over_at == index),
        )


def make_factory(envs):
    """Return an env factory handing out ``envs`` in call order."""

    calls: list[FakeEnv] = []

    def factory(engine, data_dir, shm_name, role):
        env = envs[len(calls)]
        calls.append(env)
        return env

    factory.calls = calls  # type: ignore[attr-defined]
    return factory


def hashes(count: int, *, tag: str = "aa", offset: int = 0) -> list[str]:
    return [f"{tag}{index + offset:062x}" for index in range(count)]


@pytest.fixture
def fake_slice(tmp_path):
    engine = tmp_path / "th08-modern"
    engine.write_bytes(b"\x7fELF-fake-engine\x00")
    data = tmp_path / "game"
    data.mkdir()
    return engine, data


def run(fake_slice, envs, **kwargs):
    engine, data = fake_slice
    kwargs.setdefault("seeds", [1])
    kwargs.setdefault("resets", 3)
    kwargs.setdefault("frames", 5)
    kwargs.setdefault("role", "shadow")
    return run_consistency(
        engine=engine,
        data_dir=data,
        env_factory=make_factory(envs),
        start_factory=lambda **kw: dict(kw),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# digest helpers
# ---------------------------------------------------------------------------
def test_sequence_sha256_is_order_and_length_sensitive():
    assert sequence_sha256(["aa", "bb"]) == sequence_sha256(["aa", "bb"])
    assert sequence_sha256(["aa", "bb"]) != sequence_sha256(["bb", "aa"])
    assert sequence_sha256(["ab", "c"]) != sequence_sha256(["a", "bc"])
    assert sequence_sha256(["AA", "bb"]) != sequence_sha256(["aa", "bb"])
    assert sequence_sha256([]) == hashlib.sha256(b"").hexdigest()


def test_normalize_hash_rejects_empty_and_non_strings():
    assert normalize_hash(" AABB ") == "aabb"
    assert normalize_hash(None) is None
    assert normalize_hash("") is None
    assert normalize_hash("   ") is None
    assert normalize_hash(17) is None


def test_action_mask_idle_is_neutral_and_cycle_walks_candidates():
    assert action_mask("idle", 0) == 0
    assert action_mask("idle", 999) == 0
    # cycle: two frames per candidate, 18 candidates, shooting always on.
    from touhou_rl.v400.gym.actions import cand_to_mask

    for frame in range(0, 40):
        assert action_mask("cycle", frame) == cand_to_mask((frame // 2) % 18, 0)
    assert action_mask("cycle", 0) == action_mask("cycle", 1)
    assert action_mask("cycle", 2) == cand_to_mask(1, 0)


def test_first_divergence_and_compare_pair():
    assert first_divergence(["a", "b"], ["a", "b"]) is None
    assert first_divergence(["a", "b"], ["a", "c"]) == 1
    assert first_divergence(["a"], ["a", "b"]) == 1
    assert first_divergence(["a", "b"], ["a"]) == 1

    same = compare_sequence_pair(["a", "b"], ["a", "b"])
    assert same["mismatch_count"] == 0 and same["first_mismatch_frame"] is None

    diff = compare_sequence_pair(["a", "b", "c"], ["a", "x", "c"])
    assert diff["mismatch_count"] == 1
    assert diff["first_mismatch_frame"] == 1
    assert diff["details"][0]["frame"] == 1

    short = compare_sequence_pair(["a", "b", "c"], ["a", "b"])
    assert short["mismatch_count"] == 1
    assert short["first_mismatch_frame"] == 2
    cut = compare_sequence_pair(["a", "b", "c"], ["a", "b"], ignore_length=True)
    assert cut["mismatch_count"] == 0


# ---------------------------------------------------------------------------
# passing slice
# ---------------------------------------------------------------------------
def test_identical_resets_pass_and_report_is_schema_tagged(fake_slice, tmp_path):
    out = tmp_path / "nested" / "consistency.json"
    envs = [FakeEnv(hashes(5)) for _ in range(3)]
    report = run(fake_slice, envs, out=out)

    assert report["schema"] == SCHEMA
    assert report["status"] == "pass"
    assert runtime.report_exit_code(report) == 0
    assert report["mode"] == "frames"
    assert report["totals"] == {"frames": 15, "resets": 3, "errors": 0, "stale": 0}
    seed = report["seeds"][0]
    assert seed["identical"] is True
    assert seed["mismatch_count"] == 0
    assert seed["first_mismatch_frame"] is None
    assert [item["sequence_sha256"] for item in seed["resets"]] == [
        sequence_sha256(hashes(5))
    ] * 3
    assert all(item["mismatch"] == 0 for item in seed["resets"])
    assert all(item["hash_count"] == 5 for item in seed["resets"])
    assert report["engine"]["sha256"] == hashlib.sha256(
        (fake_slice[0]).read_bytes()
    ).hexdigest()

    # every engine process got its own shared-memory name
    shm_names = [item["shm_name"] for item in seed["resets"]]
    assert len(set(shm_names)) == 3
    assert all("v410c-" in name for name in shm_names)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["schema"] == SCHEMA
    assert written["status"] == "pass"


def test_reset_hash_is_recorded_and_must_agree(fake_slice):
    ok = run(fake_slice, [FakeEnv(hashes(5), reset_hash="cd" * 32) for _ in range(3)])
    assert ok["status"] == "pass"
    assert ok["seeds"][0]["resets"][0]["reset_hash"] == "cd" * 32

    envs = [FakeEnv(hashes(5), reset_hash="cd" * 32) for _ in range(2)]
    envs.append(FakeEnv(hashes(5), reset_hash="ef" * 32))
    bad = run(fake_slice, envs)
    assert bad["status"] == "fail"
    assert bad["seeds"][0]["reset_hash_mismatch"] is True
    assert any("RESET hash" in item for item in bad["failures"])


def test_game_over_repetitions_still_compare(fake_slice):
    envs = [FakeEnv(hashes(5), game_over_at=3) for _ in range(3)]
    report = run(fake_slice, envs)
    assert report["status"] == "pass"
    assert [item["game_over_frame"] for item in report["seeds"][0]["resets"]] == [3, 3, 3]
    # the game-over frame's hash is recorded before the loop stops
    assert all(item["frames"] == 4 for item in report["seeds"][0]["resets"])


# ---------------------------------------------------------------------------
# failing slices
# ---------------------------------------------------------------------------
def test_single_frame_difference_fails_with_first_mismatch(fake_slice):
    base = hashes(5)
    other = list(base)
    other[2] = "ff" * 32
    envs = [FakeEnv(base), FakeEnv(base), FakeEnv(other)]
    report = run(fake_slice, envs)

    assert report["status"] == "fail"
    assert runtime.report_exit_code(report) == 1
    seed = report["seeds"][0]
    assert seed["identical"] is False
    assert seed["mismatch_count"] == 1
    assert seed["first_mismatch_frame"] == 2
    assert seed["resets"][2]["mismatch"] == 1
    assert seed["resets"][2]["first_mismatch_frame"] == 2
    assert seed["mismatch_details"][0]["iteration"] == 2
    assert any("mismatch" in item for item in report["failures"])


def test_frame_counter_jump_is_an_error_and_stale(fake_slice):
    base = hashes(5)
    envs = [FakeEnv(base) for _ in range(2)]
    envs.append(FakeEnv(base, frame_jump_at=2))
    report = run(fake_slice, envs)

    assert report["status"] == "fail"
    seed = report["seeds"][0]
    assert seed["stale"] == 1
    cut = seed["resets"][2]
    assert cut["frames"] == 2
    assert cut["stale"] == 1
    assert any("frame counter" in item for item in cut["errors"])
    assert seed["mismatch_count"] >= 1  # the shortened sequence differs too


def test_advance_count_other_than_one_fails(fake_slice):
    envs = [FakeEnv(hashes(5)) for _ in range(2)]
    envs.append(FakeEnv(hashes(5), advanced=2))
    report = run(fake_slice, envs)

    assert report["status"] == "fail"
    bad = report["seeds"][0]["resets"][2]
    assert bad["frames"] == 0
    assert any("advanced=2" in item for item in bad["errors"])


def test_none_hash_fails(fake_slice):
    base = hashes(5)
    other = list(base)
    other[1] = None
    envs = [FakeEnv(base) for _ in range(2)] + [FakeEnv(other)]
    report = run(fake_slice, envs)

    assert report["status"] == "fail"
    bad = report["seeds"][0]["resets"][2]
    assert bad["frames"] == 1
    assert any("empty engine hash" in item for item in bad["errors"])


def test_advance_exception_is_journalled(fake_slice):
    base = hashes(5)
    envs = [FakeEnv(base) for _ in range(2)] + [FakeEnv(base, advance_error_at=3)]
    report = run(fake_slice, envs)

    assert report["status"] == "fail"
    bad = report["seeds"][0]["resets"][2]
    assert bad["frames"] == 3
    assert any("advance failed" in item for item in bad["errors"])


def test_reset_exception_is_journalled(fake_slice):
    envs = [FakeEnv(hashes(5))] + [FakeEnv(hashes(5), reset_error="no stage")] * 2
    report = run(fake_slice, envs)

    assert report["status"] == "fail"
    bad = report["seeds"][0]["resets"][1]
    assert bad["frames"] == 0
    assert any("reset failed" in item for item in bad["errors"])


def test_env_start_failure_is_journalled(fake_slice):
    engine, data = fake_slice

    def factory(*args, **kwargs):
        raise OSError("engine refused to start")

    report = run_consistency(
        engine=engine,
        data_dir=data,
        seeds=[1],
        resets=2,
        frames=5,
        role="shadow",
        env_factory=factory,
        start_factory=lambda **kw: dict(kw),
    )
    assert report["status"] == "fail"
    assert report["totals"]["resets"] == 2
    assert any("env start failed" in item for item in report["failures"])


# ---------------------------------------------------------------------------
# seeds, pixel check, wall-clock mode, arguments
# ---------------------------------------------------------------------------
def test_cross_seed_divergence_is_recorded_but_not_a_failure(fake_slice):
    envs = [FakeEnv(hashes(5, tag="aa")) for _ in range(3)]
    envs += [FakeEnv(hashes(5, tag="bb")) for _ in range(3)]
    report = run(fake_slice, envs, seeds=[1, 2], resets=3)

    assert report["status"] == "pass"
    assert report["cross_seed"] == [
        {
            "a": 1,
            "b": 2,
            "first_divergence_frame": 0,
            "identical": False,
            "frames": [5, 5],
        }
    ]
    assert report["cross_seed"][0]["first_divergence_frame"] is not None


def test_pixel_check_requires_env_role(fake_slice):
    engine, data = fake_slice
    with pytest.raises(ConsistencyError):
        run_consistency(
            engine=engine,
            data_dir=data,
            seeds=[1],
            resets=1,
            frames=PIXEL_EVERY,
            role="shadow",
            pixel_check=True,
            env_factory=make_factory([FakeEnv(hashes(PIXEL_EVERY))]),
            start_factory=lambda **kw: dict(kw),
        )


def test_pixel_sequences_are_hashed_and_compared(fake_slice):
    base = hashes(PIXEL_EVERY * 2)
    envs = [FakeEnv(base, shm=FakeShm(0)) for _ in range(2)]
    report = run(fake_slice, envs, role="env", frames=PIXEL_EVERY * 2, resets=2,
                 pixel_check=True)

    assert report["status"] == "pass"
    assert report["pixel_check"]["enabled"] is True
    assert report["pixel_check"]["samples"] == 4
    first = report["seeds"][0]["resets"][0]
    assert first["pixel_samples"] == 2
    assert first["pixel_sequence_sha"] == report["seeds"][0]["pixel_sequence_sha256"]
    assert report["seeds"][0]["pixel_identical"] is True

    # one repetition renders different bytes -> pixel failure
    envs = [FakeEnv(base, shm=FakeShm(0)), FakeEnv(base, shm=FakeShm(9))]
    bad = run(fake_slice, envs, role="env", frames=PIXEL_EVERY * 2, resets=2,
              pixel_check=True)
    assert bad["status"] == "fail"
    assert bad["seeds"][0]["pixel_identical"] is False


def test_minutes_mode_repeats_until_the_budget_is_spent(fake_slice):
    step = 0.05

    class Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def __call__(self) -> float:
            value = self.now
            self.now += step
            return value

    envs = [FakeEnv(hashes(5)) for _ in range(10)]
    engine, data = fake_slice
    report = run_consistency(
        engine=engine,
        data_dir=data,
        seeds=[1],
        resets=2,
        frames=5,
        role="shadow",
        minutes=0.002,
        env_factory=make_factory(envs),
        start_factory=lambda **kw: dict(kw),
        clock=Clock(),
    )
    assert report["mode"] == "stability"
    assert report["stability"]["iterations"] >= 1
    assert report["stability"]["minutes"] == 0.002
    assert report["totals"]["resets"] == report["stability"]["iterations"]
    assert report["totals"]["frames"] >= 0
    assert report["status"] in ("pass", "fail")  # a cut repetition is not a crash
    for seed in report["seeds"]:
        assert seed["resets"][0]["budget_cut"] in (True, False)


def test_argument_validation(fake_slice, tmp_path):
    engine, data = fake_slice

    def call(**overrides):
        kwargs = dict(
            seeds=[1], resets=1, frames=1, role="shadow",
            env_factory=make_factory([FakeEnv(hashes(1))]),
            start_factory=lambda **kw: dict(kw),
        )
        kwargs.update(overrides)
        return run_consistency(engine=engine, data_dir=data, **kwargs)

    with pytest.raises(ConsistencyError):
        call(seeds=[])
    with pytest.raises(ConsistencyError):
        call(seeds=[1, 1])
    with pytest.raises(ConsistencyError):
        call(role="renderer")
    with pytest.raises(ConsistencyError):
        call(resets=0)
    with pytest.raises(ConsistencyError):
        call(frames=0)
    with pytest.raises(ConsistencyError):
        call(minutes=-1.0)
    with pytest.raises(ConsistencyError):
        run_consistency(engine=tmp_path / "missing", data_dir=data, seeds=[1],
                        env_factory=make_factory([FakeEnv(hashes(1))]),
                        start_factory=lambda **kw: dict(kw))
    with pytest.raises(ConsistencyError):
        run_consistency(engine=engine, data_dir=tmp_path / "no-data", seeds=[1],
                        env_factory=make_factory([FakeEnv(hashes(1))]),
                        start_factory=lambda **kw: dict(kw))


def test_cli_parse_seeds_and_exit_code(fake_slice):
    from tools.rl.v410_consistency import build_parser, parse_seeds

    assert parse_seeds("1, 2,3") == [1, 2, 3]
    with pytest.raises(Exception):
        parse_seeds("1,x")
    args = build_parser().parse_args(
        ["--engine", "e", "--data-dir", "d", "--seeds", "7", "--frames", "9"]
    )
    assert args.seeds == [7] and args.frames == 9
    assert args.role == "shadow" and args.pattern == "idle"
