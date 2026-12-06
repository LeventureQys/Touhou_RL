"""WP01.2b baseline-runner tests: pure logic, no engine, no WSL, no GL.

The fake environment implements exactly the duck-typed gym surface
``run_episode`` uses (``reset(start)``, ``step(cand, bomb)`` and the
``frame`` / ``state`` / ``events`` / ``game_over`` attributes of ``info``), so
every case here runs without ``th08-modern``, without xvfb and without shared
memory.  The JSON structure assertions cover the report the tool writes; the
real numbers only ever come from the WSL run recorded in
``Document/Update/Alpha/v4.1.0/evidence/WP01/baselines.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct

import numpy as np
import pytest

from tools.rl import v410_baselines as B
from touhou_rl.spec import BTN_LEFT, BTN_RIGHT
from touhou_rl.v400.gym.actions import N_CAND, cand_to_mask
from touhou_rl.v400.gym.env import (
    F_BOMBS,
    F_DEATHS,
    F_LIVES,
    F_SCORE,
    F_STAGE,
    F_POWER,
)
from touhou_rl.v410.boundary import assert_no_privilege


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def f32(value: float) -> int:
    """The bit pattern the engine publishes for a float state field."""

    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def make_state(
    *,
    stage: int = 0,
    deaths: float = 0.0,
    lives: float = 3.0,
    bombs: float = 3.0,
    score: int = 0,
    power: float = 0.0,
) -> dict[int, int]:
    state = {index: 0 for index in range(25)}
    state[F_STAGE] = int(stage)
    state[F_SCORE] = int(score)
    state[F_DEATHS] = f32(deaths)
    state[F_LIVES] = f32(lives)
    state[F_BOMBS] = f32(bombs)
    state[F_POWER] = f32(power)
    return state


class FakeClock:
    """Deterministic wall clock: the fake env advances it by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class FakeInfo:
    def __init__(self, *, frame, state, game_over=False, events=()) -> None:
        self.frame = int(frame)
        self.state = state
        self.game_over = bool(game_over)
        self.events = list(events)


class FakeEnv:
    """Scripted engine stand-in: one entry per decision step.

    ``deaths_at`` holds the *cumulative* death count after step ``i``;
    ``stage_change_at`` flips ``F_STAGE`` to 1 from step ``i`` on;
    ``game_over_at``/``exit_at``/``crash_at`` are step indices.
    """

    def __init__(
        self,
        *,
        decision_frames: int = 2,
        start_frame: int = 0,
        deaths_at: dict[int, float] | None = None,
        stage_change_at: int | None = None,
        game_over_at: int | None = None,
        exit_at: int | None = None,
        crash_at: int | None = None,
        frame_stall: bool = False,
        reset_error: str | None = None,
        state_none: bool = False,
        clock: FakeClock | None = None,
    ) -> None:
        self.decision_frames = int(decision_frames)
        self.start_frame = int(start_frame)
        self.deaths_at = dict(deaths_at or {})
        self.stage_change_at = stage_change_at
        self.game_over_at = game_over_at
        self.exit_at = exit_at
        self.crash_at = crash_at
        self.frame_stall = bool(frame_stall)
        self.reset_error = reset_error
        self.state_none = state_none
        self.clock = clock
        self.closed = False
        self.reset_calls: list[object] = []
        self.calls: list[tuple[int, int]] = []
        self._step = 0

    # -- context manager --------------------------------------------------
    def __enter__(self) -> "FakeEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed = True

    # -- gym surface ------------------------------------------------------
    def reset(self, start):
        if self.reset_error is not None:
            raise RuntimeError(self.reset_error)
        self.reset_calls.append(start)
        self._step = 0
        if self.clock is not None:
            self.clock.advance(0.5)
        if self.state_none:
            return None, FakeInfo(frame=self.start_frame, state=None)
        return None, FakeInfo(frame=self.start_frame, state=self._state(0))

    def step(self, cand: int, bomb: int = 0):
        index = self._step
        self._step += 1
        self.calls.append((int(cand), int(bomb)))
        if self.crash_at == index:
            raise RuntimeError("scripted harness death")
        if self.clock is not None:
            self.clock.advance(0.01)
        game_over = self.game_over_at == index
        events: list[str] = []
        if game_over:
            events.append("game_over")
        if self.exit_at == index:
            events.append("exit")
        frame = self.start_frame if self.frame_stall else (
            self.start_frame + (index + 1) * self.decision_frames
        )
        return (
            None,
            0.0,
            game_over,
            False,
            FakeInfo(
                frame=frame,
                state=self._state(index),
                game_over=game_over,
                events=events,
            ),
        )

    # -- internals --------------------------------------------------------
    def _state(self, index: int) -> dict[int, int]:
        stage = 1 if (
            self.stage_change_at is not None and index >= self.stage_change_at
        ) else 0
        deaths = self.deaths_at.get(index, 0.0)
        return make_state(stage=stage, deaths=deaths)


class RecordingFactory:
    """Env factory recording call arguments and handing out fresh fakes."""

    def __init__(self, builder) -> None:
        self._builder = builder
        self.calls: list[dict[str, object]] = []
        self.envs: list[FakeEnv] = []

    def __call__(self, engine, data_dir, *, shm_name, role, max_frames):
        self.calls.append(
            {
                "engine": str(engine),
                "data_dir": str(data_dir),
                "shm_name": shm_name,
                "role": role,
                "max_frames": int(max_frames),
            }
        )
        env = self._builder(len(self.calls) - 1)
        self.envs.append(env)
        return env


@pytest.fixture
def engine_tree(tmp_path):
    engine = tmp_path / "th08-modern"
    engine.write_bytes(b"\x7fELF-v410-baselines-fake-engine\x00")
    data = tmp_path / "game"
    data.mkdir()
    return engine, data


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("policy,cand", [("still", 0), ("fixed_east", 3), ("fixed_west", 7)])
def test_fixed_policy_actions_do_not_need_an_rng(policy, cand):
    assert B.policy_choice(policy) == (cand, 0)


def test_fixed_policies_hold_the_documented_directions():
    east = cand_to_mask(3, 0)
    west = cand_to_mask(7, 0)
    assert east & BTN_RIGHT and not east & BTN_LEFT
    assert west & BTN_LEFT and not west & BTN_RIGHT
    idle = cand_to_mask(0, 0)
    assert idle & (BTN_RIGHT | BTN_LEFT) == 0


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="unknown policy"):
        B.policy_choice("sprint")
    with pytest.raises(ValueError, match="unknown policy"):
        B.policy_choice("sprint", B.make_rng(1))


def test_random_policy_requires_an_rng():
    with pytest.raises(ValueError, match="needs an np.random.Generator"):
        B.policy_choice("random")


def test_random_policy_is_reproducible_from_the_seed():
    rng_a = B.make_rng(1)
    rng_b = B.make_rng(1)
    first = [B.policy_choice("random", rng_a) for _ in range(80)]
    second = [B.policy_choice("random", rng_b) for _ in range(80)]
    assert first == second
    assert all(0 <= cand < N_CAND and bomb == 0 for cand, bomb in first)
    assert len({cand for cand, _ in first}) > 6

    rng_c = B.make_rng(2)
    other = [B.policy_choice("random", rng_c) for _ in range(80)]
    assert other != first


def test_random_rng_stream_is_the_documented_formula():
    ours = B.make_rng(7)
    reference = np.random.default_rng(7 * B.RNG_STRIDE + B.RNG_SALT)
    assert [int(ours.integers(0, N_CAND)) for _ in range(40)] == [
        int(reference.integers(0, N_CAND)) for _ in range(40)
    ]


# ---------------------------------------------------------------------------
# termination
# ---------------------------------------------------------------------------
def test_termination_events_use_pixel_event_names_only():
    events = B.termination_events(game_over=True, stage_clear=True, death=True)
    assert set(events) == {
        "game_over_visible",
        "stage_clear_visible",
        "death_visible",
        "menu_visible",
        "paused_visible",
    }
    assert_no_privilege(events)  # no privileged key smuggled in


@pytest.mark.parametrize(
    "flags, frame, cap, expected",
    [
        ({"game_over": True, "stage_clear": True, "death": True}, 10, 100, "game_over"),
        ({"game_over": True}, 10, 100, "game_over"),
        ({"stage_clear": True, "death": True}, 10, 100, "stage_clear"),
        ({"death": True}, 10, 100, "first_death"),
        ({}, 99, 100, None),
        ({}, 100, 100, "cap"),
        ({}, 250, 100, "cap"),
    ],
)
def test_termination_precedence_matches_the_boundary_module(flags, frame, cap, expected):
    assert B.classify_engine_termination(
        B.termination_events(**flags), frame=frame, cap=cap
    ) == expected


# ---------------------------------------------------------------------------
# episode loop
# ---------------------------------------------------------------------------
def test_still_episode_runs_to_the_cap():
    env = FakeEnv()
    result = B.run_episode(env, policy="still", seed=1, max_frames=10)
    assert result["end"] == "cap"
    assert result["frames"] == 10
    assert result["decisions"] == 5
    assert result["end_frame"] == 10
    assert result["cand_counts"] == {"0": 5}
    assert result["status"] == "ok"
    assert result["anomalies"] == []
    assert env.calls == [(0, 0)] * 5
    assert env.reset_calls[0].seed == 1
    assert env.reset_calls[0].resources == "standard"
    assert env.reset_calls[0].stage == 0
    assert result["start"]["deaths"] == 0.0
    assert result["start"]["lives"] == 3.0
    assert result["final"]["deaths"] == 0.0


def test_game_over_episode_stops_at_the_engine_flag():
    result = B.run_episode(FakeEnv(game_over_at=2), policy="fixed_east", seed=3,
                           max_frames=100)
    assert result["end"] == "game_over"
    assert result["end_frame"] == 6
    assert result["game_over_frame"] == 6
    assert result["decisions"] == 3
    assert result["first_death_frame"] is None
    assert result["stage_clear_frame"] is None
    assert result["terminal_events"] == ["game_over"]


def test_first_death_episode_records_the_frame_and_delta():
    result = B.run_episode(
        FakeEnv(deaths_at={3: 1.0}), policy="still", seed=2, max_frames=100
    )
    assert result["end"] == "first_death"
    assert result["end_frame"] == 8
    assert result["first_death_frame"] == 8
    assert result["final"]["deaths"] == 1.0
    assert result["deaths_delta"] == 1.0
    assert result["decisions"] == 4


def test_stage_clear_episode_is_not_reported_as_a_death():
    result = B.run_episode(
        FakeEnv(stage_change_at=2), policy="random", seed=4, max_frames=100
    )
    assert result["end"] == "stage_clear"
    assert result["end_frame"] == 6
    assert result["stage_clear_frame"] == 6
    assert result["final"]["deaths"] == 0.0


def test_stage_clear_outranks_a_simultaneous_death():
    result = B.run_episode(
        FakeEnv(stage_change_at=2, deaths_at={2: 1.0}),
        policy="still",
        seed=1,
        max_frames=100,
    )
    assert result["end"] == "stage_clear"
    assert result["deaths_delta"] == 1.0


def test_game_over_outranks_stage_clear_and_death():
    result = B.run_episode(
        FakeEnv(game_over_at=1, stage_change_at=1, deaths_at={1: 1.0}),
        policy="still",
        seed=1,
        max_frames=100,
    )
    assert result["end"] == "game_over"
    assert result["end_frame"] == 4


def test_engine_exit_without_game_over_is_an_anomaly():
    result = B.run_episode(FakeEnv(exit_at=1), policy="still", seed=1, max_frames=100)
    assert result["end"] == "engine_exit"
    assert result["status"] == "fail"
    assert result["anomalies"] and "engine exit" in result["anomalies"][0]


def test_step_failure_keeps_the_frames_it_reached():
    result = B.run_episode(FakeEnv(crash_at=2), policy="still", seed=1, max_frames=100)
    assert result["end"] == "error"
    assert result["status"] == "fail"
    assert result["frames"] == 4
    assert result["decisions"] == 2
    assert "scripted harness death" in result["anomalies"][0]


def test_stalled_frame_counter_is_an_anomaly_not_survival():
    result = B.run_episode(FakeEnv(frame_stall=True), policy="still", seed=1,
                           max_frames=100)
    assert result["end"] == "engine_stall"
    assert result["status"] == "fail"
    assert "did not advance" in result["anomalies"][0]
    assert result["decisions"] == 1


def test_reset_failure_is_recorded_not_raised():
    result = B.run_episode(FakeEnv(reset_error="boom"), policy="still", seed=1,
                           max_frames=100)
    assert result["end"] == "error"
    assert result["status"] == "fail"
    assert result["frames"] == 0
    assert "reset failed" in result["anomalies"][0]


def test_missing_state_block_after_reset_is_recorded():
    result = B.run_episode(FakeEnv(state_none=True), policy="still", seed=1,
                           max_frames=100)
    assert result["end"] == "error"
    assert result["status"] == "fail"
    assert "state unreadable" in result["anomalies"][0]


def test_timing_and_throughput_figures_come_from_the_clock():
    clock = FakeClock()
    env = FakeEnv(clock=clock)
    result = B.run_episode(env, policy="still", seed=1, max_frames=10, clock=clock)
    assert result["frames"] == 10
    assert result["decisions"] == 5
    assert result["reset_seconds"] == pytest.approx(0.5)
    assert result["loop_seconds"] == pytest.approx(0.05)
    assert result["wall_seconds"] == pytest.approx(0.55)
    assert result["fps_frames"] == pytest.approx(200.0)
    assert result["fps_decisions"] == pytest.approx(100.0)


def test_random_episode_actions_stay_inside_the_candidate_space():
    result = B.run_episode(FakeEnv(), policy="random", seed=9, max_frames=40)
    assert result["end"] == "cap"
    assert set(result["cand_counts"]) <= {str(index) for index in range(N_CAND)}
    assert sum(result["cand_counts"].values()) == result["decisions"] == 20


def test_max_frames_must_be_positive():
    with pytest.raises(ValueError, match="max_frames must be positive"):
        B.run_episode(FakeEnv(), policy="still", seed=1, max_frames=0)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def test_run_baselines_report_structure(engine_tree, tmp_path):
    engine, data = engine_tree
    factory = RecordingFactory(
        lambda index: FakeEnv(deaths_at={3: 1.0}, clock=FakeClock())
    )
    out = tmp_path / "baselines.json"
    report = B.run_baselines(
        engine=engine,
        data_dir=data,
        seeds=[1, 2],
        policies=["still", "random"],
        max_frames=50,
        out=out,
        quiet=True,
        env_factory=factory,
    )

    assert report["schema"] == "v410-baselines/1"
    assert report["wp"] == "WP01.2b"
    assert report["role"] == "shadow"
    assert report["privilege"] == "engine_state_readonly"
    assert report["engine"]["sha256"] == hashlib.sha256(
        engine.read_bytes()
    ).hexdigest()
    assert report["boundary"]["strict_pixel_evidence"] is False
    assert report["config"]["seeds"] == [1, 2]
    assert report["config"]["policies"] == ["still", "random"]
    assert report["config"]["max_frames"] == 50
    assert report["config"]["stage"] == 0
    assert report["config"]["difficulty"] == "normal"
    assert report["config"]["team"] == 0
    assert report["config"]["decision_frames"] == 2
    assert report["status"] == "pass"

    assert len(report["results"]) == 4
    for row in report["results"]:
        assert set(
            [
                "policy",
                "seed",
                "end",
                "end_frame",
                "frames",
                "decisions",
                "start",
                "final",
                "fps_frames",
                "fps_decisions",
                "wall_seconds",
                "anomalies",
                "status",
            ]
        ) <= set(row)
        assert row["end"] == "first_death"
        assert row["frames"] == 8
        assert row["decisions"] == 4
        assert row["status"] == "ok"

    assert set(report["summary"]) == {"still", "random", "overall"}
    assert report["summary"]["still"]["frames"] == {
        "mean": 8.0,
        "median": 8.0,
        "min": 8,
        "max": 8,
    }
    assert report["summary"]["still"]["ends"] == {"first_death": 2}
    assert report["summary"]["still"]["runs"] == 2
    assert report["summary"]["still"]["decisions_per_second"] > 0
    assert report["summary"]["still"]["frames_per_second"] > 0
    assert report["summary"]["overall"]["ends"] == {"first_death": 4}
    assert report["limitations"]

    # one engine per (policy, seed), never reused, never shared
    assert len(factory.calls) == 4
    assert len({call["shm_name"] for call in factory.calls}) == 4
    assert all(call["role"] == "shadow" for call in factory.calls)
    assert all(call["max_frames"] == 50 for call in factory.calls)
    assert all(env.closed for env in factory.envs)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == report
    assert "NaN" not in out.read_text(encoding="utf-8")


def test_run_baselines_status_fails_when_an_engine_dies(engine_tree):
    engine, data = engine_tree
    factory = RecordingFactory(lambda index: FakeEnv(exit_at=1))
    report = B.run_baselines(
        engine=engine,
        data_dir=data,
        seeds=[1],
        policies=["still"],
        max_frames=20,
        quiet=True,
        env_factory=factory,
    )
    assert report["status"] == "fail"
    assert report["results"][0]["end"] == "engine_exit"
    assert report["summary"]["overall"]["status"] == "fail"
    assert B.report_exit_code(report) == 1


def test_run_baselines_records_a_factory_failure_as_a_failed_row(engine_tree):
    engine, data = engine_tree

    def broken(engine_path, data_dir, *, shm_name, role, max_frames):
        raise RuntimeError("cannot start engine")

    report = B.run_baselines(
        engine=engine,
        data_dir=data,
        seeds=[1],
        policies=["still"],
        max_frames=20,
        quiet=True,
        env_factory=broken,
    )
    row = report["results"][0]
    assert row["status"] == "fail"
    assert row["end"] == "error"
    assert "cannot start engine" in row["anomalies"][0]
    assert report["status"] == "fail"


def test_run_baselines_rejects_unusable_arguments(engine_tree, tmp_path):
    engine, data = engine_tree
    with pytest.raises(B.BaselinesError, match="engine binary not found"):
        B.run_baselines(
            engine=tmp_path / "missing",
            data_dir=data,
            seeds=[1],
            policies=["still"],
            quiet=True,
        )
    with pytest.raises(B.BaselinesError, match="data directory not found"):
        B.run_baselines(
            engine=engine,
            data_dir=tmp_path / "missing-data",
            seeds=[1],
            policies=["still"],
            quiet=True,
        )
    with pytest.raises(B.BaselinesError, match="unknown policy"):
        B.run_baselines(
            engine=engine,
            data_dir=data,
            seeds=[1],
            policies=["sprint"],
            quiet=True,
        )
    with pytest.raises(B.BaselinesError, match="--max-frames must be positive"):
        B.run_baselines(
            engine=engine,
            data_dir=data,
            seeds=[1],
            policies=["still"],
            max_frames=0,
            quiet=True,
        )
    with pytest.raises(B.BaselinesError, match="seed out of range"):
        B.run_baselines(
            engine=engine,
            data_dir=data,
            seeds=[70000],
            policies=["still"],
            quiet=True,
        )


def test_write_report_creates_parent_directories(tmp_path):
    path = tmp_path / "deep" / "nested" / "report.json"
    B.write_report({"schema": B.SCHEMA}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"schema": B.SCHEMA}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_parser_defaults_match_the_contract():
    args = B.build_parser().parse_args(["--engine", "engine", "--data-dir", "data"])
    assert args.seeds == [1, 2, 3]
    assert args.policies == ["random", "still", "fixed_east", "fixed_west"]
    assert args.max_frames == 19887
    assert args.stage == 0
    assert args.difficulty == "normal"
    assert args.team == 0
    assert args.role == "shadow"
    assert args.out is None
    assert args.quiet is False


def test_parse_seeds_and_policies_reject_garbage():
    assert B.parse_seeds(" 4, 5 ,6 ") == [4, 5, 6]
    assert B.parse_policies("still,random") == ["still", "random"]
    with pytest.raises(argparse.ArgumentTypeError):
        B.parse_seeds("1,x")
    with pytest.raises(argparse.ArgumentTypeError):
        B.parse_seeds(" , ")
    with pytest.raises(argparse.ArgumentTypeError):
        B.parse_policies("sprint")
    with pytest.raises(argparse.ArgumentTypeError):
        B.parse_policies("")


def test_main_returns_two_for_a_missing_engine(tmp_path, capsys):
    code = B.main(
        ["--engine", str(tmp_path / "nope"), "--data-dir", str(tmp_path), "--quiet"]
    )
    assert code == 2
    assert "engine binary not found" in capsys.readouterr().err


def test_report_exit_code_tracks_status():
    assert B.report_exit_code({"status": "pass"}) == 0
    assert B.report_exit_code({"status": "fail"}) == 1
