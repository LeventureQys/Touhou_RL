"""T08 tests — the v4.2.0 SHOOT-pulse evaluator, engine-free.

``tools/rl/v420_eval_shoot.py`` is the v4.1.0 closed-loop ruler plus one
behaviour difference: one frame of every ``shoot_pulse_period`` decisions
carries ``mask & ~(BTN_SHOOT|BTN_BOMB)`` so the engine sees the ``SHOOT``
rising edge it needs (T08 ``CLEAR_REACHABILITY.md``).  Nothing here launches the
engine; what is pinned instead is everything that could silently make a number
incomparable or a release frame vanish:

* the **pulse arithmetic** — decision ``i`` is a release decision iff
  ``(i + 1) % period == 0``, the release frame is that decision's last STEP
  frame, every other frame carries the unmodified candidate mask, and a
  one-STEP decision never releases;
* the **fail-closed rules** — ``period = 0`` (or negative/None/bool) is refused
  by the arithmetic, by the record validator and by the CLI *before* any engine
  could exist; the ``strided`` window is refused because it has no separate last
  frame; there is no flag that turns the pulse off or changes the candidate set;
* the **episode identity** — every record states ``shoot_pulse_period``, its
  field set is the v4.1.0 field set plus exactly that one field, and the frozen
  v4.1.0 validator still runs (on a copy whose only changed values are the two
  frozen identity values);
* the **mixed-table refusal** — ``check_same_pulse_period`` and
  ``--merge-summaries`` refuse different periods, a missing period, and any
  v4.1.0 summary (which has no period at all);
* the **control mode** — the tape record must account for every frame it shot
  and every release it applied, so the positive/negative control numbers cannot
  be produced by something other than the pulse;
* the **old instrument is untouched** — sha256 of
  ``tools/rl/v410_student_eval.py`` and ``tools/rl/v400_student_eval.py`` is
  pinned, their git status is checked, and their source is proved to contain no
  SHOOT/pulse/release path at all.

No test starts the game, downloads data or writes outside pytest's ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "rl" / "v420_eval_shoot.py"
V410 = ROOT / "tools" / "rl" / "v410_student_eval.py"
V400 = ROOT / "tools" / "rl" / "v400_student_eval.py"
CONFIG_AUDIT = ROOT / "configs" / "v420" / "rl-engine-audit.json"
CONFIG_PILOT = ROOT / "configs" / "v420" / "rl-engine-pilot.json"
EVIDENCE = (ROOT / "Document" / "Update" / "Alpha" / "v4.2.0" / "evidence"
            / "T08" / "eval_shoot_pulse.json")

#: sha256 of the frozen v4.1.0 ruler and of the v4.0.0 runner it reuses.  These
#: files are read-only for the whole v4.2.0 T08 task; a change here means the
#: instrument that produced every v4.1.0 number moved.
V410_SHA256 = "2db2caaf9089c1698cef9b6a682991a7594ebac47ae93244c3d9932591eddddc"
V400_SHA256 = "7bccf2409cd31065a4e0e3148f03672fc764b1e562986e47404ed989e843c1a2"

#: The frozen clear tape (the positive control) and its frozen numbers.
CLEAR_SHARD_SHA256 = (
    "f759de7dacc78343dec8825da5de14942e749b8a5a2c5319304e513d1618b7b9")
POSITIVE_FRAMES = 13195
POSITIVE_SCORE = 2631430
NEGATIVE_FRAMES = 15564
NEGATIVE_SCORE_AT_13195 = 141379


def _load_tool() -> "object":
    """Load the tool the way the other ``tools/rl`` tests do, without the engine."""

    spec = importlib.util.spec_from_file_location("v420_eval_shoot_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses/typing need the module registered
    spec.loader.exec_module(module)
    return module


TOOL_MODULE = _load_tool()
V410_MODULE = TOOL_MODULE._V410
N_ACTIONS = int(TOOL_MODULE.N_ACTIONS)
BTN_SHOOT = 1 << 0
BTN_BOMB = 1 << 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# fixtures: a synthetic episode run, a real checkpoint identity, a tape
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> Path:
    """A stand-in engine file: only its sha256 is ever read by these tests."""

    path = tmp_path_factory.mktemp("engine") / "th08-modern"
    path.write_bytes(b"stand-in engine binary for the engine-free tests\n")
    return path


@pytest.fixture(scope="module")
def checkpoint(engine) -> "object":
    """The real WP04.2 B0 pre-registration, as a ``CheckpointInfo``."""

    pin = TOOL_MODULE.ARM_PINS["B0"]
    return TOOL_MODULE.CheckpointInfo(
        path=".tmp_v420_data/T06/checkpoints/a0_seed0_step5000.pt",
        sha256="96cb219eac83391f42b18ea656b5a6c5ac81e97cd1fd8c1e2c0d404aee6b89ad",
        schema="v410-wp04-bc-arm-checkpoint/1",
        arm=pin.name,
        family=pin.family,
        model_class=pin.model_class,
        model_config={},
        parameters=int(pin.parameters),
        seed=0,
        epochs=41,
        last_epoch=41,
        metrics={},
        bomb_head=bool(pin.bomb_head),
        bomb_aux_weight=float(pin.bomb_aux_weight),
        parameters_pinned=int(pin.parameters),
    )


@pytest.fixture(scope="module")
def identity(checkpoint, engine) -> dict:
    return TOOL_MODULE.policy_identity(
        checkpoint, engine=str(engine), engine_sha256=TOOL_MODULE.sha256_file(engine),
        seed=1000, stage=0, difficulty="normal", max_frames=19887,
        obs_window="consecutive", stop_on_death=False, shoot_pulse_period=48)


def synthetic_run(*, frames: int = 100, steps: int = 2, stage_start: int = 0,
                  stage_end: int = 0, stop_reason: str = "game_over",
                  exit_reason: str = "game_over", error=None,
                  bomb_logits=()) -> dict:
    """The measured block ``run_episode`` would produce, without the engine."""

    counts = np.zeros(N_ACTIONS, dtype=np.int64)
    counts[0] = int(steps)
    return {
        "frames": int(frames),
        "steps": int(steps),
        "renders": int(steps),
        "zero_advances": 0,
        "pixels_warmup_frames": 0,
        "start": {"deaths": 0.0, "lives": 3.0, "bombs": 3.0, "score": 0},
        "finish": {"deaths": 3.0, "lives": 0.0, "bombs": 3.0, "score": 1234},
        "state": {"frame": int(frames), "gameplay_frame": int(frames),
                  "stage": int(stage_end)},
        "stage_start": int(stage_start),
        "stage_end": int(stage_end),
        "stage_clear": bool(stage_end > stage_start),
        "stop_reason": stop_reason,
        "exit": exit_reason,
        "error": error,
        "action_counts": counts,
        "bomb_logits": list(bomb_logits),
        "action_sequence_sha256": hashlib.sha256(b"actions").hexdigest(),
        "policy_input_sha256": hashlib.sha256(b"observations").hexdigest(),
        "wall_s": 0.5,
        "harness_role": "env",
        "tail_generated_decisions": 0,
        "shoot": {
            "pulse_period": 48,
            "release_rule": "release_due(i, period)",
            "releases_planned": 0,
            "releases_applied": 0,
            "release_decision_indices_head": [],
            "shoot_frames": int(frames),
            "no_shoot_frames": 0,
            "shoot_rising_edges": 1,
            "distinct_masks": 1,
            "mask_trace_sha256": hashlib.sha256(b"masks").hexdigest(),
        },
        "score_at_frames": {"100": 1234},
    }


def build_record(identity, *, period: int = 48, run=None) -> dict:
    payload = dict(identity)
    payload["shoot_pulse_period"] = int(period)
    return TOOL_MODULE._assemble_episode_record(
        payload, run or synthetic_run(), bomb_head=False,
        no_bomb_note=TOOL_MODULE.NO_BOMB_WITHOUT_HEAD)


def summary_payload(record) -> dict:
    return {
        "schema": TOOL_MODULE.SUMMARY_SCHEMA,
        "kind": "dev-smoke",
        "tool": TOOL_MODULE.CONTROLLER,
        "shoot_pulse_period": int(record["shoot_pulse_period"]),
        "checkpoint": {"arm": record["arm"], "sha256": record["checkpoint_sha256"]},
        "engine": {"path": record["engine"], "sha256": record["engine_sha256"]},
        "obs_spec": {"version": record["obs_spec_version"],
                     "digest": record["obs_spec_digest"]},
        "suite": {"stage": record["stage"], "difficulty": record["difficulty"],
                  "max_frames": record["max_frames"],
                  "stop_on_death": record["stop_on_death"],
                  "obs_window": record["obs_window"]},
        "seed_policy": {"seeds_requested": [int(record["seed"])], "all_dev": True},
        "episodes": [record],
    }


# ---------------------------------------------------------------------------
# the frozen instruments really are unchanged
# ---------------------------------------------------------------------------
def test_v410_evaluator_is_byte_identical():
    assert V410.is_file(), f"missing frozen ruler: {V410}"
    assert sha256_file(V410) == V410_SHA256, (
        "tools/rl/v410_student_eval.py changed: the v4.1.0 instrument that every "
        "v4.1.0/v4.2.0 number is bound to must stay byte-identical")
    assert sha256_file(V400) == V400_SHA256, (
        "tools/rl/v400_student_eval.py changed: the v4.1.0 ruler reuses it")


def _git_status(path: Path):
    """``git status --porcelain`` for one path, or ``None`` if git is unusable."""

    try:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", str(path.relative_to(ROOT))],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            check=False)
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - no git
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.decode("utf-8", "replace")


def test_v410_evaluator_git_status_is_unchanged():
    status = _git_status(V410)
    if status is None:  # pragma: no cover - only when git itself is unusable
        pytest.skip("git is not usable from this interpreter; sha256 is pinned above")
    # The v4.1.0 ruler is untracked in this worktree (``??``) or, if it ever gets
    # committed, clean ("").  Anything else would mean it was modified/staged.
    allowed = {"", f"?? tools/rl/v410_student_eval.py"}
    assert status.strip() in allowed, (
        f"git reports a change to the frozen v4.1.0 ruler: {status!r}")
    v400_status = _git_status(V400)
    if v400_status is not None:
        assert v400_status.strip() == "", (
            f"git reports a change to the frozen v4.0.0 runner: {v400_status!r}")


def test_frozen_instruments_have_no_shoot_release_path():
    for path in (V410, V400):
        source = path.read_text(encoding="utf-8")
        lowered = source.lower()
        for token in ("shoot", "pulse", "btn_", "release_due"):
            assert token not in lowered, (
                f"{path.name} unexpectedly contains {token!r}: the v4.1.0 ruler "
                f"must keep its no-release action channel")
    new_source = TOOL.read_text(encoding="utf-8")
    assert "pulse_step_mask(" in new_source
    assert "release_due(" in new_source


# ---------------------------------------------------------------------------
# pulse arithmetic
# ---------------------------------------------------------------------------
def test_release_decision_is_every_period_th_decision():
    releases = [index for index in range(0, 480)
                if TOOL_MODULE.release_decision(index, 48)]
    assert releases[:5] == [47, 95, 143, 191, 239]
    assert releases == [index for index in range(480) if (index + 1) % 48 == 0]
    assert TOOL_MODULE.release_decision(0, 48) is False
    assert TOOL_MODULE.release_decision(47, 48) is True
    assert TOOL_MODULE.release_decision(48, 48) is False
    assert TOOL_MODULE.release_decision(0, 1) is True
    assert TOOL_MODULE.release_decision(23, 24) is True


def test_pulse_releases_only_the_last_step_frame():
    cand = 17
    mask = TOOL_MODULE.gym_actions.cand_to_mask(cand, 0)
    assert mask == 85  # focus + NW + SHOOT
    released = TOOL_MODULE.pulse_step_mask(
        mask, decision_index=47, unit=1, units=2, period=48)
    assert released == (mask & ~BTN_SHOOT & ~BTN_BOMB) == 84
    assert released & BTN_SHOOT == 0
    assert released & BTN_BOMB == 0
    # The direction/focus bits survive the release: it is a one-frame trigger
    # release, not a movement change.
    assert released & ~(BTN_SHOOT | BTN_BOMB) == mask & ~(BTN_SHOOT | BTN_BOMB)
    for decision_index in range(0, 480):
        release = (decision_index + 1) % 48 == 0
        for unit in range(2):
            step_mask = TOOL_MODULE.pulse_step_mask(
                mask, decision_index=decision_index, unit=unit, units=2,
                period=48)
            if release and unit == 1:
                assert step_mask == mask & ~BTN_SHOOT & ~BTN_BOMB
            else:
                assert step_mask == mask
    # Candidate 0 has no direction/focus bits, so its release frame is mask 0.
    assert TOOL_MODULE.pulse_step_mask(
        TOOL_MODULE.gym_actions.cand_to_mask(0, 0), decision_index=47, unit=1,
        units=2, period=48) == 0


def test_single_step_decision_never_releases():
    mask = TOOL_MODULE.gym_actions.cand_to_mask(9, 0)
    for decision_index in (47, 95, 143):
        assert TOOL_MODULE.pulse_step_mask(
            mask, decision_index=decision_index, unit=0, units=1, period=48) == mask


def test_pulse_period_zero_is_refused_arithmetically():
    for bad in (0, -1, -48):
        with pytest.raises(TOOL_MODULE.EvalError):
            TOOL_MODULE.check_shoot_pulse_period(bad)
        with pytest.raises(TOOL_MODULE.EvalError):
            TOOL_MODULE.release_decision(47, bad)
        with pytest.raises(TOOL_MODULE.EvalError):
            TOOL_MODULE.pulse_step_mask(
                TOOL_MODULE.gym_actions.cand_to_mask(0, 0), decision_index=47,
                unit=1, units=2, period=bad)
    for bad in (None, 48.0, True, "48"):
        with pytest.raises(TOOL_MODULE.EvalError):
            TOOL_MODULE.check_shoot_pulse_period(bad)


def test_expected_release_decisions_is_a_ceiling():
    assert TOOL_MODULE.expected_release_decisions(6598, 48) == 137
    assert TOOL_MODULE.expected_release_decisions(47, 48) == 0
    assert TOOL_MODULE.expected_release_decisions(48, 48) == 1
    assert TOOL_MODULE.expected_release_decisions(0, 48) == 0


def test_strided_window_is_refused():
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.check_obs_window_pulse("strided", 48)
    assert TOOL_MODULE.check_obs_window_pulse("consecutive", 48) == "consecutive"
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.check_obs_window_pulse("sideways", 48)


def test_the_loop_sends_every_decision_frame_through_the_pulse():
    source = inspect.getsource(TOOL_MODULE._run_loop)
    assert source.count("client.step(") == 2, (
        "the loop must have exactly one warm-up STEP and one decision STEP")
    assert "client.step(step_mask, want)" in source
    assert "client.step(gym_actions.cand_to_mask(0, 0), 1)" in source
    assert source.count("pulse_step_mask(") == 1
    assert ("mask, decision_index=decision_index, unit=_unit, units=units,"
            in source)


# ---------------------------------------------------------------------------
# CLI: fail closed before any engine, and no pulse-off switch
# ---------------------------------------------------------------------------
def option_strings() -> list[str]:
    return [option for action in TOOL_MODULE.build_parser()._actions
            for option in action.option_strings]


def test_cli_default_period_is_the_training_value():
    args = TOOL_MODULE.build_parser().parse_args(["--out", "x.json"])
    assert args.shoot_pulse_period == 48 == TOOL_MODULE.SHOOT_PULSE_PERIOD
    assert args.obs_window == "consecutive"


def test_cli_has_no_pulse_off_switch():
    options = option_strings()
    assert "--shoot-pulse-period" in options
    for option in options:
        lowered = option.lower()
        for banned in ("no-pulse", "no_pulse", "disable", "shoot-off", "no-release",
                       "no-shoot", "pulse-off", "pulse_off", "unpulsed"):
            assert banned not in lowered, (
                f"CLI exposes {option!r}: this ruler must not have a way to turn "
                f"the pulse off")
    assert "--seeds" in options and "--stage" in options
    assert "--obs-window" in options and "--max-frames" in options


def test_cli_refuses_period_zero_before_any_engine(tmp_path):
    out = tmp_path / "never.json"
    for bad in ("0", "-48"):
        assert TOOL_MODULE.main(["--shoot-pulse-period", bad, "--out", str(out)]) == 2
        assert not out.exists()
    # The same refusal arrives through a full (but still engine-free) command.
    engine = tmp_path / "engine"
    engine.write_bytes(b"x")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    code = TOOL_MODULE.main([
        "--engine", str(engine), "--data-dir", str(data_dir),
        "--checkpoint", str(tmp_path / "missing.pt"),
        "--shoot-pulse-period", "0", "--out", str(out)])
    assert code == 2
    assert not out.exists()


def test_cli_refuses_strided_window(tmp_path):
    out = tmp_path / "never.json"
    assert TOOL_MODULE.main(["--obs-window", "strided", "--out", str(out)]) == 2
    assert not out.exists()


def test_cli_refuses_merge_combined_with_engine(tmp_path):
    assert TOOL_MODULE.main([
        "--merge-summaries", str(tmp_path / "a.json"), "--engine", "x",
        "--out", str(tmp_path / "merged.json")]) == 2


def test_cli_refuses_period_zero_even_in_merge_mode(tmp_path):
    out = tmp_path / "merged.json"
    assert TOOL_MODULE.main([
        "--merge-summaries", str(tmp_path / "a.json"),
        "--shoot-pulse-period", "0", "--out", str(out)]) == 2
    assert not out.exists()


# ---------------------------------------------------------------------------
# episode identity and record shape
# ---------------------------------------------------------------------------
def test_episode_identity_carries_the_pulse_period(identity):
    assert identity["shoot_pulse_period"] == 48
    assert identity["schema"] == TOOL_MODULE.EPISODE_SCHEMA
    assert identity["controller"] == TOOL_MODULE.CONTROLLER
    assert identity["seed_role"] == "dev"
    assert identity["decision_frames"] == 2
    other = TOOL_MODULE.policy_identity(
        TOOL_MODULE.CheckpointInfo(
            path=identity["checkpoint"], sha256=identity["checkpoint_sha256"],
            schema=identity["checkpoint_schema"], arm=identity["arm"],
            family=identity["arm_family"], model_class=identity["model_class"],
            model_config={}, parameters=identity["parameters"],
            seed=identity["checkpoint_train_seed"], epochs=identity["checkpoint_epochs"],
            last_epoch=None, metrics={}, bomb_head=False, bomb_aux_weight=0.0,
            parameters_pinned=identity["arm_parameters_pinned"]),
        engine=identity["engine"], engine_sha256=identity["engine_sha256"],
        seed=1000, stage=0, difficulty="normal", max_frames=19887,
        obs_window="consecutive", stop_on_death=False, shoot_pulse_period=24)
    assert other["shoot_pulse_period"] == 24


def test_episode_identity_carries_the_frozen_suite_flags(record_checkpoint_args):
    checkpoint, engine, engine_sha256 = record_checkpoint_args
    other = TOOL_MODULE.policy_identity(
        checkpoint, engine=str(engine), engine_sha256=engine_sha256, seed=1001,
        stage=0, difficulty="normal", max_frames=4000,
        obs_window="consecutive", stop_on_death=True, shoot_pulse_period=48)
    assert other["stop_on_death"] is True
    assert other["max_frames"] == 4000
    assert other["seed"] == 1001
    assert other["suite"] == "S1N"
    assert other["difficulty"] == "normal"
    assert other["stage"] == 0
    assert other["decision_frames"] == 2
    assert other["privilege"] == "deploy_pixel"
    assert other["not_a_gate"] is True
    assert other["not_a_dev_score"] is True
    assert other["not_the_confirm_split"] is True


def test_episode_record_field_set_is_v410_plus_one(identity):
    record = build_record(identity)
    expected = (set(TOOL_MODULE.REQUIRED_EPISODE_FIELDS)
                | set(TOOL_MODULE.V410_EXTRA_WRITTEN_FIELDS)
                | {"shoot_pulse_period"})
    assert set(record) == expected, (
        f"unexpected extra fields: {sorted(set(record) - expected)}; "
        f"missing fields: {sorted(expected - set(record))}")
    assert TOOL_MODULE.REQUIRED_EPISODE_FIELDS == V410_MODULE.REQUIRED_EPISODE_FIELDS
    assert record["shoot_pulse_period"] == 48
    assert record["actions"]["decisions"] == record["steps"]
    assert record["stage_clear"] is (record["stage_end"] > record["stage_start"])


def test_episode_record_passes_the_frozen_validator(identity):
    record = build_record(identity)
    TOOL_MODULE.validate_episode_record(
        record, expected_spec=(record["obs_spec_version"], record["obs_spec_digest"]))


def test_episode_record_without_period_is_refused(identity):
    record = build_record(identity)
    del record["shoot_pulse_period"]
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_episode_record(record)


def test_episode_record_with_zero_period_is_refused(identity):
    record = build_record(identity, period=0)
    assert record["shoot_pulse_period"] == 0
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_episode_record(record)


def test_episode_record_still_runs_the_frozen_checks(identity):
    record = build_record(identity)
    record["actions"]["histogram"][0] += 1  # histogram no longer sums to steps
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_episode_record(record)

    record = build_record(identity)
    record["stage_clear"] = True  # disagrees with the stage counters
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_episode_record(record)

    record = build_record(identity)
    record["controller"] = TOOL_MODULE.V410_CONTROLLER
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_episode_record(record)


def test_summary_is_the_frozen_summary_plus_one_field(identity, record_checkpoint_args):
    checkpoint, engine, engine_sha256 = record_checkpoint_args
    record = build_record(identity)
    common = dict(checkpoint=checkpoint, seeds=[1000], engine=str(engine),
                  engine_sha256=engine_sha256, stage=0, difficulty="normal",
                  max_frames=19887, stop_on_death=False,
                  obs_window="consecutive", argv=["--out", "x.json"], device="cpu")
    frozen = V410_MODULE.summarise([record], **common)
    ours = TOOL_MODULE.summarise([record], shoot_pulse_period=48, **common)
    assert set(ours) == set(frozen) | {"shoot_pulse_period"}
    assert ours["shoot_pulse_period"] == 48
    assert ours["schema"] == TOOL_MODULE.SUMMARY_SCHEMA
    assert ours["tool"] == TOOL_MODULE.CONTROLLER
    assert ours["version"] == "4.2.0"
    for key in ("aggregate", "arm_summary", "per_seed", "episodes", "seed_policy",
                "suite", "obs_spec", "verdict"):
        assert key in ours
    assert ours["aggregate"]["clears"] == 0
    assert ours["episodes"][0]["shoot_pulse_period"] == 48


@pytest.fixture(scope="module")
def record_checkpoint_args(identity, engine):
    return (TOOL_MODULE.CheckpointInfo(
        path=identity["checkpoint"], sha256=identity["checkpoint_sha256"],
        schema=identity["checkpoint_schema"], arm=identity["arm"],
        family=identity["arm_family"], model_class=identity["model_class"],
        model_config={}, parameters=identity["parameters"],
        seed=identity["checkpoint_train_seed"], epochs=identity["checkpoint_epochs"],
        last_epoch=None, metrics={}, bomb_head=False, bomb_aux_weight=0.0,
        parameters_pinned=identity["arm_parameters_pinned"]),
        engine, identity["engine_sha256"])


# ---------------------------------------------------------------------------
# mixed tables are refused
# ---------------------------------------------------------------------------
def test_same_period_check_refuses_a_mixed_table():
    assert TOOL_MODULE.check_same_pulse_period([48, 48, 48]) == 48
    assert TOOL_MODULE.check_same_pulse_period([24]) == 24
    with pytest.raises(TOOL_MODULE.EvalError, match="shoot_pulse_period"):
        TOOL_MODULE.check_same_pulse_period([48, 24])
    with pytest.raises(TOOL_MODULE.EvalError, match="shoot_pulse_period"):
        TOOL_MODULE.check_same_pulse_period([48, None])
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.check_same_pulse_period([])


def test_summary_loader_accepts_this_tool_and_refuses_v410(tmp_path, identity):
    record = build_record(identity)
    ours = summary_payload(record)
    ours_path = tmp_path / "ours.json"
    ours_path.write_text(json.dumps(ours), encoding="utf-8")
    loaded = TOOL_MODULE.load_arm_summary(ours_path)
    assert loaded["_source_period"] == 48

    old = summary_payload(record)
    old["schema"] = V410_MODULE.SUMMARY_SCHEMA
    old["tool"] = TOOL_MODULE.V410_CONTROLLER
    old_path = tmp_path / "old.json"
    old_path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(TOOL_MODULE.EvalError, match="schema"):
        TOOL_MODULE.load_arm_summary(old_path)

    no_period = summary_payload(record)
    del no_period["shoot_pulse_period"]
    no_period_path = tmp_path / "no-period.json"
    no_period_path.write_text(json.dumps(no_period), encoding="utf-8")
    with pytest.raises(TOOL_MODULE.EvalError, match="shoot_pulse_period"):
        TOOL_MODULE.load_arm_summary(no_period_path)

    mixed = summary_payload(record)
    mixed["episodes"] = [build_record(identity, period=24)]
    mixed_path = tmp_path / "mixed.json"
    mixed_path.write_text(json.dumps(mixed), encoding="utf-8")
    with pytest.raises(TOOL_MODULE.EvalError, match="mix"):
        TOOL_MODULE.load_arm_summary(mixed_path)


def test_merge_refuses_mixed_period_summaries(tmp_path, identity):
    first = summary_payload(build_record(identity))
    second = summary_payload(build_record(identity, period=24))
    first_path = tmp_path / "a.json"
    second_path = tmp_path / "b.json"
    first_path.write_text(json.dumps(first), encoding="utf-8")
    second_path.write_text(json.dumps(second), encoding="utf-8")
    with pytest.raises(TOOL_MODULE.EvalError, match="shoot_pulse_period"):
        TOOL_MODULE.build_arms_summary([first_path, second_path], argv=["--merge"])
    # ... and the CLI refuses it too, writing nothing.
    out = tmp_path / "merged.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(first_path), str(second_path),
                             "--out", str(out)])
    assert code == 2
    assert not out.exists()


def test_merge_accepts_same_period_summaries(tmp_path, identity):
    b0 = summary_payload(build_record(identity))
    pin = TOOL_MODULE.ARM_PINS["B1"]
    b1_record_identity = dict(identity)
    b1_record_identity.update({
        "arm": pin.name, "arm_family": pin.family,
        "model_class": pin.model_class, "parameters": int(pin.parameters),
        "arm_parameters_pinned": int(pin.parameters),
        "arm_bomb_head": bool(pin.bomb_head),
        "arm_bomb_aux_weight": float(pin.bomb_aux_weight)})
    run = synthetic_run(bomb_logits=[0.1, -0.2])
    b1_record = TOOL_MODULE._assemble_episode_record(
        {**b1_record_identity, "shoot_pulse_period": 48, "schema":
         TOOL_MODULE.EPISODE_SCHEMA},
        run, bomb_head=bool(pin.bomb_head),
        no_bomb_note=TOOL_MODULE.NO_BOMB_WITH_HEAD)
    TOOL_MODULE.validate_episode_record(b1_record)
    b1 = summary_payload(b1_record)
    b0_path = tmp_path / "b0.json"
    b1_path = tmp_path / "b1.json"
    b0_path.write_text(json.dumps(b0), encoding="utf-8")
    b1_path.write_text(json.dumps(b1), encoding="utf-8")
    merged = TOOL_MODULE.build_arms_summary([b0_path, b1_path], argv=["--merge"])
    assert merged["schema"] == TOOL_MODULE.ARMS_SUMMARY_SCHEMA
    assert merged["shoot_pulse_period"] == 48
    assert merged["arm_order"] == ["B0", "B1"]
    assert merged["aggregate"]["arms"] == 2
    assert all(row["shoot_pulse_period"] == 48
               for row in merged["source_summaries"])


# ---------------------------------------------------------------------------
# the tape control record cannot be produced by something else
# ---------------------------------------------------------------------------
def tape_identity(engine) -> dict:
    tape = {
        "shard": "/tmp/slots.jsonl",
        "shard_sha256": TOOL_MODULE.CLEAR_SHARD_SHA256,
        "slots": 10,
        "leading_decisions": 8,
        "tail_decisions": 64,
        "schedule_decisions": 6660,
        "last_recorded_decision_frame": 13318,
    }
    return TOOL_MODULE.tape_identity(
        tape, engine=str(engine), seed=12, stage=0, difficulty="normal",
        max_frames=200, obs_window="consecutive", stop_on_death=False,
        shoot_pulse_period=48)


def tape_run(*, frames: int = 200, decisions: int = 100) -> dict:
    run = synthetic_run(frames=frames, steps=decisions, stage_start=0,
                        stage_end=1, stop_reason="stage_clear",
                        exit_reason="controller")
    run["shoot"].update({
        "releases_planned": 2, "releases_applied": 2,
        "shoot_frames": frames - 2, "no_shoot_frames": 2,
        "shoot_rising_edges": 3})
    run["score_at_frames"] = {"100": 5, "200": 6}
    return run


def test_tape_identity_and_record(engine):
    identity = tape_identity(engine)
    assert identity["shoot_pulse_period"] == 48
    assert identity["not_a_policy_result"] is True
    record = TOOL_MODULE._assemble_tape_record(identity, tape_run())
    assert record["stage_clear"] is True
    assert record["shoot"]["releases_applied"] == 2
    assert record["score_at_frames"] == {"100": 5, "200": 6}
    TOOL_MODULE.validate_tape_record(record)
    # A cleared stage that stopped for another reason is refused.
    broken = dict(record)
    broken["stop_reason"] = "frame_cap"
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_tape_record(broken)


def test_tape_record_accounts_for_every_frame_and_release(engine):
    identity = tape_identity(engine)
    record = TOOL_MODULE._assemble_tape_record(identity, tape_run())
    unaccounted = dict(record)
    unaccounted["shoot"] = dict(record["shoot"])
    unaccounted["shoot"]["shoot_frames"] = record["shoot"]["shoot_frames"] - 1
    with pytest.raises(TOOL_MODULE.EvalError, match="accounting"):
        TOOL_MODULE.validate_tape_record(unaccounted)

    too_many = dict(record)
    too_many["shoot"] = dict(record["shoot"])
    too_many["shoot"]["releases_applied"] = 3
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_tape_record(too_many)

    no_count = dict(record)
    no_count["shoot"] = dict(record["shoot"])
    no_count["shoot"]["no_shoot_frames"] = 0
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_tape_record(no_count)

    wrong_period = dict(record)
    wrong_period["shoot"] = dict(record["shoot"])
    wrong_period["shoot"]["pulse_period"] = 24
    with pytest.raises(TOOL_MODULE.EvalError):
        TOOL_MODULE.validate_tape_record(wrong_period)


def test_tape_mode_refuses_stop_on_death(tmp_path):
    engine = tmp_path / "engine"
    engine.write_bytes(b"x")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out = tmp_path / "tape.json"
    code = TOOL_MODULE.main([
        "--engine", str(engine), "--data-dir", str(data_dir), "--replay-tape",
        "--stop-on-death", "--out", str(out)])
    assert code == 2
    assert not out.exists()


# ---------------------------------------------------------------------------
# the frozen pins the control numbers rest on
# ---------------------------------------------------------------------------
def test_tape_pins_match_the_frozen_audit_config():
    audit = json.loads(CONFIG_AUDIT.read_text(encoding="utf-8"))
    pilot = json.loads(CONFIG_PILOT.read_text(encoding="utf-8"))
    for config in (audit, pilot):
        assert config["rollout"]["shoot_pulse_period"] == (
            TOOL_MODULE.SHOOT_PULSE_PERIOD)
    assert audit["audit"]["clear_shard_sha256"] == TOOL_MODULE.CLEAR_SHARD_SHA256
    assert TOOL_MODULE.CLEAR_SHARD_SHA256 == CLEAR_SHARD_SHA256
    assert audit["audit"]["clear_tail_decisions"] == (
        TOOL_MODULE.CLEAR_TAIL_DECISIONS)
    assert audit["audit"]["clear_shard"].endswith("d1-s0d1-n3300-seed12-shard/"
                                                  "slots.jsonl")


def test_evidence_records_the_control_numbers():
    if not EVIDENCE.is_file():
        pytest.skip(f"{EVIDENCE} not generated yet")
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert data["old_instrument"]["sha256"]["v410_student_eval"] == V410_SHA256
    assert data["old_instrument"]["sha256"]["v400_student_eval"] == V400_SHA256
    positive = data["positive_control"]
    assert positive["stage_clear"] is True
    assert positive["frames"] == POSITIVE_FRAMES
    assert positive["score"] == POSITIVE_SCORE
    assert positive["stop_reason"] == "stage_clear"
    negative = data["negative_control"]
    assert negative["stage_clear"] is False
    assert negative["frames"] == NEGATIVE_FRAMES
    assert negative["score_at_frame_13195"] == NEGATIVE_SCORE_AT_13195
    assert negative["stop_reason"] == "game_over"
    assert data["shoot_pulse_period"] == 48
    for side in ("old_instrument", "new_instrument"):
        assert len(data["dev"][side]["episodes"]) == 5
        assert [row["seed"] for row in data["dev"][side]["episodes"]] == [
            1000, 1001, 1002, 1003, 1004]
    assert data["field_isomorphism"]["new_only_fields"] == ["shoot_pulse_period"]
    assert data["field_isomorphism"]["missing_fields"] == []
    assert data["mixed_table_refusal"]["different_periods_refused"] is True
    assert data["old_instrument"]["unchanged"] is True
