"""WP05.0 -- unit tests for ``tools/rl/v410_dagger_collect.py``.

Everything here runs **without an engine, a checkpoint or torch**: the collector's
contract (seed policy, beta-injection, the seeded draw sequence, action
range-checks, HASH-checkpoint alignment, label-row invariants, shard writing and
the smoke accounting) is pure logic plus numpy, so a fake student, a fake teacher
label and a fake checkpoint payload are enough to pin it.

What is *not* proved here (and must never be claimed from these tests): that the
real engine produces these rows.  That is the job of the two-episode smoke in
``Document/Update/Alpha/v4.1.0/evidence/WP05/dagger_smoke.json``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "tools" / "rl" / "v410_dagger_collect.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_tool():
    assert TOOL.is_file(), f"missing collector: {TOOL}"
    spec = importlib.util.spec_from_file_location("v410_dagger_collect_tested", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dagger = _load_tool()

N = dagger.N_ACTIONS


# ---------------------------------------------------------------------------
# fakes (no engine, no torch)
# ---------------------------------------------------------------------------
class FakeStudent:
    """A deterministic stand-in for the B0 ``ProbePolicy``."""

    def __init__(self, actions) -> None:
        self.actions = list(actions)
        self.calls = 0
        self.last_shapes = None

    def act(self, play, hud, act_hist):  # noqa: ANN001 - mirrors ProbePolicy.act
        self.last_shapes = (np.shape(play), np.shape(hud), np.shape(act_hist))
        action = int(self.actions[self.calls % len(self.actions)])
        self.calls += 1
        return action


class FakeTeacher:
    """A deterministic stand-in for the shadow teacher's per-decision label."""

    def __init__(self, choices, *, bombs=None, verified=None) -> None:
        self.choices = list(choices)
        self.bombs = list(bombs or [0] * len(self.choices))
        self.verified = verified
        self.calls = 0

    def label(self, step: int) -> dict:
        """One ``TeacherLabel.as_dict()`` shaped payload."""

        chosen = self.choices[step % len(self.choices)]
        scores = np.full(N, -5.0, dtype=np.float64)
        chosen_plan = None
        verified_mask = np.zeros(N, dtype=bool)
        verified = []
        if chosen is not None:
            scores[chosen] = 10.0
            verified_mask[chosen] = True
            entry = {
                "first_action": int(chosen),
                "duration": 2,
                "died": False,
                "death_frame": None,
                "margin": 1.5,
                "frames_advanced": 2,
                "max_position_error": 0.0,
                "trajectory_matches": True,
                "events": [],
                "end_xy": [10.0, 20.0],
            }
            if self.verified is not None:
                entry.update(self.verified)
            verified = [entry]
            chosen_plan = {"first_action": int(chosen), "duration": 2,
                           "slots": [int(chosen), int(chosen)], "margin": 1.5,
                           "death_frame": None, "end_xy": [10.0, 20.0],
                           "score": 10.0, "verified": True}
        return {
            "frame": 0,
            "stage": 0,
            "difficulty": 1,
            "scores": [float(value) for value in scores],
            "verified_mask": [bool(value) for value in verified_mask],
            "bomb": int(self.bombs[step % len(self.bombs)]),
            "bomb_death_available": False,
            "frame_event_flags": 0,
            "bombs": 3.0,
            "shoot": True,
            "shoot_release": False,
            "margin": 1.5,
            "chosen_plan": chosen_plan,
            "events": [],
            "verified": verified,
            "timing_ms": {},
            "extra": {},
        }


def fake_checkpoint_payload(**overrides) -> dict:
    payload = {
        "schema": "v410-wp04-bc-arm-checkpoint/1",
        "arm": "B0",
        "model_class": "touhou_rl.v410.student.diagnostics.ProbeNet",
        "parameters": dagger.B0_PARAMETERS,
        "model_config": {"play_width": 24, "hud_width": 16, "hist_hidden": 64,
                         "readout": 128, "trunk": 128, "groups": 8},
        "seed": 0,
        "epochs": 20,
    }
    payload.update(overrides)
    return payload


def checkpoint(hash_value: str = "0123456789abcdef", frames: int = 0) -> dict:
    return {"hash": hash_value, "frames": int(frames)}


# ---------------------------------------------------------------------------
# seed policy
# ---------------------------------------------------------------------------
def test_train_seeds_are_accepted():
    assert dagger.parse_seeds("2000,2001") == [2000, 2001]
    assert dagger.parse_seeds("2000-2003") == [2000, 2001, 2002, 2003]
    # duplicates are dropped, order preserved
    assert dagger.parse_seeds("2001,2000,2001") == [2001, 2000]


@pytest.mark.parametrize("seed", [60000, 60199, 1000, 1099, 1, 14, 20, 0, 7])
def test_forbidden_seed_ranges_are_refused(seed):
    with pytest.raises(dagger.RefusedError):
        dagger.check_seed(seed)


@pytest.mark.parametrize("seed", ["2000", 2000.0, True, None])
def test_non_integer_seeds_are_refused(seed):
    with pytest.raises(dagger.RefusedError):
        dagger.check_seed(seed)


def test_forbidden_seed_inside_a_list_refuses_the_whole_invocation():
    with pytest.raises(dagger.RefusedError):
        dagger.parse_seeds("2000,60000")
    with pytest.raises(dagger.RefusedError):
        dagger.parse_seeds("")


# ---------------------------------------------------------------------------
# beta-mixing
# ---------------------------------------------------------------------------
def test_beta_is_validated():
    assert dagger.check_beta(0.5) == 0.5
    assert dagger.check_beta(0) == 0.0
    assert dagger.check_beta(1) == 1.0
    for bad in (-0.1, 1.1, float("nan"), float("inf"), "nope", None):
        with pytest.raises(dagger.RefusedError):
            dagger.check_beta(bad)


def test_injection_probability_matches_beta():
    beta = 0.3
    draws = np.linspace(0.0, 0.999, 1000)
    injected = [dagger.inject_decision(float(draw), beta, 5) for draw in draws]
    rate = sum(injected) / len(injected)
    assert abs(rate - beta) < 0.01
    # strictly: draw < beta injects, draw >= beta does not
    assert dagger.inject_decision(0.2999, beta, 5) is True
    assert dagger.inject_decision(0.3, beta, 5) is False
    assert dagger.inject_decision(0.9, beta, 5) is False


def test_injection_is_never_taken_without_a_teacher():
    for draw in (0.0, 0.1, 0.5, 0.99):
        assert dagger.inject_decision(draw, 1.0, None) is False


def test_draw_must_be_augmented_uniform():
    for bad in (-0.001, 1.0, float("nan"), "x"):
        with pytest.raises(dagger.DaggerError):
            dagger.inject_decision(bad, 0.5, 1)


def test_mix_decision_executes_the_injected_teacher_action():
    block = dagger.mix_decision(decision=3, frame=6, draw=0.2, beta=0.5,
                                student_cand=4, teacher_cand=11,
                                teacher_slots=[11, 2], teacher_bomb=1)
    assert block["injected"] is True
    assert block["executed_cand"] == 11
    assert block["executed_bomb"] == 1
    assert block["source"] == "teacher"
    assert block["agreement"] is False


def test_mix_decision_executes_the_student_action_when_not_injected():
    block = dagger.mix_decision(decision=0, frame=0, draw=0.8, beta=0.5,
                                student_cand=4, teacher_cand=11,
                                teacher_slots=[11, 2], teacher_bomb=1)
    assert block["injected"] is False
    assert block["executed_cand"] == 4
    # the B0 student has no bomb head, so a student action is always bomb=0
    assert block["executed_bomb"] == 0
    assert block["source"] == "student"


def test_mix_decision_marks_a_missing_teacher():
    block = dagger.mix_decision(decision=0, frame=0, draw=0.0, beta=1.0,
                                student_cand=4, teacher_cand=None)
    assert block["teacher_available"] is False
    assert block["teacher_cand"] is None
    assert block["injected"] is False
    assert block["executed_cand"] == 4
    assert block["source"] == "student_no_teacher"


def test_mix_decision_rejects_out_of_range_actions():
    for kwargs in (
        {"student_cand": N},
        {"student_cand": -1},
        {"teacher_cand": N},
        {"teacher_cand": -2},
        {"teacher_slots": [0, N]},
    ):
        base = {"decision": 0, "frame": 0, "draw": 0.1, "beta": 0.5,
                "student_cand": 3, "teacher_cand": 5, "teacher_slots": [5]}
        base.update(kwargs)
        with pytest.raises(dagger.DaggerError):
            dagger.mix_decision(**base)


def test_mix_decision_rejects_inconsistent_teacher_slots():
    with pytest.raises(dagger.DaggerError):
        dagger.mix_decision(decision=0, frame=0, draw=0.1, beta=0.5,
                            student_cand=3, teacher_cand=None,
                            teacher_slots=[5])


def test_check_action_rejects_non_integers():
    for bad in ("3", 3.5, True, None):
        with pytest.raises(dagger.DaggerError):
            dagger.check_action(bad, name="student_cand")


# ---------------------------------------------------------------------------
# seeded draw determinism
# ---------------------------------------------------------------------------
def test_draw_sequence_is_deterministic_per_seed():
    first = dagger.draw_sequence(2000, count=32)
    second = dagger.draw_sequence(2000, count=32)
    assert first == second
    assert all(0.0 <= value < 1.0 for value in first)
    assert len(set(first)) == len(first)


def test_draw_sequence_depends_on_the_seed():
    assert dagger.draw_sequence(2000, count=16) != dagger.draw_sequence(2001, count=16)


def test_episode_rng_seed_is_the_documented_offset():
    assert dagger.episode_rng_seed(0, 2000) == 2000
    assert dagger.episode_rng_seed(7, 2000) == 2007
    with pytest.raises(dagger.RefusedError):
        dagger.episode_rng_seed(-1, 2000)


def test_injection_rng_counts_and_digests_its_draws():
    left = dagger.InjectionRng(1234)
    right = dagger.InjectionRng(1234)
    left_draws = [left.draw() for _ in range(8)]
    right_draws = [right.draw() for _ in range(8)]
    assert left_draws == right_draws
    assert left.draws == 8
    assert left.digest() == right.digest()
    assert len(left.digest()) == 64


# ---------------------------------------------------------------------------
# HASH checkpoint alignment (fail closed)
# ---------------------------------------------------------------------------
def test_checkpoint_reply_parsing():
    parsed = dagger.checkpoint_from_reply("OK hash=0123456789abcdef frames=42", side="env")
    assert parsed["hash"] == "0123456789abcdef"
    assert parsed["frames"] == 42
    for reply in ("OK frames=42", "OK hash=zzz frames=1", "OK hash=0123456789abcdef",
                  "OK hash=0123456789abcdef frames=nan"):
        with pytest.raises(dagger.AlignError):
            dagger.checkpoint_from_reply(reply, side="shadow")


def test_check_checkpoint_frames_fails_closed_on_drift():
    ok = checkpoint(frames=10)
    assert dagger.check_checkpoint_frames(ok, expected=10, side="env")["frames"] == 10
    with pytest.raises(dagger.AlignError):
        dagger.check_checkpoint_frames(ok, expected=12, side="env")


def test_align_pair_detects_a_hash_mismatch():
    same = dagger.align_pair(0, "pre", 0, checkpoint("aaaaaaaaaaaaaaaa", 0),
                             checkpoint("aaaaaaaaaaaaaaaa", 0))
    assert same["equal"] is True
    differ = dagger.align_pair(0, "pre", 0, checkpoint("aaaaaaaaaaaaaaaa", 0),
                               checkpoint("bbbbbbbbbbbbbbbb", 0))
    assert differ["equal"] is False
    frame_drift = dagger.align_pair(0, "post", 4, checkpoint("aaaaaaaaaaaaaaaa", 4),
                                    checkpoint("aaaaaaaaaaaaaaaa", 2))
    assert frame_drift["equal"] is False


def test_require_aligned_raises_on_the_first_mismatch():
    pairs = [
        dagger.align_pair(0, "pre", 0, checkpoint("aaaaaaaaaaaaaaaa", 0),
                          checkpoint("aaaaaaaaaaaaaaaa", 0)),
        dagger.align_pair(0, "post", 2, checkpoint("bbbbbbbbbbbbbbbb", 2),
                          checkpoint("aaaaaaaaaaaaaaaa", 2)),
    ]
    with pytest.raises(dagger.AlignError) as excinfo:
        dagger.require_aligned(pairs, decisions=1)
    assert "checkpoint mismatch" in str(excinfo.value)
    report = dagger.require_aligned(pairs[:1], decisions=1)
    assert report["all_equal"] is True
    assert report["checkpoints_equal"] == 1
    assert report["checkpoints_mismatched"] == 0


def test_require_aligned_refuses_an_empty_checkpoint_list():
    with pytest.raises(dagger.AlignError):
        dagger.require_aligned([], decisions=0)


# ---------------------------------------------------------------------------
# label rows
# ---------------------------------------------------------------------------
def build_block(step: int, *, beta: float = 0.5, draw: float | None = None,
                student: int = 4, teacher: int | None = 11) -> dict:
    teacher_label = FakeTeacher([teacher]).label(0)
    choice = teacher
    if draw is None:
        draw = 0.1 if beta > 0.5 else 0.9
    return dagger.build_label_row(
        shard="dagger-s0d1seed2000",
        seed=2000,
        mixing=dagger.mix_decision(
            decision=step, frame=step * 2, draw=draw, beta=beta,
            student_cand=student, teacher_cand=choice,
            teacher_slots=[] if choice is None else [choice], teacher_bomb=0),
        teacher_label=teacher_label,
        obs_row=step,
        env_pre=checkpoint("aaaaaaaaaaaaaaaa", step * 2),
        shadow_pre=checkpoint("aaaaaaaaaaaaaaaa", step * 2),
        env_post=checkpoint("aaaaaaaaaaaaaaaa", step * 2 + 2),
        shadow_post=checkpoint("aaaaaaaaaaaaaaaa", step * 2 + 2),
        frames_advanced=2,
        stage=0,
        difficulty=1,
    )


def test_label_row_carries_the_three_actions_and_the_mixing_flags():
    row = build_block(0, draw=0.2)
    for key in ("student_cand", "teacher_cand", "executed_cand", "injected", "beta",
                "draw", "agreement", "teacher_available", "mixing_source"):
        assert key in row
    assert row["student_cand"] == 4
    assert row["teacher_cand"] == 11
    assert row["injected"] is True
    assert row["executed_cand"] == 11
    assert row["beta"] == 0.5 and row["draw"] == 0.2


def test_label_row_keeps_the_raw_teacher_channel():
    row = build_block(0)
    assert len(row["raw_geo_score"]) == N
    assert len(row["verified_mask"]) == N
    assert len(row["verified"]) == 1
    assert row["verified"][0]["died"] is False
    assert row["verified"][0]["first_action"] == 11
    assert row["chosen"] == 11
    assert row["chosen_verified"] is True
    assert row["query_status"][11] == "verified"
    assert row["query_status"].count("unknown") == N - 1
    # survival is deferred, never fabricated
    assert row["survival_status"] is None
    assert "relabel" in row["survival_status_source"]


def test_label_row_without_a_teacher_plan():
    row = build_block(0, teacher=None, draw=0.0)
    assert row["teacher_available"] is False
    assert row["teacher_cand"] is None
    assert row["chosen"] is None
    assert row["query_status"] == ["unknown"] * N


def test_label_row_rejects_a_forged_executed_action():
    row = build_block(0, draw=0.8)  # not injected -> student action
    assert row["executed_cand"] == row["student_cand"]
    forged = dict(row, executed_cand=row["teacher_cand"])
    with pytest.raises(dagger.DaggerError):
        dagger.validate_label_row(forged)
    # an injection whose executed action is the student's is forged too
    injected = build_block(0, draw=0.2)
    with pytest.raises(dagger.DaggerError):
        dagger.validate_label_row(dict(injected, executed_cand=injected["student_cand"]))


def test_label_row_rejects_a_bomb_on_a_student_action():
    row = build_block(0, draw=0.9)
    with pytest.raises(dagger.DaggerError):
        dagger.validate_label_row(dict(row, executed_bomb=1))


def test_label_row_rejects_a_broken_query_channel():
    row = build_block(0)
    with pytest.raises(dagger.DaggerError):
        dagger.validate_label_row(dict(row, query_status=["verified"] * N))


def test_label_row_rejects_a_bad_hash():
    row = build_block(0)
    with pytest.raises(dagger.DaggerError):
        dagger.validate_label_row(dict(row, hash_pre="not-a-hash"))


def test_label_row_requires_every_field():
    row = build_block(0)
    for key in ("student_cand", "teacher_cand", "executed_cand", "draw", "hash_pre"):
        broken = dict(row)
        broken.pop(key)
        with pytest.raises(dagger.DaggerError):
            dagger.validate_label_row(broken)


def test_query_status_mapping_is_the_inverse_of_the_v410_reader():
    mask = [False] * N
    mask[0] = True
    mask[17] = True
    query = dagger.query_status_from_mask(mask)
    assert query[0] == "verified" and query[17] == "verified"
    assert query[1] == "unknown"
    # s1_data.parse_label_row rebuilds verified_mask as ``item != 'unknown'``
    rebuilt = [item != "unknown" for item in query]
    assert rebuilt == mask


def test_label_row_records_resources_and_events():
    row = build_block(0)
    # without the referee reading the field is None, never a fabricated value
    assert row["resources"] is None
    assert row["teacher_events"] == []
    resources = {"deaths": 0.0, "lives": 2.0, "bombs": 3.0, "score": 12_345.0}
    labelled = dagger.build_label_row(
        shard="dagger-s0d1seed2000", seed=2000,
        mixing=dagger.mix_decision(decision=0, frame=0, draw=0.2, beta=0.5,
                                   student_cand=4, teacher_cand=11,
                                   teacher_slots=[11], teacher_bomb=0),
        teacher_label=FakeTeacher([11]).label(0), obs_row=0,
        env_pre=checkpoint("aaaaaaaaaaaaaaaa", 0),
        shadow_pre=checkpoint("aaaaaaaaaaaaaaaa", 0),
        env_post=checkpoint("aaaaaaaaaaaaaaaa", 2),
        shadow_post=checkpoint("aaaaaaaaaaaaaaaa", 2),
        frames_advanced=2, stage=0, difficulty=1, resources=resources)
    assert labelled["resources"] == resources
    with pytest.raises(dagger.DaggerError):
        dagger.validate_label_row(dict(labelled, resources={"deaths": 0}))
    with pytest.raises(dagger.DaggerError):
        dagger.validate_label_row(dict(labelled, resources=dict(resources, lives=-1.0)))


def test_observation_planes_match_the_model_input_shapes():
    play = np.zeros((4, 112, 96), dtype=np.uint8)
    hud = np.zeros((56, 160), dtype=np.uint8)
    hist = np.zeros((8, 18), dtype=np.uint8)
    hist[7, 5] = 1
    planes = dagger.observation_planes(play, hud, hist)
    assert planes["play"].shape == (4, 112, 96)
    assert planes["hud"].shape == (1, 56, 160)  # normalize_hud adds the channel axis
    # the ProbeNet forward consumes the (8,18) grid, not the flattened 144-vector
    assert planes["act_hist"].shape == (8, 18)
    for value in planes.values():
        assert value.dtype == np.float32


def test_observation_planes_refuse_a_wrong_contract():
    hist = np.zeros((8, 18), dtype=np.uint8)
    hist[0, 3] = 1
    hist[1, 4] = 1
    with pytest.raises(Exception):
        dagger.observation_planes(np.zeros((4, 112, 96), dtype=np.uint8),
                                  np.zeros((56, 160), dtype=np.uint8),
                                  np.ones((8, 18), dtype=np.uint8) * 2)
    with pytest.raises(dagger.DaggerError):
        dagger.observation_planes(np.zeros((2, 112, 96), dtype=np.uint8),
                                  np.zeros((56, 160), dtype=np.uint8), hist)
    with pytest.raises(dagger.DaggerError):
        dagger.observation_planes(np.zeros((4, 112, 96), dtype=np.uint8),
                                  np.zeros((8, 8), dtype=np.uint8), hist)
    # a valid history is accepted once: the helper is not the thing under test above
    ok = dagger.observation_planes(np.zeros((4, 112, 96), dtype=np.uint8),
                                   np.zeros((56, 160), dtype=np.uint8), hist)
    assert ok["act_hist"].shape == (8, 18)


def test_student_action_range_checks_the_policy_output():
    planes = dagger.observation_planes(
        np.zeros((4, 112, 96), dtype=np.uint8),
        np.zeros((56, 160), dtype=np.uint8),
        np.zeros((8, 18), dtype=np.uint8))
    assert dagger.student_action(FakeStudent([0]), planes) == 0
    assert dagger.student_action(FakeStudent([17]), planes) == 17
    with pytest.raises(dagger.DaggerError):
        dagger.student_action(FakeStudent([18]), planes)
    with pytest.raises(dagger.DaggerError):
        dagger.student_action(FakeStudent([-1]), planes)


# ---------------------------------------------------------------------------
# the mixing loop itself (fake student + fake teacher, no engine)
# ---------------------------------------------------------------------------
def _simulate(decisions: int, *, beta: float, rng_seed: int, students, teachers):
    """Build label rows exactly as ``run_episode`` does, without any engine."""

    policy = FakeStudent(students)
    teacher = FakeTeacher(teachers)
    rows = []
    rng = dagger.InjectionRng(rng_seed)
    history = []
    from touhou_rl.v400.student import obs_spec_v3

    for step in range(decisions):
        play = np.zeros((4, 112, 96), dtype=np.uint8)
        hud = np.zeros((56, 160), dtype=np.uint8)
        # exactly the obs-v3 history contract: zero rows, then one-hot rows in order
        hist = np.zeros((8, 18), dtype=np.uint8)
        window = history[-8:]
        for offset, action in enumerate(window):
            hist[8 - len(window) + offset, int(action)] = 1
        student = dagger.student_action(
            policy, dagger.observation_planes(play, hud, hist))
        label = teacher.label(step)
        chosen = None if label["chosen_plan"] is None else int(
            label["chosen_plan"]["first_action"])
        mixing = dagger.mix_decision(
            decision=step, frame=step * obs_spec_v3.DECISION_FRAMES,
            draw=rng.draw(), beta=beta, student_cand=student, teacher_cand=chosen,
            teacher_slots=[] if chosen is None else [chosen],
            teacher_bomb=int(label["bomb"]))
        row = dagger.build_label_row(
            shard="dagger-s0d1seed2000", seed=2000, mixing=mixing,
            teacher_label=label, obs_row=step,
            env_pre=checkpoint("aaaaaaaaaaaaaaaa", step * 2),
            shadow_pre=checkpoint("aaaaaaaaaaaaaaaa", step * 2),
            env_post=checkpoint("aaaaaaaaaaaaaaaa", step * 2 + 2),
            shadow_post=checkpoint("aaaaaaaaaaaaaaaa", step * 2 + 2),
            frames_advanced=2, stage=0, difficulty=1)
        rows.append(row)
        history.append(int(row["executed_cand"]))
    return rows, rng


def test_simulated_mixing_uses_the_fake_student_and_teacher():
    rows, rng = _simulate(50, beta=0.5, rng_seed=2000, students=[4, 5, 6],
                          teachers=[11, 12])
    assert len(rows) == 50
    assert rng.draws == 50
    injections = sum(1 for row in rows if row["injected"])
    assert 0 < injections < 50
    for row in rows:
        expected = row["teacher_cand"] if row["injected"] else row["student_cand"]
        assert row["executed_cand"] == expected
    assert {row["student_cand"] for row in rows} <= {4, 5, 6}
    assert {row["teacher_cand"] for row in rows} <= {11, 12}


def test_beta_zero_executes_only_student_actions():
    rows, _ = _simulate(30, beta=0.0, rng_seed=2000, students=[7], teachers=[11])
    assert not any(row["injected"] for row in rows)
    assert {row["executed_cand"] for row in rows} == {7}
    assert sum(1 for row in rows if not row["agreement"]) == 30


def test_beta_one_executes_only_teacher_actions():
    rows, _ = _simulate(30, beta=1.0, rng_seed=2000, students=[7], teachers=[11])
    assert all(row["injected"] for row in rows)
    assert {row["executed_cand"] for row in rows} == {11}


def test_simulated_rows_are_reproducible():
    left, _ = _simulate(20, beta=0.5, rng_seed=4321, students=[1, 2], teachers=[3])
    right, _ = _simulate(20, beta=0.5, rng_seed=4321, students=[1, 2], teachers=[3])
    assert [row["draw"] for row in left] == [row["draw"] for row in right]
    assert [row["executed_cand"] for row in left] == [
        row["executed_cand"] for row in right]


def test_summarise_shard_counts_injections_and_disagreements():
    rows, _ = _simulate(40, beta=0.5, rng_seed=2000, students=[4], teachers=[11])
    summary = dagger.summarise_shard(
        rows, seed=2000, beta=0.5,
        alignment={"method": "hash-checkpoint", "boundaries": 80,
                   "checkpoints_equal": 80, "checkpoints_mismatched": 0,
                   "all_equal": True},
        checkpoint={"path": "b0.pt", "sha256": "a" * 64})
    assert summary["decisions"] == 40
    assert summary["injections"] == sum(1 for row in rows if row["injected"])
    assert summary["injection_rate"] == pytest.approx(summary["injections"] / 40)
    assert summary["disagreement"] == 40  # student 4 never equals teacher 11
    assert summary["agreement"] == 0
    assert summary["teacher_available"] == 40
    assert summary["alignment"]["checkpoints_equal"] == 80


def test_summarise_shard_refuses_a_beta_it_did_not_run():
    rows, _ = _simulate(4, beta=0.5, rng_seed=2000, students=[4], teachers=[11])
    with pytest.raises(dagger.DaggerError):
        dagger.summarise_shard(rows, seed=2000, beta=0.25,
                              alignment={"boundaries": 1, "checkpoints_equal": 1},
                              checkpoint={})


# ---------------------------------------------------------------------------
# shard writing
# ---------------------------------------------------------------------------
def _rows(n: int = 6) -> list[dict]:
    rows, _ = _simulate(n, beta=0.5, rng_seed=2000, students=[4, 5], teachers=[11, 12])
    return rows


def _write_shard(tmp_path, rows) -> dict:
    writer = dagger.ShardWriter(tmp_path, key="dagger-s0d1seed2000", meta={})
    for index, row in enumerate(rows):
        writer.add(row=row,
                   play_u8=np.full((4, 112, 96), index, dtype=np.uint8),
                   hud_u8=np.full((1, 56, 160), index, dtype=np.uint8),
                   hist_u8=np.zeros((8, 18), dtype=np.uint8))
    summary = dagger.summarise_shard(
        rows, seed=2000, beta=0.5,
        alignment={"method": "hash-checkpoint", "boundaries": 2 * len(rows),
                   "checkpoints_equal": 2 * len(rows), "checkpoints_mismatched": 0,
                   "all_equal": True},
        checkpoint={"path": "b0.pt", "sha256": "b" * 64})
    return writer.finalize(shard_meta={
        "seed": 2000, "stage": 0, "difficulty": "normal", "frames": 2 * len(rows),
        "stop_reason": "decisions", "injection": summary,
        "alignment": {"method": "hash-checkpoint", "boundaries": 2 * len(rows),
                      "checkpoints_equal": 2 * len(rows),
                      "checkpoints_mismatched": 0, "all_equal": True},
        "beta": 0.5,
    })


def test_shard_writer_emits_the_documented_layout(tmp_path):
    rows = _rows(6)
    files = _write_shard(tmp_path, rows)
    shard_dir = tmp_path / "shards" / "dagger-s0d1seed2000"
    assert shard_dir.is_dir()
    assert (shard_dir / "shard.json").is_file()
    assert (shard_dir / "labels.jsonl").is_file()
    for plane in dagger.OBS_PLANES:
        assert (shard_dir / "obs" / f"{plane}.npy").is_file()
    payload = json.loads((shard_dir / "shard.json").read_text(encoding="utf-8"))
    assert payload["schema"] == dagger.SCHEMA_SHARD
    assert payload["complete"] is True
    assert payload["decisions"] == 6
    assert payload["beta"] == 0.5
    assert payload["injection"]["injections"] == sum(1 for row in rows if row["injected"])
    assert payload["alignment"]["all_equal"] is True
    assert payload["obs"]["files"]["play96x112"]["shape"] == [6, 4, 112, 96]
    assert payload["labels"]["rows"] == 6
    assert payload["labels"]["raw_teacher_rows_kept"] is True
    assert files["decisions"] == 6


def test_shard_writer_writes_one_label_row_per_decision(tmp_path):
    rows = _rows(9)
    _write_shard(tmp_path, rows)
    lines = (tmp_path / "shards" / "dagger-s0d1seed2000" / "labels.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(lines) == len(rows) == 9
    parsed = [json.loads(line) for line in lines]
    assert [row["decision"] for row in parsed] == list(range(9))
    assert [row["obs_row"] for row in parsed] == list(range(9))
    # every row still carries the three actions after the round trip
    for row in parsed:
        assert {"student_cand", "teacher_cand", "executed_cand", "verified"} <= set(row)


def test_obs_planes_round_trip_through_numpy(tmp_path):
    rows = _rows(3)
    _write_shard(tmp_path, rows)
    shard_dir = tmp_path / "shards" / "dagger-s0d1seed2000"
    play = np.load(shard_dir / "obs" / "play96x112.npy")
    hud = np.load(shard_dir / "obs" / "hud.npy")
    hist = np.load(shard_dir / "obs" / "act_hist.npy")
    assert play.dtype == np.uint8 and play.shape == (3, 4, 112, 96)
    assert hud.shape == (3, 1, 56, 160)
    assert hist.shape == (3, 8, 18)
    assert [int(play[index].flat[0]) for index in range(3)] == [0, 1, 2]


def test_shard_writer_refuses_to_overwrite_an_existing_shard(tmp_path):
    rows = _rows(3)
    _write_shard(tmp_path, rows)
    with pytest.raises(dagger.DaggerError):
        dagger.ShardWriter(tmp_path, key="dagger-s0d1seed2000", meta={})


def test_aborted_shard_leaves_nothing_behind(tmp_path):
    writer = dagger.ShardWriter(tmp_path, key="dagger-s0d1seed2000", meta={})
    writer.add(row=_rows(1)[0], play_u8=np.zeros((4, 112, 96), dtype=np.uint8),
               hud_u8=np.zeros((1, 56, 160), dtype=np.uint8),
               hist_u8=np.zeros((8, 18), dtype=np.uint8))
    writer.abort()
    assert not (tmp_path / "shards" / "dagger-s0d1seed2000").exists()
    assert not (tmp_path / ".dagger-s0d1seed2000.partial").exists()
    assert writer.complete is False


def test_empty_shard_is_never_written(tmp_path):
    writer = dagger.ShardWriter(tmp_path, key="dagger-s0d1seed2000", meta={})
    with pytest.raises(dagger.DaggerError):
        writer.finalize(shard_meta={"seed": 2000})
    assert not (tmp_path / "shards" / "dagger-s0d1seed2000").exists()


def test_shard_writer_refuses_out_of_order_rows(tmp_path):
    rows = _rows(2)
    writer = dagger.ShardWriter(tmp_path, key="k", meta={})
    writer.add(row=rows[0], play_u8=np.zeros((4, 112, 96), dtype=np.uint8),
               hud_u8=np.zeros((1, 56, 160), dtype=np.uint8),
               hist_u8=np.zeros((8, 18), dtype=np.uint8))
    with pytest.raises(dagger.DaggerError):
        writer.add(row=rows[0], play_u8=np.zeros((4, 112, 96), dtype=np.uint8),
                   hud_u8=np.zeros((1, 56, 160), dtype=np.uint8),
                   hist_u8=np.zeros((8, 18), dtype=np.uint8))


# ---------------------------------------------------------------------------
# checkpoint identity (fail closed)
# ---------------------------------------------------------------------------
def test_b0_checkpoint_payload_is_accepted():
    identity = dagger.check_student_identity(fake_checkpoint_payload(),
                                             built_parameters=dagger.B0_PARAMETERS)
    assert identity["arm"] == "B0"
    assert identity["parameters"] == dagger.B0_PARAMETERS


@pytest.mark.parametrize("overrides", [
    {"schema": "v400-bc-checkpoint/1"},
    {"arm": "B1"},
    {"model_class": "touhou_rl.v410.student.bc.BombAuxNet"},
    {"parameters": 731_931},
    {"model_config": {"play_width": 24}},
])
def test_non_b0_checkpoints_are_refused(overrides):
    with pytest.raises(dagger.RefusedError):
        dagger.check_student_identity(fake_checkpoint_payload(**overrides),
                                      built_parameters=dagger.B0_PARAMETERS)


def test_a_model_that_is_not_the_b0_space_is_refused():
    with pytest.raises(dagger.RefusedError):
        dagger.check_student_identity(fake_checkpoint_payload(),
                                      built_parameters=2_600_951)


def test_the_pinned_obs_contract_is_enforced():
    from touhou_rl.v400.student import obs_spec_v3

    contract = dagger.check_obs_contract(obs_spec_v3.OBS_SPEC_VERSION,
                                         obs_spec_v3.obs_spec_v3_digest())
    assert contract["spec_version"] == "obs-v3"
    with pytest.raises(dagger.RefusedError):
        dagger.check_obs_contract("obs-v2", obs_spec_v3.obs_spec_v3_digest())
    with pytest.raises(dagger.RefusedError):
        dagger.check_obs_contract("obs-v3", "0" * 64)


# ---------------------------------------------------------------------------
# smoke accounting
# ---------------------------------------------------------------------------
def _episode_record(seed: int, *, decisions: int, injections: int,
                    mismatch: int = 0, status: str = "ok") -> dict:
    record = {
        "schema": dagger.SCHEMA_EPISODE,
        "status": status,
        "shard": f"dagger-s0d1seed{seed}",
        "seed": seed,
        "decisions": decisions,
        "frames": decisions * 2,
        "stop_reason": "decisions" if status == "ok" else "error",
        "injection": {
            "decisions": decisions,
            "injections": injections,
            "teacher_available": decisions,
            "agreement": decisions - injections,
            "disagreement": injections,
        },
        "alignment": {
            "method": "hash-checkpoint",
            "boundaries": 2 * decisions,
            "checkpoints_equal": 2 * decisions - mismatch,
            "checkpoints_mismatched": mismatch,
            "all_equal": mismatch == 0,
        },
        "beta": 0.5,
        "files": {"path": f"/tmp/{seed}", "shard_json": "shard.json",
                  "labels": "labels.jsonl", "shard_json_sha256": "c" * 64,
                  "labels_sha256": "d" * 64, "obs_sha256": {}},
    }
    if status != "ok":
        record["error"] = "AlignError: forged"
        record["shard_written"] = False
    return record


def test_smoke_report_is_ok_only_when_every_episode_has_a_shard():
    report = dagger.summarise_smoke(
        records=[_episode_record(2000, decisions=10, injections=5),
                 _episode_record(2001, decisions=10, injections=4)],
        config={"beta": 0.5, "work_dir": "logs"},
        checkpoint={"sha256": "e" * 64}, engine={"sha256": "f" * 64},
        obs={"spec_version": "obs-v3"}, shard_root="shards",
        started_at="2026-01-01T00:00:00Z", wall_s=1.0, exit_code=0)
    assert report["status"] == "ok"
    assert report["totals"]["decisions"] == 20
    assert report["totals"]["frames"] == 40
    assert report["totals"]["injections"] == 9
    assert report["totals"]["injection_rate"] == pytest.approx(0.45)
    assert report["totals"]["hash_checkpoints"] == 40
    assert report["totals"]["hash_alignment_rate"] == 1.0
    assert report["alignment"]["all_equal"] is True
    assert report["pipeline_smoke_only"] is True
    assert report["schema"] == dagger.SCHEMA_SMOKE
    assert any("G410-2" in item for item in report["not_claimed"])


def test_smoke_report_is_failed_when_an_episode_wrote_no_shard():
    report = dagger.summarise_smoke(
        records=[_episode_record(2000, decisions=10, injections=5),
                 _episode_record(2001, decisions=0, injections=0, status="failed")],
        config={"beta": 0.5}, checkpoint={}, engine={}, obs={},
        shard_root="shards", started_at="2026-01-01T00:00:00Z", wall_s=1.0,
        exit_code=dagger.EXIT_FAIL_CLOSED)
    assert report["status"] == "failed"
    assert report["totals"]["episodes_failed"] == 1
    assert report["totals"]["decisions"] == 10  # only the shard-producing episode
    assert report["problems"]


def test_smoke_report_is_failed_on_a_checkpoint_mismatch():
    report = dagger.summarise_smoke(
        records=[_episode_record(2000, decisions=4, injections=1, mismatch=1)],
        config={"beta": 0.5}, checkpoint={}, engine={}, obs={},
        shard_root="shards", started_at="2026-01-01T00:00:00Z", wall_s=1.0,
        exit_code=dagger.EXIT_FAIL_CLOSED)
    assert report["status"] == "failed"
    assert report["alignment"]["checkpoints_mismatched"] == 1
    assert report["alignment"]["all_equal"] is False


# ---------------------------------------------------------------------------
# CLI / plan phase (no engine)
# ---------------------------------------------------------------------------
def test_plan_phase_needs_no_engine(tmp_path):
    engine = tmp_path / "th08-modern"
    engine.write_bytes(b"not really an engine")
    report_path = tmp_path / "out" / "dagger_smoke.json"
    code = dagger.main([
        "--phase", "plan", "--engine", str(engine), "--expected-engine-sha", "",
        "--data-dir", str(tmp_path), "--checkpoint", __file__,
        "--seeds", "2000,2001", "--out", str(report_path),
    ])
    assert code == dagger.EXIT_OK
    assert not report_path.exists()


def test_bad_invocations_exit_2(tmp_path):
    engine = tmp_path / "th08-modern"
    engine.write_bytes(b"engine")
    common = ["--engine", str(engine), "--expected-engine-sha", "",
              "--data-dir", str(tmp_path), "--checkpoint", __file__,
              "--out", str(tmp_path / "out.json")]
    assert dagger.main([*common, "--seeds", "60000"]) == dagger.EXIT_REFUSED
    assert dagger.main([*common, "--beta", "1.5"]) == dagger.EXIT_REFUSED
    assert dagger.main([*common, "--decisions", "0"]) == dagger.EXIT_REFUSED
    assert dagger.main([*common, "--max-frames", "1"]) == dagger.EXIT_REFUSED
    assert dagger.main([*common, "--mode", "nope"]) == dagger.EXIT_REFUSED
    assert dagger.main(["--engine", str(engine)]) == dagger.EXIT_REFUSED  # no --out


def test_engine_sha_pin_is_enforced(tmp_path):
    engine = tmp_path / "th08-modern"
    engine.write_bytes(b"engine")
    code = dagger.main([
        "--phase", "plan", "--engine", str(engine), "--data-dir", str(tmp_path),
        "--checkpoint", __file__, "--out", str(tmp_path / "o.json"),
        "--expected-engine-sha", "0" * 64,
    ])
    assert code == dagger.EXIT_REFUSED


def test_episode_plan_uses_the_v4_shard_key_shape(tmp_path):
    args = dagger.build_parser().parse_args([
        "--seeds", "2000,2001", "--stage", "0", "--difficulty", "normal",
        "--engine", str(tmp_path / "e"), "--data-dir", str(tmp_path),
        "--checkpoint", __file__, "--out", str(tmp_path / "o.json"),
        "--expected-engine-sha", "",
    ])
    (tmp_path / "e").write_bytes(b"x")
    dagger.check_invocation(args)
    plan = dagger.episode_plan(args)
    assert [entry["key"] for entry in plan] == [
        "dagger-s0d1seed2000", "dagger-s0d1seed2001"]
    assert [entry["rng_seed"] for entry in plan] == [2000, 2001]
