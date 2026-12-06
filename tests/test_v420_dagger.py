"""T05: the bounded DAgger collector's pure logic (no engine, no torch).

Every test here drives the same functions the real round uses, with a fake env,
a fake student and a fake teacher, so the five claims the round makes can be
checked without an engine:

1. the beta draw produces the requested injection **rate** and a decision without
   a teacher plan is never injected;
2. ``injected`` and ``agreement`` mean what the shard says they mean (executed is
   the teacher's action iff injected; agreement is "teacher == student", and
   independent of injection);
3. the start-kind counter keeps all three kinds 鈥?including the two this round
   cannot produce, which must appear as zeros and never as a simulation;
4. a HASH disagreement between the env and the shadow teacher stops the episode,
   keeps the rows already recorded and never averages over the diverged pair;
5. ``beta = 0`` labels every decision and executes the **student's** action only.

Nothing here is an experiment result: the fake engines measure the collector's
bookkeeping, not the game.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v400.student.obs_spec_v2 import ActionHistoryBuffer
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import dagger as D
from touhou_rl.v420 import dataset_2f as DS

N_ACTIONS = C.N_MOVE_FOCUS


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
def _hash_for(frame: int, *, salt: int = 0) -> str:
    """A deterministic 16-hex pseudo-HASH: the two engines agree by construction."""

    return f"{(frame * 0x1000003 + salt) % (16 ** 16):016x}"


def _play(frame: int) -> np.ndarray:
    plane = np.zeros(C.PLAY_SHAPE, dtype=np.uint8)
    plane[frame % C.PLAY_SHAPE[0], frame % C.PLAY_SHAPE[1]] = 255
    return plane


def _hud(frame: int) -> np.ndarray:
    plane = np.zeros(C.HUD_SHAPE, dtype=np.uint8)
    plane[frame % C.HUD_SHAPE[0], frame % C.HUD_SHAPE[1]] = 255
    return plane


class FakeEnv:
    """The env-side primitives ``collect_episode`` uses, without an engine."""

    def __init__(self, *, cands=None, diverge_at=None) -> None:
        self.obs_spec = obs_spec_v3
        self.buffer = obs_spec_v3.ObservationBufferV3()
        self.history = ActionHistoryBuffer()
        self._frame = 0
        self._cands = list(cands or [])
        self._cursor = 0
        self._diverge_at = diverge_at
        self.stats = {"process_starts": 1, "resets": 0, "engine_frames": 0,
                      "student_forwards": 0, "renders": 0}
        self.state_now = {"deaths": 0.0, "lives_remaining": 3.0,
                          "bombs_remaining": 3.0, "score": 0, "stage": 0,
                          "power": 1.0}
        self.pushes: list[int] = []

    # -- lifecycle ---------------------------------------------------------
    def reset(self, seed: int):
        self.buffer = obs_spec_v3.ObservationBufferV3()
        self.history = ActionHistoryBuffer()
        self._frame = 0
        self._cursor = 0
        self.pushes = []
        self.stats["resets"] += 1
        return 0, _hash_for(0)

    def pixels(self):
        return _play(self._frame), _hud(self._frame)

    def state(self):
        return dict(self.state_now)

    def frame(self) -> int:
        return int(self._frame)

    def hash(self) -> str:
        return _hash_for(self._frame)

    def step(self, mask: int, count: int = 1):
        assert count == 1, "the collector advances one frame at a time"
        allowed = {C.cand_to_mask(cand, bomb) for cand in range(N_ACTIONS)
                   for bomb in (0, 1)}
        allowed |= {D._apply_release(mask_value) for mask_value in allowed}
        assert int(mask) in allowed, f"unexpected mask 0x{int(mask):04x}"
        self._frame += 1
        self.stats["engine_frames"] += 1
        return {"hash": _hash_for(self._frame), "advanced": 1,
                "exited": False, "game_over": False}

    def student_forward(self) -> int:
        cand = self._cands[self._cursor % len(self._cands)] if self._cands else 0
        self._cursor += 1
        self.stats["student_forwards"] += 1
        return int(cand)

    def snapshot(self):
        return dict(self.stats)


class FakeTeacher:
    """The shadow teacher's primitives; labels are scripted, not searched."""

    def __init__(self, *, cands, verify=True, diverge_at=None,
                 scores=None) -> None:
        self._cands = list(cands)
        self._cursor = 0
        self._frame = 0
        self._diverge_at = diverge_at
        self._verify = verify
        self._scores = scores
        self.stats = {"process_starts": 1, "resets": 0, "queries": 0,
                      "shadow_frames": 0, "releases": 0, "teacher_s": 0.0}
        self.config = None

    def reset(self, seed: int):
        self._frame = 0
        self._cursor = 0
        self.stats["resets"] += 1
        return {"reset_hash": self.hash(), "frame": 0}

    def frame(self) -> int:
        return int(self._frame)

    def hash(self) -> str:
        salt = 0
        if self._diverge_at is not None and self._frame >= self._diverge_at:
            salt = 0xBAD
        return _hash_for(self._frame, salt=salt)

    def checkpoint(self):
        return {"hash": self.hash(), "frames": self._frame, "side": "shadow"}

    def step(self, mask: int, count: int = 1):
        self._frame += int(count)
        self.stats["shadow_frames"] += int(count)
        return {"hash": self.hash(), "advanced": int(count),
                "exited": False, "game_over": False}

    def decide(self, *, frame: int, committed, release):
        cand = int(self._cands[self._cursor % len(self._cands)])
        self._cursor += 1
        self.stats["queries"] += 1
        if release:
            self.stats["releases"] += 1
        scores = (list(self._scores) if self._scores is not None
                  else [100.0] * N_ACTIONS)
        if self._verify:
            mask = [index == cand for index in range(N_ACTIONS)]
        else:
            mask = [False] * N_ACTIONS
        return {"scores": [float(value) for value in scores],
                "verified_mask": mask,
                "teacher_slots": [cand],
                "teacher_cand": cand,
                "bomb": 0,
                "margin": 1.0,
                "seconds": 0.0}

    def snapshot(self):
        payload = dict(self.stats)
        payload.update({"profile": "fast", "replan_decisions": 1,
                        "shoot_pulse_period": 48})
        return payload


def _protocol(tmp_path: Path, *, beta: float = 0.25, decisions: int = 24,
              seeds=(3000,), pulse: int = 48) -> D.RoundConfig:
    """A round config built by the real validator, pointed at ``tmp_path``."""

    episodes = tuple(
        D.EpisodePlan(seed=int(seed), shard_key=D.shard_key("D1", int(seed)),
                      start_kind=D.START_NATURAL, decisions=int(decisions))
        for seed in seeds)
    return D.RoundConfig(
        round_id="D1",
        beta=float(beta),
        seeds=tuple(int(seed) for seed in seeds),
        decisions=int(decisions) * len(seeds),
        episodes=episodes,
        rng_seed=42000,
        stage=0,
        difficulty=1,
        team=0,
        max_frames=19887,
        student_checkpoint=str(tmp_path / "student.pt"),
        student_checkpoint_sha256=None,
        teacher_profile="fast",
        teacher_replan_decisions=1,
        teacher_shoot_pulse_period=int(pulse),
        engine=str(tmp_path / "engine"),
        engine_sha256=None,
        data_template=str(tmp_path / "data"),
        shard_root=tmp_path / "D1",
        work_root=tmp_path / "work",
        v420_data=tmp_path,
        record_planes=False,
        resume_mode="refuse_existing",
    )


def _run_episode(tmp_path: Path, *, beta: float, decisions: int = 24,
                 student=(0, 1, 2), teacher=(7, 8, 9), verify: bool = True,
                 diverge_at=None, obs_planes: bool = False, pulse: int = 48,
                 plan_decisions=None):
    protocol = _protocol(tmp_path, beta=beta,
                         decisions=int(plan_decisions or decisions), pulse=pulse)
    plan = protocol.episodes[0]
    env = FakeEnv(cands=list(student))
    teacher_side = FakeTeacher(cands=list(teacher), verify=verify,
                               diverge_at=diverge_at)
    writer = D.ShardWriter(shard_dir=tmp_path / "D1" / plan.shard_key,
                           key=plan.shard_key, obs_planes=obs_planes)
    record = D.collect_episode(plan=plan, protocol=protocol, env=env,
                               teacher=teacher_side, writer=writer)
    return record, writer, env, teacher_side, protocol


# ---------------------------------------------------------------------------
# 1. beta
# ---------------------------------------------------------------------------
def test_draw_sequence_is_deterministic_and_in_range():
    first = D.draw_sequence(42000, count=64)
    again = D.draw_sequence(42000, count=64)
    assert first == again
    assert all(0.0 <= value < 1.0 for value in first)
    assert first != D.draw_sequence(42001, count=64)


@pytest.mark.parametrize("beta", [0.0, 0.25, 0.5, 1.0])
def test_injection_rate_matches_beta(beta):
    draws = D.draw_sequence(42000, count=20000)
    injected = sum(1 for draw in draws if D.inject_decision(draw, beta, 3))
    expected = beta * len(draws)
    # A binomial of 20,000 draws: 5 sigma is ~ 0.0056 for beta = 0.25, so a
    # 2 % absolute band is far outside sampling noise and still catches a
    # wrong-beta bug (0.25 vs 0.5, or an off-by-one on ``draw < beta``).
    assert abs(injected - expected) <= max(0.02 * len(draws), 3.0)
    if beta == 0.0:
        assert injected == 0
    if beta == 1.0:
        assert injected == len(draws)


def test_no_teacher_plan_is_never_injected():
    for draw in (0.0, 0.1, 0.9, 0.999999):
        assert D.inject_decision(draw, 1.0, None) is False
    verdict = D.mix_decision(decision=0, frame=16, draw=0.0, beta=1.0,
                             student_cand=4, teacher_cand=None)
    assert verdict["injected"] is False
    assert verdict["executed_cand"] == 4
    assert verdict["source"] == "student_no_teacher"
    assert verdict["teacher_available"] is False


def test_bad_beta_and_bad_draw_are_refused():
    for value in (-0.1, 1.5, float("nan"), float("inf"), "x"):
        with pytest.raises(D.DaggerError):
            D.check_beta(value)
    with pytest.raises(D.DaggerError):
        D.check_draw(1.0)
    with pytest.raises(D.DaggerError):
        D.check_draw(-0.5)
    with pytest.raises(D.DaggerError):
        D.inject_decision(0.1, 0.25, 18)


def test_round_name_pins_its_beta():
    assert D.check_round("D1", 0.25) == ("D1", 0.25)
    assert D.check_round("D2", 0.0)[1] == 0.0
    with pytest.raises(D.DaggerError):
        D.check_round("D1", 0.0)
    with pytest.raises(D.DaggerError):
        D.check_round("D9", 0.25)


# ---------------------------------------------------------------------------
# 2. the two flags
# ---------------------------------------------------------------------------
def test_injected_and_agreement_are_independent():
    # disagreeing teacher, draw below beta -> injected, no agreement
    disagree = D.mix_decision(decision=0, frame=16, draw=0.1, beta=0.25,
                              student_cand=3, teacher_cand=7, teacher_slots=[7])
    assert (disagree["injected"], disagree["agreement"]) == (True, False)
    assert disagree["executed_cand"] == 7
    assert disagree["source"] == "teacher"
    # agreeing teacher, draw below beta -> injected *and* agreement
    agree = D.mix_decision(decision=1, frame=18, draw=0.1, beta=0.25,
                           student_cand=7, teacher_cand=7, teacher_slots=[7])
    assert (agree["injected"], agree["agreement"]) == (True, True)
    # disagreeing teacher, draw above beta -> not injected, no agreement
    student = D.mix_decision(decision=2, frame=20, draw=0.9, beta=0.25,
                             student_cand=3, teacher_cand=7, teacher_slots=[7])
    assert (student["injected"], student["agreement"]) == (False, False)
    assert student["executed_cand"] == 3
    assert student["source"] == "student"


def test_agreement_is_teacher_equals_student_in_a_real_episode(tmp_path):
    record, writer, _env, teacher, _protocol_ = _run_episode(
        tmp_path, beta=0.25, student=(0, 1, 2), teacher=(7, 8, 9))
    rows = writer.rows
    assert rows, "the episode recorded no decision"
    for row in rows:
        teacher_cand = row["teacher_cand"]
        assert row["agreement"] == (teacher_cand is not None
                                    and teacher_cand == row["student_cand"])
        assert row["injected"] == (row["executed_cand"] == teacher_cand
                                   and row["draw"] < row["beta"])
        assert row["executed_cand"] == (teacher_cand if row["injected"]
                                        else row["student_cand"])
        assert len(row["scores"]) == N_ACTIONS
        assert len(row["verified_mask"]) == N_ACTIONS
        assert row["verified_count"] == sum(1 for value in row["verified_mask"]
                                            if value)
    summary = record["injection"]
    assert summary["decisions"] == len(rows)
    assert summary["agreement"] == sum(1 for row in rows if row["agreement"])
    assert summary["injections"] == sum(1 for row in rows if row["injected"])
    assert summary["teacher_available"] == len(rows)


# ---------------------------------------------------------------------------
# 3. start kinds
# ---------------------------------------------------------------------------
def test_start_kind_counts_keep_all_three_kinds():
    rows = ([{"start_kind": D.START_NATURAL}] * 5
            + [{"start_kind": D.START_TEACHER_MID}] * 2)
    counts = D.start_kind_counts(rows)
    assert counts == {D.START_NATURAL: 5, D.START_TEACHER_MID: 2,
                      D.START_PREV_FAILURE: 0}
    with pytest.raises(D.DaggerError):
        D.start_kind_counts([{"start_kind": "made_up"}])


def test_natural_only_round_reports_the_two_missing_kinds(tmp_path):
    record, writer, _env, _teacher, _protocol_ = _run_episode(tmp_path, beta=0.0)
    counts = record["start_kind_counts"]
    assert counts[D.START_NATURAL] == len(writer.rows)
    assert counts[D.START_TEACHER_MID] == 0
    assert counts[D.START_PREV_FAILURE] == 0
    meta = json.loads((tmp_path / "D1" / writer.key / "meta.json").read_text(
        encoding="utf-8"))
    assert meta["unavailable_start_kinds"] == [D.START_TEACHER_MID,
                                               D.START_PREV_FAILURE]
    assert meta["start_kind_counts"][D.START_TEACHER_MID] == 0
    assert meta["complete"] is True
    # the shard's own meta carries the contract version and the student identity,
    # so a shard is readable without the round report
    assert meta["contract"] == {
        "contract": C.CONTRACT_VERSION, "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "decision_frames": C.DECISION_FRAMES,
        "frame_stack": C.FRAME_STACK,
        "action_history": C.ACTION_HISTORY,
    }
    assert meta["student"]["path"] == str(tmp_path / "student.pt")
    assert meta["student"]["loader"] == D.FROZEN_EVALUATOR
    assert meta["teacher"]["profile"] == "fast"
    assert meta["teacher"]["replan_decisions"] == 1
    assert meta["beta"] == 0.0


def test_curriculum_start_is_refused_not_simulated(tmp_path):
    payload = {
        "schema": D.CONFIG_SCHEMA,
        "root420": str(tmp_path),
        "py420": "/usr/bin/python3",
        "engine420": str(tmp_path / "engine"),
        "data_dir": str(tmp_path / "data"),
        "v420_data": str(tmp_path),
        "round": "D1",
        "beta": 0.25,
        "seeds": [3000, 3001],
        "decisions": 4,
        "decisions_per_episode": 2,
        "student_checkpoint": str(tmp_path / "student.pt"),
        "shard_root": str(tmp_path / "D1"),
        "work_root": str(tmp_path / "work"),
        "resume_mode": "refuse_existing",
        "starts": {"3000": D.START_TEACHER_MID},
    }
    with pytest.raises(D.DaggerError) as excinfo:
        D.build_round_config(payload)
    assert "curriculum" in str(excinfo.value)
    payload["starts"] = {}
    payload["start_kind"] = D.START_PREV_FAILURE
    with pytest.raises(D.DaggerError):
        D.build_round_config(payload)
    payload["start_kind"] = D.START_NATURAL
    protocol = D.build_round_config(payload)
    assert [plan.start_kind for plan in protocol.episodes] == [D.START_NATURAL] * 2


# ---------------------------------------------------------------------------
# 4. HASH fail-closed
# ---------------------------------------------------------------------------
def test_require_aligned_refuses_one_mismatch():
    good = D.align_pair(decision=0, boundary="pre", frame=16,
                        shadow_hash=_hash_for(16), env_hash=_hash_for(16),
                        shadow_frames=16, env_frames=16)
    bad = D.align_pair(decision=1, boundary="post", frame=18,
                       shadow_hash=_hash_for(18, salt=0xBAD),
                       env_hash=_hash_for(18), shadow_frames=18, env_frames=18)
    assert good["equal"] is True
    assert bad["equal"] is False
    with pytest.raises(D.AlignmentError) as excinfo:
        D.require_aligned([good, bad], decisions=2)
    assert "checkpoint mismatch" in str(excinfo.value)
    report = D.require_aligned([good], decisions=1)
    assert report["checkpoints_equal"] == 1
    with pytest.raises(D.AlignmentError):
        D.require_aligned([], decisions=1)
    # a frame-counter disagreement is a mismatch even when the hashes agree
    stale = D.align_pair(decision=2, boundary="pre", frame=20,
                         shadow_hash=_hash_for(20), env_hash=_hash_for(20),
                         shadow_frames=19, env_frames=20)
    assert stale["equal"] is False


def test_hash_mismatch_stops_the_episode_and_keeps_the_rows(tmp_path):
    record, writer, _env, _teacher, _protocol_ = _run_episode(
        tmp_path, beta=0.25, decisions=24, diverge_at=20)
    assert record["alignment_failed"] is True
    assert record["status"] == "partial"
    assert record["stop_reason"] == "alignment_failed"
    assert record["alignment"]["all_equal"] is False
    assert record["alignment"]["first_mismatch"] is not None
    assert 0 < record["decisions"] < 24
    assert len(writer.rows) == record["decisions"]
    shard_dir = tmp_path / "D1" / writer.key
    assert (shard_dir / "slots.jsonl").is_file()
    meta = json.loads((shard_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["complete"] is False
    assert meta["alignment_failed"] is True
    lines = (shard_dir / "slots.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == record["decisions"]


def test_a_clean_episode_counts_its_hash_checks(tmp_path):
    record, writer, _env, _teacher, protocol = _run_episode(
        tmp_path, beta=0.25, decisions=8)
    decisions = record["decisions"]
    assert decisions == 8
    # the cold start's frames are checked too (16 frames = 8 decisions x 2), and
    # every recorded decision adds one pre-boundary plus one check per frame plus
    # one post-boundary
    expected = D.FIRST_DECISION_FRAME + decisions * (1 + C.DECISION_FRAMES + 1)
    assert record["align_checks"] == expected
    assert record["alignment"]["all_equal"] is True
    assert record["alignment"]["checkpoints_mismatched"] == 0
    assert record["status"] == "ok"
    meta = json.loads((tmp_path / "D1" / writer.key / "meta.json").read_text(
        encoding="utf-8"))
    assert meta["alignment"]["hash_checks"] == record["align_checks"]
    assert meta["alignment"]["pre_boundaries"] == decisions
    assert meta["alignment"]["post_boundaries"] == decisions


# ---------------------------------------------------------------------------
# 5. beta = 0 is label-only
# ---------------------------------------------------------------------------
def test_beta_zero_labels_every_decision_and_executes_the_student(tmp_path):
    student_cands = (0, 1, 2)
    record, writer, env, teacher, protocol = _run_episode(
        tmp_path, beta=0.0, decisions=16, student=student_cands,
        teacher=(7, 8, 9))
    rows = writer.rows
    assert len(rows) == 16
    assert teacher.stats["queries"] == len(rows), "the teacher must label every decision"
    assert record["injection"]["injections"] == 0
    assert record["injection"]["injection_rate"] == 0.0
    for row in rows:
        assert row["injected"] is False
        assert row["executed_cand"] == row["student_cand"]
        assert row["executed_cand"] != row["teacher_cand"]
        assert row["agreement"] is False
        assert row["source"] == "student"
        assert len(row["scores"]) == N_ACTIONS
        assert row["verified_count"] == 1
    # the history plane carries the executed (student) actions, oldest first
    for index, row in enumerate(rows):
        if index:
            assert row["history"][-1] == rows[index - 1]["executed_cand"]
        else:
            cold = D.FIRST_DECISION_FRAME // C.DECISION_FRAMES
            assert row["history"][-1] == (cold - 1) % len(student_cands)
    assert env.stats["student_forwards"] == len(rows) + D.FIRST_DECISION_FRAME // 2
    assert record["start_kind_counts"][D.START_NATURAL] == 16


def test_release_decisions_mask_the_shoot_bit_and_are_counted(tmp_path):
    record, writer, _env, _teacher, _protocol_ = _run_episode(
        tmp_path, beta=0.0, decisions=6, student=(0,), teacher=(7,), pulse=2)
    rows = writer.rows
    releases = [row for row in rows if row["release_shoot"]]
    assert len(releases) == len(rows) // 2
    for row in rows:
        base = C.cand_to_mask(row["executed_cand"], row["executed_bomb"])
        first, last = row["masks"]
        assert first == base
        if row["release_shoot"]:
            assert last == D._apply_release(base)
        else:
            assert last == base
    assert record["injection"]["shoot_release_decisions"] == len(releases)


def test_beta_one_executes_the_teacher_everywhere(tmp_path):
    record, writer, _env, _teacher, _protocol_ = _run_episode(
        tmp_path, beta=1.0, decisions=8, student=(0, 1, 2), teacher=(7, 8, 9))
    rows = writer.rows
    assert record["injection"]["injections"] == len(rows)
    for row in rows:
        assert row["injected"] is True
        assert row["executed_cand"] == row["teacher_cand"]
        assert row["draw"] < row["beta"] or row["beta"] == 1.0


# ---------------------------------------------------------------------------
# the row contract
# ---------------------------------------------------------------------------
def test_slot_row_carries_every_field_the_plan_names(tmp_path):
    _record, writer, _env, _teacher, _protocol_ = _run_episode(tmp_path, beta=0.25,
                                                              decisions=6)
    row = writer.rows[0]
    for key in ("slot_id", "decision_frame", "episode_seed", "obs", "student_cand",
                "teacher_cand", "injected", "agreement", "bomb", "masks",
                "hash_pre", "hash_post", "start_kind", "scores", "verified_mask",
                "verified_count", "chosen_verified", "executed_cand", "draw",
                "beta", "history", "frame_hashes"):
        assert key in row, f"the slot row lost {key}"
    assert row["slot_id"] == 0
    assert row["decision_frame"] == D.FIRST_DECISION_FRAME
    assert row["episode_seed"] == 3000
    assert len(row["masks"]) == row["frames_advanced"] == C.DECISION_FRAMES
    assert len(row["history"]) == C.ACTION_HISTORY
    assert len(row["frame_hashes"]) == C.DECISION_FRAMES
    assert row["obs"]["row"] == 0
    assert row["obs"]["hud_frame"] == row["decision_frame"] - 1
    assert row["obs"]["history_frames"] == list(DS.history_window(
        row["decision_frame"]))
    assert row["obs"]["play_frames"] == list(range(
        row["decision_frame"] - C.FRAME_STACK, row["decision_frame"]))


def test_rows_start_at_the_first_decision_frame_and_are_ordered(tmp_path):
    _record, writer, _env, _teacher, _protocol_ = _run_episode(tmp_path, beta=0.25,
                                                              decisions=6)
    frames = [row["decision_frame"] for row in writer.rows]
    assert frames == [D.FIRST_DECISION_FRAME + C.DECISION_FRAMES * index
                      for index in range(len(frames))]
    for index, row in enumerate(writer.rows):
        assert row["slot_id"] == row["decision_index"] == row["obs"]["row"] == index
        if index:
            assert row["hash_pre"] == writer.rows[index - 1]["hash_post"]


def test_shard_row_invariants_are_enforced():
    base = {
        "teacher_cand": 7, "student_cand": 3, "injected": True, "executed_cand": 3,
        "beta": 0.25, "draw": 0.1, "mask": C.cand_to_mask(3, 0),
        "executed_bomb": 0, "verified_mask": [False] * N_ACTIONS,
        "verified_count": 0, "chosen_verified": False, "agreement": False,
        "decision_index": 0, "start_kind": D.START_NATURAL, "frames_advanced": 1,
        "frame_hashes": [_hash_for(1)], "hash_pre": _hash_for(0),
        "hash_post": _hash_for(1), "shadow_hash_pre": _hash_for(0),
        "shadow_hash_post": _hash_for(1), "history": [0] * C.ACTION_HISTORY,
        "scores": [0.0] * N_ACTIONS, "obs": {"row": 0},
        "schema": D.SLOT_SCHEMA, "round": "D1", "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT, "action_contract": C.ACTION_CONTRACT,
        "shard_key": "dagger-D1-s0d1-seed3000", "episode_seed": 3000,
        "slot_id": 0, "decision_frame": 16, "commit_frames": [16, 18],
        "duration_frames": 2, "masks": [C.cand_to_mask(3, 0)],
        "teacher_slots": [7], "teacher_available": True, "source": "teacher",
        "bomb": 0, "release_shoot": False,
        "state": {"deaths": 0.0, "lives_remaining": 3.0, "bombs_remaining": 3.0,
                  "score": 0, "stage": 0, "power": 1.0},
    }
    row = dict(base)
    missing = [key for key in D.SLOT_FIELDS if key not in row]
    if missing:
        pytest.fail(f"the fixture misses {missing}")
    with pytest.raises(D.DaggerError):
        D.check_slot_row(row)  # injected but executed is the student's action
    row = dict(base, executed_cand=7, mask=C.cand_to_mask(7, 0))
    D.check_slot_row(row)
    for broken in (
        dict(row, beta=0.0),                       # draw >= beta yet injected
        dict(row, injected=False),                 # then executed must be student
        dict(row, agreement=True, teacher_cand=3),  # agreement needs teacher==student
        dict(row, verified_count=1),               # mask says otherwise
        dict(row, chosen_verified=True),           # nothing is verified
        dict(row, masks=[1, 2], frames_advanced=1),
    ):
        with pytest.raises(D.DaggerError):
            D.check_slot_row(broken)


# ---------------------------------------------------------------------------
# the round report
# ---------------------------------------------------------------------------
def test_g420_3_is_not_passed_by_one_beta_quarter_round():
    report = {"round": "D1", "beta": 0.25, "decisions": 5000,
              "ancestor_count": 5,
              "start_kind_counts": {D.START_NATURAL: 5000,
                                    D.START_TEACHER_MID: 0,
                                    D.START_PREV_FAILURE: 0}}
    verdict = D.g420_3_status(report)
    assert verdict["status"] == "not_passed"
    assert verdict["measured_here"]["self_driven_decisions"] == 0
    assert verdict["measured_here"]["beta_zero_decisions"] == 0
    assert any("0 of 2" in gap for gap in verdict["gaps"])
    assert any("0 of 50,000" in gap for gap in verdict["gaps"])
    assert verdict["measured_here"]["start_kind_counts"][D.START_TEACHER_MID] == 0


def test_plan_aggregate_keeps_the_fixed_shares():
    plan = D.plan_aggregate(current=5000, available_history=19772)
    assert (plan["current_round"], plan["history_round"], plan["fixed_bc"]) == (
        5000, 3000, 2000)
    assert plan["shares_actual"] == {"current_round": 0.5, "history_round": 0.3,
                                     "fixed_bc": 0.2}
    with pytest.raises(D.DaggerError):
        D.plan_aggregate(current=5000, available_history=4000)
    with pytest.raises(D.DaggerError):
        D.plan_aggregate(current=0, available_history=100)
    with pytest.raises(D.DaggerError):
        D.plan_aggregate(current=10, available_history=100,
                         shares={"current_round": 0.5, "history_round": 0.6,
                                 "fixed_bc": 0.2})


def test_dry_run_payload_touches_nothing(tmp_path):
    payload = {
        "schema": D.CONFIG_SCHEMA,
        "root420": str(tmp_path),
        "py420": "/usr/bin/python3",
        "engine420": str(tmp_path / "engine"),
        "data_dir": str(tmp_path / "data"),
        "v420_data": str(tmp_path),
        "round": "D1",
        "beta": 0.25,
        "seeds": [3000, 3001],
        "decisions": 4,
        "decisions_per_episode": 2,
        "student_checkpoint": str(tmp_path / "student.pt"),
        "shard_root": str(tmp_path / "D1"),
        "work_root": str(tmp_path / "work"),
        "resume_mode": "refuse_existing",
    }
    plan = D.collect_round(payload)
    assert plan["mode"] == "dry-run"
    assert plan["executed"] is False
    assert plan["engine_started"] is False
    assert plan["planned_decisions"] == 4
    assert plan["planned_frames"] == 8
    assert [row["decisions"] for row in plan["planned_episodes"]] == [2, 2]
    assert not (tmp_path / "D1").exists()
    assert not (tmp_path / "work").exists()
    with pytest.raises(D.DaggerError):
        D.collect_round(dict(payload, beta=0.5))
    with pytest.raises(D.DaggerError):
        D.collect_round(dict(payload, resume_mode=None))


# ---------------------------------------------------------------------------
# 6. round D2: beta = 0 is label-only, and a non-zero rate fails closed
# ---------------------------------------------------------------------------
def test_a_beta_zero_episode_reports_an_exactly_zero_injection_rate(tmp_path):
    """The round's hard check: at beta = 0 nothing may be injected."""

    record, writer, _env, teacher, _protocol = _run_episode(
        tmp_path, beta=0.0, decisions=12, student=(0, 1, 2), teacher=(7, 8, 9))
    injection = record["injection"]
    assert injection["injections"] == 0
    assert injection["injection_rate"] == 0.0
    assert teacher.stats["queries"] == len(writer.rows), (
        "the teacher must label every decision even though it never acts")
    audit = D.require_label_only(beta=0.0, decisions=record["decisions"],
                                 injections=injection["injections"],
                                 rounds=[{"shard_key": record["shard_key"],
                                          "decisions": record["decisions"],
                                          "injections": injection["injections"],
                                          "injection_rate": injection["injection_rate"]}])
    assert audit["label_only"] is True
    assert audit["passed"] is True
    assert audit["injection_rate_is_zero"] is True
    assert audit["injection_rate"] == 0.0
    assert [row["injections"] for row in audit["per_shard"]] == [0]


def test_a_beta_zero_round_with_one_injection_fails_closed():
    """One injected decision is enough: the round measured something else."""

    with pytest.raises(D.DaggerError):
        D.require_label_only(beta=0.0, decisions=100, injections=1)
    with pytest.raises(D.DaggerError):
        D.require_label_only(beta=0.0, decisions=100, injections=1,
                             rounds=[{"shard_key": "dagger-D2-s0d1-seed3010",
                                      "decisions": 60, "injections": 1,
                                      "injection_rate": 0.016667}])
    # an injection count above the decision count is not a rounding error either
    with pytest.raises(D.DaggerError):
        D.require_label_only(beta=0.0, decisions=10, injections=11)
    # the per-shard table is part of the audit, so a shard-level injection is
    # caught even when the round-level counter was already zeroed
    with pytest.raises(D.DaggerError):
        D.require_label_only(beta=0.0, decisions=60, injections=0,
                             rounds=[{"shard_key": "dagger-D2-s0d1-seed3010",
                                      "decisions": 60, "injections": 3,
                                      "injection_rate": 0.05}])


def test_a_beta_quarter_round_is_not_held_to_the_label_only_rule():
    """D1's 1,225 injections out of 5,000 are its design, not a violation."""

    audit = D.require_label_only(beta=0.25, decisions=5000, injections=1225)
    assert audit["label_only"] is False
    assert audit["passed"] is True
    assert audit["injection_rate"] == 0.245
    # ... but more injections than decisions never passes
    with pytest.raises(D.DaggerError):
        D.require_label_only(beta=0.25, decisions=10, injections=11)


def test_g420_3_accumulates_the_beta_zero_rounds():
    """D2 adds one beta = 0 round; the gate still needs D3 and 25,000 more."""

    verdict = D.g420_3_status({"round": "D2", "beta": 0.0, "decisions": 25000,
                              "ancestor_count": 5,
                              "start_kind_counts": {D.START_NATURAL: 25000,
                                                    D.START_TEACHER_MID: 0,
                                                    D.START_PREV_FAILURE: 0}},
                             prior_beta_zero_rounds=[],
                             prior_beta_zero_decisions=0)
    assert verdict["status"] == "not_passed"
    assert verdict["measured_here"]["self_driven_decisions"] == 25000
    cumulative = verdict["cumulative"]
    assert cumulative["beta_zero_rounds"] == ["D2"]
    assert cumulative["beta_zero_rounds_completed"] == 1
    assert cumulative["beta_zero_decisions"] == 25000
    assert cumulative["shortfall_rounds"] == 1
    assert cumulative["shortfall_decisions"] == 25000
    assert any("1 of 2" in gap for gap in verdict["gaps"])
    assert any("25000 of 50,000" in gap for gap in verdict["gaps"])
    # the same verdict, with a previous beta = 0 round behind it, is still short
    later = D.g420_3_status({"round": "D2", "beta": 0.0, "decisions": 25000},
                            prior_beta_zero_rounds=["D2"],
                            prior_beta_zero_decisions=25000)
    assert later["cumulative"]["beta_zero_rounds_completed"] == 2
    assert later["cumulative"]["beta_zero_decisions"] == 50000
    assert later["status"] == "not_passed", (
        "the plan's aggregate/start-kind legs are not satisfied by a count alone")


# ---------------------------------------------------------------------------
# 7. the aggregate's shares and its declared bootstrap
# ---------------------------------------------------------------------------
def test_plan_aggregate_keeps_the_fixed_shares_when_a_history_round_exists():
    """D2: 25,000 current rows -> 50,000 rows when both sources can pay."""

    plan = D.plan_aggregate(current=25000, available_history=40000,
                            history_round_available=5000)
    assert (plan["current_round"], plan["history_round"], plan["fixed_bc"]) == (
        25000, 15000, 10000)
    assert plan["total"] == 50000
    assert plan["shares_actual"] == {"current_round": 0.5, "history_round": 0.3,
                                     "fixed_bc": 0.2}
    assert plan["history_round_from_history_source"] == 5000
    assert plan["history_round_topup_from_legacy"] == 10000
    assert plan["bootstrap"]["shortfall"] == 0
    assert plan["bootstrap"]["applied"] is True, (
        "a top-up is itself a bootstrap and must be declared")


def test_plan_aggregate_declares_the_shortfall_instead_of_reweighting():
    """The real D2 numbers: the corpus holds 19,772 slots, not 20,000."""

    with pytest.raises(D.DaggerError):
        D.plan_aggregate(current=25000, available_history=19772,
                         history_round_available=5000)
    plan = D.plan_aggregate(current=25000, available_history=19772,
                            history_round_available=5000, allow_shortfall=True)
    assert (plan["current_round"], plan["history_round"], plan["fixed_bc"]) == (
        25000, 14772, 10000)
    assert plan["total"] == 49772
    assert plan["history_round_from_history_source"] == 5000
    assert plan["history_round_topup_from_legacy"] == 9772
    assert plan["bootstrap"]["history_round_target"] == 15000
    assert plan["bootstrap"]["history_round_realised"] == 14772
    assert plan["bootstrap"]["shortfall"] == 228
    assert plan["bootstrap"]["legacy_rows_used"] == 19772
    assert plan["bootstrap"]["legacy_rows_available"] == 19772
    shares = plan["shares_actual"]
    assert shares == {"current_round": 0.50229, "history_round": 0.296793,
                      "fixed_bc": 0.200916}
    assert abs(sum(shares.values()) - 1.0) < 2e-6
    # the fixed-BC floor is never the share that is cut
    assert plan["fixed_bc"] == 10000


def test_plan_aggregate_refuses_a_corpus_that_cannot_pay_the_fixed_bc_share():
    with pytest.raises(D.DaggerError):
        D.plan_aggregate(current=25000, available_history=9000,
                         history_round_available=5000, allow_shortfall=True)


def test_plan_aggregate_without_a_history_round_is_round_d1s_bootstrap():
    plan = D.plan_aggregate(current=5000, available_history=19772)
    assert plan["history_round_from_history_source"] == 0
    assert plan["history_round_topup_from_legacy"] == 3000
    assert plan["bootstrap"]["applied"] is True
    assert plan["bootstrap"]["shortfall"] == 0


# ---------------------------------------------------------------------------
# 8. round D3: the cumulative beta = 0 arithmetic, fail-closed beta = 0 and the
#    three-source aggregate
# ---------------------------------------------------------------------------
#: The two realised beta = 0 collections of this recipe, read from the frozen
#: evidence (``evidence/T05/dagger_d2.json#collection.decisions`` and round D3's
#: own merged report).  Round D2's pilot is deliberately NOT in this number: D2 and
#: D3 both treat a pilot as a distribution check that is not counted, so the
#: cumulative count is comparable across rounds.
D2_BETA_ZERO_DECISIONS = 24671
D3_BETA_ZERO_DECISIONS = 27000
G420_3_MIN_DECISIONS = 50000


def test_d3_cumulative_beta_zero_decisions_clear_the_fifty_thousand_gate():
    """D2 + D3 is what closes the count; neither round can close it alone."""

    assert D2_BETA_ZERO_DECISIONS < G420_3_MIN_DECISIONS, (
        "round D2 delivered only 24,671 of the 50,000, so D3 is load-bearing")
    needed_from_d3 = G420_3_MIN_DECISIONS - D2_BETA_ZERO_DECISIONS
    assert needed_from_d3 == 25329
    assert D3_BETA_ZERO_DECISIONS >= needed_from_d3

    verdict = D.g420_3_status(
        {"round": "D3", "beta": 0.0, "decisions": D3_BETA_ZERO_DECISIONS,
         "ancestor_count": 27,
         "start_kind_counts": {D.START_NATURAL: D3_BETA_ZERO_DECISIONS,
                               D.START_TEACHER_MID: 0,
                               D.START_PREV_FAILURE: 0}},
        prior_beta_zero_rounds=["D2"],
        prior_beta_zero_decisions=D2_BETA_ZERO_DECISIONS)
    cumulative = verdict["cumulative"]
    assert cumulative["beta_zero_rounds"] == ["D2", "D3"]
    assert cumulative["beta_zero_rounds_completed"] == 2
    assert cumulative["beta_zero_decisions"] == (
        D2_BETA_ZERO_DECISIONS + D3_BETA_ZERO_DECISIONS)
    assert cumulative["beta_zero_decisions"] == 51671
    assert cumulative["beta_zero_decisions"] >= G420_3_MIN_DECISIONS
    assert cumulative["shortfall_rounds"] == 0
    assert cumulative["shortfall_decisions"] == 0
    assert verdict["measured_here"]["self_driven_decisions"] == D3_BETA_ZERO_DECISIONS
    # the count is met; the gate still is not, because the other legs are not
    assert verdict["status"] == "not_passed"


def test_d3_a_short_d3_leaves_the_count_leg_unmet():
    """The arithmetic has to be able to fail, or the check above proves nothing."""

    verdict = D.g420_3_status(
        {"round": "D3", "beta": 0.0, "decisions": 24000},
        prior_beta_zero_rounds=["D2"],
        prior_beta_zero_decisions=D2_BETA_ZERO_DECISIONS)
    cumulative = verdict["cumulative"]
    assert cumulative["beta_zero_decisions"] == 48671
    assert cumulative["beta_zero_decisions"] < G420_3_MIN_DECISIONS
    assert cumulative["shortfall_decisions"] == 1329
    assert any("48671 of 50,000" in gap for gap in verdict["gaps"])


def test_d3_a_non_zero_injection_rate_fails_a_beta_zero_round_closed():
    """beta = 0 means the teacher never acts: one injected decision is a failure."""

    # the round-level counter
    with pytest.raises(D.DaggerError):
        D.require_label_only(beta=0.0, decisions=D3_BETA_ZERO_DECISIONS, injections=1)
    # a single shard of the 27 carrying the injection is enough, even when the
    # round-level counter was already zeroed
    shards = [{"shard_key": f"dagger-D3-s0d1-seed{3042 + index}",
               "decisions": 1000, "injections": 0, "injection_rate": 0.0}
              for index in range(27)]
    clean = D.require_label_only(beta=0.0, decisions=D3_BETA_ZERO_DECISIONS,
                                 injections=0, rounds=shards)
    assert clean["passed"] is True
    assert clean["injection_rate_is_zero"] is True
    assert clean["injection_rate"] == 0.0
    assert len(clean["per_shard"]) == 27
    dirty = [dict(shard) for shard in shards]
    dirty[13] = dict(dirty[13], injections=1, injection_rate=0.001)
    with pytest.raises(D.DaggerError):
        D.require_label_only(beta=0.0, decisions=D3_BETA_ZERO_DECISIONS,
                             injections=0, rounds=dirty)


def test_d3_aggregate_has_three_independent_sources_and_no_top_up():
    """D3 is the first round whose 30% history share comes wholly from D2."""

    plan = D.plan_aggregate(current=D3_BETA_ZERO_DECISIONS,
                            available_history=19772,
                            history_round_available=D2_BETA_ZERO_DECISIONS)
    assert (plan["current_round"], plan["history_round"], plan["fixed_bc"]) == (
        27000, 16200, 10800)
    assert plan["total"] == 54000
    assert plan["shares_actual"] == {"current_round": 0.5, "history_round": 0.3,
                                     "fixed_bc": 0.2}
    assert plan["history_round_from_history_source"] == 16200
    assert plan["history_round_topup_from_legacy"] == 0
    bootstrap = plan["bootstrap"]
    assert bootstrap["applied"] is False, (
        "with D2 able to pay the whole 30% share there is nothing to bootstrap")
    assert bootstrap["shortfall"] == 0
    assert bootstrap["legacy_rows_used"] == 10800


def test_d3_aggregate_declares_a_bootstrap_when_the_history_round_is_short():
    """The declaration must survive a short history source, without re-weighting."""

    with pytest.raises(D.DaggerError):
        D.plan_aggregate(current=D3_BETA_ZERO_DECISIONS, available_history=19772,
                         history_round_available=1000)
    plan = D.plan_aggregate(current=D3_BETA_ZERO_DECISIONS, available_history=19772,
                            history_round_available=1000, allow_shortfall=True)
    assert plan["history_round_from_history_source"] == 1000
    assert plan["history_round_topup_from_legacy"] == 8972
    assert plan["history_round"] == 9972
    assert plan["fixed_bc"] == 10800, "the fixed-BC floor is never the share cut"
    bootstrap = plan["bootstrap"]
    assert bootstrap["applied"] is True
    assert bootstrap["history_round_target"] == 16200
    assert bootstrap["history_round_realised"] == 9972
    assert bootstrap["shortfall"] == 6228
    shares = plan["shares_actual"]
    expected = {"current_round": 27000 / 47772, "history_round": 9972 / 47772,
                "fixed_bc": 10800 / 47772}
    for key, value in expected.items():
        assert abs(shares[key] - value) <= 1e-6
    assert abs(sum(shares.values()) - 1.0) < 2e-6


