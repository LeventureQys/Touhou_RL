"""T02d unit tests: the two-frame teacher reslot, without an engine.

Everything here is pure logic: a fake shard (``shard.json`` + ``labels.jsonl``), a
fake shadow engine that only knows how to hash, step and be probed, and a fake
teacher that returns a well-formed ``Decision``-shaped object.  The real engine
and the real teacher are *not* imported into a test run; what is tested is

* the slot grid (``4i`` / ``4i + 2``) and the ``slot_id`` naming T02c's
  ``slots.jsonl`` uses;
* the 18-way shape of every label and the ``verified_count`` / ``verified_mask``
  and ``scores[chosen]`` rules;
* that the masks submitted to the engine are the corpus's ``step_frames`` and not
  the teacher's ``chosen`` action;
* that a HASH mismatch or a malformed label aborts the shard **without writing**.
"""

from __future__ import annotations

import json
import types
from dataclasses import replace
from pathlib import Path

import pytest

from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import reslot

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 77
SHARD_KEY = f"d1-s0d1-n3300-seed{SEED}-shard"
LEGACY_CONTRACT = "v400-teacher-obs-1"
#: A value no real state hash can take, so a corrupted corpus is unambiguous.
BAD_HASH = "bad0bad0bad0bad0"


# ---------------------------------------------------------------------------
# fake corpus
# ---------------------------------------------------------------------------
def _frame_hash(frame: int) -> str:
    """A deterministic 16-hex state hash per logical frame."""

    return f"{frame:016x}"


def _cand_for(frame: int) -> int:
    """The executed candidate of one frame boundary (deterministic, never 17)."""

    return (frame // 2) % 17


def make_shard(root: Path, *, decisions: int = 10, seed: int = SEED,
               bad_post_block: int | None = None,
               break_reset: bool = False) -> Path:
    """Write a minimal, self-consistent legacy shard and return its directory."""

    shard_dir = root / "shards" / f"d1-s0d1-n3300-seed{seed}-shard"
    shard_dir.mkdir(parents=True, exist_ok=True)
    frames = decisions * 4
    hashes = {frame: _frame_hash(frame) for frame in range(frames + 1)}
    rows = []
    for index in range(decisions):
        slot0 = _cand_for(index * 4)
        slot1 = _cand_for(index * 4 + 2)
        masks = [C.cand_to_mask(slot0), C.cand_to_mask(slot0),
                 C.cand_to_mask(slot1), C.cand_to_mask(slot1)]
        rows.append({
            "kind": "decision",
            "schema": LEGACY_CONTRACT,
            "decision": index,
            "decision_frame": index * 4,
            "frames_per_decision": 4,
            "decision_frames": 2,
            "scores": [100.0 + value for value in range(C.N_MOVE_FOCUS)],
            "verified_mask": [value == slot0 for value in range(C.N_MOVE_FOCUS)],
            "verified_count": 1,
            "bomb": 0,
            "margin": 16.0,
            "chosen_plan": {"first_action": slot0, "duration": 2,
                            "slots": [slot0, slot1] + [0] * 14},
            "step_frames": masks,
            "hash_pre": hashes[index * 4],
            "hash_post": hashes[index * 4 + 4],
        })
    if bad_post_block is not None:
        rows[bad_post_block]["hash_post"] = BAD_HASH
    if break_reset:
        rows[0]["hash_pre"] = BAD_HASH
    (shard_dir / "shard.json").write_text(json.dumps({
        "schema": "v400-teacher-obs-shard-1",
        "shard": shard_dir.name,
        "complete": True,
        "decision_count": decisions,
        "decision_frames": 2,
        "frames_per_decision": 4,
        "first_decision_frame": 0,
        "last_decision_frame": frames - 4,
        "stage": 0,
        "difficulty": 1,
        "team": 0,
        "seed": seed,
        "mode": "fast",
        "stop_reason": "max_frames",
        "stage_clear": False,
        "deaths_observed": 0,
        "reset_command": f"RESET 0 1 0 {seed} 0",
        "engine_shadow": {"binary": "fake-engine", "sha256": "", "role": "shadow"},
        "labels": {"path": "labels.jsonl", "rows": decisions},
    }, indent=2) + "\n", encoding="utf-8")
    (shard_dir / "labels.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return shard_dir


def make_config(root: Path, shard_dir: Path, *, decisions: int | None = None,
                output_kind: str = "reslot") -> reslot.ReslotConfig:
    engine = root / "fake-engine.bin"
    engine.write_bytes(b"not-a-real-engine")
    return reslot.ReslotConfig(
        repo_root=str(REPO_ROOT),
        engine=str(engine),
        v420_data=str(root / "v420"),
        shard_root=str(shard_dir.parent),
        source_env_root=None,
        seeds=(SEED,),
        decisions=decisions,
        run_id="T02d",
        output_kind=output_kind,
    )


# ---------------------------------------------------------------------------
# fake engine + fake teacher
# ---------------------------------------------------------------------------
class FakeEngine:
    """A shadow stand-in: it hashes what it stepped and nothing else."""

    def __init__(self, hashes, *, log=None) -> None:
        self.hashes = dict(hashes)
        self.frame_now = 0
        self.log = log if log is not None else []
        self.masks: list[int] = []
        self.reset_kwargs: dict[str, object] = {}
        self.closed = False

    # -- teacher engine surface -------------------------------------------
    def reset(self, **kwargs):
        self.log.append(("reset", dict(kwargs)))
        self.reset_kwargs = dict(kwargs)
        self.frame_now = 0
        return {"ready": "1", "frames": "0", "hash": self.hashes[0]}

    def frame(self) -> int:
        return int(self.frame_now)

    def hash(self) -> str:
        return self.hashes[self.frame_now]

    def step(self, mask: int, frames: int = 1):
        self.masks.append(int(mask))
        self.frame_now += int(frames)
        return {"advanced": "1", "frame": str(self.frame_now),
                "hash": self.hashes[self.frame_now]}

    def probe_capabilities(self):
        self.log.append(("probe_capabilities", {}))
        return {"role": "shadow", "child_hazards": "OK"}

    def probe_child_hazards(self, refresh: bool = False):
        self.log.append(("probe_child_hazards", {"refresh": refresh}))
        return {"available": True, "reason": "CHILD <h> HAZARDS accepted"}

    def close(self) -> int:
        self.closed = True
        self.log.append(("close", {}))
        return 0


class FakeTeacher:
    """A ``decide()`` double: 18 scores, one verified candidate, a chosen plan."""

    def __init__(self, *, verified: int = 1, n_scores: int = C.N_MOVE_FOCUS,
                 verify_offset: int = 1) -> None:
        self.calls: list[dict[str, object]] = []
        self.verified = verified
        self.n_scores = n_scores
        self.verify_offset = verify_offset

    def __call__(self, engine, config, **kwargs):
        frame = int(kwargs["frame"])
        # Deliberately choose a candidate the corpus did NOT execute, so a test
        # can prove the submitted mask cannot have come from here.
        chosen = (frame // 2 + self.verify_offset) % self.n_scores
        scores = [100.0] * self.n_scores
        mask = [0] * self.n_scores
        for index in range(self.verified):
            cand = (chosen + index) % self.n_scores
            mask[cand] = 1
            scores[cand] = 120.0 + index
        for index in range(self.n_scores):
            if not mask[index]:
                scores[index] -= 5.0
        self.calls.append({"frame": frame, "committed": tuple(kwargs["committed"]),
                           "chosen": chosen,
                           "record_source": kwargs["record_source"],
                           "shoot_release": kwargs["shoot_release"]})
        label = types.SimpleNamespace(
            scores=tuple(scores),
            verified_mask=tuple(mask),
            bomb=0,
            margin=16.0,
        )
        plan = types.SimpleNamespace(
            first_action=chosen,
            duration=2 if frame % 4 == 0 else 1,
            score=float(scores[chosen]),
            death_frame=None,
            verified=True,
        )
        return types.SimpleNamespace(
            label=label,
            chosen=plan,
            timing_ms={"record": 20.0, "search": 35.0, "verify": 9.0, "events": 0.1},
            events_frame={"available": True, "names": [], "frame_event_flags": 5120},
            bombs=3.0,
        )


def run_reslot(root: Path, *, decisions: int = 10, teacher: FakeTeacher | None = None,
               bad_post_block: int | None = None, break_reset: bool = False,
               shard_decisions: int = 10, **config_kwargs) -> tuple[object, FakeEngine]:
    shard_dir = make_shard(root, decisions=shard_decisions,
                           bad_post_block=bad_post_block,
                           break_reset=break_reset)
    config = make_config(root, shard_dir, decisions=decisions, **config_kwargs)
    frames = shard_decisions * 4
    hashes = {frame: _frame_hash(frame) for frame in range(frames + 1)}
    engine = FakeEngine(hashes)
    label_file = config.slot_dir(SHARD_KEY) / reslot.SLOT_FILE
    if label_file.exists():  # pragma: no cover - a rerun in the same tmp dir
        label_file.unlink()
    report = reslot.reslot_legacy_shard(
        config,
        engine_factory=lambda cfg, info: engine,
        decide_fn=teacher or FakeTeacher(),
        data_dir_factory=lambda src, dst: {"source": None, "copy": str(dst),
                                           "copied": False},
    )
    return report, engine


def read_labels(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------------------
# 1. slot grid and slot_id naming
# ---------------------------------------------------------------------------
def test_slot_grid_and_slot_id_naming() -> None:
    blocks = [
        reslot.decode_block({
            "step_frames": [C.cand_to_mask(0), C.cand_to_mask(0),
                            C.cand_to_mask(1), C.cand_to_mask(1)],
            "chosen_plan": {"first_action": 0},
            "hash_pre": _frame_hash(0),
            "hash_post": _frame_hash(4),
        }, 0)
    ]
    boundaries = reslot.slot_boundaries(blocks)
    assert [item.decision_frame for item in boundaries] == [0, 2]
    assert [item.slot_in_block for item in boundaries] == [0, 2]
    assert [item.slot_id for item in boundaries] == [-8, -7]
    assert [item.emitted for item in boundaries] == [False, False]
    # Four-frame block i owns the slot boundaries 4i and 4i + 2.
    assert boundaries[0].commit_frames == (0, 2)
    assert boundaries[1].commit_frames == (2, 4)
    # The tape's previous commit is a *past* action (or nothing at frame 0).
    assert boundaries[0].previous_cand is None
    assert boundaries[1].previous_cand == 0

    # slot 0 of the first emitted block is decision frame 16, exactly as T02c.
    assert reslot.slot_id_for(16) == 0
    assert reslot.slot_id_for(18) == 1
    assert reslot.slot_id_for(13198) == 6591
    for frame in range(0, 256, 2):
        assert reslot.decision_frame_for(reslot.slot_id_for(frame)) == frame
        assert reslot.is_emitted(frame) == (frame >= reslot.FIRST_DECISION_FRAME)
    assert reslot.FIRST_DECISION_FRAME == 16
    assert reslot.COLD_START_DECISION_FRAMES == (0, 2, 4, 6, 8, 10, 12, 14)
    with pytest.raises(reslot.ReslotError):
        reslot.slot_id_for(17)


def test_slot_id_matches_the_t02c_rebuild_product() -> None:
    """T02c's ``slots.jsonl`` is the authority for the naming (read-only)."""

    slots = (REPO_ROOT / ".tmp_v420_data" / "T02c" / "rebuild"
             / "d1-s0d1-n3300-seed10-shard" / "2f" / "slots.jsonl")
    if not slots.is_file():
        pytest.skip(f"T02c rebuild product absent: {slots}")
    rows = []
    with slots.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle):
            rows.append(json.loads(line))
            if number >= 7:
                break
    with slots.open(encoding="utf-8") as handle:
        tail = [json.loads(line) for line in handle][-2:]
    for row in rows + tail:
        assert row["slot_id"] == reslot.slot_id_for(row["decision_frame"])
        assert row["decision_frame"] == reslot.decision_frame_for(row["slot_id"])
    assert rows[0]["decision_frame"] == 16
    assert rows[0]["slot_id"] == 0
    assert {row["slot_in_block"] for row in rows} == {0, 2}
    assert tail[-1]["slot_id"] == 6591 == reslot.slot_id_for(13198)


# ---------------------------------------------------------------------------
# 2. the teacher profile is the measured two-frame one
# ---------------------------------------------------------------------------
def test_teacher_profile_is_the_measured_fast_2f(tmp_path: Path) -> None:
    shard_dir = make_shard(tmp_path)
    config = make_config(tmp_path, shard_dir)
    cfg = reslot.teacher_config(config)
    snapshot = reslot.profile_snapshot(cfg)
    assert cfg.mode == "fast"
    assert (cfg.horizon, cfg.decision_frames, cfg.beam, cfg.verify_k) == (32, 2, 24, 1)
    assert cfg.durations == (1, 2)
    assert cfg.replan_decisions == 1
    assert cfg.shoot_pulse_period == 48
    assert snapshot["internal_frames_per_query"] == 64 == 32 * (1 + 1)
    assert snapshot["shoot_pulse_frames"] == 96 == 48 * 2
    assert snapshot["commit_frames_per_query"] == 2
    assert len(snapshot["sha256"]) == 64


# ---------------------------------------------------------------------------
# 3. end-to-end run on fakes
# ---------------------------------------------------------------------------
def test_run_writes_one_label_per_two_frames(tmp_path: Path) -> None:
    teacher = FakeTeacher()
    report, engine = run_reslot(tmp_path, decisions=10, teacher=teacher,
                                shard_decisions=10)
    shard = report.shards[0]
    assert shard.slots_expected == 20 == 2 * 10
    assert shard.slots_queried == 20
    assert shard.slots_written == 20
    assert shard.slots_emitted == 12
    assert shard.slots_cold_start == 8
    assert shard.hash_pre_checks == 10
    assert shard.hash_post_checks == 10
    assert shard.hash_frame_checks == 40
    assert shard.hash_mismatches == 0
    assert shard.reset_hash_matches is True
    assert shard.teacher_queries == 20
    assert shard.teacher_internal_frames == 20 * 64
    assert shard.engine_frames_advanced == 40
    assert report.totals["self_check_passed"] is True
    assert report.totals["self_check_violations"] == 0
    assert engine.closed is True

    label_file = Path(shard.slot_dir) / reslot.SLOT_FILE
    rows = read_labels(label_file)
    assert len(rows) == 20
    assert [row["decision_frame"] for row in rows] == list(range(0, 40, 2))
    assert [row["slot_id"] for row in rows] == list(range(-8, 12))
    assert [row["emitted"] for row in rows] == [False] * 8 + [True] * 12
    for row in rows:
        assert len(row["scores"]) == C.N_MOVE_FOCUS == 18
        assert len(row["verified_mask"]) == 18
        assert row["verified_count"] == sum(row["verified_mask"]) == 1
        assert row["duration"] == C.DECISION_FRAMES == 2
        assert row["commit_frames"] == [row["decision_frame"],
                                        row["decision_frame"] + 2]
        assert row["teacher"]["replan_decisions"] == 1
        assert row["teacher"]["decision_frames"] == 2

    meta = json.loads((Path(shard.slot_dir) / reslot.META_FILE).read_text(
        encoding="utf-8"))
    assert meta["counts"]["slots_expected"] == 20
    assert meta["teacher"]["internal_frames"] == 20 * 64
    assert meta["teacher"]["queries"] == 20
    assert meta["teacher"]["profile"]["horizon"] == 32
    assert meta["hash"]["mismatches"] == 0
    assert meta["self_check"]["passed"] is True
    assert meta["engineering"]["engine"]["sha256"] == reslot.sha256_file(
        meta["engineering"]["engine"]["path"])["sha256"]


def test_query_happens_at_every_slot_boundary_and_never_moves_the_shadow(
        tmp_path: Path) -> None:
    teacher = FakeTeacher()
    report, engine = run_reslot(tmp_path, decisions=6, teacher=teacher,
                                shard_decisions=6)
    assert [call["frame"] for call in teacher.calls] == list(range(0, 24, 2))
    assert all(call["record_source"] == "child" for call in teacher.calls)
    # The tape's "previous plan remainder" is one *past* executed candidate.
    assert teacher.calls[0]["committed"] == ()
    for call in teacher.calls[1:]:
        assert len(call["committed"]) == 1
        assert call["committed"][0] == _cand_for(call["frame"] - 2)
    # The shadow was on the boundary frame for every query and every step.
    assert report.shards[0].slots_queried == 12
    assert engine.frame() == 24
    # probe_capabilities -> probe_child_hazards, after RESET, before the first
    # decide (the order whose inversion produced 'ERR spawn-template').
    names = [name for name, _ in engine.log if name != "close"]
    assert names[:3] == ["reset", "probe_capabilities", "probe_child_hazards"]
    assert engine.reset_kwargs == {"stage": 0, "difficulty": 1, "team": 0, "seed": SEED}


def test_submitted_masks_come_from_step_frames_not_from_chosen(tmp_path: Path) -> None:
    teacher = FakeTeacher(verify_offset=1)
    report, engine = run_reslot(tmp_path, decisions=6, teacher=teacher,
                                shard_decisions=6)
    rows = read_labels(Path(report.shards[0].slot_dir) / reslot.SLOT_FILE)
    corpus_masks = []
    for row in rows:
        corpus_masks.extend(row["executed"]["frames"])
    assert engine.masks == corpus_masks
    assert report.shards[0].engine_frames_advanced == len(corpus_masks) == 24

    # The teacher's chosen candidate is a different action on every slot, and it
    # never reaches the engine: the executed candidate is the corpus's own.
    differed = 0
    for row, call in zip(rows, teacher.calls):
        assert row["chosen"] == call["chosen"]
        assert row["executed"]["source"] == "step_frames"
        assert row["executed"]["cand"] == _cand_for(row["decision_frame"])
        if row["chosen"] != row["executed"]["cand"]:
            differed += 1
        assert C.mask_to_cand(row["executed"]["mask"]) == (row["executed"]["cand"], 0)
    assert differed >= len(rows) - 2


# ---------------------------------------------------------------------------
# 4. fail-closed rules
# ---------------------------------------------------------------------------
def test_hash_mismatch_aborts_the_shard_without_writing(tmp_path: Path) -> None:
    # The last block's hash_post is corrupted: 19 of the 20 labels are already in
    # the temporary file when the replay diverges, so this also proves a rejected
    # shard publishes nothing.
    with pytest.raises(reslot.ReslotError) as error:
        run_reslot(tmp_path, decisions=10, bad_post_block=9, shard_decisions=10)
    message = str(error.value)
    assert "hash_post" in message and "diverged" in message
    shard_dir = tmp_path / "v420" / "T02d" / "reslot" / SHARD_KEY
    assert not (shard_dir / reslot.SLOT_FILE).exists()
    assert not (shard_dir / reslot.META_FILE).exists()
    assert list(shard_dir.glob("*.tmp-*")) == []


def test_reset_hash_mismatch_aborts_before_any_query(tmp_path: Path) -> None:
    teacher = FakeTeacher()
    with pytest.raises(reslot.ReslotError) as error:
        run_reslot(tmp_path, decisions=10, break_reset=True, shard_decisions=10,
                   teacher=teacher)
    assert "RESET hash" in str(error.value)
    assert teacher.calls == []
    shard_dir = tmp_path / "v420" / "T02d" / "reslot" / SHARD_KEY
    assert not (shard_dir / reslot.SLOT_FILE).exists()
    assert list(shard_dir.glob("*.tmp-*")) == []


@pytest.mark.parametrize("bad", ["short_scores", "chosen_out_of_range"])
def test_malformed_label_aborts_without_writing(tmp_path: Path, bad: str) -> None:
    teacher = FakeTeacher()
    if bad == "short_scores":
        teacher.n_scores = 17
    original = teacher.__call__

    def patched(engine, config, **kwargs):
        decision = original(engine, config, **kwargs)
        if bad == "chosen_out_of_range":
            decision.chosen.first_action = 99
        return decision

    with pytest.raises(reslot.ReslotError) as error:
        run_reslot(tmp_path, decisions=4, teacher=patched, shard_decisions=4)
    assert "violates the contract" in str(error.value)
    shard_dir = tmp_path / "v420" / "T02d" / "reslot" / SHARD_KEY
    assert not (shard_dir / reslot.SLOT_FILE).exists()
    assert list(shard_dir.glob("*.tmp-*")) == []


# ---------------------------------------------------------------------------
# 5. per-record checks in isolation
# ---------------------------------------------------------------------------
def _valid_record() -> dict:
    block = reslot.decode_block({
        "step_frames": [C.cand_to_mask(3), C.cand_to_mask(3),
                        C.cand_to_mask(4), C.cand_to_mask(4)],
        "chosen_plan": {"first_action": 3},
        "hash_pre": _frame_hash(0),
        "hash_post": _frame_hash(4),
    }, 0)
    boundary = reslot.slot_boundaries([block])[0]
    view = reslot.DecisionView(
        scores=tuple([100.0] * 7 + [120.0] + [100.0] * 10),
        verified_mask=tuple([0] * 7 + [1] + [0] * 10),
        bomb=0, margin=16.0, chosen=7, chosen_score=120.0, chosen_duration=2,
        chosen_death_frame=None, chosen_verified=True, verified_count=1,
    )
    return reslot.build_slot_record(
        boundary=boundary, view=view, seed=SEED, shard_key=SHARD_KEY,
        teacher={"replan_decisions": 1, "decision_frames": 2},
        hash_pre=_frame_hash(0), hash_post=_frame_hash(4),
        events={"names": [], "frame_event_flags": None},
        bombs_left=3.0, deaths=None, timing_ms={"record": 1.0},
        committed_tape=(),
        corpus_label={"cand": 3, "bomb": 0, "mask": C.cand_to_mask(3)},
    )


def test_check_label_record_accepts_a_valid_slot() -> None:
    assert reslot.check_label_record(_valid_record()) == {}
    # every score is required, and 17 of them is a refusal
    short = dict(_valid_record())
    short["scores"] = short["scores"][:17]
    assert "scores_length" in reslot.check_label_record(short)
    nan = dict(_valid_record())
    nan["scores"] = list(nan["scores"])
    nan["scores"][3] = float("nan")
    assert "scores_finite" in reslot.check_label_record(nan)


def test_verified_count_must_agree_with_the_mask() -> None:
    record = dict(_valid_record())
    record["verified_count"] = 2
    errors = reslot.check_label_record(record)
    assert "verified_count" in errors
    assert "2" in errors["verified_count"]


def test_chosen_must_be_the_verified_argmax() -> None:
    record = dict(_valid_record())
    record["chosen"] = 2                        # not verified
    assert "verified_argmax" in reslot.check_label_record(record)

    record = _valid_record()
    record["verified_mask"] = [0] * 7 + [1, 1] + [0] * 9
    record["verified_count"] = 2
    record["scores"] = list(record["scores"])
    record["scores"][8] = 130.0                 # verified, and better than chosen
    record["chosen"] = 7
    assert "verified_argmax" in reslot.check_label_record(record)

    record = _valid_record()
    record["verified_mask"] = [0] * 18          # nothing verified: no argmax rule
    record["verified_count"] = 0
    assert reslot.check_label_record(record) == {}


def test_record_must_declare_step_frames_as_the_mask_source() -> None:
    record = _valid_record()
    record["executed"] = dict(record["executed"], source="teacher_chosen")
    assert "executed_mask" in reslot.check_label_record(record)


# ---------------------------------------------------------------------------
# 6. configuration guards
# ---------------------------------------------------------------------------
def test_config_refuses_env_role_and_a_two_slot_replan(tmp_path: Path) -> None:
    shard_dir = make_shard(tmp_path)
    config = make_config(tmp_path, shard_dir)
    with pytest.raises(reslot.ReslotError) as error:
        replace(config, role="env").validate()
    assert "shadow" in str(error.value)
    with pytest.raises(reslot.ReslotError):
        replace(config, replan_decisions=2).validate()
    with pytest.raises(reslot.ReslotError):
        replace(config, committed_mode="future").validate()
    with pytest.raises(reslot.ReslotError):
        replace(config, output_kind=".tmp_v410_s1c").validate()
    with pytest.raises(reslot.ReslotError):
        reslot.check_output_path(tmp_path / "elsewhere" / "x.jsonl", config.v420_data)


def test_seeds_outside_the_train_partition_are_refused(tmp_path: Path) -> None:
    shard_dir = make_shard(tmp_path)
    config = make_config(tmp_path, shard_dir)
    for seed in (1050, 61000, 60000):
        with pytest.raises(reslot.ReslotError):
            replace(config, seeds=(seed,)).validate()
