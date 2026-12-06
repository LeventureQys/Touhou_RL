"""``audit_legacy_shard`` must detect every defect and explain every legacy fact.

Two layers of evidence:

* a hand-built shard under ``--basetemp`` (a few rows, real ``labels.jsonl`` +
  ``shard.json`` + ``obs/act_hist.npy``) with one injected defect at a time, so
  the detector is shown to fire on the defect and on nothing else;
* the real 3,300-row v4.1.0 shard, skipped when the asset host does not have it,
  which pins the measured counts of the contract specification's §0 table.

The second layer is the one that matters: `status=fail` with
`unexplained_diffs == 0` is the *expected* legacy outcome.  A green run of this
file therefore does **not** mean the legacy data satisfies the two-frame
contract, and the assertions say so explicitly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from touhou_rl.spec import BTN_SHOOT
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import replay_audit as A

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_SHARD = (REPO_ROOT / ".tmp_v410_s1c" / "d1" / "shards"
              / "d1-s0d1-n3300-seed10-shard")
NEEDS_REAL_SHARD = pytest.mark.skipif(
    not REAL_SHARD.is_dir(),
    reason=f"legacy shard not present on this host: {REAL_SHARD}")

LEGACY_ALIGNMENT = {
    "observation_time": "decision_time_before_commit",
    "label_time": "scores[18] ranks the plan's first student decision (slot 0)",
    "label_is_first_slot_not_continuation": True,
    "stack_order": "oldest-first t-3,t-2,t-1,t",
    "stack": 4,
    "decision_frames": 2,
}
LEGACY_ACT_HIST = {
    "field": "act_hist",
    "order": "oldest-first a[t-8],...,a[t-1]",
    "excludes_current_action": True,
    "source": "chosen_plan.first_action (teacher-driven dual shard)",
}


# ---------------------------------------------------------------------------
# fixture builder
# ---------------------------------------------------------------------------
def _row(index: int, *, first: int, second: int, bomb: int = 0,
         shoot_release: bool = False, label_frames: int | None = None,
         scores: list[float] | None = None) -> dict:
    decision_frame = index * C.LEGACY_BLOCK_FRAMES
    mask0 = C.cand_to_mask(first, bomb)
    mask1 = C.cand_to_mask(second, 0)
    tail = (mask1 & ~int(BTN_SHOOT)) if shoot_release else mask1
    if decision_frame < C.FRAME_STACK:
        # the first decision is startup padding: fewer than four rendered frames
        # exist behind it, which the writer records as ``pad``
        frames = [0] * C.FRAME_STACK
    else:
        frames = list(range(decision_frame - C.FRAME_STACK, decision_frame))
    return {
        "schema": "v400-teacher-obs-1",
        "kind": "decision",
        "channel": "shadow-labels",
        "decision": index,
        "index": index,
        "frame": decision_frame,
        "decision_frame": decision_frame,
        "frames_per_decision": C.LEGACY_BLOCK_FRAMES,
        "decision_frames": C.DECISION_FRAMES,
        "stage": 0,
        "difficulty": 1,
        "bomb": bomb,
        "bomb_death_available": True,
        "shoot_release": shoot_release,
        "frame_event_flags": 0,
        "hash_pre": f"genesis-{index:04d}",
        "hash_post": f"hash-{index:04d}",
        "step_frames": [mask0, mask0, mask1, tail],
        "chosen_plan": {
            "first_action": first,
            "duration": 2,
            "slots": [first, second] + [0] * 14,
            "margin": 1.0,
            "verified": True,
        },
        "scores": [float(value) for value in (scores or [0.0] * C.N_MOVE_FOCUS)],
        "verified_count": 1,
        "verified_mask": [False] * C.N_MOVE_FOCUS,
        "margin": 1.0,
        "pixel_channel": "env",
        "start_frame": 0,
        "start_mode": "shard",
        "obs": {
            "row": index,
            "shard": "fixture",
            "observation_time": "decision_time_before_commit",
            "stack": C.FRAME_STACK,
            "stack_order": "oldest-first t-3,t-2,t-1,t",
            "render_frames": frames,
            "newest_render_frame": decision_frame - 1,
            "label_frames": ([decision_frame + offset for offset in
                              range(label_frames if label_frames is not None
                                    else C.DECISION_FRAMES)]),
            "pad": 3 if decision_frame < C.FRAME_STACK else 0,
        },
    }


def _build_shard(root: Path, rows: list[dict], *, legacy_declared: bool = True,
                 act_hist: np.ndarray | None = None) -> Path:
    shard_dir = root / "fixture-shard"
    (shard_dir / "obs").mkdir(parents=True, exist_ok=True)
    (shard_dir / "labels.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8")
    actions = [row["chosen_plan"]["first_action"] for row in rows]
    plane = (np.stack([A.onehot_history(actions, index) for index in range(len(rows))])
             if act_hist is None else act_hist)
    np.save(shard_dir / "obs" / "act_hist.npy", plane.astype(np.uint8))
    shard_json = {
        "schema": "v400-teacher-obs-shard-1",
        "shard": "fixture-shard",
        "seed": 10,
        "stage": 0,
        "difficulty": 1,
        "decision_count": len(rows),
        "decisions": len(rows),
        "frames_committed": len(rows) * C.LEGACY_BLOCK_FRAMES,
        "frames": len(rows) * C.LEGACY_BLOCK_FRAMES,
        "frames_per_decision": C.LEGACY_BLOCK_FRAMES,
        "decision_frames": C.DECISION_FRAMES,
        "first_decision_frame": 0,
        "last_decision_frame": (len(rows) - 1) * C.LEGACY_BLOCK_FRAMES,
        "obs_spec_version": "obs-v3",
        "obs_spec_digest":
            "ef2fbd15385f26f425db2bfe855d105ee009023acb08c26916e811963553a105",
        "deaths_observed": 0,
        "stage_clear": False,
        "stop_reason": "max_frames",
        "labels": {"path": "labels.jsonl", "rows": len(rows)},
        "act_hist": dict(LEGACY_ACT_HIST),
        "report": {"hash_alignment": {"checkpoints_equal":
                                    2 * len(rows), "checkpoints_mismatched": 0}},
    }
    if legacy_declared:
        shard_json["alignment"] = dict(LEGACY_ALIGNMENT)
    (shard_dir / "shard.json").write_text(
        json.dumps(shard_json, indent=2), encoding="utf-8")
    return shard_dir


def _rows(count: int = 6) -> list[dict]:
    firsts = [7, 7, 12, 12, 3, 3, 7, 12]
    seconds = [7, 9, 12, 16, 3, 5, 7, 12]
    rows = [_row(index, first=firsts[index % len(firsts)],
                 second=seconds[index % len(seconds)])
            for index in range(count)]
    # a real shard's HASH chain is post[i] == pre[i+1]; build it that way so a
    # broken chain is a defect and not the fixture's default
    for index in range(1, len(rows)):
        rows[index]["hash_pre"] = rows[index - 1]["hash_post"]
    return rows


# ---------------------------------------------------------------------------
# a clean legacy fixture: everything explained, nothing unexplained
# ---------------------------------------------------------------------------
def test_clean_legacy_fixture_has_zero_unexplained_and_fails_the_contract(tmp_path):
    findings = A.audit_legacy_shard(_build_shard(tmp_path, _rows()))
    assert findings.unexplained_diffs == 0
    assert findings.status == "fail"          # the legacy block is not 2-frame data
    assert findings.contract_ready is False
    assert findings.rows == 6
    assert findings.slots_expected == 12
    assert findings.slots_with_own_obs == 6
    assert findings.slots_with_own_label == 6
    assert findings.findings["hash_chain_breaks"].count == 0
    assert findings.findings["mask_decode_slot0"].count == 0
    assert findings.findings["mask_decode_slot1_lead"].count == 0


def test_status_is_not_pass_just_because_every_failure_is_explained(tmp_path):
    findings = A.audit_legacy_shard(_build_shard(tmp_path, _rows()))
    failures = {name for name, finding in findings.findings.items()
                if finding.is_failure}
    assert "slot_coverage" in failures
    assert "label_scope" in failures
    assert "history_stride_frames" in failures
    assert findings.unexplained_diffs == 0
    # pass requires *both* zero unexplained diffs and zero failures
    assert findings.status == "fail"


# ---------------------------------------------------------------------------
# defect (a): the second slot reuses the first slot's label
# ---------------------------------------------------------------------------
def test_defect_a_slot1_label_reuse_is_detected(tmp_path):
    rows = _rows()
    rows[2]["obs"]["label_frames"] = [row for row in
                                      range(8, 8 + C.LEGACY_BLOCK_FRAMES)]
    findings = A.audit_legacy_shard(_build_shard(tmp_path, rows))
    reuse = findings.findings["label_reuse_slot1_from_slot0"]
    assert reuse.count == 1
    assert reuse.verdict == "fail"
    assert reuse.is_unexplained
    assert reuse.samples[0]["row"] == 2
    assert reuse.samples[0]["score_vectors"] == 1
    assert findings.unexplained_diffs >= 1


def test_defect_a_absent_when_the_label_covers_one_slot(tmp_path):
    findings = A.audit_legacy_shard(_build_shard(tmp_path, _rows()))
    assert findings.findings["label_reuse_slot1_from_slot0"].count == 0
    assert findings.findings["label_reuse_slot1_from_slot0"].verdict == "pass"


# ---------------------------------------------------------------------------
# defect (b): the history contains the current decision's action
# ---------------------------------------------------------------------------
def test_defect_b_history_off_by_one_is_detected(tmp_path):
    rows = _rows(count=12)
    actions = [row["chosen_plan"]["first_action"] for row in rows]
    leaked = np.stack([A.onehot_history(actions, index) for index in range(12)])
    # rows 9..11 end on their own action (the off-by-one leak); the rest are legal
    for index in (9, 10, 11):
        leaked[index] = A.onehot_history(actions, index, offset=1)
    findings = A.audit_legacy_shard(
        _build_shard(tmp_path, rows, act_hist=leaked))
    leak = findings.findings["history_contains_current_or_future"]
    assert leak.count == 3
    assert leak.verdict == "fail"
    assert leak.is_unexplained
    assert {sample["row"] for sample in leak.samples} == {9, 10, 11}
    assert findings.unexplained_diffs >= 1


def test_defect_b_absent_when_the_history_ends_at_t_minus_1(tmp_path):
    findings = A.audit_legacy_shard(_build_shard(tmp_path, _rows(count=12)))
    leak = findings.findings["history_contains_current_or_future"]
    assert leak.count == 0
    assert leak.verdict == "pass"
    assert findings.findings["history_reconstruction"].count == 0


# ---------------------------------------------------------------------------
# defect (c): broken HASH chain
# ---------------------------------------------------------------------------
def test_defect_c_hash_chain_break_is_detected(tmp_path):
    rows = _rows()
    rows[3]["hash_pre"] = "tampered"
    findings = A.audit_legacy_shard(_build_shard(tmp_path, rows))
    hashes = findings.findings["hash_chain_breaks"]
    assert hashes.count == 1
    assert hashes.verdict == "fail"
    assert hashes.is_unexplained
    # the break is the pair (2, 3): row 2's post no longer meets row 3's pre
    assert hashes.samples[0]["row"] == 2
    assert hashes.samples[0]["next_row"] == 3
    assert hashes.samples[0]["next_hash_pre"] == "tampered"


def test_defect_c_absent_on_a_consistent_chain(tmp_path):
    findings = A.audit_legacy_shard(_build_shard(tmp_path, _rows()))
    assert findings.findings["hash_chain_breaks"].count == 0
    assert findings.findings["hash_chain_breaks"].verdict == "pass"


# ---------------------------------------------------------------------------
# defect (d): the second slot has no observation of its own
# ---------------------------------------------------------------------------
def test_defect_d_slot1_without_an_observation_is_detected(tmp_path):
    findings = A.audit_legacy_shard(
        _build_shard(tmp_path, _rows(), legacy_declared=False))
    coverage = findings.findings["slot_coverage"]
    assert findings.slots_expected == 12
    assert findings.slots_with_own_obs == 6
    assert coverage.count == 6
    assert coverage.is_unexplained, (
        "a shard that does not declare its legacy structure cannot have its "
        "50% slot coverage explained away")
    registry = findings.findings["slot_registry"]
    assert registry.detail["slots_total"] == 12
    assert registry.detail["slots_action_only"] == 6
    assert registry.detail["slots_hud_missing"] == 6
    assert findings.unexplained_diffs >= 1


def test_defect_d_is_explained_only_when_the_shard_declares_its_block(tmp_path):
    declared = A.audit_legacy_shard(_build_shard(tmp_path, _rows()))
    assert declared.findings["slot_coverage"].verdict == "explained"
    assert declared.findings["slot_coverage"].explanation
    assert declared.unexplained_diffs == 0


# ---------------------------------------------------------------------------
# shoot_release block-period difference: explained, never unexplained
# ---------------------------------------------------------------------------
def test_shoot_release_tail_difference_is_explained(tmp_path):
    # the release is part of the recorded row, so it must be built, not patched
    # afterwards: it changes step_frames[3] at write time
    rows = _rows()
    rows[1] = _row(1, first=7, second=9, shoot_release=True)
    rows[1]["hash_pre"] = rows[0]["hash_post"]
    rows[2]["hash_pre"] = rows[1]["hash_post"]
    findings = A.audit_legacy_shard(_build_shard(tmp_path, rows))
    tail = findings.findings["mask_decode_slot1_tail"]
    assert tail.count == 1
    assert tail.verdict == "explained"
    assert tail.is_unexplained is False
    assert tail.detail["mismatched_with_shoot_release"] == 1
    assert tail.detail["mismatched_by_clearing_shoot_only"] == 1
    assert findings.unexplained_diffs == 0
    # the leading frame is unaffected: the release only touches the last frame
    assert findings.findings["mask_decode_slot1_lead"].count == 0


def test_an_unexplained_tail_difference_without_shoot_release_is_a_failure(tmp_path):
    rows = _rows()
    rows[1]["step_frames"][3] = C.cand_to_mask(0, 0)   # not a release, still wrong
    findings = A.audit_legacy_shard(_build_shard(tmp_path, rows))
    tail = findings.findings["mask_decode_slot1_tail"]
    assert tail.count == 1
    assert tail.verdict == "fail"
    assert tail.is_unexplained
    assert findings.unexplained_diffs >= 1


# ---------------------------------------------------------------------------
# refusals: a missing plane or a bad shard is never a silent skip
# ---------------------------------------------------------------------------
def test_missing_act_hist_is_refused_not_skipped(tmp_path):
    shard_dir = _build_shard(tmp_path, _rows())
    (shard_dir / "obs" / "act_hist.npy").unlink()
    with pytest.raises(A.AuditError, match="act_hist"):
        A.audit_legacy_shard(shard_dir)


def test_missing_labels_or_shard_json_is_refused(tmp_path):
    shard_dir = _build_shard(tmp_path, _rows())
    (shard_dir / "shard.json").unlink()
    with pytest.raises(A.AuditError):
        A.audit_legacy_shard(shard_dir)
    with pytest.raises(A.AuditError):
        A.audit_legacy_shard(tmp_path / "does-not-exist")


def test_act_hist_shape_mismatch_is_refused(tmp_path):
    rows = _rows(count=4)
    wrong = np.zeros((3, C.ACTION_HISTORY, C.N_MOVE_FOCUS), dtype=np.uint8)
    with pytest.raises(A.AuditError, match="rows"):
        A.audit_legacy_shard(_build_shard(tmp_path, rows, act_hist=wrong))


def test_finding_without_an_explanation_cannot_be_marked_explained():
    with pytest.raises(A.AuditError):
        A.Finding(check="x", count=1, verdict="explained", expected="y")


# ---------------------------------------------------------------------------
# the real shard: reproduce the specification's §0 counts
# ---------------------------------------------------------------------------
@NEEDS_REAL_SHARD
def test_real_shard_reproduces_the_measured_counts():
    findings = A.audit_legacy_shard(REAL_SHARD)

    # rows / slots
    assert findings.rows == 3300
    assert findings.slots_expected == 6600
    assert findings.slots_with_own_obs == 3300
    assert findings.slots_with_own_label == 3300

    # stride and label scope
    assert findings.facts["decision_frame_stride_histogram"] == {"4": 3299}
    assert findings.findings["decision_frame_stride"].count == 3299
    assert findings.findings["label_scope"].count == 3300
    assert findings.findings["slot1_action_recoverable"].count == 3300

    # history: 4-frame stride, 32-frame span, no slot 1 entry
    assert findings.findings["history_stride_frames"].count == 4
    assert findings.findings["history_stride_frames"].detail[
        "history_span_frames"] == 32
    assert findings.findings["history_contains_slot1_action"].count == 0
    assert findings.findings["history_contains_slot1_action"].verdict == "fail"
    assert findings.findings["history_reconstruction"].count == 0
    assert findings.findings["history_contains_current_or_future"].count == 0

    # HASH chain intact
    assert findings.findings["hash_chain_breaks"].count == 0
    assert findings.findings["hash_chain_breaks"].verdict == "pass"

    # mask decode: slot 0 and slot 1's lead frame clean, 137 tail differences
    assert findings.facts["mask_decode_mismatches"] == {
        "slot0_mismatch": 0,
        "slot1_lead_mismatch": 0,
        "slot1_tail_mismatch": 137,
    }
    assert findings.findings["mask_decode_slot1_tail"].verdict == "explained"
    assert findings.findings["mask_decode_slot1_tail"].detail[
        "mismatched_with_shoot_release"] == 137
    assert findings.findings["mask_decode_slot1_tail"].detail[
        "mismatched_by_clearing_shoot_only"] == 137

    # bomb
    assert findings.findings["bomb_nonzero"].count == 0

    # per-slot registry
    slots = findings.facts["slots"]
    assert slots["slots_total"] == 6600
    assert slots["slots_with_own_label"] == 3300
    assert slots["slots_action_only"] == 3300
    assert slots["slots_hud_missing"] == 3300
    assert slots["slots_play_reconstructible"] == 3299
    assert slots["slots_play_reconstructible_including_boundary"] == 3300

    # observation windows are the literal d-4..d-1, with one startup pad
    assert findings.findings["obs_newest_render_frame"].count == 0
    assert findings.findings["obs_render_window"].count == 0
    assert findings.findings["obs_render_window"].detail[
        "startup_padded_rows"] == 1

    # ... and the headline: fail, but nothing unexplained
    assert findings.status == "fail"
    assert findings.unexplained_diffs == 0
    assert findings.contract_ready is False


@NEEDS_REAL_SHARD
def test_real_shard_report_is_self_describing():
    payload = A.audit_legacy_shard(REAL_SHARD).as_json()
    assert payload["schema"] == "v420-legacy-shard-audit/1"
    assert payload["status"] == "fail"
    assert payload["unexplained_diffs"] == 0
    assert payload["counts"] == {"rows": 3300, "slots_expected": 6600,
                                 "slots_with_own_obs": 3300,
                                 "slots_with_own_label": 3300}
    assert "G420-0" in " ".join(payload["limits"])
    assert payload["facts"]["legacy_declared"] is True
    assert payload["facts"]["obs_spec_digest"] == (
        "ef2fbd15385f26f425db2bfe855d105ee009023acb08c26916e811963553a105")
    # the headline number is the same one the findings carry
    unexplained = sum(1 for finding in payload["findings"].values()
                      if finding["is_unexplained"])
    assert payload["unexplained_diffs"] == unexplained == 0
    for name, finding in payload["findings"].items():
        if finding["verdict"] == "explained":
            assert finding["explanation"], name
        if finding["is_unexplained"]:
            assert finding["verdict"] == "fail", name


# ---------------------------------------------------------------------------
# the online leg's pure logic: a fake engine, a fake clock, no engine process
# ---------------------------------------------------------------------------
#: A direction bit of the engine mask (candidate 3 = move east without focus).
_EAST_BIT = C.cand_to_mask(3, 0) & ~int(BTN_SHOOT)


class _FakeReply:
    """The subset of ``Th08Env.advance``'s reply the audit reads."""

    def __init__(self, frame: int, advanced: int = 1, digest: str | None = None,
                 exit: bool = False, game_over: bool = False) -> None:
        self.frame = frame
        self.advanced = advanced
        self.hash = digest
        self.exit = exit
        self.game_over = game_over


class _FakeShared:
    def __init__(self, engine: "_FakeEngine") -> None:
        self._engine = engine

    def pixels(self) -> np.ndarray:
        return self._engine.pixels()

    def state(self) -> np.ndarray:
        return self._engine.state()


class _FakeEngine:
    """A deterministic stand-in for ``Th08Env``: frames, HASHes, pixels, state.

    It is *not* a simulation of the game and it never claims to be one: it exists so
    the online leg's accounting can be tested without an engine process.  Every
    number the audit reads is produced here in the same units the real engine
    reports (frame count after the advance, 16-hex-digit HASH, 640x480 RGBA
    readback, the 25-field state block), **including the engine's own +1 frame
    input latency**: the mask handed to ``advance`` takes effect on the next frame,
    which is what the real engine was measured doing (see
    ``Document/Update/Alpha/v4.2.0/evidence/T02``).
    """

    def __init__(self, *, end_at: int | None = None, exit_kind: str = "game_over",
                 deaths_at_end: float = 1.0, lives_at_end: float = 0.0,
                 stage_bump: int = 0, silent_hash_frames: tuple[int, ...] = (),
                 input_latency: int = 1) -> None:
        self.end_at = end_at
        self.exit_kind = exit_kind
        self.deaths_at_end = deaths_at_end
        self.lives_at_end = lives_at_end
        self.stage_bump = stage_bump
        self.silent_hash_frames = silent_hash_frames
        self.input_latency = int(input_latency)
        self.frame = 0
        self.player_x = 192.0
        self.player_y = 384.0
        self.deaths = 0.0
        self.lives = 3.0
        self.stage = 0
        self.last_reset_hash: str | None = None
        self.closed = False
        self._pending: list[int] = []

    # -- lifetime ---------------------------------------------------------
    def __enter__(self) -> "_FakeEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed = True

    # -- gym surface ------------------------------------------------------
    def reset(self, start) -> tuple[np.ndarray, None]:
        self.frame = 0
        self.player_x = 192.0
        self.player_y = 384.0
        self.deaths = 0.0
        self.lives = 3.0
        self.stage = 0
        self.start = start
        self._pending = [0] * self.input_latency
        self.last_reset_hash = self._digest(0)
        return self.pixels(), None

    def advance(self, mask: int, frames: int = 1) -> _FakeReply:
        assert frames == 1
        self.frame += 1
        self._pending.append(int(mask))
        applied = self._pending.pop(0) if self.input_latency else int(mask)
        if applied & _EAST_BIT:
            self.player_x += 4.0
        ending = self.end_at is not None and self.frame >= self.end_at
        if ending:
            self.deaths = self.deaths_at_end
            self.lives = self.lives_at_end
            self.stage += self.stage_bump
        digest = None if (ending or self.frame in self.silent_hash_frames) \
            else self._digest(self.frame)
        if not ending:
            return _FakeReply(self.frame, 1, digest)
        return _FakeReply(self.frame, 1, digest, exit=True,
                          game_over=self.exit_kind == "game_over")

    # -- shared block -----------------------------------------------------
    @property
    def shm(self) -> _FakeShared:
        return _FakeShared(self)

    def pixels(self) -> np.ndarray:
        block = np.zeros((480, 640, 4), dtype=np.uint8)
        block[0, 0, 0] = self.frame % 251
        block[0, 1, 0] = (self.frame // 251) % 251
        block[300, 200, 1] = int(self.player_x) % 251
        return block

    def state(self) -> np.ndarray:
        values = np.zeros(25, dtype=np.uint32)
        values[0] = self.frame
        values[1] = self.stage
        values[6] = _f32_bits(self.deaths)
        values[7] = _f32_bits(self.lives)
        values[10] = _f32_bits(self.player_x)
        values[11] = _f32_bits(self.player_y)
        return values

    def _digest(self, frame: int) -> str:
        return f"{frame:016x}"


def _f32_bits(value: float) -> int:
    import struct

    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _fake_factory(**kwargs) -> Any:
    """A factory of fake engines; ``kwargs`` are forwarded to :class:`_FakeEngine`."""

    built: list[_FakeEngine] = []

    def build() -> _FakeEngine:
        engine = _FakeEngine(**kwargs)
        built.append(engine)
        return engine

    build.built = built          # type: ignore[attr-defined]
    return build


def _fake_forward(play: np.ndarray, hud: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """A deterministic 18-way logit vector derived from the obs bytes."""

    seed = float(np.asarray(play, dtype=np.uint8).sum() % 97)
    return (np.arange(C.N_MOVE_FOCUS, dtype=np.float32) + seed) / 256.0


def _captures(*, frames: int = 60, end_at: int | None = None,
              skip_render: int | None = None, end_reason: str = "game_over",
              end_deaths: float = 1.0, end_lives: float = 0.0,
              segregate: bool = False) -> list[A.FrameCapture]:
    """Build a synthetic capture stream that obeys the contract.

    ``end_at`` marks the last frame of a segment; when ``segregate`` is set a reset
    capture for a new segment follows it, which is what the real driver emits when
    a game over forces a new engine process.
    """

    captures = [A.FrameCapture(frame=0, hash="0" * 16, render_frame=-1, reset=True,
                               state={"deaths": 0.0, "lives_remaining": 3.0, "stage": 0},
                               play=np.zeros((112, 96), np.uint8),
                               hud=np.zeros((56, 160), np.uint8))]
    slot = 0
    for frame in range(1, frames + 1):
        mask = C.cand_to_mask(slot % C.N_MOVE_FOCUS, 0)
        ending = end_at is not None and frame >= end_at
        play = np.full((112, 96), frame % 251, np.uint8)
        hud = np.full((56, 160), frame % 241, np.uint8)
        captures.append(A.FrameCapture(
            frame=frame,
            hash=(f"{frame:016x}" if not ending else None),
            render_frame=(-1 if (skip_render is not None and frame == skip_render)
                          else frame - 1),
            mask=mask,
            play_sha=A.bytes_sha256(play),
            hud_sha=A.bytes_sha256(hud),
            play=play,
            hud=hud,
            end=(end_reason if ending else None),
            state={"deaths": (end_deaths if ending else 0.0),
                   "lives_remaining": (end_lives if ending else 3.0), "stage": 0},
        ))
        if frame % 2 == 0:
            slot += 1
        if ending and not segregate:
            break
        if ending and segregate:
            captures.append(A.FrameCapture(
                frame=0, hash="0" * 16, render_frame=-1, reset=True,
                state={"deaths": 0.0, "lives_remaining": 3.0, "stage": 0},
                play=np.zeros((112, 96), np.uint8),
                hud=np.zeros((56, 160), np.uint8)))
            break
    return captures


# ---------------------------------------------------------------------------
# (1) two-frame slots, own observation, no label
# ---------------------------------------------------------------------------
def test_live_slots_span_two_frames_and_carry_their_own_observation():
    audit = A.audit_captures(_captures(frames=60), seed=1, target_frames=40)
    assert audit.frames_audited == 40
    assert len(audit.slots) == 20
    assert audit.unexplained_diffs == 0
    assert set(audit.violations.values()) == {0}
    assert all(count == 20 for count in audit.checks.values()), audit.checks
    for index, slot in enumerate(audit.slots):
        decision = slot["decision_frame"]
        assert decision == 16 + 2 * index
        assert slot["commit_frames"] == [decision, decision + 2]
        assert slot["duration_frames"] == 2
        assert slot["elapsed_frames_observed"] == 2
        assert slot["last_visible_render_frame"] == decision - 1
        # four contiguous renders, oldest first, exactly d-4..d-1
        assert slot["obs_render_frames"] == [decision - 4, decision - 3,
                                             decision - 2, decision - 1]
        assert len(slot["render_shas"]) == 4
        assert all(item["play_sha256"] and item["hud_sha256"]
                   for item in slot["render_shas"])
        # the history is the eight decisions before it, 16 frames back
        assert slot["history_frames"] == [decision - 16 + 2 * offset
                                          for offset in range(8)]
        # the key is transmitted at the decision point and first affects the next
        # logical frame (the engine's own +1 input latency)
        assert slot["key_send_frame"] == decision
        assert slot["key_effective_frame"] == decision + 1
        # an audit policy is not a teacher: own observation, no own label
        assert slot["label_source"] == "none"
        assert slot["label_verified"] is False
    labels = audit.labels
    assert labels["slots"] == 20
    assert labels["slots_with_own_obs"] == 20
    assert labels["slots_with_own_label"] == 0


def test_live_history_plane_matches_the_stored_corpus_rule():
    actions = [index % C.N_MOVE_FOCUS for index in range(20)]
    for row in range(len(actions) + 1):
        assert np.array_equal(A.history_plane(actions[:row]),
                              A.onehot_history(actions, row)), row
    # a short history pads at the front and never fabricates a full window
    assert A.history_plane([3]).sum() == 1
    assert A.history_plane([3])[-1, 3] == 1


# ---------------------------------------------------------------------------
# (2) the history never contains the current or a future action
# ---------------------------------------------------------------------------
def test_live_history_never_contains_the_current_or_a_future_action():
    audit = A.audit_captures(_captures(frames=60), seed=1, target_frames=40)
    for slot in audit.slots:
        assert max(slot["history_frames"]) == slot["decision_frame"] - 2
        assert slot["history_frames"][-1] < slot["decision_frame"]
        assert slot["history"][-1] == (slot["history"][-2] + 1) % C.N_MOVE_FOCUS
        assert slot["history"][-1] != slot["cand"] or len(set(slot["history"])) == 1
    assert audit.checks["check_no_future"] == len(audit.slots)
    assert audit.checks["check_history_excludes_current"] == len(audit.slots)


def test_live_a_history_that_leaks_the_current_action_is_a_violation():
    def shifted(executed, executed_frames, decision_frame):
        # one decision too new: the newest entry is the current decision's own
        # action and the frame window is no longer d-16..d-2
        history = tuple(int(value) for value in executed[-C.ACTION_HISTORY:])
        frames = tuple(int(value) + 2 for value in executed_frames[-C.ACTION_HISTORY:])
        return history, frames

    audit = A.audit_captures(_captures(frames=60), seed=1, target_frames=40,
                             history_of=shifted)
    assert audit.violations["check_history_frames"] >= 1
    assert audit.violations["check_no_future"] >= 1
    assert audit.unexplained_diffs >= 1
    assert audit.slots == []           # nothing was accepted as a sample


# ---------------------------------------------------------------------------
# (3) a non-contiguous render stack must be reported
# ---------------------------------------------------------------------------
def test_live_noncontiguous_render_frames_are_reported():
    audit = A.audit_captures(_captures(frames=60, skip_render=20), seed=1,
                             target_frames=40)
    assert audit.violations["check_contiguous_render_frames"] == 2
    assert audit.unexplained_diffs >= 2
    samples = [sample for sample in audit.samples
               if sample.get("check") == "check_contiguous_render_frames"]
    assert samples and "render" in samples[0]["error"]


# ---------------------------------------------------------------------------
# (4) two runs of the same prefix must have the same HASH sequence
# ---------------------------------------------------------------------------
def test_live_repeat_hash_difference_is_an_error():
    left = [[frame, f"{frame:016x}"] for frame in range(1, 21)]
    right = [[frame, ("dead" * 4 if frame == 7 else f"{frame:016x}")]
             for frame in range(1, 21)]
    same = A.compare_repeats(left, left)
    assert same["equal"] is True and same["mismatches"] == 0
    assert same["frames_compared"] == 20
    different = A.compare_repeats(left, right)
    assert different["equal"] is False
    assert different["mismatches"] == 1
    assert different["first_mismatch_index"] == 6
    assert different["first_mismatch"][1][1] == "dead" * 4
    short = A.compare_repeats(left, right[:10])
    assert short["equal"] is False
    assert short["length_mismatch_frames"] == 10
    assert short["element_mismatches"] == 1        # the tampered element is inside
    assert short["mismatches"] == 11


def test_live_forward_logits_are_compared_bitwise():
    left = np.zeros((4, C.N_MOVE_FOCUS), dtype=np.float32)
    right = left.copy()
    assert A.compare_logits(left, right)["bitwise_equal"] is True
    right[2, 5] = np.float32(1e-9)
    mismatch = A.compare_logits(left, right)
    assert mismatch["bitwise_equal"] is False
    assert mismatch["mismatches"] == 1
    assert mismatch["first_mismatch"] == 2
    # -0.0 == 0.0 by value but not by bytes: only the byte comparison catches it
    signed = left.copy()
    signed[0, 0] = np.float32(-0.0)
    assert A.compare_logits(left, signed)["bitwise_equal"] is False
    shaped = A.compare_logits(left, np.zeros((3, C.N_MOVE_FOCUS), dtype=np.float32))
    assert shaped["bitwise_equal"] is False
    assert shaped["mismatches"] == 4


# ---------------------------------------------------------------------------
# (5) ``unknown`` is never a death, and a truncated slot is not unexplained
# ---------------------------------------------------------------------------
def test_live_unknown_end_is_not_a_death():
    kind, note = A.classify_live_segment(
        start_state={"deaths": 0.0, "lives_remaining": 3.0, "stage": 0},
        end_state={"deaths": 0.0, "lives_remaining": 3.0, "stage": 0},
        end_reason="engine_exit")
    assert kind == "unknown"
    assert kind not in ("engine_death", "first_death", "game_over", "stage_clear")
    assert "attributed" in note
    # a frame cap is truncation, never a clear
    assert A.classify_live_segment(
        start_state={"deaths": 0.0, "lives_remaining": 3.0, "stage": 0},
        end_state={"deaths": 0.0, "lives_remaining": 3.0, "stage": 0},
        end_reason="frame_cap")[0] == "cap"
    # a real death is attributed, and keeps first_death / game_over apart
    assert A.classify_live_segment(
        start_state={"deaths": 0.0, "lives_remaining": 3.0, "stage": 0},
        end_state={"deaths": 1.0, "lives_remaining": 2.0, "stage": 0},
        end_reason="engine_exit")[0] == "first_death"
    assert A.classify_live_segment(
        start_state={"deaths": 0.0, "lives_remaining": 1.0, "stage": 0},
        end_state={"deaths": 1.0, "lives_remaining": 0.0, "stage": 0},
        end_reason="game_over")[0] == "game_over"


def test_live_unknown_end_is_counted_as_an_unexplained_diff():
    audit = A.audit_captures(_captures(frames=60, end_at=41,
                                       end_reason="engine_exit",
                                       end_deaths=0.0, end_lives=3.0),
                             seed=1, target_frames=200)
    assert audit.anomalies["unknown_terminal"] == 1
    assert audit.unexplained_diffs == 1
    # the exit frame carries no HASH; that is the engine's documented behaviour and
    # is part of the truncation record, not a second unexplained difference
    assert "frame_without_hash" not in audit.anomalies


def test_live_truncated_slot_at_a_game_over_is_counted_not_unexplained():
    audit = A.audit_captures(_captures(frames=60, end_at=41), seed=1,
                             target_frames=200)
    assert audit.truncated_slots == 1
    assert audit.unexplained_diffs == 0
    assert audit.segments[-1]["terminal_kind"] == "game_over"
    assert audit.segments[-1]["end_frame"] == 41
    truncated = [sample for sample in audit.samples
                 if sample.get("kind") == "truncated_slot"]
    assert truncated and truncated[0]["frames_committed"] == 1


# ---------------------------------------------------------------------------
# (6) the argv is a list and xvfb's screen argument stays one element
# ---------------------------------------------------------------------------
def test_live_run_argv_is_a_list_with_one_xvfb_screen_element():
    argv = A.build_live_run_argv(
        py420="/root/v400-venv/bin/python", engine="/e/th08", data_dir="/d",
        seed=2, repeat=1, frames=2000, out_dir="/o/seed2-r1",
        checkpoint="/c/b0.pt")
    assert isinstance(argv, list)
    assert argv[0] == "xvfb-run"
    assert "-screen 0 1024x768x24" in argv
    assert argv.count("-screen 0 1024x768x24") == 1
    assert "--seed" in argv and argv[argv.index("--seed") + 1] == "2"
    assert "--frames" in argv and argv[argv.index("--frames") + 1] == "2000"
    assert argv[argv.index("--checkpoint") + 1] == "/c/b0.pt"
    assert "touhou_rl.v420.replay_audit" in argv
    assert A.build_live_run_argv(
        py420="p", engine="e", data_dir="d", seed=1, repeat=0, frames=8,
        out_dir="o", xvfb=False)[0] == "p"
    offline = A.build_offline_forward_argv(py420="p", run_dir="/r",
                                           checkpoint="/c/b0.pt")
    assert offline[0] == "p" and "offline-forward" in offline
    assert offline[offline.index("--run-dir") + 1] == "/r"


# ---------------------------------------------------------------------------
# (7) one live stage with a fake engine: artefacts, counts, measured latency
# ---------------------------------------------------------------------------
def test_live_stage_writes_its_artefacts_without_real_engine(tmp_path):
    ticks = iter(range(0, 10_000))
    factory = _fake_factory()
    payload = A.run_live_stage(
        engine="/nonexistent-th08", data_dir=str(tmp_path / "data"),
        seed=1, repeat=0, out_dir=tmp_path / "run", frames=40,
        env_factory=factory, forward=_fake_forward,
        clock=lambda: float(next(ticks)))
    assert payload["frames_audited"] == 40
    assert payload["slots"] == 20
    assert payload["unexplained_diffs"] == 0
    assert payload["policy"]["mode"] == "cycle"
    measured = payload["key_timing"]["measured"]
    assert measured["conclusive"] is True
    assert measured["measured_latency_frames"] == 1
    assert payload["key_timing"]["effective_offset"] == 1
    run_dir = tmp_path / "run"
    for name in (A.RUN_SUMMARY, A.RUN_SLOTS, A.RUN_FRAME_HASHES, A.RUN_OBS_PLAY,
                 A.RUN_OBS_HUD, A.RUN_OBS_HIST, A.RUN_LOGITS_ONLINE):
        assert (run_dir / name).is_file(), name
    lines = (run_dir / A.RUN_SLOTS).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 20
    hashes = json.loads((run_dir / A.RUN_FRAME_HASHES).read_text(encoding="utf-8"))
    assert len(hashes["frames"]) == 40 + A.PREROLL_FRAMES
    plays = np.load(run_dir / A.RUN_OBS_PLAY)
    assert plays.shape == (20, *A.OBS_CONTRACT_SHAPES["play"])
    assert plays.dtype == np.uint8
    logits = np.load(run_dir / A.RUN_LOGITS_ONLINE)
    assert logits.shape == (20, C.N_MOVE_FOCUS)
    assert logits.dtype == np.float32
    # every engine the factory built was closed
    assert all(engine.closed for engine in factory.built)  # type: ignore[attr-defined]


def test_live_stage_reports_a_short_run_instead_of_passing_it(tmp_path):
    payload = A.run_live_stage(
        engine="/nonexistent-th08", data_dir=str(tmp_path / "data"),
        seed=1, repeat=0, out_dir=tmp_path / "run", frames=40, max_segments=1,
        env_factory=_fake_factory(end_at=25), forward=_fake_forward,
        clock=lambda: 0.0)
    assert payload["frames_audited"] < 40
    assert payload["stopped_reason"] == "budget_not_reached"
    assert payload["truncated_slots"] == 1


# ---------------------------------------------------------------------------
# (8) the parent: scheduling refuses a config that cannot be evidence
# ---------------------------------------------------------------------------
def _online_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    source = tmp_path / "engine-data"
    source.mkdir(exist_ok=True)
    for name in ("th08.dat", "thbgm.dat"):
        (source / name).write_bytes(b"blob")
    for name in ("score.dat", "th08.cfg"):
        (source / name).write_bytes(b"small")
    checkpoint = tmp_path / "b0_seed0_last.pt"
    checkpoint.write_bytes(b"not-a-real-checkpoint")
    config = {
        "root420": str(tmp_path),
        "py420": "/usr/bin/python3",
        "engine420": str(tmp_path / "th08-modern"),
        "data_dir": str(source),
        "v420_data": str(tmp_path / "v420data"),
        "frames": 8,
        "min_frames": 8,
        "repeats": 2,
        "train_seeds": [1, 2],
        "policy": {"mode": "cycle"},
        "online_leg": {
            "frames": 8, "min_frames": 8, "seeds": [1, 2], "repeats": 2,
            "forward_checkpoint": str(checkpoint), "device": "cpu",
        },
    }
    config.update(overrides)
    return config


def test_audit_live_episode_refuses_a_run_that_cannot_be_evidence(tmp_path):
    config = _online_config(tmp_path)
    config["online_leg"]["frames"] = 4          # below the pre-registered minimum
    with pytest.raises(A.AuditError, match="min_frames"):
        A.audit_live_episode(config, tmp_path / "live")
    config = _online_config(tmp_path)
    config["online_leg"]["repeats"] = 1         # one run cannot disagree with itself
    with pytest.raises(A.AuditError, match="repeats"):
        A.audit_live_episode(config, tmp_path / "live")
    config = _online_config(tmp_path)
    config["online_leg"]["seeds"] = [1000]      # a dev seed is not the online slice
    with pytest.raises(A.AuditError, match="train"):
        A.audit_live_episode(config, tmp_path / "live")


def _symlinks_supported(directory: Path) -> bool:
    """Whether this host allows creating a symlink (Windows needs a privilege)."""

    probe = directory / "symlink-probe"
    try:
        probe.symlink_to(directory)
        probe.unlink()
        return True
    except (OSError, NotImplementedError):
        return False


def test_audit_live_episode_compares_repeats_and_forward_passes(tmp_path):
    """The parent's scheduling is exercised end to end with a scripted runner."""

    if not _symlinks_supported(tmp_path):
        pytest.skip("host cannot create symlinks; the private engine data dir "
                    "symlinks the two large blobs")
    config = _online_config(tmp_path)
    tampered = {"armed": False}

    def scripted_runner(argv, *, cwd=None, timeout=None, env=None):
        assert isinstance(argv, list)
        if "live-run" in argv:
            run_dir = Path(argv[argv.index("--out-dir") + 1])
            seed = int(argv[argv.index("--seed") + 1])
            repeat = int(argv[argv.index("--repeat") + 1])
            run_dir.mkdir(parents=True, exist_ok=True)
            frames = int(argv[argv.index("--frames") + 1])
            slots = (frames // C.DECISION_FRAMES)
            hashes = [[frame, f"{frame:016x}"]
                      for frame in range(1, frames + A.PREROLL_FRAMES + 1)]
            if tampered["armed"] and seed == 2 and repeat == 1:
                hashes[5] = [hashes[5][0], "0" * 16]
            (run_dir / A.RUN_FRAME_HASHES).write_text(
                json.dumps({"frames": hashes}), encoding="utf-8")
            np.save(run_dir / A.RUN_OBS_PLAY,
                    np.zeros((slots, *A.OBS_CONTRACT_SHAPES["play"]), np.uint8))
            np.save(run_dir / A.RUN_OBS_HUD,
                    np.zeros((slots, *A.OBS_CONTRACT_SHAPES["hud"]), np.uint8))
            np.save(run_dir / A.RUN_OBS_HIST,
                    np.zeros((slots, *A.OBS_CONTRACT_SHAPES["act_hist"]), np.uint8))
            logits = np.full((slots, C.N_MOVE_FOCUS), 0.25, dtype=np.float32)
            np.save(run_dir / A.RUN_LOGITS_ONLINE, logits)
            (run_dir / A.RUN_SLOTS).write_text("", encoding="utf-8")
            (run_dir / A.RUN_SUMMARY).write_text(json.dumps({
                "schema": A.LIVE_RUN_SCHEMA, "seed": seed, "repeat": repeat,
                "frames_audited": frames, "slots": slots, "unexplained_diffs": 0,
                "truncated_slots": 0,
                "checks": {name: slots for name in A.LIVE_CHECKS},
                "violations": {name: 0 for name in A.LIVE_CHECKS},
                "anomalies": {}, "key_timing": {"effective_offset": 1,
                                                "measured": None},
            }), encoding="utf-8")
            return {"argv": list(argv), "exit_code": 0, "timed_out": False,
                    "wall_s": 0.0, "stdout_tail": "", "stderr_tail": "", "error": None}
        run_dir = Path(argv[argv.index("--run-dir") + 1])
        out = Path(argv[argv.index("--out") + 1])
        plays = np.load(run_dir / A.RUN_OBS_PLAY)
        logits = np.full((len(plays), C.N_MOVE_FOCUS), 0.25, dtype=np.float32)
        if tampered["armed"] and run_dir.name == "seed1-r1":
            logits[3, 7] += np.float32(1e-6)     # a second kind of difference
        np.save(run_dir / A.RUN_LOGITS_OFFLINE, logits)
        out.write_text(json.dumps({"schema": A.LIVE_FORWARD_SCHEMA,
                                   "rows": len(plays)}), encoding="utf-8")
        return {"argv": list(argv), "exit_code": 0, "timed_out": False,
                "wall_s": 0.0, "stdout_tail": "", "stderr_tail": "", "error": None}

    clean = A.audit_live_episode(config, tmp_path / "live", runner=scripted_runner,
                                 clock=lambda: 1.0)
    assert clean["status"] == "pass"
    assert clean["exit_code"] == 0
    assert clean["aggregate"]["hash_mismatches"] == 0
    assert clean["aggregate"]["forward_mismatches"] == 0
    slots_per_run = config["online_leg"]["frames"] // C.DECISION_FRAMES
    assert clean["aggregate"]["slots"] == (slots_per_run
                                           * len(config["online_leg"]["seeds"])
                                           * config["online_leg"]["repeats"])
    assert clean["aggregate"]["hash_repeat_comparisons"] == 2
    assert clean["aggregate"]["forward_rows_compared"] == 16
    assert len(clean["runs"]) == 4
    # the private engine data dir is a copy, never the source tree
    private = Path(clean["runs"][0]["private_data_dir"])
    assert private.is_dir() and private != Path(config["data_dir"])
    assert (private / "th08.dat").is_symlink()
    assert (private / "score.dat").read_bytes() == b"small"
    assert (private / "score.dat").is_symlink() is False

    tampered["armed"] = True
    dirty = A.audit_live_episode(config, tmp_path / "live2", runner=scripted_runner,
                                 clock=lambda: 1.0)
    assert dirty["status"] == "fail"
    assert dirty["exit_code"] == 3
    mismatched = [row for row in dirty["repeats"] if not row["equal"]]
    assert mismatched and mismatched[0]["seed"] == 2
    assert dirty["aggregate"]["hash_mismatches"] == 1
    assert dirty["aggregate"]["forward_mismatches"] == 1


def test_g420_0_verdict_requires_every_leg_to_hold(tmp_path):
    offline = {"available": True, "contract_ready": False,
               "counts": {"slots_with_own_obs": 3, "slots_expected": 6},
               "facts": {"slots": {"slots_total": 6, "slots_with_own_label": 3,
                                   "slots_action_only": 3, "slots_hud_missing": 3}}}
    live = {"status": "pass", "aggregate": {
        "slots": 10, "frames_audited": 20, "hash_mismatches": 0,
        "frames_compared": 20, "hash_repeat_comparisons": 1,
        "forward_rows_compared": 10, "forward_mismatches": 0,
        "forward_device": "cpu",
        "checks": {name: 10 for name in A.LIVE_CHECKS},
        "violations": {name: 0 for name in A.LIVE_CHECKS},
        "labels": {"slots_with_own_label": 0}}}
    verdict = A.g420_0_verdict(offline=offline, live=live)
    assert verdict["gate"] == "G420-0"
    assert verdict["status"] == "not_passed"
    assert verdict["legs"]["l1_time_action_index"]["status"] == "fail"
    assert verdict["legs"]["l2_hash_reconstruction"]["status"] == "pass"
    assert verdict["legs"]["l3_deploy_input_boundary"]["status"] == "pass"
    assert verdict["unmet_legs"] == ["l1_time_action_index"]

    # a HASH difference fails L2 even when every other leg holds
    broken = json.loads(json.dumps(live))
    broken["aggregate"]["hash_mismatches"] = 2
    verdict = A.g420_0_verdict(offline=offline, live=broken)
    assert verdict["legs"]["l2_hash_reconstruction"]["status"] == "fail"
    # nothing measured at all is never a pass
    empty = A.g420_0_verdict(offline=None, live=None)
    assert empty["status"] == "not_passed"
    assert set(empty["unmet_legs"]) == {"l1_time_action_index",
                                        "l2_hash_reconstruction",
                                        "l3_deploy_input_boundary"}

