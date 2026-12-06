"""T02c: the two-frame rebuild's slot arithmetic and fail-closed rules.

The tests drive :func:`touhou_rl.v420.rebuild.rebuild_legacy_shard` with an
**injected fake engine** and a tiny synthetic shard, so they are pure logic: no
engine, no xvfb, no corpus, no ``/root/v400-data``.  The fake engine publishes a
640x480 frame whose RGB channels carry its own render-frame number, which is what
lets a test *prove* which frame a slot's HUD came from instead of trusting the
profiling output.

Nothing here re-tests :mod:`touhou_rl.v420.contracts`; the tests only assert that
the rebuild feeds that contract the values it demands (and fails closed when the
replay diverges).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from touhou_rl.spec import BTN_SHOOT
from touhou_rl.v400.gym.actions import cand_to_mask
from touhou_rl.v400.student.obs_spec_v3 import encode_planes_v3
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import rebuild as R

SEED = 10
#: ``cand`` for every executed two-frame slot, in order (two per legacy row).
CANDS = (7, 16, 2, 9, 0, 5, 12, 3, 6, 17, 1, 8)
DECISIONS = len(CANDS) // 2


# ---------------------------------------------------------------------------
# fake engine
# ---------------------------------------------------------------------------
def fake_hash(render_frame: int, mask: int) -> str:
    """Deterministic 16-hex stand-in for the engine's state hash."""

    return hashlib.sha256(f"{render_frame}:{mask}".encode()).hexdigest()[:16]


class FakeReply:
    def __init__(self, frame: int, advanced: int, hash: str | None,
                 exit: bool = False, game_over: bool = False) -> None:
        self.frame = frame
        self.advanced = advanced
        self.hash = hash
        self.exit = exit
        self.game_over = game_over


def frame_pixels(render_frame: int):
    """A 480x640 RGBA frame whose every RGB channel equals ``render_frame + 8``.

    With equal R/G/B the frozen BT.601 luminance is exactly the channel value, so
    a play plane pixel is the frame number and the HUD's green strip is too.
    """

    import numpy as np

    value = (int(render_frame) + 8) % 256
    pixels = np.zeros((480, 640, 4), dtype=np.uint8)
    pixels[:, :, :3] = value
    pixels[:, :, 3] = 255
    return pixels


class FakeEnv:
    """Injected engine: replays masks, publishes indexed pixels, one frame each."""

    def __init__(self, seed: int = SEED, *, corrupt_at: int | None = None) -> None:
        self.seed = int(seed)
        self.corrupt_at = corrupt_at
        self.frame = 0
        self.last_reset_hash: str | None = None
        self.closed = False
        self.advances: list[tuple[int, int]] = []
        self._pixels = frame_pixels(-1)
        self._hash: str | None = None

    def reset(self, start) -> None:
        self.frame = 0
        self.last_reset_hash = fake_hash(-1, int(start.seed))
        self._pixels = frame_pixels(-1)
        self._hash = self.last_reset_hash

    def advance(self, mask: int, frames: int = 1) -> FakeReply:
        for _ in range(int(frames)):
            self.frame += 1
            render_frame = self.frame - 1
            self.advances.append((render_frame, int(mask)))
            self._pixels = frame_pixels(render_frame)
            self._hash = fake_hash(render_frame, int(mask))
        value = self._hash
        if self.corrupt_at is not None and (self.frame - 1) == self.corrupt_at:
            value = "0123456789abcdef"
        return FakeReply(self.frame, int(frames), value)

    def pixels(self):
        return self._pixels

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# synthetic legacy shard
# ---------------------------------------------------------------------------
def build_rows(seed: int = SEED, cands=tuple(CANDS)) -> list[dict]:
    rows = []
    previous = fake_hash(-1, seed)
    for index in range(len(cands) // 2):
        slot0, slot1 = int(cands[2 * index]), int(cands[2 * index + 1])
        masks = [cand_to_mask(slot0), cand_to_mask(slot0),
                 cand_to_mask(slot1), cand_to_mask(slot1)]
        hashes = [fake_hash(index * 4 + offset, mask)
                  for offset, mask in enumerate(masks)]
        scores = [0.0] * C.N_MOVE_FOCUS
        scores[slot0] = 1.0
        verified = [0] * C.N_MOVE_FOCUS
        verified[slot0] = 1
        rows.append({
            "schema": "v400-teacher-obs-1",
            "kind": "decision",
            "channel": "B",
            "decision": index,
            "decision_frame": index * 4,
            "frame": index * 4,
            "frames_per_decision": C.LEGACY_BLOCK_FRAMES,
            "decision_frames": C.DECISION_FRAMES,
            "start_frame": 0,
            "start_mode": "shard",
            "stage": 0,
            "difficulty": 1,
            "step_frames": masks,
            "hash_pre": previous,
            "hash_post": hashes[-1],
            "bomb": 0,
            "shoot_release": False,
            "chosen_plan": {"first_action": slot0, "duration": 1,
                            "slots": [slot0, slot1] + [0] * 14},
            "scores": scores,
            "verified_mask": verified,
            "margin": 0.5,
            "obs": {"render_frames": [index * 4 - 4 + offset for offset in range(4)],
                    "newest_render_frame": index * 4 - 1,
                    "pad": 3 if index == 0 else 0},
        })
        previous = hashes[-1]
    return rows


def build_shard(root: Path, *, seed: int = SEED, rows: list[dict] | None = None,
                with_legacy_obs: bool = False) -> Path:
    import numpy as np

    rows = build_rows(seed) if rows is None else rows
    shard_dir = root / f"d1-s0d1-n3300-seed{seed}-shard"
    shard_dir.mkdir(parents=True, exist_ok=True)
    with (shard_dir / "labels.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    meta = {
        "schema": "v400-teacher-obs-shard-1",
        "shard": shard_dir.name,
        "seed": seed,
        "stage": 0,
        "difficulty": 1,
        "team": 0,
        "decision_count": len(rows),
        "frames_committed": len(rows) * C.LEGACY_BLOCK_FRAMES,
        "frames_per_decision": C.LEGACY_BLOCK_FRAMES,
        "decision_frames": C.DECISION_FRAMES,
        "first_decision_frame": 0,
        "last_decision_frame": (len(rows) - 1) * C.LEGACY_BLOCK_FRAMES,
        "start_frame": 0,
        "stop_reason": "max_frames",
        "stage_clear": False,
        "deaths_observed": 0,
    }
    (shard_dir / "shard.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    if with_legacy_obs:
        (shard_dir / "obs").mkdir(exist_ok=True)
        play = np.zeros((len(rows), C.FRAME_STACK, *C.PLAY_SHAPE), dtype=np.uint8)
        hud = np.zeros((len(rows), *C.HUD_SHAPE), dtype=np.uint8)
        for index in range(1, len(rows)):
            for offset in range(C.FRAME_STACK):
                frame = index * 4 - C.FRAME_STACK + offset
                play[index, offset], _ = encode_planes_v3(frame_pixels(frame))
            _, hud[index] = encode_planes_v3(frame_pixels(index * 4 - 1))
        np.save(shard_dir / "obs" / "play96x112.npy", play)
        np.save(shard_dir / "obs" / "hud.npy", hud)
    return shard_dir


def make_config(root: Path, *, seed: int = SEED, decisions: int | None = None,
                verify_legacy_obs: bool = False) -> R.RebuildConfig:
    repo = root / "repo"
    for name in ("touhou_rl/v420/rebuild.py", "touhou_rl/v420/contracts.py"):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("identity fixture\n", encoding="utf-8")
    (root / "engine").write_text("engine fixture\n", encoding="utf-8")
    return R.RebuildConfig(
        repo_root=str(repo),
        engine=str(root / "engine"),
        v420_data=str(root / "data"),
        shard_root=str(root / "shards"),
        source_env_root=None,
        seeds=(seed,),
        decisions=decisions,
        verify_legacy_obs=verify_legacy_obs,
    )


def fake_data_dir(src, dst):
    return {"source": str(src) if src else None, "copy": str(dst),
            "files": [], "copied": False}


def rebuild(root: Path, *, seed: int = SEED, decisions: int | None = None,
            verify_legacy_obs: bool = False, corrupt_at: int | None = None,
            rows: list[dict] | None = None, with_legacy_obs: bool = False):
    build_shard(root / "shards", seed=seed, rows=rows, with_legacy_obs=with_legacy_obs)
    config = make_config(root, seed=seed, decisions=decisions,
                         verify_legacy_obs=verify_legacy_obs)
    envs: list[FakeEnv] = []

    def factory(config_, info):
        env = FakeEnv(seed=info.seed, corrupt_at=corrupt_at)
        envs.append(env)
        return env

    report = R.rebuild_legacy_shard(
        config, env_factory=factory, data_dir_factory=fake_data_dir,
        encoder=encode_planes_v3)
    return report, envs


def slot_dir(root: Path, seed: int = SEED) -> Path:
    return root / "data" / "T02c" / "rebuild" / f"d1-s0d1-n3300-seed{seed}-shard" / "2f"


def read_slots(directory: Path) -> list[dict]:
    with (directory / R.SLOT_FILE).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------------------
# 1. one legacy row -> two two-frame slots
# ---------------------------------------------------------------------------
def test_one_row_becomes_two_slots():
    blocks = [R.decode_block_actions(row, index)
              for index, row in enumerate(build_rows())]
    specs = R.slot_specs(blocks)
    assert len(specs) == 2 * len(blocks) == 2 * DECISIONS
    assert [spec.decision_frame for spec in specs] == [
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    # the pair of one row is 4i and 4i+2, not 2i and 2i+1
    for index, block in enumerate(blocks):
        pair = [spec for spec in specs if spec.block_index == index]
        assert [spec.decision_frame for spec in pair] == [4 * index, 4 * index + 2]
        assert [spec.slot_in_block for spec in pair] == [0, C.DECISION_FRAMES]
        assert [spec.cand for spec in pair] == [CANDS[2 * index], CANDS[2 * index + 1]]
    # cold start is excluded by arithmetic, never padded
    kept = R.eligible_specs(specs)
    dropped = R.dropped_specs(specs)
    assert [spec.decision_frame for spec in dropped] == list(
        R.COLD_START_DECISION_FRAMES)
    assert R.FIRST_DECISION_FRAME == C.HISTORY_SPAN_FRAMES == 16
    assert all(spec.decision_frame >= 16 for spec in kept)


def test_cold_start_slots_are_counted_not_written(tmp_path):
    report, _ = rebuild(tmp_path, decisions=DECISIONS)
    shard = report.shards[0]
    assert shard.slots_expected == 2 * DECISIONS == 12
    assert shard.slots_written == 4  # decision frames 16, 18, 20, 22
    assert shard.slots_cold_start_dropped == 8
    records = read_slots(slot_dir(tmp_path))
    assert [record["decision_frame"] for record in records] == [16, 18, 20, 22]
    assert [record["block_index"] for record in records] == [4, 4, 5, 5]
    assert [record["slot_in_block"] for record in records] == [0, 2, 0, 2]


# ---------------------------------------------------------------------------
# 2. slot 1's HUD is frame 4i+1, not the legacy 4i-1
# ---------------------------------------------------------------------------
def test_slot1_hud_comes_from_frame_4i_plus_1(tmp_path):
    import numpy as np

    rebuild(tmp_path, decisions=DECISIONS)
    directory = slot_dir(tmp_path)
    records = read_slots(directory)
    hud = np.load(directory / R.HUD_FILE)
    play = np.load(directory / R.PLAY_FILE)

    by_frame = {record["decision_frame"]: index
                for index, record in enumerate(records)}
    for decision_frame, index in by_frame.items():
        assert records[index]["corpus"]["hud_frame"] == decision_frame - 1
        # every pixel of the HUD strip carries the frame it was captured at
        expected = (decision_frame - 1 + 8) % 256
        assert hud[index].min() == hud[index].max() == expected
        # and the play stack carries d-4 .. d-1, oldest first
        expected_stack = [(decision_frame - 4 + offset + 8) % 256
                          for offset in range(C.FRAME_STACK)]
        assert [int(row[0, 0]) for row in play[index]] == expected_stack

    # the property the legacy corpus cannot express: the two slots of block 4
    # have *different* HUDs (frames 15 and 17), not one shared row
    slot0 = hud[by_frame[16]]
    slot1 = hud[by_frame[18]]
    assert not np.array_equal(slot0, slot1)
    assert int(slot1[0, 0]) == 17 + 8
    assert int(slot0[0, 0]) == 15 + 8


# ---------------------------------------------------------------------------
# 3. slot 1 is an executed action, never a shifted teacher label
# ---------------------------------------------------------------------------
def test_slot1_is_executed_action_without_teacher_scores(tmp_path):
    rebuild(tmp_path, decisions=DECISIONS)
    records = read_slots(slot_dir(tmp_path))
    sources = [record["label_source"] for record in records]
    assert sources == [R.LABEL_TEACHER_SLOT0, R.LABEL_EXECUTED_SLOT1,
                       R.LABEL_TEACHER_SLOT0, R.LABEL_EXECUTED_SLOT1]
    for record in records:
        executed = record["label_source"] == R.LABEL_EXECUTED_SLOT1
        assert record["label_verified"] is (not executed)
        if executed:
            # no score vector of any name: slot 1 was executed, never scored
            assert "teacher_scores" not in record
            assert "teacher_margin" not in record
            assert "teacher_verified_mask" not in record
            assert "scores" not in record
            assert record["cand"] == CANDS[2 * record["block_index"] + 1]
        else:
            assert record["teacher_scores"] is not None
            assert len(record["teacher_scores"]) == C.N_MOVE_FOCUS
            assert record["cand"] == CANDS[2 * record["block_index"]]
    # the fixture makes the two slots of a block different actions, so a shifted
    # label would be visible as cand == first_action on the executed slot
    executed = [record for record in records
                if record["label_source"] == R.LABEL_EXECUTED_SLOT1]
    assert all(record["cand"] != CANDS[2 * record["block_index"]]
               for record in executed)
    assert C.LABEL_SOURCES[0] == R.LABEL_TEACHER_SLOT0
    # documented coordination gap: the frozen tuple does not name slot 1's source
    assert R.contract_label_sources()["contract_label_sources"] == list(C.LABEL_SOURCES)


# ---------------------------------------------------------------------------
# 4. history: eight interleaved executed actions, no current, no future
# ---------------------------------------------------------------------------
def test_history_is_eight_interleaved_executed_actions(tmp_path):
    import numpy as np

    rebuild(tmp_path, decisions=DECISIONS)
    directory = slot_dir(tmp_path)
    records = {record["decision_frame"]: record for record in read_slots(directory)}
    hist_plane = np.load(directory / R.ACT_HIST_FILE)

    frame_to_cand = {}
    for index in range(DECISIONS):
        frame_to_cand[4 * index] = CANDS[2 * index]
        frame_to_cand[4 * index + 2] = CANDS[2 * index + 1]

    # the first emitted slot (frame 16) sees the eight actions executed at
    # frames 0..14, i.e. the interleaved a0, a1 of the first four rows
    assert records[16]["history_frames"] == [0, 2, 4, 6, 8, 10, 12, 14]
    assert records[16]["history"] == list(CANDS[:8])
    # and the slot at 18 (block 4, second slot) sees frames 2..16
    record18 = records[18]
    assert record18["history_frames"] == [2, 4, 6, 8, 10, 12, 14, 16]
    assert record18["history"] == [frame_to_cand[frame]
                                   for frame in record18["history_frames"]]

    for frame, entry in records.items():
        assert len(entry["history"]) == C.ACTION_HISTORY
        assert entry["history_frames"] == list(C.history_frames_for(frame))
        assert entry["history_frames"][-1] == frame - C.DECISION_FRAMES
        assert all(item < frame for item in entry["history_frames"])
        assert entry["history"] == [frame_to_cand[item]
                                    for item in entry["history_frames"]]
        row = np.asarray(hist_plane[entry["corpus"]["obs_row"]])
        assert np.array_equal(row, R.onehot_history(entry["history"]))


def test_history_requires_every_frame_to_be_executed():
    specs = R.slot_specs([R.decode_block_actions(row, index)
                          for index, row in enumerate(build_rows())])
    actions = R.action_lookup(specs)
    with pytest.raises(R.RebuildError):
        R.history_actions(16, {})
    assert len(R.history_actions(16, actions)) == C.ACTION_HISTORY


# ---------------------------------------------------------------------------
# 5. a HASH mismatch aborts before anything is published
# ---------------------------------------------------------------------------
def test_hash_mismatch_raises_and_writes_nothing(tmp_path):
    # frame 15 is the last frame of block 3; slot 16 is emitted right after it,
    # so the HASH check must fire before that slot is written.
    with pytest.raises(R.RebuildError) as caught:
        rebuild(tmp_path, decisions=DECISIONS, corrupt_at=15)
    assert "hash_post" in str(caught.value)
    assert not slot_dir(tmp_path).exists()
    published = tmp_path / "data" / "T02c" / "rebuild"
    leftovers = [path for path in published.rglob("*")
                 if path.is_dir() and ".tmp-" in path.name]
    assert leftovers == []
    assert list(published.rglob(R.SLOT_FILE)) == []


def test_hash_mismatch_after_the_first_slots_also_writes_nothing(tmp_path):
    with pytest.raises(R.RebuildError):
        rebuild(tmp_path, decisions=DECISIONS, corrupt_at=4 * DECISIONS - 1)
    assert not slot_dir(tmp_path).exists()


# ---------------------------------------------------------------------------
# 6. the self-check the real run uses
# ---------------------------------------------------------------------------
def test_self_check_passes_on_a_rebuilt_corpus(tmp_path):
    report, _ = rebuild(tmp_path, decisions=DECISIONS)
    directory = slot_dir(tmp_path)
    check = R.self_check_corpus(directory)
    assert check["passed"] is True
    assert check["violations_total"] == 0
    assert check["unexplained_diffs"] == 0
    assert check["rows"] == 4
    assert check["label_source_counts"] == {
        R.LABEL_TEACHER_SLOT0: 2, R.LABEL_EXECUTED_SLOT1: 2}
    assert report.totals["self_check_passed"] is True
    assert report.totals["self_check_unexplained_diffs"] == 0


def test_self_check_detects_a_tampered_record(tmp_path):
    rebuild(tmp_path, decisions=DECISIONS)
    directory = slot_dir(tmp_path)
    lines = (directory / R.SLOT_FILE).read_text(encoding="utf-8").splitlines()
    payload = json.loads(lines[1])
    payload["obs_render_frames"] = [11, 12, 13, 14]  # not d-4..d-1 for d=18
    payload["history"] = payload["history"][1:] + [payload["cand"]]  # lagged
    lines[1] = json.dumps(payload)
    (directory / R.SLOT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    check = R.self_check_corpus(directory)
    assert check["passed"] is False
    assert check["violations"]["obs_render_frames"] == 1
    # a history that no longer matches its own one-hot plane row is caught too
    assert check["violations"]["history_plane"] == 1
    assert check["unexplained_diffs"] >= 2


# ---------------------------------------------------------------------------
# 7. identity, metadata and path guards
# ---------------------------------------------------------------------------
def test_meta_records_contract_counts_hashes_and_identity(tmp_path):
    report, envs = rebuild(tmp_path, decisions=DECISIONS)
    meta = json.loads((slot_dir(tmp_path) / R.META_FILE).read_text(encoding="utf-8"))
    assert meta["contract"]["contract_version"] == C.CONTRACT_VERSION
    assert meta["contract"]["obs_contract"] == C.OBS_CONTRACT
    assert meta["counts"]["slots_written"] == 4
    assert meta["counts"]["slots_with_own_hud"] == 4
    assert meta["counts"]["slots_with_teacher_label"] == 2
    assert meta["counts"]["verified_label_coverage"] == round(2 / 12, 6)
    assert meta["hash"]["hash_post_checks"] == DECISIONS
    assert meta["hash"]["hash_post_equal"] == DECISIONS
    assert meta["hash"]["hash_first_mismatch"] is None
    assert meta["hash"]["reset_hash_matches_first_pre"] is True
    assert meta["engineering"]["data_dir"]["copy"] == meta["engineering"][
        "replay_data_dir"]
    assert meta["engineering"]["source"]["modules"]["touhou_rl/v420/rebuild.py"]
    assert len(meta["engineering"]["source"]["modules"][
        "touhou_rl/v420/rebuild.py"]) == 64
    assert len(meta["engineering"]["engine"]["sha256"]) == 64
    assert meta["engineering"]["source_score_dat_unchanged"] is True
    assert meta["legacy_obs_cross_check"]["play_compared"] == 0
    # the fake engine really saw every recorded mask, four frames per decision
    assert len(envs[0].advances) == DECISIONS * C.LEGACY_BLOCK_FRAMES
    assert [frame for frame, _ in envs[0].advances] == list(
        range(DECISIONS * C.LEGACY_BLOCK_FRAMES))
    assert [mask for _, mask in envs[0].advances][:4] == [
        cand_to_mask(CANDS[0]), cand_to_mask(CANDS[0]),
        cand_to_mask(CANDS[1]), cand_to_mask(CANDS[1])]


def test_legacy_obs_cross_check_matches_the_stored_slot0_rows(tmp_path):
    report, _ = rebuild(tmp_path, decisions=DECISIONS, verify_legacy_obs=True,
                        with_legacy_obs=True)
    shard = report.shards[0]
    assert shard.legacy_play_compared == 2  # blocks 4 and 5, slot 0 only
    assert shard.legacy_play_matches == shard.legacy_play_compared
    assert shard.legacy_hud_matches == shard.legacy_hud_compared
    assert shard.legacy_obs_mismatch_samples == []


def test_output_path_guard_refuses_legacy_trees_and_foreign_roots(tmp_path):
    root = tmp_path / "data"
    R.check_output_path(root / "T02c" / "x", root)
    with pytest.raises(R.RebuildError):
        R.check_output_path(Path("/tmp/.tmp_v410_s1c/x"), root)
    with pytest.raises(R.RebuildError):
        R.check_output_path(tmp_path / "elsewhere" / "x", root)
    config = R.RebuildConfig(
        repo_root=str(tmp_path), engine=str(tmp_path / "e"),
        v420_data=str(root), shard_root=str(tmp_path / "s"),
        source_env_root=None, seeds=(SEED,))
    config.validate()
    bad = R.RebuildConfig(
        repo_root=str(tmp_path), engine=str(tmp_path / "e"),
        v420_data=str(tmp_path / ".tmp_v410_s1c"), shard_root=str(tmp_path / "s"),
        source_env_root=None, seeds=(SEED,))
    with pytest.raises(R.RebuildError):
        bad.validate()
    with pytest.raises(R.RebuildError):
        R.RebuildConfig(
            repo_root=str(tmp_path), engine=str(tmp_path / "e"),
            v420_data=str(root), shard_root=str(tmp_path / "s"),
            source_env_root=None, seeds=(61000,)).validate()
