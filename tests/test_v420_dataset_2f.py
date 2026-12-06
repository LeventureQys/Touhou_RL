"""T04 unit tests: the two-frame join, the two targets and the packed batch.

Everything here is a **small synthetic fixture**: five two-frame slots of a fake
"T02c" shard and the matching eight cold-start + five emitted "T02d" labels, both
written into ``tmp_path`` in the real on-disk layout (``slots.jsonl`` + the three
``.npy`` planes + ``meta.json``, and ``teacher_2f.jsonl`` + ``meta.json``).  No
engine is started, no pixel from the asset host is read, and no number produced by
this file is evidence of anything beyond "the code does what it says".

The fixture keeps the real defects on purpose: the eight cold-start labels of T02d
carry negative slot ids and ``emitted=false``, T02d's slot numbering is
``(d - 16) // 2``, and the label file is *not* row-aligned with the corpus (it
starts eight rows earlier).  A row-order join would therefore produce the wrong
pairs, which is what :func:`test_join_by_key_not_by_row_order` pins.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v420 import batch_2f as B
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import dataset_2f as D

SHARD_KEY = "d1-s0d1-n3300-seed10-shard"
SEED = 10
SLOTS = 5
COLD_START_IDS = tuple(range(-8, 0))
BLOCKS = 4  # legacy four-frame blocks covered by the fixture's slots
N_ACTIONS = C.N_MOVE_FOCUS


# ---------------------------------------------------------------------------
# the two synthetic halves
# ---------------------------------------------------------------------------
def _history_for(decision_frame: int) -> list[int]:
    """Eight executed candidates for ``d-16, d-14, ..., d-2``."""

    return [(decision_frame // 2 + index) % N_ACTIONS
            for index in range(C.ACTION_HISTORY)]


def _corpus_slot(slot_id: int, *, cand: int = 7, bomb: int = 0,
                 verified: bool = False) -> dict:
    frame = D.decision_frame_for(slot_id)
    history = _history_for(frame)
    payload = {
        "schema": "v420-slot-record/1",
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "slot_id": slot_id,
        "episode_seed": SEED,
        "decision_frame": frame,
        "commit_frames": list(C.decision_span(frame)),
        "last_visible_render_frame": frame - 1,
        "key_send_frame": frame,
        "key_effective_frame": frame + 1,
        "duration_frames": C.DECISION_FRAMES,
        "cand": cand,
        "bomb": bomb,
        "mask": C.cand_to_mask(cand, bomb),
        "obs_render_frames": list(D.obs_window(frame)),
        "history": history,
        "history_frames": list(D.history_window(frame)),
        "label_source": "teacher_slot0" if verified else "executed_slot1",
        "label_verified": verified,
        "block_index": 4 + slot_id // 2,
        "slot_in_block": 0 if slot_id % 2 == 0 else 2,
        "corpus": {
            "version": "v420-corpus-2f/1",
            "key": SHARD_KEY,
            "obs_row": slot_id,
            "hud_frame": frame - 1,
            "source_row": 4 + slot_id // 2,
            "source_decision_frame": 16 + (slot_id // 2) * 4,
            "committed_masks": [C.cand_to_mask(cand, bomb)] * 2,
            "history_span_frames": C.HISTORY_SPAN_FRAMES,
        },
    }
    if verified:
        payload["teacher_scores"] = [100.0] * N_ACTIONS
        payload["teacher_margin"] = 1.0
        payload["teacher_verified_mask"] = [0] * N_ACTIONS
    return payload


def _label(slot_id: int, *, cand: int = 7, frame: int | None = None,
           scores: list[float] | None = None,
           verified: list[int] | None = None, chosen: int | None | str = "auto",
           hash_pre: str = "0123456789abcdef",
           hash_post: str = "fedcba9876543210") -> dict:
    frame = D.decision_frame_for(slot_id) if frame is None else frame
    scores = list(scores if scores is not None else [100.0] * N_ACTIONS)
    verified = list(verified if verified is not None else [0] * N_ACTIONS)
    if chosen == "auto":
        chosen, _score = D.choose_verified(scores, verified)
    return {
        "schema": "v420-teacher-2f/1",
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "slot_id": slot_id,
        "emitted": slot_id >= 0,
        "cold_start": slot_id < 0,
        "episode_seed": SEED,
        "decision_frame": frame,
        "commit_frames": list(C.decision_span(frame)),
        "block_index": 4 + max(slot_id, 0) // 2,
        "slot_in_block": 0 if max(slot_id, 0) % 2 == 0 else 2,
        "duration": C.DECISION_FRAMES,
        "duration_frames": C.DECISION_FRAMES,
        "executed": {"cand": cand, "bomb": 0, "mask": C.cand_to_mask(cand, 0),
                     "frames": [C.cand_to_mask(cand, 0)] * 2,
                     "source": "step_frames"},
        "scores": scores,
        "verified_mask": verified,
        "verified_count": int(sum(verified)),
        "chosen": chosen,
        "chosen_verified": chosen is not None,
        "chosen_score": (None if chosen is None else scores[int(chosen)]),
        "teacher_duration": C.DECISION_FRAMES,
        "bomb": 0,
        "margin": 1.0,
        "teacher_death_frame": None,
        "hash_pre": hash_pre,
        "hash_post": hash_post,
        "events": [],
        "frame_event_flags": 0,
        "bombs_left": 3.0,
        "deaths": None,
        "timing_ms": {},
        "committed_tape": [],
        "committed_frames": [],
        "teacher": {"mode": "fast", "horizon": 32,
                    "decision_frames": C.DECISION_FRAMES, "beam": 24,
                    "verify_k": 1, "replan_decisions": 1, "shoot_pulse_period": 48,
                    "internal_frames": 64,
                    "profile_sha256": "0" * 64},
        "corpus": {"version": "v420-corpus-2f/1", "key": SHARD_KEY,
                   "source_row": 4 + max(slot_id, 0) // 2,
                   "source_decision_frame": 16 + (max(slot_id, 0) // 2) * 4,
                   "slot_in_block_frames": 0 if max(slot_id, 0) % 2 == 0 else 2,
                   "legacy_label": {"cand": cand, "bomb": 0,
                                    "mask": C.cand_to_mask(cand, 0)}},
    }


def _hash_chain(count: int, *, start: int = 0) -> list[tuple[str, str]]:
    """``count`` chained 16-hex hash pairs."""

    pairs: list[tuple[str, str]] = []
    previous = f"{start:016x}"
    for index in range(count):
        following = f"{start + index + 1:016x}"
        pairs.append((previous, following))
        previous = following
    return pairs


def build_fixture(root: Path, *, verified_by_slot: dict[int, bool] | None = None,
                  scores_by_slot: dict[int, list[float]] | None = None,
                  cand_by_slot: dict[int, int] | None = None,
                  mutate_corpus: dict[int, dict] | None = None,
                  mutate_labels: dict[int, dict] | None = None,
                  drop_label: int | None = None,
                  extra_label: dict | None = None,
                  ) -> D.Dataset2FConfig:
    """Write both halves of a synthetic shard and return the join config."""

    verified_by_slot = dict(verified_by_slot or {})
    scores_by_slot = dict(scores_by_slot or {})
    cand_by_slot = dict(cand_by_slot or {})
    mutate_corpus = dict(mutate_corpus or {})
    mutate_labels = dict(mutate_labels or {})

    v420_data = root / "v420_data"
    corpus_dir = v420_data / "T02c" / "rebuild" / SHARD_KEY / "2f"
    label_dir = v420_data / "T02d" / "reslot" / SHARD_KEY
    (corpus_dir / "obs").mkdir(parents=True)
    label_dir.mkdir(parents=True)

    rng = np.random.default_rng(1234)
    slots = [_corpus_slot(slot_id, cand=cand_by_slot.get(slot_id, 7),
                          verified=verified_by_slot.get(slot_id, False))
             for slot_id in range(SLOTS)]
    for slot_id, patch in mutate_corpus.items():
        slots[slot_id].update(patch)

    play = rng.integers(1, 255, size=(SLOTS, C.FRAME_STACK, *C.PLAY_SHAPE),
                        dtype=np.uint8)
    hud = rng.integers(1, 255, size=(SLOTS, *C.HUD_SHAPE), dtype=np.uint8)
    hist = np.stack([D.history_onehot(slot["history"]) for slot in slots])
    np.save(corpus_dir / "obs" / "play96x112.npy", play)
    np.save(corpus_dir / "obs" / "hud.npy", hud)
    np.save(corpus_dir / "obs" / "act_hist.npy", hist)
    with (corpus_dir / "slots.jsonl").open("w", encoding="utf-8") as handle:
        for slot in slots:
            handle.write(json.dumps(slot) + "\n")

    cold_pairs = _hash_chain(len(COLD_START_IDS))
    emitted_pairs = _hash_chain(SLOTS, start=len(COLD_START_IDS))
    labels = []
    for index, slot_id in enumerate(COLD_START_IDS):
        frame = D.decision_frame_for(slot_id)
        pre, post = cold_pairs[index]
        labels.append(_label(slot_id, frame=frame, hash_pre=pre, hash_post=post,
                             cand=0, verified=[1] + [0] * (N_ACTIONS - 1),
                             scores=[50.0] + [1.0] * (N_ACTIONS - 1)))
    for slot_id in range(SLOTS):
        frame = D.decision_frame_for(slot_id)
        pre, post = emitted_pairs[slot_id]
        cand = cand_by_slot.get(slot_id, 7)
        scores = scores_by_slot.get(slot_id)
        if scores is None:
            scores = [100.0] * N_ACTIONS
            scores[(slot_id + 3) % N_ACTIONS] = 120.0
        verified = [0] * N_ACTIONS
        if verified_by_slot.get(slot_id, True):
            verified[(slot_id + 3) % N_ACTIONS] = 1
        payload = _label(slot_id, cand=cand, frame=frame, scores=scores,
                         verified=verified, hash_pre=pre, hash_post=post)
        payload.update(mutate_labels.get(slot_id, {}))
        labels.append(payload)
    if extra_label is not None:
        labels.append(extra_label)
    if drop_label is not None:
        labels = [row for row in labels if row["slot_id"] != drop_label]
    with (label_dir / "teacher_2f.jsonl").open("w", encoding="utf-8") as handle:
        for row in labels:
            handle.write(json.dumps(row) + "\n")

    corpus_hash = {
        "decisions_replayed": BLOCKS,
        "frames_replayed": BLOCKS * 4,
        "frame_hashes_observed": BLOCKS * 4,
        "hash_post_checks": BLOCKS,
        "hash_post_equal": BLOCKS,
        "hash_first_mismatch": None,
        "reset_hash_matches_first_pre": True,
    }
    (corpus_dir / "meta.json").write_text(json.dumps({
        "schema": "v420-rebuild-2f/1/meta",
        "corpus_version": "v420-corpus-2f/1",
        "contract": C.contract_constants(),
        "shard": {"key": SHARD_KEY, "seed": SEED, "decision_count": BLOCKS},
        "counts": {"slots": SLOTS, "slots_written": SLOTS,
                   "slots_cold_start_dropped": len(COLD_START_IDS)},
        "hash": corpus_hash,
    }), encoding="utf-8")
    label_hash = {
        "reset_hash_matches_first_pre": True,
        "hash_pre_checks": BLOCKS,
        "hash_post_checks": BLOCKS,
        "frame_hashes_observed": BLOCKS * 4,
        "mismatches": 0,
        "first_mismatch": None,
    }
    (label_dir / "meta.json").write_text(json.dumps({
        "schema": "v420-teacher-2f/1/meta",
        "contract": C.contract_constants(),
        "shard": {"key": SHARD_KEY, "seed": SEED},
        "counts": {"slots_written": SLOTS + len(COLD_START_IDS),
                   "slots_emitted": SLOTS,
                   "slots_cold_start": len(COLD_START_IDS)},
        "hash": label_hash,
    }), encoding="utf-8")

    return D.Dataset2FConfig(repo_root=str(root), v420_data=str(v420_data),
                             seeds=(SEED,), hash_planes=False)


def build_dataset(root: Path, **kwargs) -> tuple[D.Dataset2FReport, D.Dataset2FConfig]:
    config = build_fixture(root, **kwargs)
    report = D.build_2f_dataset(config)
    return report, config


def load_shard(config: D.Dataset2FConfig) -> D.DatasetShard:
    return D.load_dataset_shard(config.dataset_dir(config.shard_key(SEED)))


# ---------------------------------------------------------------------------
# 1. the join is keyed by (shard_key, slot_id), never by row order
# ---------------------------------------------------------------------------
def test_join_by_key_not_by_row_order(tmp_path: Path) -> None:
    report, config = build_dataset(tmp_path)
    shard = load_shard(config)

    assert report.totals["slots"] == SLOTS
    assert report.totals["label_rows_emitted"] == SLOTS
    assert report.totals["label_rows_cold_start"] == len(COLD_START_IDS)
    assert [record["slot_id"] for record in shard.records] == list(range(SLOTS))
    assert [record["decision_frame"] for record in shard.records] == [
        D.decision_frame_for(slot_id) for slot_id in range(SLOTS)]
    for record in shard.records:
        assert record["provenance"]["join_key"] == {
            "shard_key": SHARD_KEY, "slot_id": record["slot_id"]}
        assert record["provenance"]["label"]["slot_id"] == record["slot_id"]
        assert record["provenance"]["corpus"]["slot_id"] == record["slot_id"]
    # the eight cold-start labels are never joined into the corpus
    assert all(record["decision_frame"] >= D.FIRST_DECISION_FRAME
               for record in shard.records)


def test_join_fails_closed_when_a_label_is_missing(tmp_path: Path) -> None:
    config = build_fixture(tmp_path, drop_label=3)
    with pytest.raises(D.Dataset2FError, match="no T02d label"):
        D.build_2f_dataset(config)
    assert not config.dataset_dir(SHARD_KEY).exists()


def test_join_fails_closed_on_an_orphan_label(tmp_path: Path) -> None:
    orphan = _label(SLOTS, frame=D.decision_frame_for(SLOTS))
    config = build_fixture(tmp_path, extra_label=orphan)
    with pytest.raises(D.Dataset2FError, match="no corpus slot"):
        D.build_2f_dataset(config)
    assert not config.dataset_dir(SHARD_KEY).exists()


def test_join_fails_closed_on_a_shifted_slot_id(tmp_path: Path) -> None:
    """A label that carries the *next* slot's decision frame is refused."""

    config = build_fixture(
        tmp_path,
        mutate_labels={2: {"decision_frame": D.decision_frame_for(3)}})
    with pytest.raises(D.Dataset2FError, match="do not describe the same instant"):
        D.build_2f_dataset(config)


def test_join_fails_closed_on_a_row_order_join(tmp_path: Path) -> None:
    """Pairing line 8 of the corpus with line 8 of the labels is refused.

    The label file starts ``len(COLD_START_IDS)`` rows earlier, so a row-order
    join pairs slot 0 with cold-start label ``-8``; the key check catches it.
    """

    config = build_fixture(tmp_path)
    corpus_slot = _corpus_slot(0)
    cold_label = _label(-8, frame=D.decision_frame_for(-8), cand=0)
    with pytest.raises(D.Dataset2FError, match="join key mismatch"):
        D.build_dataset_record(corpus_slot=corpus_slot, label=cold_label,
                               shard_key=SHARD_KEY)


# ---------------------------------------------------------------------------
# 2. decision_frame / executed-action disagreement is a hard error
# ---------------------------------------------------------------------------
def test_decision_frame_mismatch_is_an_error(tmp_path: Path) -> None:
    corpus_slot = _corpus_slot(1)
    label = _label(1, frame=corpus_slot["decision_frame"] + 2)
    with pytest.raises(D.Dataset2FError, match="decision_frame"):
        D.build_dataset_record(corpus_slot=corpus_slot, label=label,
                               shard_key=SHARD_KEY)


def test_wrong_shard_key_in_the_label_is_an_error() -> None:
    corpus_slot = _corpus_slot(0)
    label = _label(0)
    label["corpus"] = {**label["corpus"], "key": "d1-s0d1-n3300-seed11-shard"}
    with pytest.raises(D.Dataset2FError, match="labelled under shard key"):
        D.build_dataset_record(corpus_slot=corpus_slot, label=label,
                               shard_key=SHARD_KEY)


def test_executed_action_disagreement_is_an_error() -> None:
    corpus_slot = _corpus_slot(0, cand=7)
    label = _label(0, cand=8)
    with pytest.raises(D.Dataset2FError, match="executed action"):
        D.build_dataset_record(corpus_slot=corpus_slot, label=label,
                               shard_key=SHARD_KEY)


def test_mask_must_decode_to_the_executed_candidate() -> None:
    corpus_slot = {**_corpus_slot(0, cand=7), "mask": C.cand_to_mask(8, 0)}
    with pytest.raises(D.Dataset2FError, match="decodes to"):
        D.decode_executed(corpus_slot)


def test_history_must_be_eight_decisions_without_future(tmp_path: Path) -> None:
    corpus_slot = _corpus_slot(0)
    short = {**corpus_slot, "history": corpus_slot["history"][:7],
             "history_frames": corpus_slot["history_frames"][:7]}
    with pytest.raises(D.Dataset2FError, match="history"):
        D.build_dataset_record(corpus_slot=short, label=_label(0),
                               shard_key=SHARD_KEY)

    future = {**corpus_slot,
              "history_frames": [value + 2 for value in corpus_slot["history_frames"]]}
    with pytest.raises(D.Dataset2FError, match="history_frames"):
        D.build_dataset_record(corpus_slot=future, label=_label(0),
                               shard_key=SHARD_KEY)


# ---------------------------------------------------------------------------
# 3. a slot without a verified action is listed apart and never becomes a target
# ---------------------------------------------------------------------------
def test_slot_without_verified_action_is_not_a_verified_target(tmp_path: Path) -> None:
    report, config = build_dataset(tmp_path, verified_by_slot={2: False})
    shard = load_shard(config)
    record = shard.records[2]

    assert record["verified_count"] == 0
    assert record["chosen"] is None
    assert record["chosen_verified"] is False
    assert record["label_verified"] is False
    assert report.totals["slots_without_verified"] == 1
    assert report.totals["slots_with_verified"] == SLOTS - 1
    assert report.totals["slots_chosen_verified"] == SLOTS - 1

    targets = {row["slot_id"]: row for row in shard.targets}
    assert targets[2]["chosen_verified_cand"] is None
    assert targets[2]["chosen_verified"] is False
    assert targets[2]["executed_cand"] == record["executed_cand"]

    # it may still be a behaviour-cloning row ...
    assert int(D.target_vector([record], D.TARGET_EXECUTED)[0]) == record["executed_cand"]
    # ... but never a verified target, and it is not silently remapped
    with pytest.raises(D.Dataset2FError, match="no verified candidate"):
        D.target_vector([record], D.TARGET_CHOSEN_VERIFIED)
    assert record["slot_id"] not in [
        shard.records[index]["slot_id"] for index in B.verified_indices(shard)]
    with pytest.raises(D.Dataset2FError, match="no verified candidate"):
        B.build_batch([(shard, 2)], target_kind=D.TARGET_CHOSEN_VERIFIED)


def test_unverified_scores_are_kept_but_not_promoted() -> None:
    scores = [float(value) for value in range(N_ACTIONS)]
    assert D.choose_verified(scores, [0] * N_ACTIONS) == (None, None)
    chosen, score = D.choose_verified(scores, [0, 1] + [0] * (N_ACTIONS - 2))
    assert (chosen, score) == (1, 1.0)
    # the highest score is at 17 but it is not verified: 1 wins
    assert chosen != int(np.argmax(scores))


# ---------------------------------------------------------------------------
# 4. chosen is the verified-set argmax, lowest index on a tie
# ---------------------------------------------------------------------------
def test_chosen_is_the_verified_argmax() -> None:
    scores = [1.0] * N_ACTIONS
    scores[5] = 9.0
    scores[7] = 12.0
    scores[9] = 12.0
    mask = [0] * N_ACTIONS
    mask[5] = mask[9] = mask[7] = 1
    assert D.choose_verified(scores, mask) == (7, 12.0)  # tie -> lowest index
    mask[7] = 0
    assert D.choose_verified(scores, mask) == (9, 12.0)
    mask[9] = 0
    assert D.choose_verified(scores, mask) == (5, 9.0)


def test_chosen_must_be_inside_the_verified_set() -> None:
    scores = [float(value) for value in range(N_ACTIONS)]
    mask = [0] * N_ACTIONS
    mask[3] = 1
    record = D.build_dataset_record(
        corpus_slot=_corpus_slot(0), label=_label(0, scores=scores, verified=mask),
        shard_key=SHARD_KEY)
    assert record["chosen"] == 3
    # a chosen action outside the verified set is reported, not accepted
    broken = json.loads(json.dumps(record))
    broken["chosen"] = int(np.argmax(scores))
    errors = D.check_dataset_record(broken)
    assert "chosen_verified_argmax" in errors
    assert "verified" in errors["chosen_verified_argmax"]


def test_record_check_reports_a_fabricated_verified_target() -> None:
    scores = [100.0] * N_ACTIONS
    mask = [0] * N_ACTIONS
    record = D.build_dataset_record(
        corpus_slot=_corpus_slot(0), label=_label(0, scores=scores, verified=mask),
        shard_key=SHARD_KEY)
    assert record["chosen"] is None
    broken = json.loads(json.dumps(record))
    broken["chosen"] = 4
    broken["chosen_verified"] = True
    broken["verified_count"] = 1
    errors = D.check_dataset_record(broken)
    assert "chosen_verified_argmax" in errors


# ---------------------------------------------------------------------------
# 5. the two targets do not contaminate each other
# ---------------------------------------------------------------------------
def test_two_targets_are_written_apart(tmp_path: Path) -> None:
    # make the teacher's verified choice differ from the executed action
    scores = [100.0] * N_ACTIONS
    scores[11] = 140.0
    report, config = build_dataset(
        tmp_path, scores_by_slot={0: scores},
        mutate_labels={0: {"verified_mask": [0] * 11 + [1] + [0] * (N_ACTIONS - 12),
                           "verified_count": 1, "chosen": 11,
                           "chosen_verified": True, "chosen_score": 140.0}})
    shard = load_shard(config)
    record = shard.records[0]
    assert record["executed_cand"] == 7
    assert record["chosen"] == 11
    assert record["chosen_verified"] is True

    targets = {row["slot_id"]: row for row in shard.targets}
    assert targets[0]["executed_cand"] == 7
    assert targets[0]["chosen_verified_cand"] == 11
    assert targets[0]["chosen_verified"] is True
    expected_neq = sum(1 for row in shard.records
                       if row["chosen_verified"] is True
                       and row["chosen"] != row["executed_cand"])
    assert expected_neq >= 1
    assert report.totals["slots_executed_neq_chosen"] == expected_neq
    assert report.totals["slots_executed_eq_chosen"] == SLOTS - expected_neq

    executed = D.target_vector([record], D.TARGET_EXECUTED)
    verified = D.target_vector([record], D.TARGET_CHOSEN_VERIFIED)
    assert int(executed[0]) == 7 and int(verified[0]) == 11


def test_targets_rows_cannot_be_swapped(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard = load_shard(config)
    record = shard.records[1]
    target = dict(shard.targets[1])
    assert D.check_targets_record(target, record) == {}

    swapped = {**target, "executed_cand": target["chosen_verified_cand"],
               "chosen_verified_cand": target["executed_cand"]}
    if swapped["executed_cand"] != swapped["chosen_verified_cand"]:
        assert "targets_separation" in D.check_targets_record(swapped, record)
    dropped = {**target, "chosen_verified_cand": None}
    assert "targets_separation" in D.check_targets_record(dropped, record)
    assert "targets_consistency" in D.check_targets_record(dropped, record)


# ---------------------------------------------------------------------------
# 6. the published corpus self-checks clean, and a corrupted copy does not
# ---------------------------------------------------------------------------
def test_self_check_passes_on_the_joined_corpus(tmp_path: Path) -> None:
    report, config = build_dataset(tmp_path)
    shard_dir = config.dataset_dir(SHARD_KEY)
    check = D.self_check_dataset(shard_dir)

    assert check["passed"] is True
    assert check["violations_total"] == 0
    assert check["unexplained_diffs"] == 0
    assert check["rows"] == SLOTS
    assert check["hash_pairs"] == SLOTS
    assert check["checks"]["hash_reconcile"]["violations"] == 0
    assert report.totals["self_check_violations"] == 0
    assert report.totals["hash_chain_breaks"] == 0
    assert report.totals["hash_chain_heads_ok"] == 1
    assert (shard_dir / D.SLOT_FILE).is_file()
    assert (shard_dir / D.TARGETS_FILE).is_file()
    assert (shard_dir / D.META_FILE).is_file()
    assert (shard_dir / D.OBS_DIR / "SOURCE.json").is_file()


def test_self_check_catches_a_broken_hash_chain(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard_dir = config.dataset_dir(SHARD_KEY)
    rows = [json.loads(line) for line in
            (shard_dir / D.SLOT_FILE).read_text(encoding="utf-8").splitlines() if line]
    rows[2]["hash_pre"] = "0" * 16
    (shard_dir / D.SLOT_FILE).write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    check = D.self_check_dataset(shard_dir)
    assert check["passed"] is False
    assert "hash_chain" in check["violations"]


def test_self_check_catches_a_history_plane_that_does_not_match(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard_dir = config.dataset_dir(SHARD_KEY)
    hist_path = shard_dir / D.ACT_HIST_FILE
    hist = np.load(hist_path)
    hist[1] = np.roll(hist[1], 1, axis=1)
    np.save(hist_path, hist)
    check = D.self_check_dataset(shard_dir)
    assert check["passed"] is False
    assert "history_plane" in check["violations"]


# ---------------------------------------------------------------------------
# 7. batch geometry: shapes, dtypes, normalisation and the flatten order
# ---------------------------------------------------------------------------
def test_batch_shapes_dtypes_and_normalisation(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard = load_shard(config)
    rows = B.select_slice(shard, SLOTS)
    batch = B.build_batch(rows, target_kind=D.TARGET_EXECUTED)

    assert B.check_batch(batch) == {}
    assert B.check_batch_bindings(batch, rows) == {}
    assert tuple(batch.play.shape) == (SLOTS, *B.PLAY_SHAPE)
    assert tuple(batch.hud.shape) == (SLOTS, *B.HUD_SHAPE)
    assert tuple(batch.act_hist.shape) == (SLOTS, B.ACT_HIST_FLAT)
    assert tuple(batch.target.shape) == (SLOTS,)
    assert batch.play.dtype == np.float32 and batch.hud.dtype == np.float32
    assert batch.act_hist.dtype == np.float32
    assert batch.target.dtype == np.int64

    raw = np.asarray(shard.planes["play"][0])
    assert np.array_equal(batch.play[0], raw.astype(np.float32) / 255.0)
    assert float(batch.play.max()) <= 1.0 and float(batch.play.min()) >= 0.0
    assert np.array_equal(batch.target,
                          np.asarray([record["executed_cand"]
                                      for record in shard.records], dtype=np.int64))


def test_act_hist_flatten_is_the_obs_v3_c_order(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard = load_shard(config)
    rows = B.select_slice(shard, SLOTS)
    batch = B.build_batch(rows, target_kind=D.TARGET_EXECUTED)

    blocks = batch.act_hist.reshape(SLOTS, *B.ACT_HIST_SHAPE)
    for index, record in enumerate(shard.records):
        history = record["history"]
        assert blocks[index].argmax(axis=1).tolist() == history
        # exactly the flat indices row*18 + cand are hot
        hot = np.flatnonzero(batch.act_hist[index]).tolist()
        assert hot == [row * N_ACTIONS + cand
                       for row, cand in enumerate(history)]
        # and the flat row is the frozen obs-v3 normalisation of the stored plane
        assert np.array_equal(
            batch.act_hist[index],
            obs_spec_v3.normalize_action_history(
                np.asarray(shard.planes["act_hist"][index])))


def test_column_major_history_is_rejected(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard = load_shard(config)
    rows = B.select_slice(shard, SLOTS)
    batch = B.build_batch(rows, target_kind=D.TARGET_EXECUTED)
    transposed = batch.act_hist.reshape(SLOTS, *B.ACT_HIST_SHAPE)
    transposed = transposed.transpose(0, 2, 1).reshape(SLOTS, B.ACT_HIST_FLAT)
    broken = B.Batch2F(
        play=batch.play, hud=batch.hud, act_hist=transposed, target=batch.target,
        onehot=batch.onehot, bomb=batch.bomb, target_kind=batch.target_kind,
        keys=batch.keys, indices=batch.indices, shard_keys=batch.shard_keys,
        seed_of_row=batch.seed_of_row)
    assert "act_hist_flatten" in B.check_batch(broken) or \
        "history" in B.check_batch_bindings(broken, rows)


def test_verified_batch_uses_the_verified_target(tmp_path: Path) -> None:
    scores = [100.0] * N_ACTIONS
    scores[4] = 150.0
    _report, config = build_dataset(
        tmp_path, scores_by_slot={0: scores},
        mutate_labels={0: {"verified_mask": [0] * 4 + [1] + [0] * (N_ACTIONS - 5),
                           "verified_count": 1, "chosen": 4,
                           "chosen_verified": True, "chosen_score": 150.0}})
    shard = load_shard(config)
    rows = B.select_slice(shard, SLOTS)
    batch = B.build_batch(rows, target_kind=D.TARGET_CHOSEN_VERIFIED)
    assert B.check_batch(batch) == {}
    assert B.check_batch_bindings(batch, rows) == {}
    assert int(batch.target[0]) == 4
    assert int(batch.target[1]) == shard.records[1]["chosen"]


def test_spread_selection_is_deterministic_and_distinct(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard = load_shard(config)
    rows = B.select_spread([shard], SLOTS)
    assert [index for _shard, index in rows] == list(range(SLOTS))
    with pytest.raises(B.Batch2FError, match="only offer"):
        B.select_spread([shard], SLOTS + 1)


def test_batch_reuses_pack_batch_and_matches_the_frozen_spec(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard = load_shard(config)
    rows = B.select_slice(shard, SLOTS)
    batch = B.build_batch(rows, target_kind=D.TARGET_EXECUTED)

    from touhou_rl.v410.student.s1_data import pack_batch

    raw = np.stack([np.asarray(shard.planes["play"][index]) for _s, index in rows])
    hud = np.stack([np.asarray(shard.planes["hud"][index]) for _s, index in rows])
    hist = np.stack([np.asarray(shard.planes["act_hist"][index])
                     for _s, index in rows])
    reused = pack_batch(raw, hud, hist)
    for key in ("play", "hud", "act_hist"):
        assert np.array_equal(batch.__dict__[key], reused[key]), key
    assert B.pack_source() == B.PACK_SOURCE_S1


def test_select_slice_refuses_a_row_outside_the_shard(tmp_path: Path) -> None:
    _report, config = build_dataset(tmp_path)
    shard = load_shard(config)
    with pytest.raises(B.Batch2FError, match="leave"):
        B.select_slice(shard, SLOTS + 1)


def test_output_paths_must_stay_under_v420_data(tmp_path: Path) -> None:
    with pytest.raises(D.Dataset2FError, match="must live under"):
        D.check_output_path(tmp_path / "elsewhere", tmp_path / "v420_data")
    with pytest.raises(D.Dataset2FError, match="legacy artefact"):
        D.check_output_path(Path("/x/.tmp_v410_s1c/dataset"),
                            Path("/x/.tmp_v410_s1c"))
    ok = D.check_output_path(tmp_path / "v420_data" / "T04" / "dataset" / "k",
                             tmp_path / "v420_data")
    assert ok.name == "k"


def test_config_refuses_a_confirmation_seed(tmp_path: Path) -> None:
    config = D.Dataset2FConfig(repo_root=str(tmp_path),
                               v420_data=str(tmp_path / "v420_data"),
                               seeds=(61000,))
    with pytest.raises(D.Dataset2FError, match="seed"):
        config.validate()
