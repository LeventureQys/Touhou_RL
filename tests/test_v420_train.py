"""T04 unit tests: the A0/A0v trainer, the holdout split and the layer-1 accounting.

Every fixture here is **synthetic and tiny**: a two-shard corpus with 12 slots per
shard, written into ``tmp_path`` in the real on-disk layout
(``<run>/dataset/<shard-key>/{slots.jsonl,targets.jsonl,obs/*.npy,meta.json}``).
No engine is started, no asset-host pixel is read, and no number produced by this
file is evidence of learning.  What the tests pin is the *contract*:

* A0 trains on ``executed_cand`` and A0v on ``chosen_verified_cand``, and the two
  labels can never be swapped by a configuration;
* the 20 % holdout is a deterministic per-shard modular split, the training stream
  cannot contain a holdout row, and training never touches it;
* the "proper safe set" accounting is the verified set of each slot — an empty set
  is counted as empty, never padded;
* the checkpoint carries exactly the fields the **frozen**
  ``tools/rl/v410_student_eval.py`` re-checks (``arm``/``family``/``model_class``/
  ``model_config``/``parameters``/``seed``/``epochs``/``last_epoch``/``metrics``)
  and its ``state_dict`` loads strictly back into a fresh 731,802-parameter model.

The checkpoint test also runs the frozen loader itself, because "the evaluator can
load it" is the property that matters and asserting field names alone would not
prove it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from touhou_rl.v420 import batch_2f as B
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import dataset_2f as DS
from touhou_rl.v420 import diagnostics as D
from touhou_rl.v420 import train as T

N_ACTIONS = C.N_MOVE_FOCUS
SEEDS = (10, 11)
ROWS_PER_SHARD = 15
HOLDOUT_STRIDE = 5
HOLDOUT_OFFSET = 4


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def _history(slot_id: int) -> list[int]:
    return [(slot_id + index) % N_ACTIONS for index in range(C.ACTION_HISTORY)]


def _record(*, shard_key: str, seed: int, slot_id: int, executed: int,
            chosen: int) -> dict:
    frame = DS.decision_frame_for(slot_id)
    history = _history(slot_id)
    mask = [0] * N_ACTIONS
    mask[chosen] = 1
    return {
        "schema": DS.SCHEMA + "/slot",
        "dataset_version": DS.DATASET_VERSION,
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "shard_key": shard_key,
        "episode_seed": int(seed),
        "slot_id": int(slot_id),
        "decision_frame": int(frame),
        "commit_frames": list(C.decision_span(frame)),
        "duration_frames": C.DECISION_FRAMES,
        "obs_render_frames": list(DS.obs_window(frame)),
        "history_frames": list(DS.history_window(frame)),
        "history": history,
        "executed_cand": int(executed),
        "bomb": 0,
        "mask": C.cand_to_mask(executed, 0),
        "scores": [float(100 + index) for index in range(N_ACTIONS)],
        "verified_mask": mask,
        "verified_count": 1,
        "chosen": int(chosen),
        "chosen_verified": True,
        "chosen_score": 100.0 + chosen,
        "label_source": DS.LABEL_TEACHER_2F,
        "label_verified": True,
        "hash_pre": "0123456789abcdef",
        "hash_post": "fedcba9876543210",
    }


def _write_shard(root: Path, *, shard_key: str, seed: int,
                 rows: int = ROWS_PER_SHARD) -> Path:
    """Write one joined-dataset shard in the published layout."""

    directory = root / DS.DATASET_DIR_NAME / shard_key
    (directory / DS.OBS_DIR).mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    targets: list[dict] = []
    for slot_id in range(rows):
        executed = (slot_id * 3) % N_ACTIONS
        # every third slot disagrees between the two columns on purpose
        chosen = (executed + 1) % N_ACTIONS if slot_id % 3 == 0 else executed
        record = _record(shard_key=shard_key, seed=seed, slot_id=slot_id,
                         executed=executed, chosen=chosen)
        records.append(record)
        targets.append(DS.build_targets_record(record))
    with (directory / DS.SLOT_FILE).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    with (directory / DS.TARGETS_FILE).open("w", encoding="utf-8") as handle:
        for target in targets:
            handle.write(json.dumps(target) + "\n")

    play = np.zeros((rows, C.FRAME_STACK, *C.PLAY_SHAPE), dtype=np.uint8)
    hud = np.zeros((rows, *C.HUD_SHAPE), dtype=np.uint8)
    act_hist = np.stack([DS.history_onehot(record["history"]) for record in records])
    np.save(directory / DS.PLAY_FILE, play)
    np.save(directory / DS.HUD_FILE, hud)
    np.save(directory / DS.ACT_HIST_FILE, act_hist)
    meta = {
        "schema": DS.SCHEMA + "/meta",
        "dataset_version": DS.DATASET_VERSION,
        "counts": {
            "seed": int(seed),
            "shard_key": shard_key,
            "slots": rows,
            "corpus_rows": rows,
            "label_rows_emitted": rows,
            "slots_with_verified": rows,
            "slots_without_verified": 0,
            "slots_chosen_verified": rows,
        },
    }
    (directory / DS.META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    return directory


def _corpus(tmp_path: Path) -> tuple[Path, Path]:
    """A two-shard corpus plus the config that points the trainer at it."""

    v420_data = tmp_path / "v420data"
    dataset_run = v420_data / "T04test"
    for seed in SEEDS:
        _write_shard(dataset_run, shard_key=f"d1-s0d1-n3300-seed{seed}-shard",
                     seed=seed)
    config = {
        "schema": T.SCHEMA_CONFIG,
        "root420": str(tmp_path),
        "v420_data": str(v420_data),
        "seeds": list(SEEDS),
        "protocol": {
            "arms": [T.ARM_A0, T.ARM_A0V],
            "seed": 0,
            "steps": 2,
            "batch_size": 2,
            "lr": 1e-4,
            "weight_decay": 0.0,
            "grad_clip": 0.5,
            "device": "cpu",
            "deterministic": True,
            "curve_every": 1,
            "eval_batch_size": 2,
        },
        "split": {"holdout_stride": HOLDOUT_STRIDE,
                  "holdout_offset": HOLDOUT_OFFSET},
        "layer1": {"slots": 4, "steps": 2, "batch_size": 4, "curve_every": 1,
                   "device": "cpu", "seed": 0,
                   "arms": [T.ARM_A0, T.ARM_A0V]},
        "dataset_run_id": "T04test",
        "checkpoint_dir": str(v420_data / "T04" / "checkpoints"),
    }
    return v420_data, config


def _load(tmp_path: Path, config: dict) -> list[DS.DatasetShard]:
    context = T.build_context(config)
    return DS.load_dataset(context.dataset_config)


# ---------------------------------------------------------------------------
# the protocol (no torch needed)
# ---------------------------------------------------------------------------
def test_the_two_arms_name_different_target_columns():
    assert T.ARM_TARGETS[T.ARM_A0] == DS.TARGET_EXECUTED
    assert T.ARM_TARGETS[T.ARM_A0V] == DS.TARGET_CHOSEN_VERIFIED
    assert T.ARM_TARGETS[T.ARM_A0] != T.ARM_TARGETS[T.ARM_A0V]


def test_the_frozen_protocol_is_the_plan_screening_protocol():
    protocol = T.resolve_protocol(T.ARM_A0, {})
    assert protocol.seed == 0
    assert protocol.steps == 5000
    assert protocol.batch_size == 128
    assert protocol.optimiser == "adam"
    assert protocol.lr == pytest.approx(1e-4)
    assert protocol.weight_decay == 0.0
    assert protocol.grad_clip == 0.5
    assert protocol.device == "auto"
    assert protocol.deterministic is True
    assert protocol.curve_every == 100


def test_protocol_refuses_a_swapped_target():
    with pytest.raises(T.TrainError, match="different labels"):
        T.resolve_protocol(T.ARM_A0,
                           {"targets": {T.ARM_A0: DS.TARGET_CHOSEN_VERIFIED}})
    with pytest.raises(T.TrainError, match="different labels"):
        T.resolve_protocol(T.ARM_A0V,
                           {"targets": {T.ARM_A0V: DS.TARGET_EXECUTED}})


def test_protocol_refuses_an_optimiser_other_than_adam():
    with pytest.raises(T.TrainError, match="Adam"):
        T.resolve_protocol(T.ARM_A0, {"optimiser": "adamw"})


def test_protocol_refuses_an_unknown_device_or_nonpositive_budget():
    with pytest.raises(T.TrainError, match="device"):
        T.resolve_protocol(T.ARM_A0, {"device": "tpu"})
    with pytest.raises(T.TrainError, match="steps"):
        T.resolve_protocol(T.ARM_A0, {"steps": 0})
    with pytest.raises(T.TrainError, match="batch_size"):
        T.resolve_protocol(T.ARM_A0, {"batch_size": 0})


def test_protocol_refuses_an_unknown_arm():
    with pytest.raises(T.TrainError, match="unknown arm"):
        T.resolve_protocol("A1", {})


# ---------------------------------------------------------------------------
# the split
# ---------------------------------------------------------------------------
def test_split_is_twenty_percent_per_shard_disjoint_and_complete(tmp_path):
    shards = _load(tmp_path, _corpus(tmp_path)[1])
    split = D.split_rows(shards)
    assert split.train_slots + split.holdout_slots == ROWS_PER_SHARD * len(SEEDS)
    assert set(split.train).isdisjoint(set(split.holdout))
    for entry in split.per_shard:
        assert entry["holdout_slots"] == ROWS_PER_SHARD // HOLDOUT_STRIDE
        assert entry["holdout_fraction"] == pytest.approx(0.2)
    assert split.holdout_fraction == pytest.approx(0.2)
    # the rule is exactly row_index % stride == offset, per shard
    for shard_index, row in split.holdout:
        assert row % HOLDOUT_STRIDE == HOLDOUT_OFFSET
        assert 0 <= shard_index < len(shards)


def test_split_is_deterministic(tmp_path):
    config = _corpus(tmp_path)[1]
    first = D.split_rows(_load(tmp_path, config))
    second = D.split_rows(_load(tmp_path, config))
    assert first.train == second.train
    assert first.holdout == second.holdout


def test_split_refuses_a_degenerate_stride(tmp_path):
    shards = _load(tmp_path, _corpus(tmp_path)[1])
    with pytest.raises(D.DiagnosticsError, match="stride"):
        D.split_rows(shards, stride=1)
    with pytest.raises(D.DiagnosticsError, match="offset"):
        D.split_rows(shards, stride=5, offset=5)


def test_build_context_refuses_a_declared_fraction_that_is_not_the_stride(tmp_path):
    v420_data, config = _corpus(tmp_path)
    config["split"]["holdout_fraction"] = 0.3
    with pytest.raises(T.TrainError, match="holdout_fraction"):
        T.build_context(config)


def test_build_context_refuses_a_dev_seed_in_training(tmp_path):
    v420_data, config = _corpus(tmp_path)
    config["seeds"] = [10, 1000]
    with pytest.raises(T.TrainError, match="seed partition"):
        T.build_context(config)


def test_build_context_refuses_an_output_on_the_legacy_trees(tmp_path):
    v420_data, config = _corpus(tmp_path)
    config["checkpoint_dir"] = str(v420_data / ".tmp_v410_arms" / "ckpt")
    with pytest.raises(T.TrainError, match="legacy"):
        T.build_context(config)


# ---------------------------------------------------------------------------
# the stream
# ---------------------------------------------------------------------------
def test_select_spread_rows_only_uses_the_pool_and_is_unique(tmp_path):
    shards = _load(tmp_path, _corpus(tmp_path)[1])
    split = D.split_rows(shards)
    selected = D.select_spread_rows(split.train, 4)
    assert len(selected) == 4
    assert len(set(selected)) == 4
    assert set(selected).issubset(set(split.train))
    assert set(selected).isdisjoint(set(split.holdout))


def test_select_spread_rows_refuses_more_rows_than_the_pool(tmp_path):
    shards = _load(tmp_path, _corpus(tmp_path)[1])
    split = D.split_rows(shards)
    with pytest.raises(D.DiagnosticsError, match="only offers"):
        D.select_spread_rows(split.train, split.train_slots + 1)


def test_the_training_stream_never_yields_a_holdout_row(tmp_path):
    config = _corpus(tmp_path)[1]
    shards = _load(tmp_path, config)
    split = D.split_rows(shards)
    stream = T.SlotStream(shards, split.train, batch_size=4, seed=0,
                          target_kind=DS.TARGET_EXECUTED)
    seen: set[tuple[int, int]] = set()
    for step in range(stream.steps_per_epoch):
        rows = stream.rows_of(step)
        assert set(rows).isdisjoint(set(split.holdout))
        seen.update(rows)
    assert seen == set(split.train)


def test_the_stream_is_deterministic_in_the_step(tmp_path):
    config = _corpus(tmp_path)[1]
    shards = _load(tmp_path, config)
    split = D.split_rows(shards)
    first = T.SlotStream(shards, split.train, batch_size=4, seed=0,
                         target_kind=DS.TARGET_EXECUTED)
    second = T.SlotStream(shards, split.train, batch_size=4, seed=0,
                          target_kind=DS.TARGET_EXECUTED)
    assert first.rows_of(0) == second.rows_of(0)
    assert first.batch_at(0).keys == second.batch_at(0).keys


def test_the_two_target_columns_produce_different_batches(tmp_path):
    config = _corpus(tmp_path)[1]
    shards = _load(tmp_path, config)
    split = D.split_rows(shards)
    rows = split.train
    executed = B.build_batch(T.batch_rows(shards, rows),
                             target_kind=DS.TARGET_EXECUTED)
    verified = B.build_batch(T.batch_rows(shards, rows),
                             target_kind=DS.TARGET_CHOSEN_VERIFIED)
    differing = 0
    by_key = {(shard.shard_key, int(record["slot_id"])): record
              for shard in shards for record in shard.records}
    for index, key in enumerate(executed.keys):
        record = by_key[key]
        assert int(executed.target[index]) == int(record["executed_cand"])
        assert int(verified.target[index]) == int(record["chosen"])
        if int(executed.target[index]) != int(verified.target[index]):
            differing += 1
    assert differing > 0, "the fixture must contain slots where the columns differ"


# ---------------------------------------------------------------------------
# the proper safe set
# ---------------------------------------------------------------------------
def _safe_record(count: int, *, verified: tuple[int, ...] = (), slot_id: int = 0):
    mask = [0] * N_ACTIONS
    for index in verified:
        mask[index] = 1
    assert len(verified) == count
    return {"slot_id": slot_id, "verified_mask": mask, "verified_count": count}


def test_safe_set_metrics_separate_empty_all_and_proper():
    records = [
        _safe_record(0, verified=(), slot_id=0),
        _safe_record(1, verified=(3,), slot_id=1),
        _safe_record(1, verified=(5,), slot_id=2),
        _safe_record(N_ACTIONS, verified=tuple(range(N_ACTIONS)), slot_id=3),
    ]
    metrics = D.safe_set_metrics(records)
    assert metrics["slots"] == 4
    assert metrics["safe_set_empty"] == 1
    assert metrics["safe_set_all"] == 1
    assert metrics["safe_set_proper"] == 2
    assert metrics["proper_rate"] == pytest.approx(0.5)
    assert metrics["verified_count_histogram"] == {"0": 1, "1": 2, "18": 1}


def test_safe_set_hits_only_counts_the_verified_candidates():
    records = [_safe_record(1, verified=(3,)), _safe_record(1, verified=(5,)),
               _safe_record(0, verified=())]
    assert D.safe_set_hits([3, 4, 0], records) == 1
    assert D.safe_set_hits([3, 5, 0], records) == 2
    assert D.safe_set_rate([3, 5, 0], records) == pytest.approx(2 / 3)
    assert D.safe_set_rate([], []) is None


def test_safe_set_refuses_a_wrong_or_missing_mask():
    with pytest.raises(D.DiagnosticsError, match="verified_mask"):
        D.safe_set({"slot_id": 0, "verified_mask": [1, 0, 1]})
    with pytest.raises(D.DiagnosticsError, match="verified_count"):
        D.safe_set({"slot_id": 0, "verified_mask": [1] + [0] * (N_ACTIONS - 1),
                    "verified_count": 2})


def test_layer1_declaration_states_the_cost_error_is_not_available():
    declaration = D.layer1_declaration()
    assert declaration["cost_error"] == "n/a"
    assert "no cost label" in declaration["cost_error_reason"]
    assert declaration["is_g420_2"] is False
    assert declaration["is_generalisation"] is False


# ---------------------------------------------------------------------------
# the checkpoint
# ---------------------------------------------------------------------------
def test_the_checkpoint_payload_matches_the_frozen_loader_schema():
    bc = pytest.importorskip("touhou_rl.v410.student.bc")
    protocol = T.resolve_protocol(T.ARM_A0, {"device": "cpu"})
    model = bc.build_model("B0")
    payload = T.build_checkpoint_payload(
        model, protocol, epochs=41,
        metrics={"train": {"loss": 1.0, "top1": 0.5}, "val": {"loss": 2.0}},
        config_block={"schema": T.SCHEMA_CONFIG},
        budget={"steps": 5000},
        split_block={"train_slots": 10, "holdout_slots": 2},
        dataset_block={"seeds": list(SEEDS)})
    assert payload["schema"] == "v410-wp04-bc-arm-checkpoint/1"
    assert payload["arm"] == "B0"
    assert payload["family"] == "probe"
    assert payload["model_class"] == \
        "touhou_rl.v410.student.diagnostics.ProbeNet"
    assert payload["parameters"] == 731_802
    assert payload["seed"] == 0
    assert payload["epochs"] == 41
    assert payload["last_epoch"] == 41
    assert set(payload["model_config"]) == {
        "play_width", "hud_width", "hist_hidden", "readout", "trunk", "groups"}
    assert payload["v420_arm"] == T.ARM_A0
    assert payload["v420_target"] == DS.TARGET_EXECUTED
    assert set(payload["metrics"]) >= {"train", "val"}
    # the state dict loads strictly back into the same parameter space
    fresh = bc.build_model("B0")
    fresh.load_state_dict(payload["state_dict"], strict=True)
    assert bc.parameters_count(fresh) == 731_802


# ---------------------------------------------------------------------------
# the end-to-end tiny run
# ---------------------------------------------------------------------------
def test_train_a0_runs_end_to_end_and_its_checkpoints_load_back(tmp_path):
    v420_data, config = _corpus(tmp_path)
    report, exit_code = T.train_a0(config, out=v420_data / "train.json",
                                   log=lambda message: None)
    assert exit_code == T.EXIT_OK
    assert (v420_data / "train.json").is_file()
    assert set(report["arms"]) == {T.ARM_A0, T.ARM_A0V}
    assert report["arms"][T.ARM_A0]["target"] == DS.TARGET_EXECUTED
    assert report["arms"][T.ARM_A0V]["target"] == DS.TARGET_CHOSEN_VERIFIED

    # the holdout is measured, never trained on
    assert report["split"]["holdout_slots"] == 2 * (ROWS_PER_SHARD // HOLDOUT_STRIDE)
    for arm, payload in report["arms"].items():
        assert payload["train_rows"] == report["split"]["train_slots"]
        assert payload["holdout_rows"] == report["split"]["holdout_slots"]
        assert payload["epochs"] >= 1
        assert payload["throughput"]["steps"] == 2
        assert payload["final"]["train"]["samples"] == report["split"]["train_slots"]
        assert payload["final"]["holdout"]["samples"] == report["split"]["holdout_slots"]
        # the frozen loader read the file back and reproduced the logits
        assert payload["load_back"]["loaded"] is True
        assert payload["load_back"]["arm"] == "B0"
        assert payload["load_back"]["parameters"] == 731_802
        assert payload["load_back"]["parameters_match_pin"] is True
        assert payload["load_back"]["logit_max_abs_diff"] == 0.0
        assert payload["checkpoint"]["v420_arm"] == arm
        assert len(payload["checkpoint"]["sha256"]) == 64

    # two arms, two files, two different identities
    a0 = report["arms"][T.ARM_A0]["checkpoint"]
    a0v = report["arms"][T.ARM_A0V]["checkpoint"]
    assert a0["path"] != a0v["path"]
    assert a0["sha256"] != a0v["sha256"]
    assert "a0_seed0" in Path(a0["path"]).name
    assert "a0v_seed0" in Path(a0v["path"]).name

    # the report says out loud that this is not G420-2
    assert report["g420_2"]["status"] == "not_passed"
    assert report["g420_2"]["a2_status"] == "not_built"
    assert report["layer1"]["declaration"]["cost_error"] == "n/a"
    assert set(report["layer1"]["arms"]) == {T.ARM_A0, T.ARM_A0V}
    for arm, payload in report["layer1"]["arms"].items():
        assert payload["cost_error"] is None
        assert payload["curve"][0]["step"] == 0
        assert payload["curve"][-1]["step"] == 2
        assert 0.0 <= payload["final"]["proper_safe_set_rate"] <= 1.0
        assert payload["holdout_metrics"]["samples"] == report["split"]["holdout_slots"]


def test_the_dry_run_does_not_train_or_write(tmp_path):
    v420_data, config = _corpus(tmp_path)
    payload = T.dry_run_payload(config)
    assert payload["mode"] == "dry-run"
    assert payload["executed"] is False
    assert payload["exit_code"] == T.EXIT_OK
    assert [entry["arm"] for entry in payload["planned_arms"]] == [
        T.ARM_A0, T.ARM_A0V]
    assert not (v420_data / "T04" / "checkpoints").exists()
    assert payload["split"]["holdout_fraction"] == pytest.approx(0.2)
