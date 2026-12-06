"""WP01.1a parity tests: real D1 rows, CPU/GPU forward parity, fail-closed input.

The tests never launch the game, never train and never collect data.  They load
the frozen ``v3-bc1`` checkpoint and rows 0..3 of one real D1 shard.

Run with::

    $env:PYTHONPATH='D:\\WorkShop\\Touhou_RL'
    python -m pytest -p no:cacheprovider --basetemp .tmp_v410_wp011_pytest -q \
        tests/test_v410_parity.py

When CUDA is absent the two CPU/GPU tests are skipped with an explicit reason;
the skip contract itself is still tested (a skip must never claim a pass).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from touhou_rl.v410 import parity
from touhou_rl.v410.adapters import encode_observation

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO_ROOT / ".tmp_v400_p3v3" / "checkpoint-v3-bc1.pt"
CHECKPOINT_SHA = "47308386756f1997ac63d97cdb9a9699fffe502a50fb4722d16123de0325a404"
OBS_DIR = (
    REPO_ROOT
    / ".tmp_v400_d1"
    / "d1"
    / "shards"
    / "d1-s0d1-n3371-seed1-shard"
    / "obs"
)
ROWS = (0, 1, 2, 3)
BATCH = len(ROWS)
CUDA_AVAILABLE = torch.cuda.is_available()
SKIP_CUDA = "CUDA is not available; CPU/GPU parity was skipped and no pass is claimed"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def checkpoint() -> Path:
    if not CHECKPOINT.is_file():
        pytest.skip(f"missing WP01.1a checkpoint fixture: {CHECKPOINT}")
    return CHECKPOINT


@pytest.fixture(scope="module")
def rows() -> dict[str, np.ndarray]:
    if not OBS_DIR.is_dir():
        pytest.skip(f"missing WP01.1a D1 shard fixture: {OBS_DIR}")
    return parity.load_obs_rows(OBS_DIR, ROWS)


@pytest.fixture(scope="module")
def cpu_model(checkpoint: Path):
    return parity.load_v3(checkpoint, "cpu")


def _hashes(arrays: dict[str, np.ndarray]) -> dict[str, str]:
    return {
        key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        for key, value in arrays.items()
    }


def _batch(rows: dict[str, np.ndarray], size: int = BATCH) -> dict[str, np.ndarray]:
    return parity.build_batch(
        rows["play"][:size], rows["hud"][:size], rows["act_hist"][:size]
    )


# ---------------------------------------------------------------------------
# checkpoint / model loading
# ---------------------------------------------------------------------------
def test_checkpoint_sha_is_the_expected_one(checkpoint: Path) -> None:
    assert parity.sha256_file(checkpoint) == CHECKPOINT_SHA


def test_load_v3_is_eval_and_frozen(cpu_model) -> None:
    model, meta = cpu_model
    assert meta["schema"] == "v400-student-checkpoint-3"
    assert meta["arch"] == "v3"
    assert meta["obs_spec_version"]
    assert meta["parameters"] == model.n_parameters()
    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert {str(parameter.device) for parameter in model.parameters()} == {"cpu"}


@pytest.mark.parametrize(
    ("name", "writer", "match"),
    [
        ("missing", None, "does not exist"),
        ("empty", lambda path: path.write_bytes(b""), "empty"),
        (
            "garbage",
            lambda path: path.write_bytes(b"definitely not a torch checkpoint"),
            "cannot load",
        ),
        (
            "wrong_schema",
            lambda path: torch.save(
                {"schema": "not-a-v3-checkpoint", "arch": "v3"}, path
            ),
            "cannot load",
        ),
    ],
)
def test_load_v3_rejects_bad_checkpoints(tmp_path, name, writer, match) -> None:
    path = tmp_path / f"{name}.pt"
    if writer is not None:
        writer(path)
    with pytest.raises(parity.ParityError, match=match):
        parity.load_v3(path, "cpu")


def test_load_v3_rejects_unknown_device(checkpoint: Path) -> None:
    with pytest.raises(parity.ParityError, match="device"):
        parity.load_v3(checkpoint, "tpu")


# ---------------------------------------------------------------------------
# adapter byte-exactness on the real D1 rows
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("row", ROWS)
def test_real_d1_row_adapter_is_byte_exact(rows, row: int) -> None:
    play = rows["play"][row].copy()
    hud = rows["hud"][row].copy()
    act_hist = rows["act_hist"][row].copy()
    assert play.dtype == np.uint8 and play.shape == (4, 112, 96)
    assert int(play.max()) > int(play.min())  # a real, non-constant frame stack
    before = {"play": play.tobytes(), "hud": hud.tobytes(),
              "act_hist": act_hist.tobytes()}

    observation = encode_observation(play, hud, act_hist)

    assert observation["play"].dtype == np.uint8
    assert observation["play"].tobytes() == before["play"]
    assert observation["hud"].tobytes() == before["hud"]
    assert observation["act_hist"].tobytes() == before["act_hist"]

    reference = play.astype(np.float32) / 255.0
    assert observation["play_norm"].dtype == np.float32
    assert np.array_equal(observation["play_norm"], reference)
    assert observation["play_norm"].tobytes() == reference.tobytes()

    # the adapter never writes back into its inputs
    assert play.tobytes() == before["play"]
    assert hud.tobytes() == before["hud"]
    assert act_hist.tobytes() == before["act_hist"]


def test_build_batch_matches_per_row_adapter(rows) -> None:
    batch = _batch(rows)
    assert set(batch) == {"play", "play_norm", "hud", "act_hist"}
    for index in range(BATCH):
        expected = encode_observation(
            rows["play"][index], rows["hud"][index], rows["act_hist"][index]
        )
        for key in ("play", "play_norm", "hud", "act_hist"):
            assert batch[key].shape == (BATCH,) + expected[key].shape
            assert batch[key].dtype == expected[key].dtype
            assert np.array_equal(batch[key][index], expected[key])

    # the unbatched form is accepted as B=1 and produces the same row
    single = parity.build_batch(rows["play"][0], rows["hud"][0], rows["act_hist"][0])
    for key in ("play", "play_norm", "hud", "act_hist"):
        assert single[key].shape[0] == 1
        assert np.array_equal(single[key][0], batch[key][0])


# ---------------------------------------------------------------------------
# offline vs online (CPU)
# ---------------------------------------------------------------------------
def test_offline_vs_online_cpu_batch4(checkpoint: Path, rows) -> None:
    report = parity.offline_vs_online(checkpoint, rows)
    assert report["device"] == "cpu"
    assert report["batch_size"] == BATCH
    assert report["online_batch_size"] == 1
    assert report["tolerance"] == parity.CPU_LOGIT_TOL
    assert report["max_abs"] <= parity.CPU_LOGIT_TOL, report["max_abs_per_row"]
    assert report["argmax_all_equal"] is True
    assert report["argmax_match"] == BATCH
    assert report["play_uint8_equal"] is True
    assert report["play_norm_exact"] is True
    assert report["inputs_unchanged"] is True
    assert report["passed"] is True


def test_offline_vs_online_cpu_batch1(checkpoint: Path, rows) -> None:
    one = {key: value[:1] for key, value in rows.items()}
    report = parity.offline_vs_online(checkpoint, one)
    assert report["batch_size"] == 1
    assert report["max_abs"] <= parity.CPU_LOGIT_TOL
    assert report["argmax_match"] == 1
    assert report["argmax_all_equal"] is True
    assert report["play_uint8_equal"] is True
    assert report["passed"] is True


def test_offline_vs_online_rejects_bad_arrays(checkpoint: Path, rows) -> None:
    with pytest.raises(parity.ParityError, match="missing keys"):
        parity.offline_vs_online(checkpoint, {"play": rows["play"]})
    broken = {
        "play": rows["play"][:, :, :, :95],
        "hud": rows["hud"],
        "act_hist": rows["act_hist"],
    }
    with pytest.raises(parity.ParityError, match="play"):
        parity.offline_vs_online(checkpoint, broken)


def test_offline_vs_online_does_not_mutate_inputs(checkpoint: Path, rows) -> None:
    arrays = {key: value.copy() for key, value in rows.items()}
    before = _hashes(arrays)
    report = parity.offline_vs_online(checkpoint, arrays)
    assert report["inputs_unchanged"] is True
    assert report["input_sha256"] == before
    assert _hashes(arrays) == before


# ---------------------------------------------------------------------------
# CPU vs CUDA
# ---------------------------------------------------------------------------
def test_cpu_gpu_parity_rejects_cpu_device(checkpoint: Path, rows) -> None:
    batch = _batch(rows, 1)
    with pytest.raises(parity.ParityError, match="CUDA device"):
        parity.cpu_gpu_parity(checkpoint, batch, device="cpu")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason=SKIP_CUDA)
def test_cpu_gpu_parity_batch1(checkpoint: Path, rows) -> None:
    report = parity.cpu_gpu_parity(checkpoint, _batch(rows, 1))
    assert report["skipped"] is False
    assert report["batch_size"] == 1
    assert report["tolerance"] == parity.CUDA_LOGIT_TOL
    assert report["max_abs"] <= parity.CUDA_LOGIT_TOL
    assert report["argmax_match"] == 1
    assert report["argmax_all_equal"] is True
    assert report["weights_identical"] is True
    assert report["weights_max_abs_diff"] == 0.0
    assert report["devices_ok"] is True
    assert report["passed"] is True


@pytest.mark.skipif(not CUDA_AVAILABLE, reason=SKIP_CUDA)
def test_cpu_gpu_parity_batch4(checkpoint: Path, rows) -> None:
    report = parity.cpu_gpu_parity(checkpoint, _batch(rows))
    assert report["skipped"] is False
    assert report["batch_size"] == BATCH
    assert report["tolerance"] == parity.CUDA_LOGIT_TOL
    assert report["max_abs"] <= parity.CUDA_LOGIT_TOL
    assert report["argmax_match"] == BATCH
    assert report["argmax_all_equal"] is True
    assert report["weights_identical"] is True
    assert report["weights_max_abs_diff"] == 0.0
    assert report["devices_ok"] is True
    assert report["passed"] is True


def test_cpu_gpu_parity_skips_without_faking_a_pass(
    checkpoint: Path, rows, monkeypatch
) -> None:
    """Without CUDA the check must return a skip, never a pass."""

    monkeypatch.setattr(parity.torch.cuda, "is_available", lambda: False)
    report = parity.cpu_gpu_parity(checkpoint, _batch(rows, 1))
    assert report["skipped"] is True
    assert report["passed"] is False
    assert "cuda" in report["reason"].lower()
    assert "max_abs" not in report


# ---------------------------------------------------------------------------
# fail-closed inputs
# ---------------------------------------------------------------------------
def test_build_batch_rejects_float_play(rows) -> None:
    with pytest.raises(parity.ParityError, match="dtype"):
        parity.build_batch(
            rows["play"].astype(np.float32), rows["hud"], rows["act_hist"]
        )


def test_build_batch_rejects_bad_play_shape(rows) -> None:
    with pytest.raises(parity.ParityError, match="expected shape"):
        parity.build_batch(rows["play"][:, :, :, :95], rows["hud"], rows["act_hist"])


def test_build_batch_rejects_row_mismatch(rows) -> None:
    with pytest.raises(parity.ParityError, match="rows disagree"):
        parity.build_batch(rows["play"], rows["hud"][:2], rows["act_hist"])


def test_build_batch_rejects_empty_batch(rows) -> None:
    empty = np.zeros((0, 4, 112, 96), dtype=np.uint8)
    with pytest.raises(parity.ParityError, match="batch size"):
        parity.build_batch(empty, rows["hud"][:0], rows["act_hist"][:0])


def test_forward_logits_rejects_missing_key(cpu_model, rows) -> None:
    model, _ = cpu_model
    batch = _batch(rows, 1)
    del batch["hud"]
    with pytest.raises(parity.ParityError, match="missing keys"):
        parity.forward_logits(model, batch, "cpu")


def test_forward_logits_rejects_bad_batch_shape(cpu_model, rows) -> None:
    model, _ = cpu_model
    batch = _batch(rows, 1)
    batch["play"] = batch["play"][:, :, :, :95]
    with pytest.raises(parity.ParityError, match="play"):
        parity.forward_logits(model, batch, "cpu")


def test_forward_logits_rejects_model_on_other_device(cpu_model, rows) -> None:
    model, _ = cpu_model
    batch = _batch(rows, 1)
    with pytest.raises(parity.ParityError, match="cuda"):
        parity.forward_logits(model, batch, "cuda")


def test_forward_logits_returns_argmax_and_keeps_batch(cpu_model, rows) -> None:
    model, _ = cpu_model
    batch = _batch(rows)
    before = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
              for key, value in batch.items()}
    result = parity.forward_logits(model, batch, "cpu")
    assert result["move"].shape == (BATCH, 18)
    assert result["move"].dtype == np.float32
    assert result["argmax"].tolist() == result["move"].argmax(axis=1).tolist()
    assert result["argmax"].dtype == np.int64
    assert result["batch_size"] == BATCH
    assert result["device"] == "cpu"
    assert result["parameter_devices"] == ["cpu"]
    assert all(value == "cpu" for value in result["input_devices"].values())
    assert result["input_dtypes"]["play"] == "torch.float32"
    assert result["input_dtypes"]["hud"] == "torch.float32"
    assert result["input_dtypes"]["act_hist"] == "torch.float32"
    after = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
             for key, value in batch.items()}
    assert after == before


# ---------------------------------------------------------------------------
# disk reader / RNN note / report writer
# ---------------------------------------------------------------------------
def test_load_obs_rows_rejects_missing_dir(tmp_path) -> None:
    with pytest.raises(parity.ParityError, match="does not exist"):
        parity.load_obs_rows(tmp_path / "absent")


def test_load_obs_rows_rejects_out_of_range() -> None:
    if not OBS_DIR.is_dir():
        pytest.skip(f"missing WP01.1a D1 shard fixture: {OBS_DIR}")
    with pytest.raises(parity.ParityError, match="out of range"):
        parity.load_obs_rows(OBS_DIR, 10**9)


def test_rnn_state_report_has_no_recurrent_state(cpu_model) -> None:
    model, _ = cpu_model
    report = parity.rnn_state_report(model)
    assert report["present"] is False
    assert report["modules"] == []
    assert "RNN" in report["note"]


def test_write_report_is_utf8_lf_json(tmp_path) -> None:
    payload = {"schema": "test/1", "note": "中文 UTF-8", "value": 1.5,
               "nested": {"passed": True}}
    destination = tmp_path / "deep" / "nested" / "parity.json"
    written = parity.write_report(destination, payload)
    assert written == destination
    raw = destination.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    assert json.loads(raw.decode("utf-8")) == payload


@pytest.mark.parametrize(
    "payload",
    [
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": np.zeros(3)},
        {"value": object()},
    ],
)
def test_write_report_rejects_unserialisable_payload(tmp_path, payload) -> None:
    with pytest.raises(parity.ParityError, match="JSON-serialisable"):
        parity.write_report(tmp_path / "bad.json", payload)


# ---------------------------------------------------------------------------
# full evidence payload
# ---------------------------------------------------------------------------
def test_build_parity_payload_records_every_check(checkpoint: Path) -> None:
    if not OBS_DIR.is_dir():
        pytest.skip(f"missing WP01.1a D1 shard fixture: {OBS_DIR}")
    arrays = parity.load_obs_rows(OBS_DIR, ROWS)
    payload = parity.build_parity_payload(
        checkpoint, arrays, obs_dir=OBS_DIR, rows=ROWS
    )
    json.dumps(payload)  # JSON-safe, no numpy scalars leak in
    assert payload["checkpoint"]["sha256"] == CHECKPOINT_SHA
    assert payload["sample"]["rows"] == list(ROWS)
    assert payload["sample"]["batch_sizes"] == [1, BATCH]
    assert set(payload["checks"]) == {
        "offline_vs_online_batch1",
        "offline_vs_online_batchN",
        "cpu_vs_cuda_batch1",
        "cpu_vs_cuda_batchN",
    }
    assert payload["rnn"]["present"] is False
    assert payload["cuda_skipped"] is (not CUDA_AVAILABLE)
    assert payload["passed"] is CUDA_AVAILABLE
    checks = payload["checks"]
    assert checks["offline_vs_online_batch1"]["passed"] is True
    assert checks["offline_vs_online_batchN"]["passed"] is True
    assert checks["offline_vs_online_batch1"]["max_abs"] <= parity.CPU_LOGIT_TOL
    assert checks["offline_vs_online_batchN"]["max_abs"] <= parity.CPU_LOGIT_TOL
    if CUDA_AVAILABLE:
        assert checks["cpu_vs_cuda_batch1"]["skipped"] is False
        assert checks["cpu_vs_cuda_batchN"]["skipped"] is False
        assert checks["cpu_vs_cuda_batch1"]["max_abs"] <= parity.CUDA_LOGIT_TOL
        assert checks["cpu_vs_cuda_batchN"]["max_abs"] <= parity.CUDA_LOGIT_TOL
        assert checks["cpu_vs_cuda_batch1"]["argmax_match"] == 1
        assert checks["cpu_vs_cuda_batchN"]["argmax_match"] == BATCH
    else:
        assert checks["cpu_vs_cuda_batch1"]["skipped"] is True
        assert checks["cpu_vs_cuda_batchN"]["skipped"] is True
        assert "cuda" in payload["skip_reason"].lower()
