"""WP04.2 tests — the formal four-arm BC matrix on synthetic D410-S1 fixtures.

The real WP04.2 matrix reads the 20 real D410-S1 shards (46,397 train rows /
9,874 val rows), trains B0/B1/B2/B3 x seeds 0/1/2 for 20 epochs on the GPU and
writes ``Document/Update/Alpha/v4.1.0/evidence/WP04/arms.json``.  Everything
here is synthetic, tiny and CPU-only, and pins the parts that could silently
produce a flattering or incomparable number:

* the **arm matrix** (B0 = 731,802-parameter ProbeNet, B1 = B0 + 129-parameter
  bomb head, B2 = the canonical 2.6 M spatial student without aux heads =
  2,600,951, B3 = B2 + a 513-parameter binary bomb head = 2,601,464),
* the **WP04.1 boundary** (``bc.arm_spec`` / ``bc.build_model`` / ``--arm`` still
  refuse B2/B3; the four-arm matrix has its own accessor),
* the **four-arm pre-registration** (``configs/v410/bc_s1_arms.json``: chosen
  one-hot CE, soft_target false, unknown not a negative, train 1-14 / val 15-17 /
  test 18-20, 20 epochs, batch 128, 363 steps/epoch, AdamW 3e-4 / wd 1e-4 /
  clip 5, seeds 0/1/2, 12 runs) and that tampering with any of it is refused,
* the **spatial adapter** (canonical encoder/trunk/readout kept, value head
  always removed, B2 has no bomb head, B3 has a 513-parameter binary one, the
  perception heads stay in the parameter count but receive no gradient),
* ``train_run`` end to end on CPU (fixed steps, train/val separated, real
  samples_seen, checkpoint schema/parameters, gradient coverage, run JSON),
* ``run_matrix`` (one run JSON + a manifest per cell, failures recorded with the
  real exit code and the matrix continuing, resume reusing a finished cell) and
  ``assemble_arms`` (nothing invented: missing cells reported, deltas computed
  from real run JSONs, exit codes copied from the manifest, duplicate/different
  split rejected), plus the CLI paths.

No test launches the game, reads a real shard, trains a formal arm or writes
outside pytest's ``tmp_path``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from touhou_rl.v410.student import bc
from touhou_rl.v410.student import s1_data

PLAY = s1_data.PLAY_SHAPE
HUD = s1_data.HUD_SHAPE
HIST = s1_data.ACT_HIST_SHAPE
N = s1_data.N_ACTIONS
ROOT = Path(__file__).resolve().parents[1]
ARMS_CONFIG = ROOT / "configs" / "v410" / "bc_s1_arms.json"
ARM_CONFIG = ROOT / "configs" / "v410" / "bc_s1_arm.json"


# ---------------------------------------------------------------------------
# synthetic D410-S1 fixtures
# ---------------------------------------------------------------------------
def label_payload(*, chosen: int, bomb: int = 0,
                  verified: tuple[int, ...] | None = None) -> dict:
    """One calibrated ``labels_v410.jsonl`` row (same shape as WP04.1's fixture)."""

    verified = ((chosen,) if chosen >= 0 else ()) if verified is None else tuple(verified)
    scores = [100.0] * N
    if chosen >= 0:
        scores[chosen] = 106.0
    query = ["unknown"] * N
    for action in verified:
        query[action] = "verified"
    entries = [{"first_action": action,
                "survival_status": s1_data.S_ALIVE, "died": False}
               for action in verified]
    return {
        "schema": "v410-teacher-label-calibrated/1",
        "kind": "label",
        "decision": 0,
        "frame": 4,
        "query_status": query,
        "verified": entries,
        "survival_status": sorted({entry["survival_status"] for entry in entries}),
        "survival_counts": {
            "verified_alive": len(entries),
            "verified_dead": 0,
            "unknown": sum(1 for status in query if status == "unknown"),
        },
        "raw_geo_score": scores,
        "chosen_plan": ({"first_action": chosen, "verified": True, "score": 105.0}
                        if chosen >= 0 else None),
        "bomb": bomb,
    }


def write_planes(root: Path, *, decisions: int, action_of: list[int]) -> Path:
    obs = root / "obs"
    obs.mkdir(parents=True, exist_ok=True)
    play = np.full((decisions, *PLAY), 214, dtype=np.uint8)
    hud = np.full((decisions, *HUD), 214, dtype=np.uint8)
    hud[:, :8, :] = 240
    history = np.zeros((decisions, *HIST), dtype=np.uint8)
    for index in range(decisions):
        column = 4 + 4 * int(action_of[index])
        play[index, :, 96, column:column + 3] = 247
        play[index, :, 20, 10] = 230
        history[index, :, int(action_of[index])] = 1
    np.save(obs / s1_data.PLAY_FILE, play)
    np.save(obs / s1_data.HUD_FILE, hud)
    np.save(obs / s1_data.ACT_HIST_FILE, history)
    return obs


def write_labels(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return path


def build_repo(root: Path, *, decisions: int = 6,
               seeds: tuple[int, ...] = tuple(range(1, 21))) -> dict:
    """A 20-seed synthetic D410-S1 tree plus its WP03-style audit JSON."""

    root = Path(root)
    entries = []
    for seed in seeds:
        shard = f"shard-seed{seed}"
        chosen = [(seed * 3 + row) % N for row in range(decisions)]
        obs = write_planes(root / shard, decisions=decisions, action_of=chosen)
        rows = [label_payload(chosen=chosen[row]) for row in range(decisions)]
        labels = write_labels(root / shard / "labels_v410.jsonl", rows)
        entries.append({
            "shard": shard, "seed": seed, "stage": 0, "seed_class": "train",
            "decisions": decisions,
            "obs": {"play96x112": {"file": str(obs / s1_data.PLAY_FILE)}},
            "calibrated_labels": {"path": str(labels), "rows": decisions},
        })
    audit = root / "audit.json"
    audit.write_text(json.dumps({
        "schema": "v410-s1-merge-audit/1", "passed": True, "status": "passed",
        "total_decisions": decisions * len(seeds), "shard_count": len(seeds),
        "unique_seeds": len(seeds), "shards": entries,
    }), encoding="utf-8")
    return {"root": root, "audit": audit, "entries": entries,
            "decisions": decisions, "seeds": seeds}


@pytest.fixture()
def repo(tmp_path: Path) -> dict:
    return build_repo(tmp_path / "repo")


def loaders_of(repo: dict, split=("train", "val"), **kwargs) -> dict:
    kwargs.setdefault("rows_per_shard", 2)
    return bc.make_loaders(repo["audit"], split, repo_root=repo["root"], **kwargs)


def tiny_run(repo: dict, tmp_path: Path, arm: str = "B0", seed: int = 0,
             **kwargs) -> dict:
    """One CPU epoch on a 2-rows-per-shard slice of the synthetic tree."""

    defaults = dict(audit_path=repo["audit"], repo_root=repo["root"],
                    config_path=ARMS_CONFIG, device="cpu", batch_size=4,
                    eval_batch_size=8, rows_per_shard=2, epochs=1,
                    workdir=tmp_path / "work",
                    out=tmp_path / f"{arm.lower()}_s{seed}.json")
    defaults.update(kwargs)
    out = defaults.pop("out")
    return bc.train_run(arm, seed, workdir=defaults.pop("workdir"),
                        out=out, **defaults), out


# ---------------------------------------------------------------------------
# arm matrix and model space
# ---------------------------------------------------------------------------
def test_the_matrix_is_the_pre_registered_four_arms() -> None:
    assert bc.ARM_NAMES == ("B0", "B1", "B2", "B3")
    assert sorted(bc.FORMAL_ARMS) == ["B0", "B1", "B2", "B3"]
    expected = {"B0": (731_802, False, 0.0, "probe"),
                "B1": (731_931, True, 0.5, "probe"),
                "B2": (2_600_951, False, 0.0, "spatial"),
                "B3": (2_601_464, True, 0.5, "spatial")}
    for arm, (parameters, bomb_head, weight, family) in expected.items():
        spec = bc.formal_arm_spec(arm)
        assert spec.name == arm
        assert spec.family == family
        assert spec.parameters == parameters
        assert spec.bomb_head is bomb_head
        assert spec.bomb_aux_weight == pytest.approx(weight)
        assert bc.formal_arm_spec(arm.lower()) is spec


def test_b0_and_b1_are_exactly_the_wp041_networks() -> None:
    b0 = bc.build_formal_model("B0")
    b1 = bc.build_formal_model("B1")
    assert type(b0) is bc.ProbeNet and type(b1) is bc.BombAuxNet
    assert bc.parameters_count(b0) == 731_802
    assert bc.parameters_count(b1) == 731_931
    assert bc.parameters_count(b1) - bc.parameters_count(b0) == 129
    assert bc.has_bomb_head(b0) is False and bc.has_bomb_head(b1) is True
    assert not hasattr(bc.build_formal_model("B2"), "bomb_head")
    # the WP04.1 builder and the four-arm builder agree bit for bit (same seed)
    torch.manual_seed(7)
    reference = bc.build_model("B0")
    torch.manual_seed(7)
    formal = bc.build_formal_model("B0")
    assert set(reference.state_dict()) == set(formal.state_dict())
    for key, value in reference.state_dict().items():
        assert torch.equal(value, formal.state_dict()[key])


def test_the_spatial_base_is_the_canonical_v400_model() -> None:
    base = bc.spatial_base()
    assert bc.parameters_count(base) == bc.SPATIAL_BASE_PARAMETERS == 2_602_490
    assert hasattr(base, "bomb_head") and hasattr(base, "value_head")
    assert base.config()["arch"] == "v3"
    assert base.config()["trunk"] == 512
    assert base.config()["play_spatial_shape"] == [14, 12]


def test_b2_is_the_spatial_adapter_without_aux_heads() -> None:
    b2 = bc.build_formal_model("B2")
    assert isinstance(b2, bc.SpatialBombNet)
    assert bc.parameters_count(b2) == 2_600_951
    assert bc.has_bomb_head(b2) is False
    names = dict(b2.named_parameters())
    assert not any(name.endswith("bomb_head.weight") for name in names)
    assert not any("value_head" in name for name in names)
    # the canonical policy path is untouched
    assert "base.move_head.weight" in names
    assert "base.readout.linear.1.weight" in names
    assert "base.trunk.0.weight" in names
    low, high = bc.SPATIAL_PARAMETER_BAND
    assert low <= bc.parameters_count(b2) <= high


def test_b3_is_b2_plus_a_513_parameter_binary_bomb_head() -> None:
    b2 = bc.build_formal_model("B2")
    b3 = bc.build_formal_model("B3")
    assert bc.parameters_count(b3) - bc.parameters_count(b2) == 513
    assert bc.parameters_count(b3) == 2_601_464
    assert isinstance(b3.base.bomb_head, torch.nn.Linear)
    assert b3.base.bomb_head.in_features == 512
    assert b3.base.bomb_head.out_features == 1
    assert bc.parameters_count(b3.base.bomb_head) == bc.SPATIAL_BOMB_HEAD_PARAMETERS
    assert bc.has_bomb_head(b3) is True
    # every non-head parameter is shared by the two arms
    shared = set(b2.state_dict()) & set(b3.state_dict())
    assert "base.bomb_head.weight" not in shared
    for key in shared:
        assert b2.state_dict()[key].shape == b3.state_dict()[key].shape


def test_the_spatial_arms_stay_inside_the_parameter_band() -> None:
    for arm in ("B2", "B3"):
        count = bc.parameters_count(bc.build_formal_model(arm))
        low, high = bc.SPATIAL_PARAMETER_BAND
        assert low <= count <= high, f"{arm} left the 2-6 M band"


def test_gradient_coverage_names_the_untrained_perception_heads(repo: dict) -> None:
    loaders = loaders_of(repo)
    device = torch.device("cpu")
    b0 = bc._gradient_coverage(bc.FORMAL_ARMS["B0"], loaders["train"],
                               device=device, batch_size=4)
    assert b0["parameters_total"] == 731_802
    assert b0["parameters_with_nonzero_grad"] >= int(731_802 * 0.99)
    b2 = bc._gradient_coverage(bc.FORMAL_ARMS["B2"], loaders["train"],
                               device=device, batch_size=4)
    perception = bc.parameters_count(bc.build_formal_model("B2").base.perception)
    assert perception == 25_557
    assert b2["parameters_total"] == 2_600_951
    assert (b2["parameters_with_nonzero_grad"] + perception
            == b2["parameters_total"])
    b3 = bc._gradient_coverage(bc.FORMAL_ARMS["B3"], loaders["train"],
                               device=device, batch_size=4)
    assert (b3["parameters_with_nonzero_grad"] + perception
            == b3["parameters_total"])


def test_the_wp041_arm_layer_still_refuses_b2_and_b3() -> None:
    for arm in ("B2", "B3"):
        with pytest.raises(bc.UnsupportedArmError):
            bc.arm_spec(arm)
        with pytest.raises(bc.UnsupportedArmError):
            bc.build_model(arm)
        assert bc.formal_arm_spec(arm).name == arm
    for bad in ("B9", "", "b4", "B0 "):
        if bad == "B0 ":
            continue
        with pytest.raises(bc.BCError):
            bc.formal_arm_spec(bad)


def test_forward_contract_of_all_four_arms() -> None:
    play = torch.rand(3, *PLAY)
    hud = torch.rand(3, 1, *HUD)
    hist = torch.rand(3, HIST[0] * HIST[1])
    tensors = {"play": play, "hud": hud, "act_hist": hist}
    for arm in bc.ARM_NAMES:
        torch.manual_seed(0)
        model = bc.build_formal_model(arm).eval()
        with torch.no_grad():
            logits, bomb = bc.forward_logits(model, tensors)
        assert tuple(logits.shape) == (3, N), arm
        if arm in ("B1", "B3"):
            assert bomb is not None and tuple(bomb.shape) == (3,), arm
        else:
            assert bomb is None, arm
        assert tuple(model(play, hud, hist).shape) == (3, N), arm


def test_spatial_forward_rejects_wrong_plane_shapes() -> None:
    model = bc.build_formal_model("B3")
    with pytest.raises(ValueError):
        model.forward(torch.rand(2, 4, 56, 96), torch.rand(2, 1, *HUD),
                      torch.rand(2, 144))
    # model_v3's HUD encoder accepts (B,56,160) but not a wrong spatial extent
    with pytest.raises(ValueError):
        model.forward(torch.rand(2, *PLAY), torch.rand(2, 1, 28, 160),
                      torch.rand(2, 144))
    with pytest.raises(ValueError):
        model.forward(torch.rand(2, *PLAY), torch.rand(2, 1, *HUD),
                      torch.rand(2, 7))


def test_model_config_of_reads_both_contracts() -> None:
    probe = bc.build_formal_model("B0")
    assert bc.model_config_of(probe)["trunk"] == 128
    spatial = bc.build_formal_model("B3")
    config = bc.model_config_of(spatial)
    assert config["adapter"] == "touhou_rl.v410.student.bc.SpatialBombNet"
    assert config["bomb_head"] is True
    assert config["base"]["arch"] == "v3"


# ---------------------------------------------------------------------------
# four-arm pre-registration
# ---------------------------------------------------------------------------
def test_arms_config_file_still_matches_the_canonical_preregistration() -> None:
    from_file = json.loads(ARMS_CONFIG.read_text(encoding="utf-8"))

    def walk(canonical, documented, path: str = "") -> None:
        for key, value in canonical.items():
            here = f"{path}.{key}" if path else key
            assert key in documented, f"{here} missing from configs/v410/bc_s1_arms.json"
            if isinstance(value, dict):
                walk(value, documented[key], here)
            else:
                assert documented[key] == value, f"{here} drifted in the config file"

    walk(bc.ARMS_PREREGISTRATION, from_file)
    config = bc.load_arms_config(ARMS_CONFIG)
    assert config["schema"] == bc.SCHEMA_ARMS_CONFIG
    assert config["labels"]["bomb_aux_weight"] == {"B0": 0.0, "B1": 0.5,
                                                   "B2": 0.0, "B3": 0.5}
    assert config["labels"]["soft_target"] is False
    assert config["split"]["train_seeds"] == list(range(1, 15))
    assert config["split"]["val_seeds"] == [15, 16, 17]
    assert config["split"]["test_seeds"] == [18, 19, 20]
    assert config["budget"]["epochs"] == 20
    assert config["budget"]["batch_size"] == 128
    assert config["budget"]["steps_per_epoch"] == 363
    assert config["budget"]["seeds"] == [0, 1, 2]
    assert config["budget"]["runs"] == 12
    assert config["budget"]["lr"] == pytest.approx(3e-4)
    assert config["budget"]["weight_decay"] == pytest.approx(1e-4)
    assert config["budget"]["grad_clip"] == pytest.approx(5.0)
    assert config["budget"]["augmentation"] is False
    assert config["model"]["B2"]["parameters"] == 2_600_951
    assert config["model"]["B3"]["parameters"] == 2_601_464


def test_the_step_budget_follows_the_pinned_row_counts() -> None:
    assert bc.EXPECTED_TRAIN_SAMPLES == 46_397
    assert bc.EXPECTED_VAL_SAMPLES == 9_874
    assert math.ceil(bc.EXPECTED_TRAIN_SAMPLES / 128) == 363
    assert bc.EXPECTED_STEPS_PER_EPOCH == 363
    config = bc.canonical_arms_preregistration()
    assert config["budget"]["steps_per_epoch"] == 363
    assert config["budget"]["train_samples"] == bc.EXPECTED_TRAIN_SAMPLES
    assert config["budget"]["val_samples"] == bc.EXPECTED_VAL_SAMPLES


@pytest.mark.parametrize("mutation,message", [
    (lambda c: c["labels"].__setitem__("soft_target", True), "soft_target"),
    (lambda c: c["labels"].__setitem__("unknown_used_as_negative", True), "unknown"),
    (lambda c: c["labels"]["bomb_aux_weight"].__setitem__("B3", 0.25),
     "bomb_aux_weight"),
    (lambda c: c["labels"]["bomb_aux_weight"].__setitem__("B2", 0.5),
     "bomb_aux_weight"),
    (lambda c: c["budget"].__setitem__("epochs", 10), "epochs"),
    (lambda c: c["budget"].__setitem__("batch_size", 64), "batch_size"),
    (lambda c: c["budget"].__setitem__("steps_per_epoch", 300), "steps_per_epoch"),
    (lambda c: c["budget"].__setitem__("seeds", [0, 1, 2, 3]), "seeds"),
    (lambda c: c["budget"].__setitem__("lr", 1e-3), "lr"),
    (lambda c: c["split"].__setitem__("val_seeds", [15, 16]), "val_seeds"),
    (lambda c: c["model"]["B2"].__setitem__("parameters", 731_802),
     "model.B2.parameters"),
    (lambda c: c["model"]["B3"].__setitem__("bomb_head", False), "bomb_head"),
])
def test_arms_config_tampering_is_refused(tmp_path: Path, mutation, message: str) -> None:
    payload = json.loads(ARMS_CONFIG.read_text(encoding="utf-8"))
    mutation(payload)
    path = tmp_path / "tampered_arms.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(bc.BCError, match=message):
        bc.load_arms_config(path)


def test_the_wp041_config_is_not_affected() -> None:
    config = bc.load_arm_config(ARM_CONFIG)
    assert config["schema"] == bc.SCHEMA_CONFIG
    assert config["labels"]["bomb_aux_weight"] == {"B0": 0.0, "B1": 0.5}
    assert config["budget"]["epochs"] == 20
    with pytest.raises(bc.BCError):
        bc.validate_arms_config(config)          # not the four-arm schema


# ---------------------------------------------------------------------------
# train_run (one arm x one seed)
# ---------------------------------------------------------------------------
def test_train_run_b2_records_the_measured_run(repo: dict, tmp_path: Path) -> None:
    report, out = tiny_run(repo, tmp_path, "B2", seed=2)
    train_samples = report["samples"]["train"]
    assert report["schema"] == bc.SCHEMA_ARMS_RUN
    assert report["wp"] == "WP04.2" and report["family"] == "spatial"
    assert report["run_id"] == "B2_s2" and report["arm"] == "B2"
    assert report["seed"] == 2 and report["epochs"] == 1
    assert report["model"]["parameters"] == 2_600_951
    assert report["model"]["bomb_head"] is False
    assert report["model"]["parameter_band"] == list(bc.SPATIAL_PARAMETER_BAND)
    assert report["budget"]["batch_size"] == 4
    assert report["budget"]["steps_per_epoch"] == math.ceil(train_samples / 4)
    assert report["budget"]["steps"] == math.ceil(train_samples / 4)
    assert report["budget"]["samples_seen"] == train_samples
    assert report["split"]["test_split_read"] is False
    assert report["split"]["seeds"]["test"] == [18, 19, 20]
    assert report["samples"]["test"] > 0
    assert report["scope"]["formal_four_arm"] is True
    assert report["scope"]["formal_four_arm_trained"] is False
    assert report["scope"]["game_launched"] is False
    assert report["scope"]["engine_connected"] is False
    assert report["scope"]["test_split_read"] is False
    assert report["gpu"]["cuda"] is False
    assert report["throughput"]["samples_per_second"] > 0.0
    assert report["throughput"]["steps"] == report["budget"]["steps"]
    assert report["val"]["aux"]["bomb_aux_weight"] == 0.0
    assert report["val"]["aux"]["bomb_bce"] == 0.0
    assert report["model"]["gradient_coverage"]["parameters_total"] == 2_600_951
    assert report["grad_norm"]["nan_steps"] == 0
    assert report["label_rule"]["primary_target"] == "chosen_onehot_ce"
    assert report["label_rule"]["unknown_used_as_negative"] is False
    assert any("G410-2" in item for item in report["not_claimed"])
    assert any("engine" in item for item in report["not_claimed"])
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == bc.SCHEMA_ARMS_RUN
    assert 0.0 <= report["val"]["top1"] <= 1.0
    assert 0.0 <= report["val"]["macro_recall"] <= 1.0


def test_train_run_b3_carries_the_bomb_auxiliary(repo: dict, tmp_path: Path) -> None:
    report, _ = tiny_run(repo, tmp_path, "B3", seed=0)
    assert report["model"]["parameters"] == 2_601_464
    assert report["model"]["bomb_head"] is True
    assert report["model"]["bomb_aux_weight"] == 0.5
    assert report["label_rule"]["bomb_aux_weight"] == 0.5
    assert report["val"]["aux"]["bomb_aux_weight"] == 0.5
    assert report["val"]["aux"]["bomb_bce"] > 0.0
    assert report["train"]["bomb_bce"] > 0.0
    assert 0.0 <= report["val"]["aux"]["bomb_accuracy"] <= 1.0
    assert report["val"]["aux"]["bomb_positive_rate"] == 0.0


def test_train_run_b0_is_the_probe_arm(repo: dict, tmp_path: Path) -> None:
    report, _ = tiny_run(repo, tmp_path, "B0", seed=1)
    assert report["family"] == "probe"
    assert report["model"]["parameters"] == 731_802
    assert report["model"]["parameter_band"] is None
    assert report["model"]["bomb_head"] is False
    assert report["model"]["config"]["trunk"] == 128
    assert report["model"]["gradient_coverage"]["parameters_total"] == 731_802


def test_train_run_keeps_train_and_val_separate(repo: dict, tmp_path: Path) -> None:
    report, _ = tiny_run(repo, tmp_path, "B1", seed=0)
    assert report["train"]["samples"] == report["samples"]["train"]
    assert report["val"]["samples"] == report["samples"]["val"]
    assert report["train"]["samples"] != report["val"]["samples"]
    assert len(report["train"]["history"]) == 1
    assert report["val_history"][0]["epoch"] == 1
    assert report["val"]["split"] == "val"
    assert report["train"]["steps"] == report["budget"]["steps_per_epoch"]


def test_train_run_writes_a_checkpoint_with_the_four_arm_schema(repo: dict,
                                                               tmp_path: Path) -> None:
    report, _ = tiny_run(repo, tmp_path, "B3", seed=1)
    checkpoint = report["checkpoint"]
    assert checkpoint is not None
    path = Path(checkpoint["path"])
    assert path.is_file() and path.name == "b3_seed1_last.pt"
    assert checkpoint["in_repo"] is False and len(checkpoint["sha256"]) == 64
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["schema"] == bc.SCHEMA_ARM_CHECKPOINT
    assert payload["wp"] == "WP04.2"
    assert payload["arm"] == "B3" and payload["seed"] == 1
    assert payload["parameters"] == 2_601_464
    assert payload["family"] == "spatial"
    assert set(payload["state_dict"]) == set(bc.build_formal_model("B3").state_dict())
    assert payload["split"]["seeds"]["train"] == list(range(1, 15))
    assert payload["budget"]["steps"] == report["budget"]["steps"]
    assert payload["metrics"]["val"]["top1"] == pytest.approx(report["val"]["top1"])
    assert payload["config"]["schema"] == bc.SCHEMA_ARMS_CONFIG


def test_train_run_fails_closed_on_a_drifted_dataset(repo: dict, tmp_path: Path) -> None:
    with pytest.raises(bc.BCError, match="pins 46397"):
        bc.train_run("B0", 0, 1, audit_path=repo["audit"], repo_root=repo["root"],
                     config_path=ARMS_CONFIG, device="cpu", batch_size=4,
                     eval_batch_size=8, out=tmp_path / "never.json",
                     workdir=tmp_path / "work")
    assert not (tmp_path / "never.json").exists()


def test_train_run_refuses_bad_inputs(repo: dict, tmp_path: Path) -> None:
    with pytest.raises(bc.BCError):
        bc.train_run("B9", 0, 1, audit_path=repo["audit"], repo_root=repo["root"],
                     config_path=ARMS_CONFIG, device="cpu")
    with pytest.raises(bc.BCError, match="epochs"):
        bc.train_run("B0", 0, 0, audit_path=repo["audit"], repo_root=repo["root"],
                     config_path=ARMS_CONFIG, device="cpu", rows_per_shard=1)
    with pytest.raises(bc.BCError, match="missing WP03 audit"):
        bc.train_run("B0", 0, 1, audit_path=tmp_path / "nope.json",
                     repo_root=tmp_path, config_path=ARMS_CONFIG, device="cpu")


# ---------------------------------------------------------------------------
# the matrix and the assembled evidence
# ---------------------------------------------------------------------------
def test_run_matrix_writes_a_manifest_and_one_json_per_cell(repo: dict,
                                                            tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    manifest = bc.run_matrix(
        ["B0", "B3"], [0], epochs=1, audit_path=repo["audit"],
        repo_root=repo["root"], config_path=ARMS_CONFIG, workdir=tmp_path / "work",
        runs_dir=runs, device="cpu", batch_size=4, eval_batch_size=8,
        rows_per_shard=2, log=None)
    assert manifest["schema"] == bc.SCHEMA_ARMS_MANIFEST
    assert manifest["arms"] == ["B0", "B3"] and manifest["seeds"] == [0]
    assert [run["run_id"] for run in manifest["runs"]] == ["B0_s0", "B3_s0"]
    for entry in manifest["runs"]:
        assert entry["status"] == "ok" and entry["exit_code"] == 0
        assert Path(entry["out"]).is_file()
        assert entry["val_top1"] is not None
    assert manifest["partial"] is False and manifest["failed"] == []
    assert (runs / "arms_manifest.json").is_file()
    assert json.loads((runs / "arms_manifest.json").read_text(
        encoding="utf-8"))["schema"] == bc.SCHEMA_ARMS_MANIFEST


def test_run_matrix_records_a_failure_and_continues(repo: dict, tmp_path: Path) -> None:
    original = bc.train_run

    def flaky(arm, seed, *args, **kwargs):
        if arm == "B1" and seed == 0:
            raise bc.BCError("simulated failure for the test")
        return original(arm, seed, *args, **kwargs)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(bc, "train_run", flaky)
    try:
        runs = tmp_path / "runs"
        manifest = bc.run_matrix(
            ["B0", "B1"], [0, 1], epochs=1, audit_path=repo["audit"],
            repo_root=repo["root"], config_path=ARMS_CONFIG,
            workdir=tmp_path / "work", runs_dir=runs, device="cpu",
            batch_size=4, eval_batch_size=8, rows_per_shard=2, log=None)
    finally:
        monkeypatch.undo()
    statuses = {run["run_id"]: (run["status"], run["exit_code"])
                for run in manifest["runs"]}
    assert statuses["B1_s0"] == ("failed", 2)
    assert statuses["B0_s0"] == ("ok", 0)
    assert statuses["B0_s1"] == ("ok", 0)
    assert statuses["B1_s1"] == ("ok", 0)
    assert manifest["failed"] == ["B1_s0"]
    assert manifest["partial"] is True
    failed = [run for run in manifest["runs"] if run["run_id"] == "B1_s0"][0]
    assert "simulated failure" in failed["error"]
    assert not (runs / "B1_s0.json").exists()


def test_run_matrix_resume_reuses_a_finished_cell(repo: dict, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    kwargs = dict(epochs=1, audit_path=repo["audit"], repo_root=repo["root"],
                  config_path=ARMS_CONFIG, workdir=tmp_path / "work",
                  runs_dir=runs, device="cpu", batch_size=4, eval_batch_size=8,
                  rows_per_shard=2, log=None)
    first = bc.run_matrix(["B0"], [0], **kwargs)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(bc, "train_run",
                        lambda *a, **k: pytest.fail("resume retrained a finished cell"))
    try:
        second = bc.run_matrix(["B0"], [0], **kwargs)
    finally:
        monkeypatch.undo()
    assert second["runs"][0]["reused"] is True
    assert second["runs"][0]["status"] == "ok"
    assert second["runs"][0]["out"] == first["runs"][0]["out"]


def test_assemble_arms_reports_missing_cells_and_real_deltas(repo: dict,
                                                             tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    manifest = bc.run_matrix(
        list(bc.ARM_NAMES), [0], epochs=1, audit_path=repo["audit"],
        repo_root=repo["root"], config_path=ARMS_CONFIG, workdir=tmp_path / "work",
        runs_dir=runs, device="cpu", batch_size=4, eval_batch_size=8,
        rows_per_shard=2, log=None)
    paths = [run["out"] for run in manifest["runs"]]
    out = tmp_path / "arms.json"
    evidence = bc.assemble_arms(paths, out, manifest_path=runs / "arms_manifest.json")
    assert evidence["schema"] == bc.SCHEMA_ARMS
    assert evidence["wp"] == "WP04.2"
    assert evidence["budget"]["runs_expected"] == 12
    assert evidence["budget"]["runs_recorded"] == 4
    assert evidence["partial"] is True
    assert len(evidence["missing_runs"]) == 8
    assert "B0_s1" in evidence["missing_runs"]
    for arm in bc.ARM_NAMES:
        entry = evidence["arms"][arm]
        assert entry["status"] == "partial"
        assert entry["runs"] == 1
        assert entry["missing_seeds"] == [1, 2]
        assert entry["parameters"] == bc.FORMAL_ARMS[arm].parameters
        seed = entry["seeds"]["0"]
        assert 0.0 <= seed["val"]["top1"] <= 1.0
        assert "confusion_matrix" in seed["val"]
        assert seed["budget"]["steps"] == math.ceil(seed["train"]["samples"] / 4)
        assert len(seed["val_history"]) == 1
    assert evidence["arms"]["B1"]["family"] == "probe"
    assert evidence["arms"]["B2"]["family"] == "spatial"
    assert evidence["deltas"]["B1_minus_B0"]["per_seed"]["0"]["val_top1"] == pytest.approx(
        evidence["arms"]["B1"]["seeds"]["0"]["val"]["top1"]
        - evidence["arms"]["B0"]["seeds"]["0"]["val"]["top1"])
    assert "B3_minus_B2" in evidence["deltas"]
    assert evidence["checks"]["same_split"] is True
    assert evidence["checks"]["same_epochs"] is True
    assert evidence["checks"]["same_steps_per_epoch"] is True
    assert evidence["checks"]["test_split_read"] is False
    assert evidence["checks"]["formal_four_arm_trained"] is False   # partial
    assert evidence["checks"]["parameter_band_ok"] == {"B2": True, "B3": True}
    assert evidence["bomb_label"]["positive_rows_seen"] == 0
    assert evidence["split_seeds"]["test"] == [18, 19, 20]
    assert all(run["exit_code"] == 0 for run in evidence["runs"])
    assert any("G410-2" in item for item in evidence["not_claimed"])
    assert any("final student" in item for item in evidence["not_claimed"])
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == bc.SCHEMA_ARMS


def test_assemble_arms_rejects_a_bad_input(tmp_path: Path) -> None:
    wp041 = tmp_path / "a.json"
    wp041.write_text(json.dumps({"schema": "v410-wp04-bc-run/1", "arm": "B0",
                                 "seed": 0}), encoding="utf-8")
    with pytest.raises(bc.BCError, match="schema"):
        bc.assemble_arms([wp041])           # a WP04.1 run JSON is not four-arm evidence
    truncated = tmp_path / "b.json"
    truncated.write_text(json.dumps({"schema": bc.SCHEMA_ARMS_RUN, "run_id": "B0_s0",
                                     "arm": "B0", "seed": 0}), encoding="utf-8")
    with pytest.raises(bc.BCError, match="missing"):
        bc.assemble_arms([truncated])       # never fills in a missing number
    wrong = tmp_path / "c.json"
    wrong.write_text(json.dumps({"schema": "wrong"}), encoding="utf-8")
    with pytest.raises(bc.BCError, match="schema"):
        bc.assemble_arms([wrong])


def test_assemble_arms_rejects_duplicates_and_a_different_split(repo: dict,
                                                                tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    manifest = bc.run_matrix(
        ["B0"], [0], epochs=1, audit_path=repo["audit"], repo_root=repo["root"],
        config_path=ARMS_CONFIG, workdir=tmp_path / "work", runs_dir=runs,
        device="cpu", batch_size=4, eval_batch_size=8, rows_per_shard=2, log=None)
    path = Path(manifest["runs"][0]["out"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(bc.BCError, match="duplicate"):
        bc.assemble_arms([path, duplicate])
    other = json.loads(json.dumps(payload))
    other["arm"] = "B1"
    other["split"]["seeds"]["train"] = [1, 2, 3]
    shifted = tmp_path / "shifted.json"
    shifted.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(bc.BCError, match="split seeds differ"):
        bc.assemble_arms([path, shifted])


def test_assemble_arms_copies_the_manifest_exit_codes(repo: dict,
                                                      tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    manifest = bc.run_matrix(
        ["B0"], [0], epochs=1, audit_path=repo["audit"], repo_root=repo["root"],
        config_path=ARMS_CONFIG, workdir=tmp_path / "work", runs_dir=runs,
        device="cpu", batch_size=4, eval_batch_size=8, rows_per_shard=2, log=None)
    path = manifest["runs"][0]["out"]
    # a manifest that records a non-zero exit code must never look like a pass
    payload = json.loads((runs / "arms_manifest.json").read_text(encoding="utf-8"))
    payload["runs"][0]["exit_code"] = 1
    payload["runs"][0]["status"] = "failed"
    (runs / "arms_manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    evidence = bc.assemble_arms([path], manifest_path=runs / "arms_manifest.json")
    assert evidence["runs"][0]["exit_code"] == 1
    assert evidence["failed_runs"]["B0_s0"]["exit_code"] == 1
    assert evidence["partial"] is True
    assert evidence["checks"]["formal_four_arm_trained"] is False


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def test_cli_matrix_and_assemble_arms_paths(repo: dict, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    code = bc.main([
        "--arms", "B0", "B2", "--seeds", "1", "--epochs", "1",
        "--audit", str(repo["audit"]), "--repo-root", str(repo["root"]),
        "--arms-config", str(ARMS_CONFIG), "--device", "cpu",
        "--batch-size", "4", "--eval-batch-size", "8", "--rows-per-shard", "2",
        "--workdir", str(tmp_path / "work"), "--runs-dir", str(runs)])
    assert code == 0
    produced = sorted(path.name for path in runs.glob("*_s1.json"))
    assert produced == ["B0_s1.json", "B2_s1.json"]
    manifest = json.loads((runs / "arms_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == bc.SCHEMA_ARMS_MANIFEST
    out = tmp_path / "arms.json"
    code = bc.main(["--assemble-arms", str(runs / "B0_s1.json"),
                    str(runs / "B2_s1.json"), "--out", str(out)])
    assert code == 0
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert evidence["schema"] == bc.SCHEMA_ARMS
    assert evidence["budget"]["runs_recorded"] == 2
    assert evidence["partial"] is True


def test_cli_still_refuses_b2_through_the_wp041_path() -> None:
    assert bc.main(["--arm", "B2"]) == 2
    assert bc.main(["--arms", "B9"]) == 2


def test_headline_summarises_the_assembled_arms(repo: dict, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    manifest = bc.run_matrix(
        ["B0", "B2"], [0], epochs=1, audit_path=repo["audit"],
        repo_root=repo["root"], config_path=ARMS_CONFIG, workdir=tmp_path / "work",
        runs_dir=runs, device="cpu", batch_size=4, eval_batch_size=8,
        rows_per_shard=2, log=None)
    evidence = bc.assemble_arms([run["out"] for run in manifest["runs"]])
    text = bc.headline(evidence)
    assert bc.SCHEMA_ARMS in text
    assert "B0 (731802 params" in text
    assert "B2 (2600951 params" in text
    assert "B1: missing" in text
    assert "test never read" in text
