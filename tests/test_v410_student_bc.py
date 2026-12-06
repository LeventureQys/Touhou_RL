"""WP04.1 tests — the minimal BC trainer on synthetic D410-S1 fixtures.

The real WP04.1 smoke reads 46,397 train rows / 9,874 validation rows of real
obs-v3 pixels and writes ``Document/Update/Alpha/v4.1.0/evidence/WP04/bc_smoke.json``.
Everything here is synthetic, tiny and CPU-only, and pins the parts of the
trainer that could silently produce a flattering number:

* the **arm space** (B0 must be the 731,802-parameter diagnostics network, B1 must
  be B0 + the 129-parameter bomb head; B2/B3 are refused),
* the **pre-registration** (``configs/v410/bc_s1_arm.json`` must still say
  ``chosen_onehot_ce`` / ``soft_target: false`` / train 1-14, val 15-17, test 18-20
  / 20 epochs, batch 128, AdamW 3e-4, wd 1e-4, clip 5),
* the **seed split** (whole seeds only, 70/15/15, no shard in two splits, the test
  split never opened),
* the **target alignment** (row -> plane -> chosen one-hot, rows without a chosen
  plan excluded and counted, ``unknown`` never a negative example),
* the **loss** (one-hot CE, B1 = CE + 0.5 * bomb BCE, gradients non-zero and
  finite, clipping respected),
* the **metrics** (top-1, macro recall over present classes, confusion matrix,
  predicted/target action distributions),
* ``train_arm`` end to end on CPU (fixed steps, train/val separated, checkpoint
  fields, run JSON) and the CLI/assemble path.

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
from touhou_rl.v410.student import diagnostics as diag

PLAY = s1_data.PLAY_SHAPE
HUD = s1_data.HUD_SHAPE
HIST = s1_data.ACT_HIST_SHAPE
N = s1_data.N_ACTIONS
ROOT = Path(__file__).resolve().parents[1]
ARM_CONFIG = ROOT / "configs" / "v410" / "bc_s1_arm.json"


# ---------------------------------------------------------------------------
# synthetic D410-S1 fixtures
# ---------------------------------------------------------------------------
def label_payload(*, chosen: int, bomb: int = 0, verified: tuple[int, ...] | None = None,
                  dead: tuple[int, ...] = (), survival: bool = True,
                  scores: list[float] | None = None) -> dict:
    """One calibrated ``labels_v410.jsonl`` row with a controllable structure.

    ``chosen=-1`` writes no ``chosen_plan`` at all, which is the one case the
    trainer has to treat as *no target* (exclude) instead of a class.
    """

    verified = ((chosen,) if chosen >= 0 else ()) if verified is None else tuple(verified)
    if scores is None:
        scores = [100.0] * N
        if chosen >= 0:
            scores[chosen] = 106.0
    query = ["unknown"] * N
    for action in verified:
        query[action] = "verified"
    entries = []
    for action in verified:
        if action in dead:
            status = s1_data.S_DEAD
        else:
            status = s1_data.S_ALIVE if survival else s1_data.S_UNKNOWN
        entries.append({"first_action": action, "survival_status": status,
                        "died": action in dead})
    payload = {
        "schema": "v410-teacher-label-calibrated/1",
        "kind": "label",
        "decision": 0,
        "frame": 4,
        "query_status": query,
        "verified": entries,
        "survival_status": sorted({entry["survival_status"] for entry in entries}),
        "survival_counts": {
            "verified_alive": sum(1 for entry in entries
                                  if entry["survival_status"] == s1_data.S_ALIVE),
            "verified_dead": sum(1 for entry in entries
                                 if entry["survival_status"] == s1_data.S_DEAD),
            "unknown": sum(1 for entry in entries
                           if entry["survival_status"] == s1_data.S_UNKNOWN),
        },
        "raw_geo_score": scores,
        "chosen_plan": ({"first_action": chosen, "verified": True, "score": 105.0}
                        if chosen >= 0 else None),
        "bomb": bomb,
    }
    return payload


def write_planes(root: Path, *, decisions: int, action_of: list[int]) -> Path:
    """Write a minimal obs-v3 shard whose bright marker column encodes the action."""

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


def build_repo(root: Path, *, decisions: int = 6, seeds: tuple[int, ...] = tuple(range(1, 21)),
               payload_of=None) -> dict:
    """A 20-seed synthetic D410-S1 tree plus its WP03-style audit JSON.

    ``payload_of(seed, row) -> dict`` lets a test change the label rule (no
    chosen plan, unverified chosen, dead candidates, bomb positives, ...) while
    keeping the audit valid.
    """

    root = Path(root)
    entries = []
    for seed in seeds:
        shard = f"shard-seed{seed}"
        chosen = [(seed * 3 + row) % N for row in range(decisions)]
        obs = write_planes(root / shard, decisions=decisions, action_of=chosen)
        rows = []
        for row in range(decisions):
            if payload_of is not None:
                rows.append(payload_of(seed, row))
            else:
                rows.append(label_payload(chosen=chosen[row]))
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


def tiny_train(repo: dict, arm: str = "B0", **kwargs) -> dict:
    """One CPU epoch on a 2-rows-per-shard slice of the synthetic tree."""

    defaults = dict(audit_path=repo["audit"], repo_root=repo["root"],
                    config_path=ARM_CONFIG, device="cpu", batch_size=4,
                    eval_batch_size=8, rows_per_shard=2, workdir=None)
    defaults.update(kwargs)
    workdir = defaults.pop("workdir")
    if workdir is None:
        workdir = repo["root"] / "work"
    return bc.train_arm(arm, 0, 1, workdir=workdir, **defaults)


# ---------------------------------------------------------------------------
# arms and model space
# ---------------------------------------------------------------------------
def test_b0_is_the_diagnostics_parameter_space() -> None:
    reference = diag.build_model(diag.DEFAULT_CONFIG["model"])
    model = bc.build_model("B0")
    assert bc.parameters_count(model) == 731_802
    assert bc.parameters_count(model) == reference.parameters_count
    assert isinstance(model, diag.ProbeNet)
    assert not isinstance(model, bc.BombAuxNet)
    assert "bomb_head" not in dict(model.named_modules())
    assert bc.arm_spec("b0").name == "B0"
    assert bc.arm_spec("B0").bomb_aux_weight == 0.0
    assert bc.arm_spec("B0").bomb_head is False


def test_b1_is_b0_plus_the_bomb_head() -> None:
    b0, b1 = bc.build_model("B0"), bc.build_model("B1")
    assert bc.parameters_count(b1) == 731_931
    assert bc.parameters_count(b1) - bc.parameters_count(b0) == 129
    assert isinstance(b1, bc.BombAuxNet)
    assert bc.arm_spec("B1").bomb_aux_weight == 0.5
    assert bc.arm_spec("B1").bomb_head is True
    assert isinstance(b1.bomb_head, torch.nn.Linear)
    assert b1.bomb_head.in_features == 128 and b1.bomb_head.out_features == 1


def test_b1_move_head_is_bitwise_the_b0_network() -> None:
    b0, b1 = bc.build_model("B0"), bc.build_model("B1")
    b1.load_state_dict(b0.state_dict(), strict=False)
    b0.eval()
    b1.eval()
    play = torch.rand(3, *PLAY)
    hud = torch.rand(3, 1, *HUD)
    hist = torch.rand(3, HIST[0] * HIST[1])
    with torch.no_grad():
        logits0 = b0(play, hud, hist)
        logits1, bomb = b1.forward_heads(play, hud, hist)
    assert logits0.shape == (3, N) and bomb.shape == (3,)
    assert torch.equal(logits0, logits1)
    assert torch.equal(b1(play, hud, hist), logits1)


def test_forward_rejects_wrong_plane_shapes() -> None:
    b1 = bc.build_model("B1")
    with pytest.raises(ValueError, match="play batch"):
        b1.forward(torch.rand(2, 4, 56, 96), torch.rand(2, 1, *HUD), torch.rand(2, 144))
    with pytest.raises(ValueError, match="hud batch"):
        b1.forward(torch.rand(2, *PLAY), torch.rand(2, *HUD), torch.rand(2, 144))
    with pytest.raises(ValueError, match="act_hist"):
        b1.forward(torch.rand(2, *PLAY), torch.rand(2, 1, *HUD), torch.rand(2, 7))


@pytest.mark.parametrize("arm", ["B2", "B3", "B9", "", "b4"])
def test_unsupported_arms_are_refused(arm: str) -> None:
    with pytest.raises(bc.UnsupportedArmError):
        bc.arm_spec(arm)
    with pytest.raises(bc.UnsupportedArmError):
        bc.build_model(arm)


def test_out_of_scope_arms_name_the_reason() -> None:
    with pytest.raises(bc.UnsupportedArmError, match="2.6 M-parameter"):
        bc.arm_spec("B2")


# ---------------------------------------------------------------------------
# pre-registration config
# ---------------------------------------------------------------------------
def test_pre_registration_file_still_matches_the_frozen_rules() -> None:
    config = bc.load_arm_config(ARM_CONFIG)
    assert config["schema"] == bc.SCHEMA_CONFIG
    assert config["labels"]["primary_target"] == "chosen_onehot_ce"
    assert config["labels"]["soft_target"] is False
    assert config["labels"]["bomb_aux_weight"] == {"B0": 0.0, "B1": 0.5}
    assert config["labels"]["unknown_used_as_negative"] is False
    assert config["split"]["train_seeds"] == list(range(1, 15))
    assert config["split"]["val_seeds"] == [15, 16, 17]
    assert config["split"]["test_seeds"] == [18, 19, 20]
    assert config["budget"]["epochs"] == 20
    assert config["budget"]["batch_size"] == 128
    assert config["budget"]["lr"] == pytest.approx(3e-4)
    assert config["budget"]["weight_decay"] == pytest.approx(1e-4)
    assert config["budget"]["grad_clip"] == pytest.approx(5.0)
    assert config["budget"]["steps_per_epoch"] == "ceil(train_samples / batch_size)"
    assert config["model"]["B0"]["parameters"] == 731_802
    assert config["model"]["B1"]["parameters"] == 731_931


@pytest.mark.parametrize("mutation,message", [
    (lambda c: c["labels"].__setitem__("soft_target", True), "soft_target"),
    (lambda c: c["labels"]["bomb_aux_weight"].__setitem__("B1", 0.25), "bomb_aux_weight"),
    (lambda c: c["labels"].__setitem__("unknown_used_as_negative", True), "unknown"),
    (lambda c: c["budget"].__setitem__("batch_size", 64), "batch_size"),
    (lambda c: c["budget"].__setitem__("epochs", 5), "epochs"),
    (lambda c: c["split"].__setitem__("val_seeds", [15, 16]), "val_seeds"),
])
def test_config_tampering_is_refused(tmp_path: Path, mutation, message: str) -> None:
    payload = json.loads(ARM_CONFIG.read_text(encoding="utf-8"))
    mutation(payload)
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(bc.BCError, match=message):
        bc.load_arm_config(path)


def test_canonical_config_matches_the_file() -> None:
    """Every frozen field of the in-code pre-registration is in the JSON artefact."""

    from_file = json.loads(ARM_CONFIG.read_text(encoding="utf-8"))

    def walk(canonical, documented, path: str = "") -> None:
        for key, value in canonical.items():
            here = f"{path}.{key}" if path else key
            assert key in documented, f"{here} missing from configs/v410/bc_s1_arm.json"
            if isinstance(value, dict):
                walk(value, documented[key], here)
            else:
                assert documented[key] == value, f"{here} drifted in the config file"

    walk(bc.PREREGISTRATION, from_file)


# ---------------------------------------------------------------------------
# seed split
# ---------------------------------------------------------------------------
def test_plan_split_is_the_frozen_20_seed_cut() -> None:
    plan = bc.plan_split(range(1, 21))
    assert plan.seeds["train"] == tuple(range(1, 15))
    assert plan.seeds["val"] == (15, 16, 17)
    assert plan.seeds["test"] == (18, 19, 20)
    assert plan.fractions == bc.SPLIT_FRACTIONS
    assert sorted(plan.all_seeds) == list(range(1, 21))
    assert len(set(plan.all_seeds)) == 20
    for name in bc.SPLIT_NAMES:
        assert plan.seeds[name] == bc.SPLIT_SEEDS[name]
    payload = plan.as_json()
    assert payload["by"] == "seed" and payload["shard_atomic"] is True
    assert payload["counts"] == {"train": 14, "val": 3, "test": 3}
    assert plan.name_of(1) == "train" and plan.name_of(15) == "val"
    assert plan.name_of(20) == "test"


def test_plan_split_keeps_seed_order_and_70_15_15() -> None:
    plan = bc.plan_split([40, 10, 30, 20, 60, 50, 70, 80, 90, 100, 110, 120])
    assert list(plan.seeds["train"]) == [10, 20, 30, 40, 50, 60, 70, 80]
    assert plan.seeds["val"] == (90, 100)
    assert plan.seeds["test"] == (110, 120)
    assert [len(plan.seeds[name]) for name in bc.SPLIT_NAMES] == [8, 2, 2]
    for name in bc.SPLIT_NAMES:
        assert plan.seeds[name] == tuple(sorted(plan.seeds[name]))


@pytest.mark.parametrize("seeds,message", [
    ([1, 2], "cannot be cut"),
    ([1, 1, 2, 3], "duplicates"),
    ([], "cannot be cut"),
])
def test_plan_split_rejects_unusable_seed_lists(seeds, message: str) -> None:
    with pytest.raises(bc.BCError, match=message):
        bc.plan_split(seeds)


def test_make_loaders_groups_whole_seeds(repo: dict) -> None:
    loaders = loaders_of(repo)
    assert sorted(loaders) == ["train", "val"]
    assert loaders["train"].seeds == tuple(range(1, 15))
    assert loaders["val"].seeds == (15, 16, 17)
    for name, loader in loaders.items():
        expected = bc.SPLIT_SEEDS[name]
        assert set(loader.seeds) <= set(expected)
        assert set(loader.seeds) == set(expected)
        assert all(shard == f"shard-seed{seed}" for shard, seed in
                   zip(loader.shards, loader.seeds))
    assert set(loaders["train"].shards) & set(loaders["val"].shards) == set()
    assert loaders["train"].samples == 14 * 2
    assert loaders["val"].samples == 3 * 2
    summary = loaders["train"].summary()
    assert summary["seeds"] == list(range(1, 15))
    assert summary["shard_count"] == 14 and summary["seed_count"] == 14
    assert summary["label_diagnostics"]["rows_without_target"] == 0


def test_train_and_val_loaders_never_open_test_shards(repo: dict, monkeypatch) -> None:
    opened: list[int] = []
    real = s1_data.ShardPlanes

    class Recording(real):
        def __init__(self, ref, *, mmap: bool = True) -> None:
            opened.append(int(ref.seed))
            super().__init__(ref, mmap=mmap)

    monkeypatch.setattr(bc, "ShardPlanes", Recording)
    loaders = loaders_of(repo)
    for loader in loaders.values():
        loader.iter_batches(batch_size=4, shuffle=False)
    assert sorted(set(opened)) == list(range(1, 18))
    assert not (set(opened) & set(bc.SPLIT_SEEDS["test"]))


def test_shard_atomicity_is_checked(repo: dict) -> None:
    refs, plan = bc.load_split_plan(repo["audit"], repo_root=repo["root"])
    integrity = bc.assert_shard_atomic(refs, plan)
    assert integrity["shard_atomic"] is True
    assert integrity["cross_split_shards"] == 0
    assert integrity["shards_per_split"] == {"train": 14, "val": 3, "test": 3}
    assert len(integrity["shards"]["train"]) == 14


# ---------------------------------------------------------------------------
# targets and alignment
# ---------------------------------------------------------------------------
def test_targets_follow_the_chosen_plan_and_the_pixel_rows(repo: dict) -> None:
    loader = loaders_of(repo)["train"]
    expected = [(f"shard-seed{seed}", row) for seed in range(1, 15) for row in range(2)]
    assert list(loader.keys) == expected
    assert [int(v) for v in loader.targets] == [
        ((1 + index // 2) * 3 + (index % 2)) % N for index in range(len(expected))]
    batch = next(loader.iter_batches(batch_size=len(loader), shuffle=False))
    assert np.array_equal(batch.target, loader.targets)
    assert np.array_equal(batch.onehot, loader.onehot)
    assert np.allclose(batch.onehot.sum(axis=1), 1.0)
    assert np.array_equal(batch.onehot.argmax(axis=1), batch.target)
    for index, (shard, row) in enumerate(batch.keys):
        play = np.load(repo["root"] / shard / "obs" / s1_data.PLAY_FILE,
                       mmap_mode="r")
        hud = np.load(repo["root"] / shard / "obs" / s1_data.HUD_FILE, mmap_mode="r")
        hist = np.load(repo["root"] / shard / "obs" / s1_data.ACT_HIST_FILE,
                       mmap_mode="r")
        packed = s1_data.pack_batch(np.asarray(play[row:row + 1]),
                                    np.asarray(hud[row:row + 1]),
                                    np.asarray(hist[row:row + 1]))
        assert np.array_equal(batch.play[index], packed["play"][0])
        assert np.array_equal(batch.hud[index], packed["hud"][0])
        assert np.array_equal(batch.act_hist[index], packed["act_hist"][0])


def test_one_hot_targets_refuse_a_missing_target() -> None:
    onehot = bc.one_hot_targets([0, 4, 17])
    assert onehot.shape == (3, N) and onehot.dtype == np.float32
    assert np.array_equal(onehot.argmax(axis=1), [0, 4, 17])
    for bad in ([0, -1], [18], [0, 99]):
        with pytest.raises(bc.BCError):
            bc.one_hot_targets(bad)


def test_rows_without_a_chosen_plan_are_excluded_not_mapped(tmp_path: Path) -> None:
    def payload_of(seed: int, row: int) -> dict:
        if seed == 2 and row == 0:
            return label_payload(chosen=-1)
        return label_payload(chosen=(seed + row) % N)

    repo = build_repo(tmp_path / "repo", payload_of=payload_of)
    loaders = bc.make_loaders(repo["audit"], ("train", "val"), repo_root=repo["root"],
                              rows_per_shard=2)
    train = loaders["train"]
    assert ("shard-seed2", 0) not in train.keys
    assert train.samples == 14 * 2 - 1
    assert train.label_diagnostics["rows_without_target"] == 1
    assert train.label_diagnostics["rows"] == 14 * 2
    assert int(train.targets.min()) >= 0  # never remapped onto a class
    assert train.bombs.shape[0] == train.samples


def test_unknown_candidates_never_become_negatives(tmp_path: Path) -> None:
    """Two label files that differ only in candidate statuses train identically."""

    def make(tag: str, status_of) -> dict:
        def payload_of(seed: int, row: int) -> dict:
            chosen = (seed + row) % N
            options = status_of(seed, row)
            return label_payload(chosen=chosen, **options)
        return build_repo(tmp_path / tag, payload_of=payload_of)

    unknown_only = make("unknown", lambda seed, row: {})
    with_dead = make("dead", lambda seed, row: {"verified": (3,), "dead": (3,)})
    with_extra = make("extra", lambda seed, row: {"verified": (4, 5)})

    def targets(repo: dict) -> tuple:
        loader = bc.make_loaders(repo["audit"], "train", repo_root=repo["root"],
                                 rows_per_shard=2)["train"]
        return (tuple(loader.keys), loader.targets.tolist(),
                loader.bombs.tolist(), loader.onehot.tolist())

    base = targets(unknown_only)
    assert targets(with_dead) == base
    assert targets(with_extra) == base
    for repo in (unknown_only, with_dead, with_extra):
        loader = bc.make_loaders(repo["audit"], "train", repo_root=repo["root"],
                                 rows_per_shard=2)["train"]
        assert loader.label_diagnostics["dead_candidates"] >= 0
        assert loader.label_diagnostics["unknown_role"].startswith("diagnostic only")


def test_unverified_chosen_plan_is_still_the_target(tmp_path: Path) -> None:
    def payload_of(seed: int, row: int) -> dict:
        return label_payload(chosen=5, verified=(3,), dead=(3,))

    repo = build_repo(tmp_path / "repo", payload_of=payload_of)
    loader = bc.make_loaders(repo["audit"], "train", repo_root=repo["root"],
                             rows_per_shard=2)["train"]
    assert set(loader.targets.tolist()) == {5}
    assert loader.label_diagnostics["chosen_verified_rows"] == 0
    assert loader.label_diagnostics["dead_candidates"] == loader.samples


# ---------------------------------------------------------------------------
# loss and gradients
# ---------------------------------------------------------------------------
def _tensors(batch: bc.BCBatch, device: torch.device) -> dict:
    return batch.tensors(device)


def test_b0_loss_is_the_one_hot_cross_entropy(repo: dict) -> None:
    torch.manual_seed(0)
    model = bc.build_model("B0")
    batch = next(loaders_of(repo)["train"].iter_batches(batch_size=8, shuffle=False))
    tensors = _tensors(batch, torch.device("cpu"))
    logits, bomb = bc.forward_logits(model, tensors)
    assert bomb is None
    loss, parts = bc.bc_loss(logits, tensors["onehot"], bomb_aux_weight=0.0)
    reference = torch.nn.functional.cross_entropy(logits, tensors["target"])
    assert loss.item() == pytest.approx(reference.item(), abs=1e-6)
    assert parts["ce"] == pytest.approx(loss.item(), abs=1e-6)
    assert parts["bomb_bce"] == 0.0
    assert parts["bomb_aux_weight"] == 0.0


def test_b1_loss_adds_half_the_bomb_bce(repo: dict) -> None:
    torch.manual_seed(0)
    model = bc.build_model("B1")
    batch = next(loaders_of(repo)["train"].iter_batches(batch_size=8, shuffle=False))
    tensors = _tensors(batch, torch.device("cpu"))
    logits, bomb_logits = bc.forward_logits(model, tensors)
    assert bomb_logits is not None and bomb_logits.shape == (8,)
    loss, parts = bc.bc_loss(logits, tensors["onehot"], bomb_logits=bomb_logits,
                             bomb=tensors["bomb"], bomb_aux_weight=0.5)
    ce = torch.nn.functional.cross_entropy(logits, tensors["onehot"])
    aux = torch.nn.functional.binary_cross_entropy_with_logits(bomb_logits,
                                                              tensors["bomb"])
    assert parts["ce"] == pytest.approx(ce.item(), abs=1e-6)
    assert parts["bomb_bce"] == pytest.approx(aux.item(), abs=1e-6)
    assert loss.item() == pytest.approx((ce + 0.5 * aux).item(), abs=1e-6)
    assert parts["bomb_aux_weight"] == 0.5


def test_bomb_aux_weight_and_head_must_agree(repo: dict) -> None:
    model = bc.build_model("B1")
    batch = next(loaders_of(repo)["train"].iter_batches(batch_size=4, shuffle=False))
    tensors = _tensors(batch, torch.device("cpu"))
    logits, bomb_logits = bc.forward_logits(model, tensors)
    with pytest.raises(bc.BCError, match="requires the bomb head"):
        bc.bc_loss(logits, tensors["onehot"], bomb_aux_weight=0.5)
    with pytest.raises(bc.BCError, match="not a defined arm"):
        bc.bc_loss(logits, tensors["onehot"], bomb_logits=bomb_logits,
                   bomb=tensors["bomb"], bomb_aux_weight=0.0)
    with pytest.raises(bc.BCError, match=">= 0"):
        bc.bc_loss(logits, tensors["onehot"], bomb_aux_weight=-1.0)


def test_gradients_are_non_zero_finite_and_clipped(repo: dict) -> None:
    torch.manual_seed(0)
    model = bc.build_model("B0")
    batch = next(loaders_of(repo)["train"].iter_batches(batch_size=8, shuffle=False))
    tensors = _tensors(batch, torch.device("cpu"))
    logits, _ = bc.forward_logits(model, tensors)
    loss, _ = bc.bc_loss(logits, tensors["onehot"], bomb_aux_weight=0.0)
    loss.backward()
    raw = diag.grad_norm(model)
    assert math.isfinite(raw) and raw > 0.0
    clipped = bc.clip_gradients(model, 5.0)
    assert clipped <= 5.0 + 1e-6
    inflated = sum(float(parameter.grad.pow(2).sum()) for parameter in model.parameters()
                   if parameter.grad is not None)
    assert math.sqrt(inflated) > 1e-12  # gradients survive the clip


def test_gradient_clipping_binds_when_the_norm_is_large() -> None:
    model = bc.build_model("B0")
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter) * 100.0
    before = diag.grad_norm(model)
    after = bc.clip_gradients(model, 5.0)
    assert before > 5.0
    assert after == pytest.approx(5.0, rel=1e-3)


def test_a_few_steps_reduce_the_loss_on_one_batch(repo: dict) -> None:
    torch.manual_seed(0)
    model = bc.build_model("B0")
    batch = next(loaders_of(repo)["train"].iter_batches(batch_size=4, shuffle=False))
    tensors = _tensors(batch, torch.device("cpu"))
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.01)
    model.train()
    losses = []
    for _ in range(10):
        logits, _ = bc.forward_logits(model, tensors)
        loss, _ = bc.bc_loss(logits, tensors["onehot"], bomb_aux_weight=0.0)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        bc.clip_gradients(model, 5.0)
        optimiser.step()
        losses.append(float(loss.detach()))
    assert losses[0] > 1.5
    assert losses[-1] < losses[0]
    assert all(math.isfinite(value) for value in losses)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_confusion_matrix_orientation() -> None:
    matrix = bc.confusion_matrix([1, 1, 2, 0], [1, 0, 2, 0])
    assert matrix.shape == (N, N)
    assert matrix[1, 1] == 1 and matrix[0, 1] == 1 and matrix[2, 2] == 1
    assert matrix[0, 0] == 1 and matrix.sum() == 4
    with pytest.raises(bc.BCError):
        bc.confusion_matrix([0, 1], [0])


def test_metrics_macro_recall_uses_present_classes_only() -> None:
    matrix = bc.confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
    metrics = bc.metrics_from_confusion(matrix)
    assert metrics["samples"] == 4
    assert metrics["top1"] == pytest.approx(0.75)
    assert metrics["classes_present"] == [0, 1]
    assert metrics["macro_recall_classes"] == 2
    assert metrics["per_class_recall"]["0"] == pytest.approx(1.0)
    assert metrics["per_class_recall"]["1"] == pytest.approx(2.0 / 3.0)
    assert metrics["macro_recall"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert metrics["majority_baseline_top1"] == pytest.approx(0.75)
    assert sum(metrics["target_distribution"].values()) == pytest.approx(1.0)
    assert sum(metrics["predicted_distribution"].values()) == pytest.approx(1.0)
    assert metrics["confusion_matrix_orientation"].startswith("rows = target")


def test_evaluate_reports_the_split_and_never_a_negative_example(repo: dict) -> None:
    torch.manual_seed(0)
    model = bc.build_model("B0")
    loader = loaders_of(repo)["val"]
    metrics = bc.evaluate(model, loader, device=torch.device("cpu"), batch_size=4)
    assert metrics["split"] == "val"
    assert metrics["samples"] == loader.samples
    assert metrics["batch_size"] == 4
    assert metrics["excluded_rows_without_target"] == 0
    assert metrics["loss_kind"] == "cross_entropy(chosen one-hot)"
    assert 0.0 <= metrics["top1"] <= 1.0
    assert 0.0 <= metrics["macro_recall"] <= 1.0
    assert metrics["aux"] == {"bomb_aux_weight": 0.0, "bomb_bce": 0.0,
                              "bomb_accuracy": 0.0, "bomb_positive_rate": 0.0}
    matrix = np.asarray(metrics["confusion_matrix"])
    assert matrix.shape == (N, N) and int(matrix.sum()) == loader.samples


def test_evaluate_b1_reports_the_bomb_head(repo: dict) -> None:
    torch.manual_seed(0)
    model = bc.build_model("B1")
    metrics = bc.evaluate(model, loaders_of(repo)["val"], device=torch.device("cpu"),
                          batch_size=4, bomb_aux_weight=0.5)
    assert metrics["aux"]["bomb_aux_weight"] == 0.5
    assert metrics["aux"]["bomb_bce"] > 0.0
    assert metrics["aux"]["bomb_positive_rate"] == 0.0
    assert 0.0 <= metrics["aux"]["bomb_accuracy"] <= 1.0


# ---------------------------------------------------------------------------
# train_arm and the checkpoint
# ---------------------------------------------------------------------------
def test_train_arm_runs_the_full_fixed_budget(repo: dict, tmp_path: Path) -> None:
    out = tmp_path / "b0.json"
    report = tiny_train(repo, "B0", out=out)
    assert report["schema"] == bc.SCHEMA_RUN
    assert report["arm"] == "B0" and report["seed"] == 0 and report["epochs"] == 1
    assert report["device"]["runtime_device"] == "cpu"
    train_samples = report["samples"]["train"]
    val_samples = report["samples"]["val"]
    assert train_samples == 14 * 2 and val_samples == 3 * 2
    assert report["budget"]["batch_size"] == 4
    assert report["budget"]["steps_per_epoch"] == math.ceil(train_samples / 4)
    assert report["budget"]["steps"] == math.ceil(train_samples / 4)
    assert report["budget"]["samples_seen"] == train_samples
    assert report["split"]["test_split_read"] is False
    assert report["split"]["seeds"]["test"] == [18, 19, 20]
    assert report["samples"]["test"] > 0
    assert report["scope"]["formal_four_arm"] is False
    assert report["scope"]["game_launched"] is False
    assert report["scope"]["smoke_rows_per_shard"] == 2
    assert report["gpu"]["cuda"] is False
    assert report["throughput"]["samples_per_second"] > 0.0
    assert report["throughput"]["steps"] == report["budget"]["steps"]
    assert report["model"]["parameters"] == 731_802
    assert report["label_rule"]["primary_target"] == "chosen_onehot_ce"
    assert report["label_rule"]["unknown_used_as_negative"] is False
    assert report["label_rule"]["query_status_used"] is False
    assert report["label_rule"]["survival_status_used"] is False
    assert 0.0 <= report["train"]["top1"] <= 1.0
    assert 0.0 <= report["val"]["top1"] <= 1.0
    assert report["train"]["steps"] == report["budget"]["steps_per_epoch"]
    assert report["val"]["samples"] == val_samples
    assert report["grad_norm"]["steps"] == report["budget"]["steps"]
    assert report["grad_norm"]["clip"] == pytest.approx(5.0)
    assert report["grad_norm"]["nan_steps"] == 0
    assert report["grad_norm"]["nonzero_steps"] == report["budget"]["steps"]
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == bc.SCHEMA_RUN
    assert any("not a WP04 pass" in item for item in report["not_claimed"])
    assert any("G410-2" in item for item in report["not_claimed"])


def test_train_arm_keeps_train_and_val_separate(repo: dict) -> None:
    report = tiny_train(repo, "B0")
    assert report["train"]["samples"] == report["samples"]["train"]
    assert report["val"]["samples"] == report["samples"]["val"]
    assert report["train"]["samples"] != report["val"]["samples"]
    assert len(report["train"]["history"]) == 1
    assert len(report["val_history"]) == 1
    assert report["val_history"][0]["epoch"] == 1
    assert report["val"]["split"] == "val"
    assert report["train"]["history"][0]["epoch"] == 1


def test_train_arm_b1_uses_the_bomb_auxiliary_loss(repo: dict) -> None:
    report = tiny_train(repo, "B1")
    assert report["arm"] == "B1"
    assert report["model"]["bomb_head"] is True
    assert report["model"]["parameters"] == 731_931
    assert report["model"]["bomb_aux_weight"] == 0.5
    assert report["label_rule"]["bomb_aux_weight"] == 0.5
    assert report["val"]["aux"]["bomb_aux_weight"] == 0.5
    assert report["val"]["aux"]["bomb_bce"] > 0.0
    assert report["train"]["bomb_bce"] > 0.0


def test_train_arm_writes_a_last_epoch_checkpoint(repo: dict, tmp_path: Path) -> None:
    report = tiny_train(repo, "B0", workdir=tmp_path / "ckpt")
    checkpoint = report["checkpoint"]
    assert checkpoint is not None
    path = Path(checkpoint["path"])
    assert path.is_file() and path.name == "b0_seed0_last.pt"
    assert checkpoint["in_repo"] is False
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["schema"] == bc.SCHEMA_CHECKPOINT
    assert payload["arm"] == "B0" and payload["seed"] == 0 and payload["epochs"] == 1
    assert payload["parameters"] == 731_802
    assert payload["model_config"]["trunk"] == 128
    assert set(payload["state_dict"]) == set(bc.build_model("B0").state_dict())
    assert payload["split"]["seeds"]["train"] == list(range(1, 15))
    assert payload["budget"]["steps"] == report["budget"]["steps"]
    assert payload["metrics"]["train"]["top1"] == pytest.approx(report["train"]["top1"])
    assert payload["metrics"]["val"]["loss"] == pytest.approx(report["val"]["loss"])
    assert payload["config"]["labels"]["primary_target"] == "chosen_onehot_ce"
    assert payload["optimiser"]["name"] == "AdamW"
    assert len(checkpoint["sha256"]) == 64


def test_train_arm_rejects_zero_epochs(repo: dict) -> None:
    with pytest.raises(bc.BCError, match="epochs"):
        bc.train_arm("B0", 0, 0, audit_path=repo["audit"], repo_root=repo["root"],
                     config_path=ARM_CONFIG, device="cpu", rows_per_shard=1)


def test_train_arm_refuses_a_missing_audit(tmp_path: Path) -> None:
    with pytest.raises(bc.BCError, match="missing WP03 audit"):
        bc.train_arm("B0", 0, 1, audit_path=tmp_path / "nope.json", repo_root=tmp_path,
                     config_path=ARM_CONFIG, device="cpu")


# ---------------------------------------------------------------------------
# command line and smoke assembly
# ---------------------------------------------------------------------------
def test_cli_parser_defaults_and_choices() -> None:
    parser = bc.build_arg_parser()
    args = parser.parse_args([])
    assert args.arm == "B0" and args.seed == 0 and args.epochs is None
    assert args.device == "auto" and args.audit == bc.DEFAULT_AUDIT
    assert args.config == bc.DEFAULT_ARM_CONFIG and args.workdir == bc.DEFAULT_WORKDIR
    parsed = parser.parse_args(["--arm", "B1", "--seed", "3", "--epochs", "2"])
    assert parsed.arm == "B1" and parsed.seed == 3 and parsed.epochs == 2
    assert parser.parse_args(["--assemble", "a.json", "b.json"]).assemble == [
        "a.json", "b.json"]
    assert bc.main(["--arm", "B2"]) == 2


def test_cli_runs_and_writes_the_run_json(repo: dict, tmp_path: Path) -> None:
    out = tmp_path / "cli_b0.json"
    code = bc.main([
        "--arm", "B0", "--seed", "0", "--epochs", "1",
        "--audit", str(repo["audit"]), "--repo-root", str(repo["root"]),
        "--config", str(ARM_CONFIG), "--device", "cpu", "--batch-size", "4",
        "--eval-batch-size", "8", "--rows-per-shard", "2",
        "--workdir", str(tmp_path / "work"), "--out", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == bc.SCHEMA_RUN and payload["arm"] == "B0"
    assert Path(payload["checkpoint"]["path"]).is_file()
    assert payload["argv"][:2] == ["--arm", "B0"]


def test_cli_returns_2_on_a_bad_audit(tmp_path: Path) -> None:
    code = bc.main([
        "--arm", "B0", "--epochs", "1", "--audit", str(tmp_path / "missing.json"),
        "--repo-root", str(tmp_path), "--config", str(ARM_CONFIG), "--device", "cpu"])
    assert code == 2


def test_assemble_smoke_keeps_both_arms_and_the_plan(repo: dict, tmp_path: Path) -> None:
    b0 = tiny_train(repo, "B0", out=tmp_path / "b0.json")
    b1 = tiny_train(repo, "B1", out=tmp_path / "b1.json")
    smoke = bc.assemble_smoke([tmp_path / "b0.json", tmp_path / "b1.json"],
                              tmp_path / "bc_smoke.json")
    assert smoke["schema"] == bc.SCHEMA_SMOKE
    assert smoke["order"] == ["B0", "B1"]
    assert smoke["split_seeds"]["train"] == list(range(1, 15))
    assert smoke["split_seeds"]["val"] == [15, 16, 17]
    assert smoke["split_seeds"]["test"] == [18, 19, 20]
    assert smoke["split_seeds"]["test_split_read"] is False
    assert smoke["samples"]["train"] == b0["samples"]["train"]
    assert smoke["preregistration"]["labels"]["primary_target"] == "chosen_onehot_ce"
    assert smoke["config"]["budget"]["batch_size"] == 128
    for arm in ("B0", "B1"):
        entry = smoke["arms"][arm]
        assert entry["train"]["loss"] == pytest.approx(
            (b0 if arm == "B0" else b1)["train"]["loss"])
        assert entry["val"]["top1"] == pytest.approx(
            (b0 if arm == "B0" else b1)["val"]["top1"])
        assert entry["budget"]["steps"] == (b0 if arm == "B0" else b1)["budget"]["steps"]
        assert entry["throughput"]["samples_per_second"] > 0.0
        assert entry["gpu"]["cuda"] is False
    assert smoke["checks"]["same_split"] is True
    assert smoke["checks"]["test_split_read"] is False
    assert smoke["checks"]["formal_four_arm_trained"] is False
    assert len(smoke["not_claimed"]) >= 5
    assert any("G410-2" in item for item in smoke["not_claimed"])
    assert json.loads((tmp_path / "bc_smoke.json").read_text(
        encoding="utf-8"))["schema"] == bc.SCHEMA_SMOKE


def test_assemble_rejects_a_different_split(tmp_path: Path) -> None:
    payload = {
        "schema": bc.SCHEMA_RUN, "arm": "B0", "seed": 0, "epochs": 1,
        "command": "x", "argv": [], "config": bc.PREREGISTRATION,
        "config_source": {"path": "in-code", "sha256": None},
        "device": {"device": "cpu"}, "model": {"parameters": 731802},
        "split": {"seeds": {"train": [1, 2], "val": [15], "test": [18]},
                  "fractions": {"train": 0.7, "val": 0.15, "test": 0.15},
                  "integrity": {}, "test_split_read": False,
                  "train": {"label_diagnostics": {}}},
        "samples": {"train": 2, "val": 1, "test": 1, "total_dataset": 4,
                    "train_loader_rows_without_target": 0,
                    "val_loader_rows_without_target": 0},
        "budget": {"steps": 1, "steps_per_epoch": 1, "batch_size": 4,
                   "batch_size_fallback": {"used": False}, "samples_seen": 2,
                   "lr": 3e-4, "weight_decay": 1e-4, "grad_clip": 5.0},
        "train": {"loss": 1.0, "top1": 0.1, "macro_recall": 0.1,
                  "loss_first_epoch": 1.0, "loss_last_epoch": 1.0, "steps": 1,
                  "samples": 2, "majority_baseline_top1": 0.5},
        "val": {"loss": 1.0, "top1": 0.1, "macro_recall": 0.1, "samples": 1,
                "batch_size": 4, "classes_present": [0], "per_class_recall": {},
                "per_class_support": {}, "target_distribution": {},
                "predicted_distribution": {}, "majority_baseline_top1": 1.0,
                "aux": {}, "confusion_matrix": []},
        "grad_norm": {}, "throughput": {}, "gpu": {"cuda": False},
        "checkpoint": None, "elapsed_seconds": 1.0, "label_rule": {},
        "not_claimed": [],
        "scope": {"test_split_read": False, "smoke_rows_per_shard": None},
    }
    first = tmp_path / "a.json"
    first.write_text(json.dumps(payload), encoding="utf-8")
    other = json.loads(json.dumps(payload))
    other["arm"] = "B1"
    other["split"]["seeds"]["train"] = [1, 2, 3]
    second = tmp_path / "b.json"
    second.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(bc.BCError, match="split seeds differ"):
        bc.assemble_smoke([first, second])
    bad = json.loads(json.dumps(payload))
    bad["schema"] = "wrong"
    path = tmp_path / "c.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(bc.BCError, match="schema"):
        bc.assemble_smoke([path])


def test_cli_assemble_path(repo: dict, tmp_path: Path) -> None:
    tiny_train(repo, "B0", out=tmp_path / "b0.json")
    tiny_train(repo, "B1", out=tmp_path / "b1.json")
    out = tmp_path / "smoke.json"
    code = bc.main(["--assemble", str(tmp_path / "b0.json"), str(tmp_path / "b1.json"),
                    "--out", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == bc.SCHEMA_SMOKE
    assert payload["checks"]["same_epochs"] is True
    assert payload["checks"]["same_batch_size"] is True
