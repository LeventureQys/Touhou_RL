"""WP04.0 tests — the v4.1.0 student diagnostics on synthetic D410-S1 data.

Every fixture here is *synthetic* and tiny: the real WP04.0 run reads 66,143
decisions and ~3.6 GB of obs planes and belongs to
``Document/Update/Alpha/v4.1.0/evidence/WP04/``.  These tests pin the parts that
can silently produce a flattering number:

* the seed policy and the shard inventory (dev/confirm seeds are refused),
* the calibrated-label parser (per-candidate masks rebuilt from the ``verified``
  array, dead/alive separation, contradiction checks),
* the 256-sample selection (single verified candidate, no ``unknown`` negative,
  stratified round-robin, tier A/B split),
* the 18-candidate label variants (raw is discounted, undiscounted adds the
  discount back, verified support is exactly bounded, chosen is one-hot),
* the probe network's parameter budget and input validation,
* the small-set fit reaching the 95 % top-1 gate on learnable synthetic data
  with a non-zero gradient,
* the determinism (repeat forward, batch size, reorder) and sensitivity probes.

No test launches the game, reads a real shard, trains a formal model or writes
outside pytest's ``--basetemp``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v410.student import diagnostics as diag
from touhou_rl.v410.student import s1_data

#: Tiny play/HUD/history shapes used by every fixture.
PLAY = s1_data.PLAY_SHAPE
HUD = s1_data.HUD_SHAPE
HIST = s1_data.ACT_HIST_SHAPE
N = s1_data.N_ACTIONS
DISCOUNT = s1_data.UNVERIFIED_DISCOUNT


# ---------------------------------------------------------------------------
# synthetic label rows and shards
# ---------------------------------------------------------------------------
def label_payload(
    *,
    chosen: int,
    scores: list[float] | None = None,
    verified: tuple[int, ...] | None = None,
    dead: tuple[int, ...] = (),
    survival: bool = True,
) -> dict:
    """One ``labels_v410.jsonl`` row with a controllable preference structure."""

    verified = (chosen,) if verified is None else tuple(verified)
    if scores is None:
        # +6.0 raw means a +1.0 *undiscounted* margin (a genuine geometric
        # preference); +5.0 raw would tie exactly once the discount is added back.
        scores = [100.0] * N
        scores[chosen] = 106.0
    elif scores[chosen] < max(scores):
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
    return {
        "schema": "v410-teacher-label-calibrated/1",
        "kind": "label",
        "decision": 0,
        "frame": 4,
        "verified_mask": [item != "unknown" for item in query],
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
        "chosen_plan": {"first_action": chosen, "verified": True, "score": 105.0},
        "bomb": 0,
    }


def one_sample(**kwargs) -> s1_data.LabelSample:
    return s1_data.parse_label_row(label_payload(**kwargs), shard="shard-a", seed=1,
                                   row=0)


def write_planes(root: Path, *, decisions: int, marker: np.ndarray | None = None) -> Path:
    """Write a minimal obs-v3 shard with a class-dependent bright marker."""

    obs = root / "obs"
    obs.mkdir(parents=True, exist_ok=True)
    play = np.full((decisions, *PLAY), 214, dtype=np.uint8)
    if marker is None:
        marker = np.arange(decisions) % N
    for index in range(decisions):
        column = 4 + 4 * int(marker[index])
        play[index, :, 96, column:column + 3] = 247
        play[index, :, 20, 10] = 230
    hud = np.full((decisions, *HUD), 214, dtype=np.uint8)
    hud[:, :8, :] = 240
    history = np.zeros((decisions, *HIST), dtype=np.uint8)
    for index in range(decisions):
        history[index, :, int(marker[index])] = 1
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


def audit_payload(shards: list[dict], *, passed: bool = True) -> dict:
    return {"schema": "v410-s1-merge-audit/1", "passed": passed, "status": "passed",
            "total_decisions": sum(entry["decisions"] for entry in shards),
            "shard_count": len(shards), "unique_seeds": len(shards),
            "shards": shards}


def build_shard(root: Path, *, shard: str, seed: int, decisions: int = 6,
                stage: int = 0) -> dict:
    obs = write_planes(root / shard, decisions=decisions)
    rows = [label_payload(chosen=index % N) for index in range(decisions)]
    labels = write_labels(root / shard / "labels_v410.jsonl", rows)
    return {
        "shard": shard, "seed": seed, "stage": stage, "seed_class": "train",
        "decisions": decisions,
        "obs": {"play96x112": {"file": str(obs / s1_data.PLAY_FILE)}},
        "calibrated_labels": {"path": str(labels), "rows": decisions},
    }


# ---------------------------------------------------------------------------
# seed policy / inventory
# ---------------------------------------------------------------------------
def test_load_shards_accepts_train_seeds(tmp_path: Path) -> None:
    entries = [build_shard(tmp_path, shard=f"shard-{seed}", seed=seed, decisions=4)
               for seed in (1, 2, 3)]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload(entries)), encoding="utf-8")
    refs = s1_data.load_shards(audit, repo_root=tmp_path, require_all=False)
    assert [ref.seed for ref in refs] == [1, 2, 3]
    assert all(ref.decisions == 4 for ref in refs)


@pytest.mark.parametrize("seed", [0, 21, 1000, 1050, 60000, 60199])
def test_load_shards_refuses_non_train_seeds(tmp_path: Path, seed: int) -> None:
    entries = [build_shard(tmp_path, shard=f"shard-{seed}", seed=seed, decisions=2)]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload(entries)), encoding="utf-8")
    with pytest.raises(s1_data.S1DataError):
        s1_data.load_shards(audit, repo_root=tmp_path, require_all=False)


def test_load_shards_refuses_failed_audit(tmp_path: Path) -> None:
    entries = [build_shard(tmp_path, shard="shard-1", seed=1, decisions=2)]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload(entries, passed=False)), encoding="utf-8")
    with pytest.raises(s1_data.S1DataError, match="passed"):
        s1_data.load_shards(audit, repo_root=tmp_path, require_all=False)


def test_load_shards_refuses_non_train_class(tmp_path: Path) -> None:
    entry = build_shard(tmp_path, shard="shard-1", seed=1, decisions=2)
    entry["seed_class"] = "dev"
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload([entry])), encoding="utf-8")
    with pytest.raises(s1_data.S1DataError, match="seed_class"):
        s1_data.load_shards(audit, repo_root=tmp_path, require_all=False)


def test_load_shards_refuses_row_mismatch(tmp_path: Path) -> None:
    entry = build_shard(tmp_path, shard="shard-1", seed=1, decisions=2)
    entry["calibrated_labels"]["rows"] = 3
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload([entry])), encoding="utf-8")
    with pytest.raises(s1_data.S1DataError, match="row-aligned"):
        s1_data.load_shards(audit, repo_root=tmp_path, require_all=False)


# ---------------------------------------------------------------------------
# label parsing
# ---------------------------------------------------------------------------
def test_parse_label_row_builds_per_candidate_masks() -> None:
    sample = one_sample(chosen=3, verified=(3, 9), dead=(9,))
    assert sample.n_verified == 2
    assert sample.verified_mask.sum() == 2
    assert sample.alive_mask[3] and not sample.dead_mask[3]
    assert sample.dead_mask[9] and not sample.alive_mask[9]
    assert sample.chosen_verified is True
    assert sample.target == 3
    assert sample.survival_status[3] == s1_data.S_ALIVE
    assert sample.survival_status[9] == s1_data.S_DEAD
    assert sample.survival_status[0] == s1_data.S_UNKNOWN


def test_parse_label_row_rejects_unknown_dead_contradiction() -> None:
    payload = label_payload(chosen=1, verified=(1,))
    payload["query_status"][1] = "unknown"
    payload["verified"][0]["survival_status"] = s1_data.S_DEAD
    with pytest.raises(s1_data.S1DataError):
        s1_data.parse_label_row(payload, shard="s", seed=1, row=0)


def test_parse_label_row_rejects_verified_array_mismatch() -> None:
    payload = label_payload(chosen=1, verified=(1, 2))
    payload["verified"].pop()  # the array now misses candidate 2
    with pytest.raises(s1_data.S1DataError, match="covers"):
        s1_data.parse_label_row(payload, shard="s", seed=1, row=0)


def test_parse_label_row_rejects_survival_count_mismatch() -> None:
    payload = label_payload(chosen=1, verified=(1,))
    payload["survival_counts"]["verified_alive"] = 2
    with pytest.raises(s1_data.S1DataError, match="survival_counts"):
        s1_data.parse_label_row(payload, shard="s", seed=1, row=0)


def test_parse_label_row_rejects_short_score_array() -> None:
    payload = label_payload(chosen=1)
    payload["raw_geo_score"] = payload["raw_geo_score"][:5]
    with pytest.raises(s1_data.S1DataError, match="18-element"):
        s1_data.parse_label_row(payload, shard="s", seed=1, row=0)


def test_raw_and_undiscounted_scores_follow_the_discount() -> None:
    scores = [111.0] * N
    scores[4] = 116.0
    sample = one_sample(chosen=4, verified=(4,), scores=scores)
    assert sample.raw_gap == pytest.approx(5.0)
    undiscounted = sample.undiscounted_scores
    assert undiscounted[0] == pytest.approx(116.0)
    assert undiscounted[4] == pytest.approx(116.0)
    assert sample.geo_gap == pytest.approx(0.0)
    assert sample.top1 == 4
    assert sample.top1_undiscounted == 0  # an exact tie resolves to the first index


# ---------------------------------------------------------------------------
# label variants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", s1_data.LABEL_VARIANTS)
def test_target_distribution_is_a_distribution(variant: str) -> None:
    target = s1_data.target_distribution(one_sample(chosen=7), variant=variant, tau=1.0)
    assert target.shape == (N,)
    assert float(target.sum()) == pytest.approx(1.0)
    assert np.all(target >= 0.0)


def test_verified_variant_has_no_mass_on_unknown_candidates() -> None:
    item = one_sample(chosen=7, verified=(7, 12))
    target = s1_data.target_distribution(item, variant="verified", tau=1.0)
    assert target[7] > 0 and target[12] > 0
    assert target[item.unknown_mask].sum() == pytest.approx(0.0)


def test_verified_uniform_is_uniform_over_the_support() -> None:
    item = one_sample(chosen=7, verified=(7, 12, 15))
    target = s1_data.target_distribution(item, variant="verified_uniform", tau=1.0)
    assert np.allclose(target[[7, 12, 15]], 1.0 / 3.0)
    assert target.sum() == pytest.approx(1.0)


def test_chosen_variant_is_one_hot_on_the_target() -> None:
    target = s1_data.target_distribution(one_sample(chosen=5), variant="chosen", tau=1.0)
    assert target[5] == 1.0
    assert target.sum() == pytest.approx(1.0)


def test_undiscounted_target_is_flatter_than_raw() -> None:
    raw = s1_data.target_distribution(one_sample(chosen=2), variant="raw", tau=1.0)
    undiscounted = s1_data.target_distribution(one_sample(chosen=2),
                                                variant="undiscounted", tau=1.0)
    entropy = lambda p: float(-np.sum(np.where(p > 0, p * np.log(np.clip(p, 1e-30, None)),
                                               0.0)))
    assert entropy(undiscounted) > entropy(raw)
    assert raw[2] > undiscounted[2]


def test_variant_matrix_matches_the_scalar_builder() -> None:
    items = [one_sample(chosen=index % N) for index in range(5)]
    matrices = diag.label_matrices(items)
    for variant in s1_data.LABEL_VARIANTS:
        vectorised = diag.variant_matrix(matrices, variant, 1.0)
        for index, item in enumerate(items):
            scalar = s1_data.target_distribution(item, variant=variant, tau=1.0)
            assert np.allclose(scalar, vectorised[index], atol=1e-12)


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------
def make_samples(count: int, *, tie_every: int = 3) -> list[s1_data.LabelSample]:
    items = []
    for index in range(count):
        chosen = index % N
        if tie_every and index % tie_every == 0:
            scores = [100.0] * N          # raw +5.0 -> undiscounted tie
            scores[chosen] = 105.0
        else:
            scores = [100.0] * N          # raw +6.0 -> undiscounted margin 1.0
            scores[chosen] = 106.0
        payload = label_payload(chosen=chosen, verified=(chosen,), scores=scores)
        items.append(s1_data.parse_label_row(payload, shard=f"shard-{index % 3}",
                                             seed=1 + index % 3, row=index))
    return items


def test_selection_is_stratified_and_never_uses_unknown_targets() -> None:
    items = make_samples(180)
    picked, report = s1_data.select_small_fit(items, n=64, per_action_cap=8)
    assert len(picked) == 64
    assert report["distinct_target_actions"] >= 8
    assert max(report["target_action_counts"].values()) <= 8
    assert all(item.verified_mask[item.target] for item in picked)
    assert report["tier_a_geometric_agreement"] + report["tier_b_discount_only"] == 64
    assert report["majority_baseline_top1"] <= 8 / 64 + 1e-9


def test_selection_excludes_dead_and_multi_verified_rows() -> None:
    alive = make_samples(20)
    dead_payload = label_payload(chosen=3, verified=(3,), dead=(3,))
    multi_payload = label_payload(chosen=3, verified=(3, 4))
    dead = s1_data.parse_label_row(dead_payload, shard="s", seed=2, row=0)
    multi = s1_data.parse_label_row(multi_payload, shard="s", seed=2, row=1)
    picked, _ = s1_data.select_small_fit([*alive, dead, multi], n=16)
    assert dead.key() not in {item.key() for item in picked}
    assert multi.key() not in {item.key() for item in picked}


def test_selection_prefers_tier_a_when_available() -> None:
    geometric = make_samples(30, tie_every=0)     # all have a real geometric margin
    picked, report = s1_data.select_small_fit(geometric, n=20, per_action_cap=2)
    assert report["tier_b_discount_only"] == 0
    assert len(picked) == 20


def test_duplicate_conflicts_detect_identical_inputs(tmp_path: Path) -> None:
    entry = build_shard(tmp_path, shard="shard-1", seed=1, decisions=20)
    # Rows 0 and 18 carry marker 0, so their planes are byte-identical; overwrite
    # row 18's label with a different action to manufacture the conflict.
    rows = [label_payload(chosen=index % N) for index in range(20)]
    rows[18] = label_payload(chosen=5)
    write_labels(tmp_path / "shard-1" / "labels_v410.jsonl", rows)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload([entry])), encoding="utf-8")
    dataset = s1_data.S1Dataset.from_audit(audit, repo_root=tmp_path,
                                           require_all=False)
    labels = dataset.labels("shard-1")
    report = s1_data.input_duplicate_conflicts([labels[0], labels[18], labels[1]],
                                               dataset)
    assert report["samples"] == 3
    assert report["conflicting_input_groups"] == 1
    assert report["conflicting_samples"] == 2
    assert report["examples"][0]["targets"] == [0, 5]
    dataset.close()


# ---------------------------------------------------------------------------
# perturbations
# ---------------------------------------------------------------------------
def test_roll_plane_moves_pixels_and_keeps_the_shape() -> None:
    plane = np.zeros(PLAY, dtype=np.uint8)
    plane[:, 10, 20] = 255
    rolled = s1_data.roll_plane(plane, dy=2, dx=5)
    assert rolled.shape == plane.shape
    assert rolled.dtype == np.uint8
    assert rolled[0, 12, 25] == 255
    assert s1_data.changed_fraction(plane, rolled) > 0


def test_occlude_patch_covers_the_marker() -> None:
    plane = np.full(PLAY, 214, dtype=np.uint8)
    plane[:, 96, 48:51] = 247
    assert s1_data.marker_centre(plane) == (96, 49)
    occluded = s1_data.occlude_patch(plane, height=16, width=12)
    assert occluded[0, 96, 49] == 214
    assert occluded[0, 96, 49] != plane[0, 96, 49]
    assert s1_data.background_value(plane) == 214


def test_translate_bullets_moves_only_the_bright_layer() -> None:
    plane = np.full(PLAY, 214, dtype=np.uint8)
    plane[:, 30, 30:34] = 240
    moved = s1_data.translate_bullets(plane, dy=4, dx=6)
    assert moved[0, 30, 30] == 214            # origin cleared
    assert moved[0, 34, 36] == 240            # target set
    assert s1_data.changed_fraction(plane, moved) > 0


def test_shuffle_and_zero_history() -> None:
    history = np.zeros(HIST, dtype=np.uint8)
    for index in range(HIST[0]):
        history[index, index] = 1
    shuffled = s1_data.shuffle_history(history, seed=3)
    assert shuffled.shape == history.shape
    assert sorted(shuffled[:, 0].tolist()) == sorted(history[:, 0].tolist())
    assert not np.array_equal(shuffled, history)
    zeroed = s1_data.zero_history(history)
    assert zeroed.sum() == 0


def test_perturbations_reject_wrong_shapes() -> None:
    with pytest.raises(s1_data.S1DataError):
        s1_data.roll_plane(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(s1_data.S1DataError):
        s1_data.shuffle_history(np.zeros((3, 18), dtype=np.uint8))


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def test_probe_network_parameter_budget() -> None:
    model = diag.build_model(diag.DEFAULT_CONFIG["model"])
    assert 400_000 <= model.parameters_count <= 800_000
    assert model.parameters_count == sum(parameter.numel() for parameter in model.parameters())


def test_probe_network_forward_and_validation() -> None:
    model = diag.ProbeNet().eval()
    play = torch.zeros(2, *PLAY)
    hud = torch.zeros(2, 1, *HUD)
    history = torch.zeros(2, *HIST)
    logits = model(play, hud, history)
    assert logits.shape == (2, N)
    flat = model(play, hud, history.flatten(1))
    assert torch.allclose(logits, flat)
    with pytest.raises(ValueError, match="play batch"):
        model(torch.zeros(2, 3, 8, 8), hud, history)
    with pytest.raises(ValueError, match="hud batch"):
        model(play, torch.zeros(2, 1, 8, 8), history)


def test_build_model_rejects_a_budget_miss() -> None:
    config = dict(diag.DEFAULT_CONFIG["model"])
    config["parameter_budget"] = [1_000, 2_000]
    with pytest.raises(RuntimeError, match="budget"):
        diag.build_model(config)


# ---------------------------------------------------------------------------
# small-set fit
# ---------------------------------------------------------------------------
def _fixture_dataset(tmp_path: Path, *, decisions: int = 64
                     ) -> tuple[s1_data.S1Dataset, list, torch.Tensor]:
    entry = build_shard(tmp_path, shard="shard-1", seed=1, decisions=decisions)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload([entry])), encoding="utf-8")
    dataset = s1_data.S1Dataset.from_audit(audit, repo_root=tmp_path,
                                           require_all=False)
    labels = dataset.labels("shard-1")
    targets = torch.tensor([item.target for item in labels], dtype=torch.long)
    return dataset, labels, targets


def _fit_arrays(tmp_path: Path, decisions: int = 64) -> tuple[Path, list]:
    entry = build_shard(tmp_path, shard="shard-1", seed=1, decisions=decisions)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(audit_payload([entry])), encoding="utf-8")
    dataset = s1_data.S1Dataset.from_audit(audit, repo_root=tmp_path,
                                           require_all=False)
    labels = dataset.labels("shard-1")
    keys = [item.key() for item in labels]
    tensors, batch = diag.take_tensors(dataset, keys, torch.device("cpu"))
    dataset.close()
    return tensors, batch["labels"]


def test_small_fit_reaches_the_top1_gate_on_learnable_data(tmp_path: Path) -> None:
    tensors, labels = _fit_arrays(tmp_path, decisions=64)
    targets = torch.tensor([item.target for item in labels], dtype=torch.long)
    config = json.loads(json.dumps(diag.DEFAULT_CONFIG))
    config["train"].update({"epochs": 60, "batch_size": 16, "lr": 0.003,
                            "extend_steps": 0})
    # A narrow probe keeps the test fast; the 0.4-0.8 M budget is pinned by
    # test_probe_network_parameter_budget instead.
    model = diag.ProbeNet(play_width=8, hud_width=4, hist_hidden=16, readout=32,
                          trunk=32, groups=4)
    report = diag.small_fit(model, tensors, targets, config=config,
                            device=torch.device("cpu"), seed=0)
    assert report["loss_last_epoch"] < report["loss_first_epoch"]
    assert report["grad_steps_nonzero"] == report["grad_steps_total"] > 0
    assert report["grad_norm_min"] > 0.0
    assert report["final_train_top1"] >= 0.95
    assert report["passed_primary"] is True
    assert report["augmentation"] is False


def test_small_fit_refuses_augmentation(tmp_path: Path) -> None:
    tensors, labels = _fit_arrays(tmp_path, decisions=8)
    targets = torch.tensor([item.target for item in labels], dtype=torch.long)
    config = json.loads(json.dumps(diag.DEFAULT_CONFIG))
    config["train"]["augmentation"] = True
    model = diag.build_model(config["model"])
    with pytest.raises(RuntimeError, match="augmentation"):
        diag.small_fit(model, tensors, targets, config=config,
                       device=torch.device("cpu"), seed=0)


# ---------------------------------------------------------------------------
# determinism and sensitivity
# ---------------------------------------------------------------------------
def test_determinism_repeat_and_batch(tmp_path: Path) -> None:
    dataset, labels, _ = _fixture_dataset(tmp_path, decisions=16)
    keys = [item.key() for item in labels]
    config = json.loads(json.dumps(diag.DEFAULT_CONFIG))
    model = diag.ProbeNet().eval()
    report = diag.offline_determinism(model, dataset, keys, config=config,
                                      device=torch.device("cpu"),
                                      workdir=tmp_path / "work")
    assert report["repeat_bitwise_equal"] is True
    assert report["repeat_max_abs_diff"] == 0.0
    assert report["batch_max_abs_diff"] <= 1e-4
    assert report["bitwise_identical"] in (True, False)
    assert report["mismatch"]["present"] is False or "atol" in report["mismatch"]
    assert any(item["atol"] == 1e-03 for item in report["tolerance_table"])
    assert report["cpu_cross_check"]["performed"] is False
    dataset.close()


def test_sensitivity_reports_pairs_and_stays_finite(tmp_path: Path) -> None:
    dataset, labels, _ = _fixture_dataset(tmp_path, decisions=16)
    keys = [item.key() for item in labels][:8]
    config = json.loads(json.dumps(diag.DEFAULT_CONFIG))
    config["sensitivity"]["pairs"] = 8
    model = diag.ProbeNet().eval()
    report = diag.input_sensitivity(model, dataset, keys, config=config,
                                    device=torch.device("cpu"))
    assert report["pairs"] == 8
    assert set(report["variants"]) == {"roll", "occlude_self", "translate_bullets",
                                       "shuffle_act_hist", "zero_act_hist"}
    for name, summary in report["summary"].items():
        assert summary["pairs"] == 8
        assert math.isfinite(summary["logit_l2_mean"])
        assert summary["logit_max_abs_max"] >= 0.0
        assert 0 <= summary["changed_fraction_mean"] <= 1
    assert len(report["pairs_detail"]) == 8
    assert report["overall"]["measurements"] == 8 * len(report["variants"])
    assert "not_claimed" in report
    dataset.close()


# ---------------------------------------------------------------------------
# label signal
# ---------------------------------------------------------------------------
def test_label_signal_coverage_and_discount_attribution() -> None:
    # No undiscounted ties here: every reading of the target must then prefer the
    # chosen action, which is what makes the coverage numbers comparable.
    items = make_samples(60, tie_every=0)
    config = json.loads(json.dumps(diag.DEFAULT_CONFIG))
    report = diag.label_signal(items, config=config)
    coverage = report["coverage"]
    assert coverage["rows"] == 60
    assert coverage["verified_per_row_histogram"] == {"1": 60}
    assert coverage["verified_candidate_fraction"] == pytest.approx(1 / N)
    assert coverage["unknown_candidate_fraction"] == pytest.approx(1 - 1 / N)
    primary = report["primary"]
    assert primary["raw_top1_is_verified_rate"] == pytest.approx(1.0)
    assert primary["undiscounted_top_gap_zero_fraction"] == pytest.approx(0.0)
    assert report["vectorisation_max_abs_difference"] <= 1e-12
    for tau, entry in report["per_tau"].items():
        for variant in s1_data.LABEL_VARIANTS:
            assert 0.0 <= entry[variant]["entropy_mean"] <= math.log(N) + 1e-9
            assert entry[variant]["top1_matches_chosen"] == pytest.approx(1.0)
        decomposition = entry["discount_decomposition"]
        assert decomposition["kl_raw_to_uniform_mean"] == pytest.approx(
            entry["raw"]["kl_to_uniform_mean"])
        assert (decomposition["verified_part_mean"]
                + decomposition["unverified_part_mean"]) == pytest.approx(
                    decomposition["kl_raw_to_uniform_mean"])
        assert decomposition["kl_created_by_discount_share_mean"] > 0.5


def test_label_signal_flags_a_geometric_tie() -> None:
    tied = make_samples(20, tie_every=1)      # every row has an undiscounted tie
    config = json.loads(json.dumps(diag.DEFAULT_CONFIG))
    report = diag.label_signal(tied, config=config)
    assert report["primary"]["undiscounted_top_gap_zero_fraction"] == pytest.approx(1.0)
    assert report["primary"]["top1_flip_rate_discount_vs_undiscounted"] <= 1.0
    assert report["primary"]["mass_on_unverified_mean"] > 0.0


def test_zero_gap_fraction_counts_only_exact_ties() -> None:
    mixed = make_samples(12, tie_every=3)      # a third of the rows tie
    config = json.loads(json.dumps(diag.DEFAULT_CONFIG))
    report = diag.label_signal(mixed, config=config)
    assert report["primary"]["undiscounted_top_gap_zero_fraction"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------
# packing and CLI plumbing
# ---------------------------------------------------------------------------
def test_pack_batch_normalises_shapes_and_ranges() -> None:
    play = np.full((3, *PLAY), 214, dtype=np.uint8)
    hud = np.full((3, *HUD), 200, dtype=np.uint8)
    history = np.zeros((3, *HIST), dtype=np.uint8)
    arrays = s1_data.pack_batch(play, hud, history)
    assert arrays["play"].shape == (3, *PLAY)
    assert arrays["hud"].shape == (3, 1, *HUD)
    assert arrays["act_hist"].shape == (3, HIST[0] * HIST[1])
    assert arrays["play"].dtype == np.float32
    assert 0.0 <= arrays["play"].min() and arrays["play"].max() <= 1.0
    with pytest.raises(s1_data.S1DataError):
        s1_data.pack_batch(play[:, :2], hud, history)


def test_config_merge_and_device_resolution(tmp_path: Path) -> None:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"train": {"epochs": 3}, "seed": 7}), encoding="utf-8")
    config = diag.load_config(path)
    assert config["train"]["epochs"] == 3
    assert config["train"]["batch_size"] == diag.DEFAULT_CONFIG["train"]["batch_size"]
    assert config["seed"] == 7
    device = diag.resolve_device("cpu")
    assert device.type == "cpu"
    assert diag.device_report(device)["device"] == "cpu"


def test_arg_parser_defaults_point_at_the_wp04_evidence() -> None:
    args = diag.build_arg_parser().parse_args([])
    assert args.out.endswith("WP04/diag.json")
    assert args.audit.endswith("WP03/s1c_full_audit.json")
    assert args.workdir == ".tmp_v410_wp04"


def test_headline_needs_every_section() -> None:
    payload = {
        "schema": diag.SCHEMA,
        "device": {"device": "cpu"},
        "scope": {"rows_read": 4},
        "sample_selection": {"selected": 2, "tier_a_geometric_agreement": 2},
        "small_fit": {"parameters": 10, "loss_first_epoch": 1.0, "loss_last_epoch": 0.5,
                      "primary_train_top1": 0.5, "final_train_top1": 1.0,
                      "target_top1": 0.95, "passed_primary": False,
                      "passed_after_extension": True, "grad_norm_last": 0.1,
                      "extension": {"accuracy": 1.0, "steps": 8}},
        "determinism": {"max_abs_diff": 0.0, "bitwise_identical": True},
        "sensitivity": {"overall": {"top1_changed": 0, "measurements": 4,
                                    "logit_l2_mean": 0.0}},
        "label_signal": {"coverage": {"verified_fraction": 1.0},
                         "primary": {"top1_flip_rate_discount_vs_undiscounted": 0.0,
                                     "kl_created_by_discount_share_mean": 0.9}},
    }
    text = diag.headline(payload)
    assert "top1 primary=0.5000 final=1.0000" in text
    assert "bitwise=True" in text


def test_jsonable_handles_torch_and_numpy() -> None:
    payload = {"a": np.float32(0.5), "b": np.int64(3), "c": np.bool_(True),
               "d": torch.tensor([1.0, 2.0]), "e": np.arange(3)}
    converted = diag.jsonable(payload)
    assert converted["a"] == pytest.approx(0.5)
    assert converted["b"] == 3
    assert converted["c"] is True
    assert converted["d"] == [1.0, 2.0]
    assert converted["e"] == [0, 1, 2]
    json.dumps(converted)


def test_obs_spec_normalisation_round_trip() -> None:
    """The adapter normalises through obs-v3, not through a private copy."""

    play = np.full(PLAY, 255, dtype=np.uint8)
    arrays = s1_data.pack_batch(play[None], np.zeros((1, *HUD), np.uint8),
                                np.zeros((1, *HIST), np.uint8))
    assert np.allclose(arrays["play"], obs_spec_v3.normalize_play(play))
