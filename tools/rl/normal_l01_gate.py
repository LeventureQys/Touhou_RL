"""Fit the NORM-L01-A stage-five gate from the eight preregistered native pairs."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from touhou_rl.training_arena.logic import sha256 as file_sha256


PHI_SHA = "e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67"
BINARY_SHA = "e941a00379c4cb784afdd3337a8505208221bf49a454c3f1b65e82f2c3c8e3c9"
SWEEPS = {
    "wide_first_action_pair_sweep": (1871, {40080: (1, 0), 40082: (0, 1)}),
    "wide_first_action_second_pair": (1873, {40088: (0, 1), 40093: (1, 0)}),
    "wide_common_loss_first_sweep": (1882, {40108: (1, 0), 40111: (1, 0)}),
    "wide_remaining_failure_first_sweep": (1907, {40090: (0, 0), 40094: (0, 0)}),
}
TRAINING_SEEDS = frozenset(seed for _, pairs in SWEEPS.values() for seed in pairs)
COHORT = Path(".tmp_v1862_state3_wide_training_cohort_20261202")
AUDIO_FIELDS = ("musicMode", "playSounds", "musicVolume", "sfxVolume")
FEATURES = ("player_x", "player_y", "lives", "move08_geometry_minus_Phi_move_geometry")
STEPS = 200
L2 = 0.1
STEP_SIZE = 0.1
THRESHOLD_LOGIT = 0.0


def _features(x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    geometry = x[..., 339:393:3]
    phi_move = (prior.argmax(dim=-1) // 4).unsqueeze(-1)
    phi_geometry = geometry.gather(-1, phi_move).squeeze(-1)
    return torch.stack((x[..., 0], x[..., 1], x[..., 2], geometry[..., 8] - phi_geometry), dim=-1)


class GateScorer(nn.Module):
    """Return the margin above the frozen intervention threshold."""

    def __init__(self, gate: dict):
        super().__init__()
        if gate["features"] != list(FEATURES):
            raise ValueError("Unexpected NORM-L01-A feature specification")
        for name in ("center", "scale", "weight", "bias", "threshold_logit"):
            self.register_buffer(name, torch.tensor(gate[name], dtype=torch.float64))

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        standardized = (_features(x, prior).to(self.center.dtype) - self.center) / self.scale
        return ((standardized * self.weight).sum(dim=-1) + self.bias - self.threshold_logit).to(x.dtype)


def should_intervene(gate: dict, vector: np.ndarray, prior: np.ndarray) -> bool:
    """Decide at the caller's age-85 opportunity. A tie defers to Phi."""
    with torch.inference_mode():
        return bool(GateScorer(gate)(torch.as_tensor(vector), torch.as_tensor(prior)) > 0)


def _digest(path: Path) -> str:
    return file_sha256(path)


def _read_json(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _require(condition: bool, context: str) -> None:
    if not condition:
        raise ValueError(f"NORM-L01-A historical identity check failed: {context}")


def _muted(rows: list[dict]) -> bool:
    return bool(rows) and all(row.get(field) == 0 for row in rows for field in AUDIO_FIELDS)


def _load_pair(repo, folder, row, expected, cohort_row):
    seed, index = row["seed"], row["source_index"]
    folder = folder / f"seed-{seed}-age-85"
    source = COHORT / "Phi" / f"campaign-{seed}"
    original, original_sha = _read_json(repo / source / "episode.json")
    source_trace = repo / source / "trajectory.npz"
    source_trace_sha = _digest(source_trace)
    _require(Path(cohort_row["source"]) == source and original["seed"] == seed
             and original["natural_start"] and not original["continues"]
             and original["reference_sha256"] == PHI_SHA and original["binary_sha256"] == BINARY_SHA
             and cohort_row["all_physical_actions_equal_reference"]
             and original_sha == cohort_row["record_sha256"]
             and source_trace_sha == cohort_row["trajectory_sha256"] == original["trajectory_sha256"], str(source))
    with np.load(source_trace, allow_pickle=False) as data:
        stage, observations = data["stage"], data["features"]
        _require(not data["option"].any() and np.array_equal(data["action"], data["reference_action"]), str(source))
        live = (stage == 5) & (observations[:, 11] > .5) & (observations[:, 8] < .5) & (observations[:, 3] == 0)
        starts = np.flatnonzero(live & ~np.r_[False, live[:-1]])
        stops = np.flatnonzero(live & ~np.r_[live[1:], False])
        detected = next((int(a) + 85 for a, b in zip(starts, stops) if b - a >= 85), -1)
        _require(row["age_decisions"] == 85 and detected == index and live[index:index + 4].all(), str(source))
        vector = observations[index].copy()
        reference = int(data["action"][index])
        origin_frame = int(data["frame"][index - 1])
        prefix_sha = sha256(np.asarray(data["mask"][:index], dtype="<u2").tobytes()).hexdigest()
    _require(not reference % 2 and vector.shape == (576,) and np.isfinite(vector).all(), str(source))

    proofs = {arm["arm"]: arm for arm in row["arms"]}
    _require(len(proofs) == len(row["arms"]) == 19, str(folder))
    results = {}
    origins = []
    baseline_masks = None
    for arm, clear in zip(("Phi", "move-08"), expected):
        episode_folder = folder / arm
        episode, episode_sha = _read_json(episode_folder / "episode.json")
        proof, proof_sha = _read_json(folder / f"audit-{arm}" / "verification.json")
        status = episode["final_native_status"]
        strict_clear = (
            episode["visited_stages"] == [0, 1, 2, 4, 5, 7]
            and status["stage"] == 7 and status["supervisor"] == 9 and status["cleared"] == 1
        )
        _require(proofs[arm] == proof and (repo / proof["source"]).resolve() == episode_folder.resolve()
                 and proof["all_NN_actions_masks_memory_rewards_equal"] and proof["native_full576_replayed"]
                 and proof["full_final_state_status_equal"] and proof["episode_sha256"] == episode_sha
                 and episode["seed"] == proof["seed"] == seed and episode["arm"] == proof["arm"] == arm
                 and episode["source_index"] == index and episode["origin_frame"] == origin_frame
                 and Path(episode["source"]) == source and episode["source_record_sha256"] == original_sha
                 and episode["source_trajectory_sha256"] == source_trace_sha
                 and episode["checkpoint_sha256"] == PHI_SHA and episode["binary_sha256"] == BINARY_SHA
                 and episode["normal_cleared"] == proof["normal_cleared"] == strict_clear == bool(clear)
                 and row["Phi_clear"] == proof["original_clear"] == cohort_row["normal_cleared"] == bool(expected[0])
                 and status["practice"] == status["retries"] == 0 and (status["supervisor"] == 9 or status["retry_menu"])
                 and episode["decision_frames"] == 2 and episode["observation_features"] == 576
                 and episode["source_natural_start"] and not episode["natural_start"] and not episode["continues"]
                 and episode["origin_state"] == proof["origin_state"] and episode["origin_native"] == proof["origin_native"]
                 and episode["origin_state"]["player_state"] == 3 and episode["origin_state"]["bombs_remaining"] == 0
                 and _muted(episode["audio"]) and _muted(proof["replay_audio"]), str(episode_folder))
        origins.append((episode["origin_state"], episode["origin_native"]))
        trajectory_path = episode_folder / "trajectory.npz"
        trajectory_sha = _digest(trajectory_path)
        _require(trajectory_sha == episode["trajectory_sha256"], str(trajectory_path))
        with np.load(trajectory_path, allow_pickle=False) as data:
            _require(np.array_equal(data["features"][0], vector)
                     and int(data["reference_action"][0]) == reference, str(trajectory_path))
            actions, masks = data["action"], data["mask"]
            if arm == "Phi":
                _require(proof["baseline_exact_source_suffix"] and episode["forced_action"] is None
                         and episode["initial_forced_frames"] == 0, str(episode_folder))
                baseline_masks = masks[:4].copy()
            else:
                physical = 8 * 4 + reference % 4
                _require(episode["forced_action"] == physical and episode["initial_forced_frames"] == 8
                         and (actions[:4] == physical).all() and not np.array_equal(masks[:4], baseline_masks)
                         and np.array_equal(actions[4:], data["reference_action"][4:])
                         and np.array_equal(data["forced_steps_before"][:4], [4, 3, 2, 1])
                         and not data["forced_steps_before"][4:].any(), str(episode_folder))
        results[arm] = {"clear": clear, "episode_sha256": episode_sha, "audit_sha256": proof_sha,
                        "trajectory_sha256": trajectory_sha}
    _require(origins[0] == origins[1], str(folder))
    prior = np.eye(72, dtype=np.float32)[reference]
    evidence = {"seed": seed, "source_index": index, "origin_frame": origin_frame,
                "source_record_sha256": original_sha, "source_trajectory_sha256": source_trace_sha,
                "source_prefix_mask_sha256": prefix_sha, "arms": results}
    return vector, prior, evidence


def fit_gate(repo: Path, out: Path | None, excluded_seeds: set[int]) -> dict:
    """Validate and fit once on CPU. Pass out=None for a read-only check."""
    repo = repo.resolve()
    excluded = set(excluded_seeds) | {40202, 40210}
    _require(TRAINING_SEEDS.isdisjoint(excluded), "training/assessment seed overlap")
    cohort, cohort_sha = _read_json(repo / COHORT / "verification.json")
    _require(cohort["training_only"] and cohort["all_actions_are_frozen_reference"], str(COHORT))
    cohort_rows = {row["seed"]: row for row in cohort["rows"]}
    observations, priors, labels, sample_weights, evidence = [], [], [], [], []
    identities = {}
    for name, (version, pairs) in SWEEPS.items():
        folder = repo / f".tmp_v{version}_state3_{name}_20261202"
        plan, plan_sha = _read_json(folder / "plan.json")
        proof, proof_sha = _read_json(folder / "verification.json")
        _require(plan["training_only"] and plan["Phi_sha256"] == PHI_SHA and plan["binary_sha256"] == BINARY_SHA
                 and plan["SDL_AUDIODRIVER"] == "dummy" and plan["cohort_proofs"] == {str(COHORT): cohort_sha}
                 and set(pairs).isdisjoint(plan["protected_never_gradient"])
                 and plan["clocks"] == [[seed, 85] for seed in pairs]
                 and proof["training_only"] and proof["gradient_updates"] == 0
                 and proof["actual_complete_native_replays"] == 38 and proof["private_audio_configs_muted"] == 76
                 and [row["seed"] for row in proof["rows"]] == list(pairs), str(folder))
        identities[folder.name] = {"plan_sha256": plan_sha, "verification_sha256": proof_sha}
        for row in proof["rows"]:
            seed = row["seed"]
            phi, fixed = pairs[seed]
            vector, prior, record = _load_pair(repo, folder, row, (phi, fixed), cohort_rows[seed])
            observations.append(vector)
            priors.append(prior)
            labels.append(float(fixed > phi))
            sample_weights.append(2.0 if phi > fixed else 1.0)
            evidence.append(record)

    x, prior = torch.from_numpy(np.stack(observations)), torch.from_numpy(np.stack(priors))
    features = _features(x, prior).to(torch.float64)
    center = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False).clamp_min(.1)
    standardized = (features - center) / scale
    y = torch.tensor(labels, dtype=torch.float64)
    sample_weight = torch.tensor(sample_weights, dtype=torch.float64)
    weight = nn.Parameter(torch.zeros_like(center))
    bias = nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.SGD((weight, bias), lr=STEP_SIZE)
    actual_steps = 0
    for _ in range(STEPS):
        scores = standardized @ weight + bias
        loss = F.binary_cross_entropy_with_logits(scores, y, weight=sample_weight, reduction="sum")
        loss = loss / sample_weight.sum() + L2 * weight.square().sum() / 2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        actual_steps += 1
    gate = {"features": list(FEATURES), "center": center.tolist(), "scale": scale.tolist(), "weight": weight.tolist(),
            "bias": bias.item(), "threshold_logit": THRESHOLD_LOGIT}
    scorer = GateScorer(gate)
    with torch.inference_mode():
        margins = scorer(x, prior)
        _require(torch.isfinite(margins).all().item()
                 and torch.equal(margins, torch.jit.script(scorer)(x, prior)), "finite scripted inference equality")
    for row, margin in zip(evidence, margins.tolist()):
        row["training_margin"] = margin
        row["selected_fixed_on_training_row"] = margin > 0
    report = {"Phi_sha256": PHI_SHA, "binary_sha256": BINARY_SHA, "cohort_verification_sha256": cohort_sha,
              "source_sha256": _digest(Path(__file__)), "source_proofs": identities, "rows": evidence,
              "excluded_seeds": sorted(excluded), "actual_optimizer_steps": actual_steps,
              "native_replayed_labels": 2 * len(evidence), "L2": L2, "learning_rate": STEP_SIZE,
              "weights": {"rescue": 1, "regression": 2, "tie": 1}, "torch_version": str(torch.__version__)}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        gate_path, report_path = out / "gate.json", out / "gate_fit_verification.json"
        if gate_path.exists() or report_path.exists():
            raise FileExistsError(f"Existing NORM-L01-A gate evidence in {out}")
        with gate_path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(gate, indent=2, allow_nan=False) + "\n")
        report["gate_sha256"] = _digest(gate_path)
        with report_path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return gate
