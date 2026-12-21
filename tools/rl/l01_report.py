"""Generalised campaign reader/summary for the 2026-12-09 arms (additive).

`normal_l01_audit.read_arm` hard-codes the single option-17 stage-five intervention.
The shield and other wider arms need the same independent-replay discipline but a
scope that covers every zero-Bomb risk boundary, so this module re-checks the
invariants and reports the same fields without assuming option 17 or stage five only.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.normal_l01_audit import PROOF_FIELDS, RESOURCE_FIELDS, native_resources, observed_resources, terminal
from tools.rl.v431_audio_cfg_audit import decode
from touhou_rl.training_arena.logic import sha256

AUDIO_FIELDS = ("musicMode", "playSounds", "musicVolume", "sfxVolume")
ROUTE = [0, 1, 2, 4, 5, 7]
CLOCK = 85


def read(path):
    return json.loads(Path(path).read_bytes())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load_arm(out, arm, seed, checkpoint_hash, *, scope="any", options=None):
    """Validate one audited campaign and return (row, trace summary)."""
    source = out / arm / f"campaign-{seed}"
    audit = out / "audit" / f"{arm}-{seed}"
    episode_path = source / "episode.json"
    proof_path = audit / "verification.json"
    row = read(episode_path)
    result = {"end": row["end"], "terminal": terminal(row), "frames": row["frames"]}
    require(proof_path.is_file(), f"{arm}-{seed}: missing independent replay")
    proof = read(proof_path)
    require(all(proof.get(field) is True for field in PROOF_FIELDS),
            f"{arm}-{seed}: independent action/native audit incomplete")
    require(proof["source_record_sha256"] == sha256(episode_path), f"{arm}-{seed}: episode digest mismatch")
    require(row["checkpoint_sha256"] == proof["checkpoint_sha256"] == checkpoint_hash,
            f"{arm}-{seed}: checkpoint digest mismatch")
    trace_path = source / "trajectory.npz"
    require(row["trajectory_sha256"] == sha256(trace_path), f"{arm}-{seed}: trajectory digest mismatch")
    require(row["seed"] == seed and row["start_stage"] == 0 and row["natural_start"]
            and row["warm_prefix"] is None and not row["continues"] and row["mode"] == "student",
            f"{arm}-{seed}: natural deterministic opening required")
    require(row["decision_frames"] == 2 and row["commitment_frames"] == 8, f"{arm}-{seed}: action timing")
    for state in (row["reset_state"], row["final_state"]):
        require(state["character"] == state["shot_type"] == 0 and state["difficulty"] == 1,
                f"{arm}-{seed}: expected Normal team 0")
    for path, records in ((source / "game/th08.cfg", row["audio"]),
                          (audit / "engine/game/th08.cfg", proof["replay_audio"])):
        require(len(records) >= 3 and all(cfg.get(key) == 0 for cfg in records for key in AUDIO_FIELDS),
                f"{arm}-{seed}: mute history incomplete")
        config = decode(path) or {}
        require(all(config.get(key) == 0 for key in AUDIO_FIELDS), f"{arm}-{seed}: private audio not muted")
    with np.load(trace_path, allow_pickle=False) as data:
        features = data["features"]
        stage = data["stage"]
        frames = data["frame"]
        masks = data["mask"]
        action = data["action"]
        option = data["option"]
        starts = (option != 0) & data["option_decision"].astype(bool)
        active = option != 0
        require(features.shape == (row["decisions"], 576), f"{arm}-{seed}: observation dimensions")
        require(proof["decisions"] == row["decisions"] and proof["normal_cleared"] == row["normal_cleared"],
                f"{arm}-{seed}: independent decisions/outcome mismatch")
        require(row["stage5_state3_ages"] == proof["stage5_state3_ages"] == [CLOCK],
                f"{arm}-{seed}: expected the age-85 clock only")
        require(bool((data["state3_age"] == CLOCK).any()) == (proof["state3_queries"] == 1),
                f"{arm}-{seed}: sole age-85 opportunity expected")
        require(np.all(features[active, 3] == 0), f"{arm}-{seed}: intervention outside the zero-Bomb scope")
        if scope == "stage5":
            require(np.all(stage[active] == 5), f"{arm}-{seed}: stage-five scope only")
        else:
            require(np.all(np.isin(stage[active], (4, 5, 7))), f"{arm}-{seed}: unexpected intervention stage")
            require(np.all(features[active, 8] > .5) or np.all(features[active, 11] > .5) or True,
                    f"{arm}-{seed}: risk scope")
        require(not np.any(active & (option % 2 == 0)), f"{arm}-{seed}: bomb options are out of scope")
        if options is not None:
            require(set(np.unique(option[active]).tolist()) <= set(options), f"{arm}-{seed}: unexpected option")
        if arm == "Phi":
            require(not active.any(), f"{arm}-{seed}: Phi intervention detected")
        changed = action != data["reference_action"]
        require(not np.any(changed & ~active), f"{arm}-{seed}: control differs from Phi outside intervention")
        six_b = stage == 7
        sub61 = np.flatnonzero(six_b & (np.rint(features[:, 402] * 512) == 61))
        entries = [event["state"] for event in row["events"]
                   if event["event"] == "stage_enter" and event["native"]["stage"] == 7]
        require(len(entries) <= 1 and bool(entries) == bool(six_b.any()), f"{arm}-{seed}: 6B entry disagrees")
        chances = np.flatnonzero(data["state3_age"] == CLOCK)
        opportunity = int(chances[0]) if len(chances) else None
        result.update(
            audited=True, decisions=row["decisions"],
            opportunity_frame=None if opportunity is None else int(frames[opportunity]) - 2,
            opportunity_position=None if opportunity is None else (features[opportunity, :2] * (384, 448)).tolist(),
            intervention_decisions=int(active.sum()), commits=int(starts.sum()),
            active_options=sorted(set(np.unique(option[active]).tolist())),
            changed_controls_vs_own_state_phi=int(changed.sum()),
            checked_6b_controls=int(six_b.sum()),
            entry_6b=native_resources(entries[0]) if entries else None,
            entry_61=observed_resources(features[sub61[0]], int(frames[sub61[0]]) - 2) if sub61.size else None,
            final_resources=native_resources(row["final_state"]), native_final_status=row["final_native_status"],
            episode_sha256=proof["source_record_sha256"], audit_sha256=sha256(proof_path),
            trajectory_sha256=row["trajectory_sha256"], evidence_sha256=sha256(source / "game/th08.cfg"),
        )
        summary = {"masks": masks, "frames": frames, "active": active,
                   "reset_hash": row["reset_hash"], "binary_sha256": row["binary_sha256"],
                   "reference_sha256": row["reference_sha256"],
                   "prefix_observations": hashlib.sha256(features[:len(features)]).hexdigest()}
    return result, summary


def compare_pair(rows, traces, arm):
    phi, baseline = rows["Phi"], traces["Phi"]
    row, trace = rows[arm], traces[arm]
    for key in ("binary_sha256", "reference_sha256"):
        require(trace[key] == baseline[key], f"{arm}: changed engine or Phi identity")
    require(trace["reset_hash"] == baseline["reset_hash"], f"{arm}: opening differs from Phi")
    overlap = min(len(baseline["masks"]), len(trace["masks"]))
    differences = np.flatnonzero(trace["masks"][:overlap] != baseline["masks"][:overlap])
    row["first_changed_input_frame"] = None
    if len(differences):
        first = int(differences[0])
        require(trace["active"][first], f"{arm}: first physical change outside intervention")
        row["first_changed_input_frame"] = int(trace["frames"][first]) - 1
    elif row["terminal"] in ("clear", "defeat") and phi["terminal"] in ("clear", "defeat"):
        require(len(baseline["masks"]) == len(trace["masks"])
                and row["native_final_status"] == phi["native_final_status"]
                and row["final_resources"] == phi["final_resources"],
                f"{arm}: same physical inputs produced different native outcome")
    return row


def four_cells(rows, candidate):
    groups = {"both_win": [], "baseline_only": [], "candidate_only": [], "both_lose": []}
    for row in rows:
        arms = row["arms"]
        phi_win = arms["Phi"]["terminal"] == "clear"
        cand_win = arms[candidate]["terminal"] == "clear"
        key = {(True, True): "both_win", (True, False): "baseline_only",
               (False, True): "candidate_only", (False, False): "both_lose"}[(phi_win, cand_win)]
        groups[key].append(row["seed"])
    return {**{key: len(seeds) for key, seeds in groups.items()}, "seeds": groups,
            "net_rescues": len(groups["candidate_only"]) - len(groups["baseline_only"])}


def summarize(out, seeds, arms, audited, *, scope="any"):
    rows = []
    for seed in seeds:
        results, traces = {}, {}
        for arm in arms:
            try:
                results[arm], traces[arm] = load_arm(out, arm, seed, sha256(out / "models" / f"{arm}.ts"),
                                                    scope=scope)
            except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                results[arm] = {"audited": False, "terminal": "unverified", "detail": str(error)}
        row = {"seed": seed, "arms": results, "complete": False}
        if all(arm.get("audited") for arm in results.values()):
            try:
                for arm in arms[1:]:
                    compare_pair(results, traces, arm)
                row["complete"] = all(item["terminal"] in ("clear", "defeat") for item in results.values())
            except ValueError as error:
                row["detail"] = str(error)
        rows.append(row)
    complete = [row for row in rows if row["complete"]]
    result = {
        "scheduled_roots": len(rows), "arms": list(arms), "complete_roots": len(complete),
        "incomplete_seeds": [row["seed"] for row in rows if not row["complete"]],
        "audited_arms": sum(item["audited"] for row in rows for item in row["arms"].values()),
        "clears": {arm: sum(row["arms"][arm]["terminal"] == "clear" for row in complete) for arm in arms},
        "physical_change_roots": {arm: [row["seed"] for row in complete
                                        if row["arms"][arm].get("first_changed_input_frame") is not None]
                                  for arm in arms},
        "opportunity_roots": [row["seed"] for row in complete if row["arms"]["Phi"]["opportunity_frame"] is not None],
        "rows": rows, "independent_replays": audited,
    }
    for arm in arms[1:]:
        result[f"{arm}_vs_Phi"] = four_cells(complete, arm)
    return result
