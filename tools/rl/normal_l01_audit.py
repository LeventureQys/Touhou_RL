"""Summarize independently replayed Normal stage-five intervention campaigns."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.rl.v431_audio_cfg_audit import decode
from touhou_rl.training_arena.logic import sha256


ARMS = ("Phi", "fixed", "student")
ROUTE = [0, 1, 2, 4, 5, 7]
CLOCK = 85
OPTION = 17
AUDIO_FIELDS = ("musicMode", "playSounds", "musicVolume", "sfxVolume")
RESOURCE_FIELDS = ("lives_remaining", "bombs_remaining", "player_power", "deaths")
PROOF_FIELDS = (
    "all_actual72_inputs_equal", "all_option_memory_equal", "native_events_and_terminal_reward_equal",
    "all_replayed576_equal", "native_final_equal", "all_state3_clocks_audited",
)


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def native_resources(state: dict) -> dict:
    return {"frame": state["frame"], **{field: state[field] for field in RESOURCE_FIELDS}}


def observed_resources(features: np.ndarray, frame: int) -> dict:
    stock = np.rint(features[2:6] * (4, 8, 128, 4)).astype(int)
    return {"frame": frame, **dict(zip(RESOURCE_FIELDS, stock.tolist()))}


def terminal(row: dict) -> str:
    status = row["final_native_status"]
    route = row["visited_stages"]
    require(route == ROUTE[:len(route)], "unexpected stage path")
    require(status["practice"] == status["retries"] == 0, "practice or continues")
    if row["end"] == "frame_cap":
        return "frame_cap"
    clear = route == ROUTE and status["stage"] == 7 and status["cleared"] == 1 and status["supervisor"] == 9
    require(row["normal_cleared"] == clear and (row["end"] == "normal_clear") == clear, "normal clear flags disagree")
    if clear:
        return "clear"
    if status["cleared"] == 0 and (status["retry_menu"] == 1 or status["supervisor"] == 9):
        return "defeat"
    return "unexpected_terminal"


def read_arm(out: Path, arm: str, seed: int, checkpoint_hash: str) -> tuple[dict, dict]:
    source = out / arm / f"campaign-{seed}"
    audit = out / "audit" / f"{arm}-{seed}"
    episode_path = source / "episode.json"
    proof_path = audit / "verification.json"
    row = read(episode_path)
    result = {"end": row["end"], "terminal": terminal(row), "frames": row["frames"]}
    if not proof_path.is_file():
        return {**result, "audited": False, "detail": "missing independent replay"}, {}

    proof = read(proof_path)
    require(all(proof.get(field) is True for field in PROOF_FIELDS), "independent action/native audit incomplete")
    require(proof["source_record_sha256"] == sha256(episode_path), "episode digest mismatch")
    require(row["checkpoint_sha256"] == proof["checkpoint_sha256"] == checkpoint_hash, "checkpoint digest mismatch")
    trace = source / "trajectory.npz"
    require(row["trajectory_sha256"] == sha256(trace), "trajectory digest mismatch")
    require(row["seed"] == seed and row["start_stage"] == 0 and row["natural_start"] and row["warm_prefix"] is None
            and not row["continues"] and row["mode"] == "student", "natural deterministic opening required")
    require(row["decision_frames"] == 2 and row["commitment_frames"] == 8, "unexpected action timing")
    for state in (row["reset_state"], row["final_state"]):
        require(state["character"] == state["shot_type"] == 0 and state["difficulty"] == 1, "expected Normal team 0")
    for path, records in ((source / "game/th08.cfg", row["audio"]),
                          (audit / "engine/game/th08.cfg", proof["replay_audio"])):
        require(len(records) >= 3 and all(cfg.get(key) == 0 for cfg in records for key in AUDIO_FIELDS),
                f"mute history incomplete: {path}")
        cfg = decode(path) or {}
        require(all(cfg.get(key) == 0 for key in AUDIO_FIELDS), f"private audio not muted: {path}")

    with np.load(trace, allow_pickle=False) as data:
        features, stage, frames = data["features"], data["stage"], data["frame"]
        action, option, masks = data["action"], data["option"], data["mask"]
        active = option != 0
        commits = np.flatnonzero(active & data["option_decision"].astype(bool))
        times = data["state3_age"]
        chances = np.flatnonzero(times == CLOCK)
        opportunity = int(chances[0]) if len(chances) else None
        active_rows = np.flatnonzero(active)
        cutoff = len(features) if opportunity is None else opportunity + 1
        require(features.shape == (row["decisions"], 576), "unexpected observation dimensions")
        require(proof["decisions"] == row["decisions"] and proof["normal_cleared"] == row["normal_cleared"],
                "independent decisions/outcome mismatch")
        require(row["stage5_state3_ages"] == proof["stage5_state3_ages"] == [CLOCK]
                and proof["state3_queries"] == int(opportunity is not None), "expected sole age-85 opportunity")
        require(np.all(option[active] == OPTION) and len(commits) == proof["state3_commits"] <= 1,
                "intervention must be a single option 17 commitment")
        if len(commits):
            require(int(commits[0]) == opportunity and 1 <= len(active_rows) <= 4
                    and np.array_equal(active_rows, np.arange(commits[0], commits[0] + len(active_rows))),
                    "intervention outside age-85 commitment")
        require(np.all(stage[active] == 5) and np.all(features[active, 11] > .5)
                and np.all(features[active, 8] < .5) and np.all(features[active, 3] == 0),
                "intervention outside stage-five state-3 zero-Bomb window")
        if arm == "Phi":
            require(not len(active_rows), "Phi intervention detected")
        if arm == "fixed":
            require(bool(len(commits)) == (opportunity is not None), "fixed arm did not exercise opportunity")

        baseline_differences = action != data["reference_action"]
        require(not np.any(baseline_differences & ~active), "control differs from Phi outside intervention")
        in_6b = stage == 7
        stage61 = np.flatnonzero(in_6b & (np.rint(features[:, 402] * 512) == 61))
        entries = [event["state"] for event in row["events"]
                   if event["event"] == "stage_enter" and event["native"]["stage"] == 7]
        require(len(entries) <= 1 and bool(entries) == bool(in_6b.any()), "6B entry disagrees with trace")
        result.update(
            audited=True, decisions=row["decisions"],
            opportunity_frame=None if opportunity is None else int(frames[opportunity]) - 2,
            opportunity_resources=None if opportunity is None else observed_resources(features[opportunity], int(frames[opportunity]) - 2),
            opportunity_position=None if opportunity is None else (features[opportunity, :2] * (384, 448)).tolist(),
            opportunity_ecl_subroutine=None if opportunity is None else int(np.rint(features[opportunity, 402] * 512)),
            committed=bool(len(commits)), intervention_decisions=int(active.sum()),
            changed_controls_vs_own_state_phi=int(baseline_differences.sum()), checked_6b_controls=int(in_6b.sum()),
            entry_6b=native_resources(entries[0]) if entries else None,
            entry_61=observed_resources(features[stage61[0]], int(frames[stage61[0]]) - 2) if stage61.size else None,
            final_resources=native_resources(row["final_state"]), native_final_status=row["final_native_status"],
            episode_sha256=proof["source_record_sha256"], audit_sha256=sha256(proof_path),
            trajectory_sha256=row["trajectory_sha256"],
        )
        comparison = {"masks": masks, "frames": frames, "active": active,
                      "reset_hash": row["reset_hash"], "binary_sha256": row["binary_sha256"],
                      "reference_sha256": row["reference_sha256"],
                      "prefix_observations": hashlib.sha256(features[:cutoff]).hexdigest()}
    return result, comparison


def compare_seed(rows: dict, traces: dict) -> None:
    phi, baseline = rows["Phi"], traces["Phi"]
    for arm in ARMS[1:]:
        row, trace = rows[arm], traces[arm]
        require(all(trace[key] == baseline[key] for key in ("binary_sha256", "reference_sha256")),
                f"{arm}: changed engine or Phi identity")
        require(trace["reset_hash"] == baseline["reset_hash"] and
                trace["prefix_observations"] == baseline["prefix_observations"] and
                row["opportunity_frame"] == phi["opportunity_frame"], f"{arm}: opening/trigger prefix differs from Phi")
        overlap = min(len(baseline["masks"]), len(trace["masks"]))
        first_diffs = np.flatnonzero(trace["masks"][:overlap] != baseline["masks"][:overlap])
        row["first_changed_input_frame"] = None
        if len(first_diffs):
            first = int(first_diffs[0])
            require(trace["active"][first], f"{arm}: first physical change outside intervention")
            row["first_changed_input_frame"] = int(trace["frames"][first]) - 1
        elif row["terminal"] in ("clear", "defeat") and phi["terminal"] in ("clear", "defeat"):
            require(len(baseline["masks"]) == len(trace["masks"]) and
                    row["native_final_status"] == phi["native_final_status"] and
                    row["final_resources"] == phi["final_resources"], f"{arm}: same physical inputs produced different native outcome")


def four_cells(rows: list[dict], baseline: str, candidate: str) -> dict:
    labels = {
        (True, True): "both_win", (True, False): "baseline_only",
        (False, True): "candidate_only", (False, False): "both_lose",
    }
    groups = {key: [] for key in labels.values()}
    for row in rows:
        arms = row["arms"]
        result = (arms[baseline]["terminal"] == "clear", arms[candidate]["terminal"] == "clear")
        groups[labels[result]].append(row["seed"])
    return {**{key: len(seeds) for key, seeds in groups.items()}, "seeds": groups,
            "net_rescues": len(groups["candidate_only"]) - len(groups["baseline_only"])}


def summarize(out: Path, seeds: list[int]) -> dict:
    """Summarize only verified complete groups; keep all scheduled roots visible."""
    plan = read(out / "plan.json")
    planned = set(plan["seeds"]) | set(plan.get("replication_seeds", []))
    require(len(seeds) == len(set(seeds)) and set(seeds) <= planned, "unregistered or duplicate seed request")
    checkpoint_hashes = plan["checkpoints_sha256"]
    for arm in ARMS:
        require(sha256(out / "models" / f"{arm}.ts") == checkpoint_hashes[arm], f"{arm}: frozen checkpoint changed")
    rows = []
    for seed in seeds:
        arms, traces = {}, {}
        for arm in ARMS:
            try:
                arms[arm], traces[arm] = read_arm(out, arm, seed, checkpoint_hashes[arm])
            except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                arms[arm] = {"audited": False, "terminal": "unverified", "detail": str(error)}
        row = {"seed": seed, "arms": arms, "complete": False}
        if all(arm.get("audited") for arm in arms.values()):
            try:
                compare_seed(arms, traces)
                row["complete"] = all(arm["terminal"] in ("clear", "defeat") for arm in arms.values())
            except ValueError as error:
                row["detail"] = str(error)
        rows.append(row)

    complete = [row for row in rows if row["complete"]]
    return {
        "scheduled_roots": len(rows), "complete_paired_roots": len(complete),
        "incomplete_seeds": [row["seed"] for row in rows if not row["complete"]],
        "audited_arms": sum(arm["audited"] for row in rows for arm in row["arms"].values()),
        "capped_arms": sum(arm.get("terminal") == "frame_cap" for row in rows for arm in row["arms"].values()),
        "fixed_vs_Phi": four_cells(complete, "Phi", "fixed"),
        "student_vs_Phi": four_cells(complete, "Phi", "student"),
        "student_vs_fixed": four_cells(complete, "fixed", "student"),
        "opportunity_roots": [row["seed"] for row in complete if row["arms"]["Phi"]["opportunity_frame"] is not None],
        "physical_change_roots": {
            arm: [row["seed"] for row in complete if row["arms"][arm]["first_changed_input_frame"] is not None]
            for arm in ARMS[1:]
        },
        "rows": rows,
    }
