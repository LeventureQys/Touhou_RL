"""Compare earlier stage-61 controls from two exact Normal training prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import audit, reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import ACTOR_SHA, GAME_HASHES, PHI_SHA, identity
from tools.rl.v1724_stage5_handoff_screen import REGISTRY, registry
from touhou_rl.training_arena.logic import require_muted, sha256


COHORT = Path(".tmp_v1920_state3_replication_training_cohort_20261202")
PLAN_SHA = "63524ded638df4b94ab9d34286c891689d27c60b18c0613a5832a20be4b03dcb"
COHORT_SHA = "75f90bd0702b8ac9acd32438d18a85c493e75ad9690de9120073ee99c54bd295"
ORIGINS = {
    40209: (118708, "4a7f47a57e829ec710918884e0b7bf80758e796435ff9a928ba97d90bbe95bf8",
            "5dd7ed25fc46527fcdb0d5b334613c87d70ad926d2f78c762c72a145dde1c0e6"),
    40218: (118396, "f7d040c49ee675587747496141ad3773ab3bb2de29c648f144c8e5ac5acd7508",
            "3ed9347ea8a2df06771924ee99f839cbfcb6a2b86b6b1f56415e30b252999737"),
}
ROUTE = [0, 1, 2, 4, 5, 7]
AUDIO_FIELDS = ("musicMode", "playSounds", "musicVolume", "sfxVolume")
MAX_INSTANCES = 4


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def phase_and_timer(features):
    slots = features[:, 394:490].reshape(-1, 4, 24)
    boss = (slots[:, :, 0] > .5) & (slots[:, :, 1] > .5)
    current = slots[np.arange(len(features)), boss.argmax(axis=1)]
    visible = (boss.sum(axis=1) == 1) & (current[:, 3] > 0) & (current[:, 3] < 8)
    phase = np.rint(current[:, 8] * 512).astype(int)
    timer = np.rint(current[:, 5] * 3600).astype(int)
    return np.where(visible, phase, -1), np.where(visible, timer, -1)


def train_sources():
    plan_path, proof_path = COHORT / "plan.json", COHORT / "verification.json"
    require(sha256(plan_path) == PLAN_SHA and sha256(proof_path) == COHORT_SHA, "cohort identity changed")
    plan, proof = read(plan_path), read(proof_path)
    require(plan["training_only"] and proof["training_only"] and proof["all_actions_are_frozen_reference"],
            "sealed Phi training-only cohort required")
    panel = registry()
    require(all(panel.get(name) == digest for name, digest in plan["registered_final_panels"].items()),
            "previous final registry changed")
    final_seeds = {seed for name in panel for seed in read(REGISTRY / name)["seeds"]}
    eligible = set(plan["seeds"]) - set(plan["known_seeds_excluded_from_allocation"]) - final_seeds
    require(ORIGINS.keys() <= eligible, "origin is outside exclusive registered training roots")
    return plan, panel, {r["seed"]: r for r in proof["rows"]}


def checked_origin(seed, plan, row):
    frame, prefix_sha, observation_sha = ORIGINS[seed]
    index = frame // 2
    source = COHORT / "Phi" / f"campaign-{seed}"
    episode = read(source / "episode.json")
    require(sha256(source / "episode.json") == row["record_sha256"]
            and sha256(source / "trajectory.npz") == row["trajectory_sha256"] == episode["trajectory_sha256"],
            f"{seed}: archived episode or trajectory digest differs")
    require(episode["seed"] == seed and episode["start_stage"] == 0 and episode["warm_prefix"] is None
            and episode["natural_start"] and not episode["continues"] and row["all_physical_actions_equal_reference"],
            f"{seed}: archived natural Phi opening required")
    require(episode["checkpoint_sha256"] == plan["checkpoint_sha256"] and episode["reference_sha256"] == PHI_SHA
            and episode["binary_sha256"] == ACTOR_SHA and episode["decision_frames"] == 2,
            f"{seed}: archived policy or engine differs")
    require(episode["visited_stages"] == ROUTE and full_outcome(episode) == row["normal_cleared"],
            f"{seed}: archived Normal outcome differs")
    d = source_arrays(str(source))
    x = d["features"][index]
    phase, timer = phase_and_timer(x[None])
    require(int(d["frame"][index - 1]) == frame and d["stage"][index] == 7 and x.shape == (576,)
            and phase[0] == 61 and timer[0] == 450 and x[3] == 0 and (x[8] > .5 or x[11] > .5)
            and int(d["action"][index]) == 58, f"{seed}: unexpected origin frame, phase, resources or action")
    prefix = np.repeat(d["mask"][:index], 2).astype("<u2")
    require(hashlib.sha256(prefix).hexdigest() == prefix_sha
            and hashlib.sha256(x.astype("<f4")).hexdigest() == observation_sha, f"{seed}: origin digest differs")
    summary = {"seed": seed, "frame": frame, "source_index": index, "stage": 7, "ecl_subroutine": 61,
               "ecl_timer": 450, "Phi_action": 58, "Phi_clear": row["normal_cleared"],
               "prefix_u16le_sha256": prefix_sha, "observation_f32le_sha256": observation_sha}
    return source, episode, d, summary


def full_outcome(episode):
    status = episode["final_native_status"]
    require(episode["visited_stages"] == ROUTE and status["stage"] == 7
            and status["practice"] == status["retries"] == 0, "unexpected route or native flags")
    won = status["cleared"] == 1 and status["supervisor"] == 9
    lost = status["cleared"] == 0 and (status["retry_menu"] == 1 or status["supervisor"] == 9)
    require((won or lost) and won == episode["normal_cleared"], "native full ending required")
    return won


def arms_by_group(action):
    shoot_bomb = action % 4
    require(shoot_bomb == 2, "shoot on, Bomb off required")
    right, left = 4 * 3 + shoot_bomb, 4 * 7 + shoot_bomb
    return {
        "fixed": {"Phi": None, "right8": right, "right32": ((right, 16),)},
        "turn": {"Phi": None, **{f"right-left{steps * 2}": ((right, steps), (left, 16 - steps))
                                 for steps in (4, 8, 12)}},
    }


def summarize_arm(path, name, proof):
    episode = read(path / name / "episode.json")
    require(all(proof[key] for key in ("native_full576_replayed", "full_final_state_status_equal",
                                      "all_NN_actions_masks_memory_rewards_equal")), "independent replay incomplete")
    for directory, checks in ((path / name / "game", episode["audio"]),
                              (path / f"audit-{name}" / "engine/game", proof["replay_audio"])):
        require(len(checks) >= 3 and all(cfg.get(k) == 0 for cfg in checks for k in AUDIO_FIELDS),
                f"private audio history incomplete: {directory}")
        require_muted(directory)
    with np.load(path / name / "trajectory.npz", allow_pickle=False) as data:
        features, frames = data["features"], data["frame"]
        phase, timer = phase_and_timer(features)
        mobile = (features[:, 8] > .5) | (features[:, 11] > .5)
        hit = mobile & np.r_[features[1:, 10] > .5, False]
        deaths = data["native_deaths_delta"]
        hits = [{"observed_by_frame": int(frames[idx]), "ecl_before": int(phase[idx]), "timer_before": int(timer[idx])}
                for idx in np.flatnonzero(hit)]
        reached67 = frames[phase == 67]
        death_frames = frames[deaths > 0]
        by_stage = {str(stage): int(deaths[phase == stage].sum()) for stage in (61, 67)}
    return {"arm": name, "normal_cleared": full_outcome(episode), "native_final_status": episode["final_native_status"],
            "origin_state": proof["origin_state"], "origin_native": proof["origin_native"],
            "baseline_exact_source_suffix": proof["baseline_exact_source_suffix"], "decisions": proof["decisions"],
            "physical_changes_vs_current_Phi": proof["physical_changes_vs_current_Phi"],
            "independent_proof_sha256": sha256(path / f"audit-{name}" / "verification.json"),
            "hits": hits, "death_frames_observed_by": death_frames.tolist(), "deaths_by_phase_before_step": by_stage,
            "first_67_frame": int(reached67[0]) - 2 if len(reached67) else None}


def run(out, plan, panel, rows, inputs):
    out.mkdir(exist_ok=False)
    save_json(out / "plan.json", {"training_only": True, "cohort_sha256": COHORT_SHA, "origins": inputs,
                                 "registered_final_panels": panel, "Phi_sha256": PHI_SHA, "binary_sha256": ACTOR_SHA,
                                 "game_sha256": GAME_HASHES, "source_sha256": sha256(__file__),
                                 "SDL_AUDIODRIVER": "dummy", "max_live_instances": MAX_INSTANCES,
                                 "arms": arms_by_group(58), "new_gradient_updates": 0})
    reports = []
    try:
        with ProcessPoolExecutor(max_workers=MAX_INSTANCES, mp_context=multiprocessing.get_context("spawn")) as pool:
            for seed in ORIGINS:
                source, episode, data, origin = checked_origin(seed, plan, rows[seed])
                unique = {}
                for group, arms in arms_by_group(origin["Phi_action"]).items():
                    path = out / f"seed-{seed}-{group}"
                    run_state(path, source, episode, data, origin["source_index"], reference(), arms=arms,
                              selection="stage 61 timer 450 matched training prefixes", max_workers=MAX_INSTANCES)
                    jobs = [(path / name, path / f"audit-{name}", True) for name in arms]
                    checks = list(pool.map(audit, jobs))
                    group_reports = [summarize_arm(path, name, proof) for name, proof in zip(arms, checks)]
                    baseline = group_reports[0]
                    require(baseline["baseline_exact_source_suffix"], f"{seed}/{group}: Phi does not match archived suffix")
                    for branch in group_reports:
                        require(branch["origin_state"] == baseline["origin_state"]
                                and branch["origin_native"] == baseline["origin_native"], "different paired native origin")
                    if "Phi" in unique:
                        require(baseline["origin_state"] == unique["Phi"]["origin_state"]
                                and baseline["origin_native"] == unique["Phi"]["origin_native"], "repeated Phi origin changed")
                    for branch in group_reports:
                        unique.setdefault(branch["arm"], branch)
                    reports.append({"seed": seed, "group": group, "arms": group_reports})
                    save_json(out / "progress.json", {"completed_groups": reports})
        require(registry() == panel, "final registry changed during training slice")
    except Exception as exc:
        save_json(out / "execution_failure.json", {"error": repr(exc), "completed_groups": reports})
        raise

    unique = {(group["seed"], branch["arm"]): branch for group in reversed(reports) for branch in group["arms"]}
    paired = {str(seed): {name: branch for (root, name), branch in unique.items() if root == seed} for seed in ORIGINS}
    save_json(out / "verification.json", {"training_only": True, "independent_origins": len(paired),
              "audited_replays": sum(len(group["arms"]) for group in reports), "unique_audited_suffixes": len(unique),
              "actual_controls_with_repeated_Phi": sum(branch["decisions"] for group in reports for branch in group["arms"]),
              "unique_suffix_controls": sum(branch["decisions"] for branch in unique.values()),
              "new_gradient_updates": 0, "new_final_allocation": False, "paired_outcomes": paired})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-inputs", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    require(__debug__, "native replay helpers require enabled assertions")
    require(args.verify_inputs or os.environ.get("SDL_AUDIODRIVER") == "dummy", "set SDL_AUDIODRIVER=dummy before running")
    identity()
    plan, panel, rows = train_sources()
    inputs = [checked_origin(seed, plan, rows[seed])[3] for seed in ORIGINS]
    print(json.dumps({"verified_inputs": inputs, "registered_final_panels": panel}), flush=True)
    if args.out is not None:
        run(args.out, plan, panel, rows, inputs)


if __name__ == "__main__":
    main()
