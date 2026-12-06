"""Pair one stage-67 intervention on a real relay and a matched Phi win."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from tools.rl.normal_l02_early61 import (
    COHORT, ROUTE, full_outcome, phase_and_timer, read, require, train_sources,
)
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1058_terminal_branch_teacher import RECIPE
from tools.rl.v1508_early_stage_paired_endings import prior_actions, restore
from tools.rl.v1509_early_stage_paired_audit import reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import ACTOR_SHA, BINARY, GAME, GAME_HASHES, PHI_SHA, identity
from tools.rl.v1724_stage5_handoff_screen import REGISTRY, registry
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import require_muted, sha256


RELAY = Path(".tmp_norm_l02_relay_preflight_20261206")
RELAY_PROOF = "e154a305a9be5d69b0296f24b11b3b22dec65c599bbb9efa1561a7292c3f0add"
LEGACY = Path(".tmp_v1072_earlier_branch_teacher_20261130/choice-20-group-2/campaign-36440")
LEGACY_EPISODE = "179036b0461abb343020472cfaad84a000718955a60056a50f674a394f49dc40"
LEGACY_PLAN = "fc3203fce00e97aaa66ed4055b87642b46b977643f46e79d532113d67cc2dcc7"
RELAY_PREFIX = "bcc59d51b02d50f626e1bcfa4c52a1edfaa72e36768ce3e65954c9294d9bae07"
RELAY_LEGACY_OBSERVATION = "97599ee95b860a116cc5b1433d9e538fd869409f90f8dce88a8ced20748eabd1"
WIN_PREFIX = "02e63191a8b85ae6ca14492dbdb5d0b0cb76ded0ce22ecfd5cb80ef00ec83ece"
WIN_OBSERVATION = "0d1198c2c78d54be4faa27efbc615e6d3cb16486cd7ec706a983715b2699e15c"
ARMS = {"Phi": None, "focus-left8": 66, "focus-right8": 50}
AUDIO_FIELDS = ("musicMode", "playSounds", "musicVolume", "sfxVolume")


def digest(array, dtype):
    return hashlib.sha256(array.astype(dtype, copy=False).tobytes()).hexdigest()


def check_67(vector):
    require(vector.shape == (576,), "full 576 anchor observation required")
    phase, timer = phase_and_timer(vector[None])
    require(phase[0] == 67 and timer[0] == 267 and vector[3] == 0 and vector[8] > .5,
            "expected stage 67 timer 267, zero Bomb and mobile")
    with torch.inference_mode():
        require(int(prior_actions(reference(), vector[None])[0]) == 38, "anchor Phi action differs")


def inputs():
    plan, panels, training = train_sources()
    final_seeds = {seed for name in panels for seed in read(REGISTRY / name)["seeds"]}
    require({36440, 40225}.isdisjoint(final_seeds), "training root in final registry")
    require(40225 in plan["seeds"] and 40225 not in plan["known_seeds_excluded_from_allocation"],
            "original win must be a registered training root")
    require(sha256(LEGACY.parent.parent / "plan.json") == LEGACY_PLAN and
            any(x["seed"] == 36440 for x in read(LEGACY.parent.parent / "plan.json")["states"]),
            "36440 training source identity differs")
    require(sha256(LEGACY / "episode.json") == LEGACY_EPISODE, "36440 historical loss identity differs")
    require(sha256(RELAY / "verification.json") == RELAY_PROOF, "full native relay replay proof differs")
    proof, old = read(RELAY / "verification.json"), read(LEGACY / "episode.json")
    require(proof["complete_historical_suffix_replayed"] and proof["exact_legacy_observations"] == 1382
            and proof["post_intervention_Phi_controls"] == 1366 and proof["historical_loss_reproduced"],
            "expected verified full native relay replay and Phi continuation")
    prefix_path, anchor_path = RELAY / "anchor-prefix.npy", RELAY / "anchor-576.npy"
    prefix = np.load(prefix_path, allow_pickle=False)
    observation = np.load(anchor_path, allow_pickle=False)
    require(prefix.shape == (119968,) and prefix.dtype == np.dtype("<u2")
            and sha256(prefix_path) == proof["prefix_artifact_sha256"]
            and digest(prefix, "<u2") == proof["prefix_u16le_sha256"] == RELAY_PREFIX
            and sha256(anchor_path) == proof["anchor_576_artifact_sha256"]
            and digest(observation[:522], "<f4") == proof["legacy_observation_sha256"] == RELAY_LEGACY_OBSERVATION,
            "locked relay input or observation digest differs")
    anchor = proof["reconstructed_anchor"]
    require(anchor["frame"] == 119968 and anchor["cooldown"] == 0 and anchor["prior_physical_action"] == 38
            and np.all(prefix[-2:] == action_mask(38)) and proof["native_final_status"] == old["final_native_status"],
            "relay prime or ending differs")
    check_67(observation)

    item = training[40225]
    source = COHORT / "Phi/campaign-40225"
    original, d = read(source / "episode.json"), source_arrays(str(source))
    require(sha256(source / "episode.json") == item["record_sha256"]
            and sha256(source / "trajectory.npz") == original["trajectory_sha256"] == item["trajectory_sha256"]
            and original["reference_sha256"] == PHI_SHA and original["binary_sha256"] == ACTOR_SHA
            and original["seed"] == 40225 and original["natural_start"] and original["warm_prefix"] is None
            and item["all_physical_actions_equal_reference"] and full_outcome(original), "expected locked original win")
    index = 61066
    require(d["frame"][index - 1] == 122132 and d["stage"][index] == 7 and d["action"][index] == 38
            and digest(np.repeat(d["mask"][:index], 2), "<u2") == WIN_PREFIX
            and digest(d["features"][index], "<f4") == WIN_OBSERVATION, "40225 origin differs")
    check_67(d["features"][index])
    return panels, (prefix, observation, anchor, old), (index, original, d)


def restore_relay(env, relay):
    prefix, expected, anchor, old = relay
    require(env.reset(36440) == old["reset_state"] and env.reset_reply["hash"] == old["reset_hash"],
            "relay reset state differs")
    _, info = env.sequence(prefix[:-2])
    require(not info["terminated"], "relay prefix ended early")
    env.observe(38, 0, RECIPE)
    state, vector, cooldown, info, status = env.fast_step(38, action_mask(38), 0, RECIPE, 2)
    require(not info["terminated"] and env.frames == anchor["frame"] and state == anchor["state"]
            and status == anchor["native"] and cooldown == anchor["cooldown"] and np.array_equal(vector, expected),
            "restored relay anchor differs from captured native state or observation")
    return state, vector, cooldown, status


def suffix(path, seed, arm, relay, win, expected=None):
    trace = {key: [] for key in ("features", "action", "mask", "frame", "deaths_delta")}
    with CampaignLogicEnv(BINARY, GAME, path) as env, torch.inference_mode():
        index, original, original_trace = win
        if seed == 36440:
            state, x, cooldown, status = restore_relay(env, relay)
            original = relay[-1]
        else:
            state, x, cooldown, status = restore(env, original, original_trace, index)
        require_muted(env.data)
        check_67(x)
        origin_state, origin_native = dict(state), dict(status)
        first_death = None
        j = 0
        while env.frames < 180000:
            require(state["stage"] == 7 and status["practice"] == status["retries"] == 0, "stage or native flags changed")
            prior = int(prior_actions(reference(), x[None])[0])
            action = ARMS[arm] if arm != "Phi" and j < 4 else prior
            mask = action_mask(action)
            if expected is not None:
                require(j < len(expected["frame"]) and np.array_equal(x, expected["features"][j])
                        and action == expected["action"][j] and mask == expected["mask"][j],
                        f"independent observation/input mismatch at frame {env.frames}")
            if arm == "Phi" and seed == 40225:
                require(np.array_equal(x, original_trace["features"][index + j])
                        and action == original_trace["action"][index + j], "40225 Phi differs from archived suffix")
            following, next_x, cooldown, info, status = env.fast_step(action, mask, cooldown, RECIPE, 2)
            delta = following["deaths"] - state["deaths"]
            if delta > 0 and first_death is None:
                phase, timer = phase_and_timer(x[None])
                first_death = {"observed_by_frame": env.frames, "phase_before_step": int(phase[0]),
                               "timer_before_step": int(timer[0])}
            for key, value in zip(trace, (x, action, mask, env.frames, delta)):
                trace[key].append(value)
            state, x = following, next_x
            j += 1
            if info["terminated"] or (env.frames % 64 == 0 and (status["retry_menu"] or status["supervisor"] == 9)):
                break
        else:
            raise RuntimeError("frame cap: branch outcome unavailable")
        won = status["stage"] == 7 and status["cleared"] == 1 and status["supervisor"] == 9
        full_outcome({"visited_stages": ROUTE, "final_native_status": status, "normal_cleared": won})
        if arm == "Phi":
            require(state == original["final_state"] and status == original["final_native_status"],
                    "Phi native ending differs from archival ending")
        env.close()
        require_muted(env.data)
        require(len(env.audio) >= 3 and all(a.get(k) == 0 for a in env.audio for k in AUDIO_FIELDS),
                "private mute history incomplete")
        result = {"seed": seed, "arm": arm, "decisions": j, "origin_state": origin_state, "origin_native": origin_native,
                  "first_death": first_death, "frames": env.frames, "final_state": state,
                  "final_native_status": status, "normal_cleared": won, "audio": env.audio}
    actual = {key: np.asarray(value) for key, value in trace.items()}
    if expected is not None:
        require(all(np.array_equal(data, expected[key]) for key, data in actual.items()),
                "independent full native suffix differs")
    return result, actual


def run(out, panels, relay, win):
    out.mkdir(exist_ok=False)
    save_json(out / "plan.json", {"training_only": True, "seed_frames": {36440: 119968, 40225: 122132},
                                 "arms": ARMS, "forced_frames": 8, "Phi_sha256": PHI_SHA, "binary_sha256": ACTOR_SHA,
                                 "game_sha256": GAME_HASHES, "SDL_AUDIODRIVER": "dummy", "max_live_instances": 1,
                                 "relay_proof_sha256": RELAY_PROOF, "source_sha256": sha256(__file__),
                                 "registered_final_panels": panels, "new_gradient_updates": 0})
    rows = []
    try:
        for seed in (36440, 40225):
            baseline = None
            for arm in ARMS:
                path = out / f"{seed}-{arm}"
                record, actual = suffix(path, seed, arm, relay, win)
                if baseline is None:
                    baseline = record
                require(record["origin_state"] == baseline["origin_state"] and record["origin_native"] == baseline["origin_native"],
                        "paired branch origin differs")
                np.savez_compressed(path / "trajectory.npz", **actual)
                save_json(path / "episode.json", record)
                audit = out / f"audit-{seed}-{arm}"
                with np.load(path / "trajectory.npz", allow_pickle=False) as recorded:
                    expected = {key: recorded[key] for key in recorded.files}
                checked, _ = suffix(audit, seed, arm, relay, win, expected=expected)
                require(all(checked[k] == v for k, v in record.items() if k != "audio"), "independent native ending differs")
                save_json(audit / "verification.json", {**checked, "native_576_inputs_final_equal": True,
                          "trajectory_sha256": sha256(path / "trajectory.npz"), "episode_sha256": sha256(path / "episode.json")})
                rows.append({**record, "proof_sha256": sha256(audit / "verification.json"),
                             "original_win_regressed": baseline["normal_cleared"] and not record["normal_cleared"],
                             "relay_loss_rescued": not baseline["normal_cleared"] and record["normal_cleared"]})
                save_json(out / "progress.json", {"audited_arms": rows})
        require(registry() == panels, "seed registry changed during run")
    except Exception as error:
        save_json(out / "execution_failure.json", {"error": repr(error), "audited_arms": rows})
        raise
    save_json(out / "verification.json", {"training_only": True, "independent_origins": 2,
              "complete_independent_replays": len(rows), "control_decisions_audited": sum(r["decisions"] for r in rows),
              "new_gradient_updates": 0, "new_final_allocation": False, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-inputs", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    require(__debug__, "native replay helpers require enabled assertions")
    require(args.verify_inputs or os.environ.get("SDL_AUDIODRIVER") == "dummy", "set SDL_AUDIODRIVER=dummy")
    identity()
    panels, relay, win = inputs()
    print("verified stage67 timer267: 36440 frame119968, 40225 frame122132", flush=True)
    if args.out is not None:
        run(args.out, panels, relay, win)


if __name__ == "__main__":
    main()
