"""Rebuild the historical 36440 stage-67 relay from recorded physical inputs."""

import argparse
from hashlib import sha256 as digest
import json
import os
from pathlib import Path

import numpy as np
import torch

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1508_early_stage_paired_endings import prior_actions
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, GAME_HASHES, RECIPE, REFERENCE, identity
from tools.rl.v1724_stage5_handoff_screen import REGISTRY, registry
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import require_muted, sha256

OLD = Path(".tmp_v1072_earlier_branch_teacher_20261130/choice-20-group-2/campaign-36440")
ANCHORED_FRAME = 119968
SEED = 36440
SOURCE_DIGESTS = {
    "episode.json": "179036b0461abb343020472cfaad84a000718955a60056a50f674a394f49dc40",
    "trajectory.npz": "0463f54783a52e25b92db266a1a27750a0973d44d6f2e6922505d8a185ad6aeb",
}
PREFIX_DIGESTS = {
    "metadata.json": "0c66646e8ef4958dd925bb47285f1505105d88856b4e6d0cbc96ac183fd178a5",
    "prefix.npy": "f05bf5fbaaa2ee1159e9612145c61a533f8c7cb00b0ac0ba4166c62860e888a3",
    "expected_observation.npy": "3469c12217037105fd5f7793b1c2e040a025d7f49108150dc45e982dfa972d72",
}
ANCHOR_PREFIX = "bcc59d51b02d50f626e1bcfa4c52a1edfaa72e36768ce3e65954c9294d9bae07"
ANCHOR_OBSERVATION_522 = "97599ee95b860a116cc5b1433d9e538fd869409f90f8dce88a8ced20748eabd1"


def checked(path, manifest):
    for name, checksum in manifest.items():
        assert sha256(path / name) == checksum, (path, name)
    record = "episode.json" if "episode.json" in manifest else "metadata.json"
    return json.loads((path / record).read_bytes())


def run(out: Path):
    assert __debug__ and os.environ.get("SDL_AUDIODRIVER") == "dummy"
    identity()
    panels = registry()
    assert panels and all(SEED not in json.loads((REGISTRY / name).read_bytes())["seeds"] for name in panels)
    row = checked(OLD, SOURCE_DIGESTS)
    assert row["seed"] == SEED and row["mode"] == "branch_probe" and row["forced_first_action"] == 42
    assert row["forced_action_steps"] == 16 and row["visited_stages"] == [0, 1, 2, 4, 5, 7]
    prefix_dir = Path(row["warm_prefix"]["folder"])
    meta = checked(prefix_dir, PREFIX_DIGESTS)
    assert sha256(Path(meta["source"]) / "episode.json") == meta["source_record_sha256"]
    assert meta["binary_sha256"] == sha256(BINARY) and meta["checkpoint_sha256"] == sha256(REFERENCE)
    assert meta["frames"] == row["warm_prefix"]["frames"] == 117364
    prefix = np.load(prefix_dir / "prefix.npy", allow_pickle=False)
    legacy_vector = np.load(prefix_dir / "expected_observation.npy", allow_pickle=False)
    with np.load(OLD / "trajectory.npz", allow_pickle=False) as trace:
        x, actions, masks, frames = (trace[key] for key in ("features", "action", "mask", "frame"))
    index = (ANCHORED_FRAME - len(prefix)) // 2
    assert x.shape == (row["decisions"], 522) and len(prefix) == meta["frames"]
    assert int(frames[index - 1]) == ANCHORED_FRAME and np.all(np.diff(np.r_[len(prefix), frames]) == 2)
    assert np.all(actions[:16] == 42)
    assert all(action_mask(a) == m for a, m in zip(actions, masks))
    torch.set_num_threads(1)
    with torch.inference_mode():
        predicted = prior_actions(torch.jit.load(str(REFERENCE)).eval(), x)
    assert np.array_equal(predicted[16:], actions[16:])
    candidate_prefix = np.concatenate([prefix, np.repeat(masks[:index], 2)]).astype("<u2")
    assert digest(candidate_prefix.tobytes()).hexdigest() == ANCHOR_PREFIX
    assert digest(x[index].astype("<f4").tobytes()).hexdigest() == ANCHOR_OBSERVATION_522
    out.mkdir(exist_ok=False)
    save_json(out / "plan.json", {"seed": SEED, "training_only": True,
              "source_branch": str(OLD), "source_sha256": SOURCE_DIGESTS,
              "source_warm_prefix_sha256": PREFIX_DIGESTS, "script_sha256": sha256(__file__),
              "Phi_sha256": sha256(REFERENCE), "binary_sha256": sha256(BINARY),
              "game_sha256": GAME_HASHES, "acceptance_registry": panels, "assemble_frame": ANCHORED_FRAME,
              "SDL_AUDIODRIVER": "dummy", "new_gradient_updates": 0})
    prime = meta["prime_tail"]
    with CampaignLogicEnv(BINARY, GAME, out / "replay") as env:
        assert env.reset(SEED) == row["reset_state"] and env.reset_reply["hash"] == row["reset_hash"]
        _, seq = env.sequence(prefix[:-2])
        assert not seq["terminated"]
        env.observe(prime["previous"], prime["cooldown"], RECIPE)
        state, vector, cooldown, info, status = env.fast_step(prime["action"], prime["mask"], prime["cooldown"], RECIPE, 2)
        assert state == meta["state"] and status == meta["native"] and not info["terminated"]
        assert np.array_equal(vector[:522], legacy_vector)
        anchor = {}
        for j, (action, mask, frame) in enumerate(zip(actions, masks, frames)):
            assert np.array_equal(vector[:522], x[j]), (j, env.frames, "legacy observation mismatch")
            assert state["stage"] == 7 and status["practice"] == status["retries"] == 0
            if j == index:
                assert env.frames == ANCHORED_FRAME and state["bombs_remaining"] == 0
                assert int(round(float(vector[402]) * 512)) == 67
                anchor = {"frame": env.frames, "decision_index_in_suffix": j, "state": dict(state),
                          "native": dict(status), "current_observation": vector.astype("<f4").copy(),
                          "phase": 67, "boss_timer": int(round(float(vector[399]) * 3600)),
                          "prior_physical_action": int(predicted[j]), "cooldown": cooldown}
            state, vector, cooldown, info, status = env.fast_step(int(action), int(mask), cooldown, RECIPE, 2)
            assert env.frames == frame
        assert state == row["final_state"] and status == row["final_native_status"]
        assert status["cleared"] == 0 and status["supervisor"] == 9
        assert anchor and anchor["boss_timer"] == 267
    require_muted(out / "replay/game")
    assert registry() == panels
    np.save(out / "anchor-576.npy", anchor.pop("current_observation"))
    np.save(out / "anchor-prefix.npy", candidate_prefix)
    save_json(out / "verification.json", {
        "seed": SEED, "complete_historical_suffix_replayed": True, "exact_legacy_observations": len(actions),
        "post_intervention_Phi_controls": len(actions) - 16, "reconstructed_anchor": anchor,
        "historical_loss_reproduced": True, "native_final_status": status, "new_interventions": 0,
        "new_gradient_updates": 0, "private_audio_checks": env.audio,
        "anchor_576_artifact_sha256": sha256(out / "anchor-576.npy"),
        "prefix_artifact_sha256": sha256(out / "anchor-prefix.npy"),
        "prefix_u16le_sha256": ANCHOR_PREFIX, "legacy_observation_sha256": ANCHOR_OBSERVATION_522,
    })
    print("stage-67 relay anchor verified", ANCHORED_FRAME, "complete historical controls", len(actions), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

