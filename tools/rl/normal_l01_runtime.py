"""Run the preregistered NORM-L01 single-intervention pilot in native Normal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import socket
import time

import numpy as np
import torch

from tools.rl.normal_l01_gate import GateScorer, fit_gate
from tools.rl.normal_l01_audit import summarize
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1352_temporal_option_campaigns import batch_campaigns
from tools.rl.v1508_early_stage_paired_endings import restore
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, GAME_HASHES, RECIPE, REFERENCE, identity
from tools.rl.v1724_stage5_handoff_screen import REGISTRY, compare, registry
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import require_muted, sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS

ARMS = ("Phi", "fixed", "student")
SEEDS = (32100, 32101, 32102, 32103)
REPLICATION_SEEDS = (32200, 32201, 32202, 32203)
ANCHORS = {40202: (True, False), 40210: (False, True)}
CAMPAIGNS = Path(".tmp_v1920_state3_replication_training_cohort_20261202")
ANCHOR_SUFFIXES = Path(".tmp_v1938_state3_replication_first_action_sweep_20261202")
ANCHOR_PROOF_SHA = "899682c7aae83bd839eede8b6304774e183c2ff01c4ac83a54e50d36c3716955"
PROTOCOLS = tuple(Path("configs/normal") / name for name in (
    "stability_protocol.json", "stability_expanded_protocol.json"))
FRAME_CAP = 180000
STORAGE_CAP = 3 * 1024**3


class PilotActor(torch.nn.Module):
    def __init__(self, arm: str, gate: GateScorer):
        super().__init__()
        self.reference = torch.jit.load(str(REFERENCE), map_location="cpu").eval()
        self.gate = gate
        self.arm = arm
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.stage5_state3_ages = [85]
        self.state3_max_commits = 1

    @torch.jit.export
    def state3_logits(self, x: torch.Tensor, prior: torch.Tensor, age: int):
        scores, value = self.option_logits(x, prior)
        if age == 85:
            if self.arm == "fixed" or (self.arm == "student" and bool(self.gate(x, prior) > 0.0)):
                scores[17] = 1.0
        return scores, value

    @torch.jit.export
    def option_logits(self, x: torch.Tensor, prior: torch.Tensor):
        scores = prior.new_full((37,), -1.e4)
        scores[0] = 0.0
        return scores, scores[0]

    def forward(self, x: torch.Tensor):
        return self.option_logits(x, self.reference(x[..., :522])[0])


def read(path: Path):
    return json.loads(path.read_bytes())


def write_once(path: Path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check_seeds():
    panels = registry()
    assert panels, "the real acceptance registry is required"
    training = read(PROTOCOLS[1])
    start = training["training_seed_start"]
    pool = set(range(start, start + training["training_seed_count"]))
    protected = set(EXPOSED_NON_FINAL_SEEDS) | set(training["initial_training_seeds"])
    for protocol in PROTOCOLS:
        protected.update(read(protocol)["development_roots"])
    for name in panels:
        protected.update(read(REGISTRY / name)["seeds"])
    candidates = set(SEEDS) | set(REPLICATION_SEEDS)
    assert len(candidates) == 8 and candidates <= pool and candidates.isdisjoint(protected)
    assert candidates.isdisjoint(ANCHORS)
    return panels


def save_models(out: Path, gate: dict):
    models = out / "models"
    models.mkdir()
    actors = {}
    for name in ARMS:
        path = models / f"{name}.ts"
        torch.jit.script(PilotActor(name, GateScorer(gate)).eval()).save(str(path))
        actors[name] = path
    return actors


def preflight(out: Path, actors: dict[str, Path]):
    assert sha256(ANCHOR_SUFFIXES / "verification.json") == ANCHOR_PROOF_SHA
    assert sha256(CAMPAIGNS / "verification.json") == "75f90bd0702b8ac9acd32438d18a85c493e75ad9690de9120073ee99c54bd295"
    anchors = read(ANCHOR_SUFFIXES / "verification.json")
    cohort = {r["seed"]: r for r in read(CAMPAIGNS / "verification.json")["rows"]}
    models = {name: torch.jit.load(str(path)).eval() for name, path in actors.items()}
    out.mkdir()
    results = []
    with torch.inference_mode():
        for row in anchors["rows"]:
            seed, index = row["seed"], row["source_index"]
            history = CAMPAIGNS / "Phi" / f"campaign-{seed}"
            episode = read(history / "episode.json")
            assert sha256(history / "episode.json") == cohort[seed]["record_sha256"]
            assert sha256(history / "trajectory.npz") == episode["trajectory_sha256"]
            with np.load(history / "trajectory.npz", allow_pickle=False) as archive:
                data = {k: archive[k] for k in ("features", "action", "mask", "frame", "stage")}
            arms = {a["arm"]: a for a in row["arms"]}
            x = torch.from_numpy(data["features"][index])
            prior = models["Phi"].reference(x[:522])[0]
            frozen_choices = {arm: int(model.state3_logits(x, prior, 85)[0].argmax())
                              for arm, model in models.items()}
            assert frozen_choices["Phi"] == 0 and frozen_choices["fixed"] == 17
            assert frozen_choices["student"] in (0, 17)
            # Reuse the two full native historical suffixes, and exercise this
            # backend and these actor decisions across the actual fork anew.
            for arm, history_arm, expected in zip(ARMS[:2], ("Phi", "move-08"), ANCHORS[seed]):
                proof = arms[history_arm]
                case = ANCHOR_SUFFIXES / f"seed-{seed}-age-85" / history_arm
                suffix = read(case / "episode.json")
                assert proof["native_full576_replayed"] and proof["full_final_state_status_equal"]
                assert proof["normal_cleared"] == suffix["normal_cleared"] == expected
                assert sha256(case / "trajectory.npz") == suffix["trajectory_sha256"]
                assert suffix["source_index"] == index and suffix["source_record_sha256"] == sha256(history / "episode.json")
                target = out / f"{arm}-{seed}"
                with np.load(case / "trajectory.npz", allow_pickle=False) as recorded:
                    features = recorded["features"][:5]
                    actions = recorded["action"][:4]
                    masks = recorded["mask"][:4]
                with CampaignLogicEnv(BINARY, GAME, target) as env:
                    state, vector, cooldown, status = restore(env, episode, data, index)
                    assert state == proof["origin_state"] == suffix["origin_state"]
                    assert status == suffix["origin_native"]
                    assert state["stage"] == 5 and state["player_state"] == 3 and state["bombs_remaining"] == 0
                    assert env.frames == suffix["origin_frame"]
                    start_action = int(prior.argmax())
                    held = 32 + (start_action // 2 % 2) * 2
                    for offset, recorded_action in enumerate(actions):
                        assert np.array_equal(vector, features[offset]), (seed, arm, offset)
                        if arm == "fixed":
                            action = held
                        else:
                            action = int(models[arm].reference(torch.from_numpy(vector[:522]))[0].argmax())
                        assert action == recorded_action and action_mask(action) == masks[offset], (seed, arm, offset)
                        state, vector, cooldown, _, status = env.fast_step(
                            action, action_mask(action), cooldown, RECIPE, 2)
                    assert np.array_equal(vector, features[4])
                require_muted(target / "game")
                results.append({"seed": seed, "arm": arm, "origin": suffix["origin_frame"],
                                "same_origin": True, "native_steps_checked": 4,
                                "historical_clear": expected, "student_option_at_anchor": frozen_choices["student"],
                                "source_verification_sha256": ANCHOR_PROOF_SHA})
                write_once(target / "preflight.json", results[-1])
                print("native anchor verified", results[-1], flush=True)
    write_once(out / "verification.json", {"results": results})


def audit_one(out: Path, arm: str, seed: int, checkpoint: Path):
    return compare(out, out, arm, seed, checkpoint, True)


def check_storage(out: Path):
    size = sum(p.stat().st_size for p in out.rglob("*") if not p.is_symlink() and p.is_file())
    if size >= STORAGE_CAP:
        raise RuntimeError(f"pilot storage limit reached at {size} bytes")


def run(out: Path):
    assert os.environ.get("SDL_AUDIODRIVER") == "dummy", "explicit dummy audio is required"
    torch.set_num_threads(1)
    identity()
    panels = check_seeds()
    out.mkdir(exist_ok=False)
    (out / "audit").mkdir()
    gate = fit_gate(Path.cwd(), out, set(SEEDS) | set(REPLICATION_SEEDS) | set(ANCHORS))
    actors = save_models(out, gate)
    hashes = {name: sha256(path) for name, path in actors.items()}
    sources = [Path(__file__), *(
        Path("tools/rl") / filename for filename in (
            "normal_l01_gate.py", "normal_l01_audit.py", "v1352_temporal_option_campaigns.py",
            "v1349_temporal_option_audit.py", "v1724_stage5_handoff_screen.py", "v904_logic_learning.py")),
        *(Path("touhou_rl/training_arena") / filename for filename in (
            "campaign_logic.py", "dual_horizon.py", "logic.py", "stability.py")),
        Path("touhou_rl/v400/gym/actions.py"), Path("touhou_rl/v400/teacher/motion.py")]
    snapshot = out / "sources"
    for path in sources:
        relative = path.resolve().relative_to(Path.cwd())
        dest = snapshot / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    write_once(out / "plan.json", {
        "ticket": "NORM-L01-A", "host": socket.gethostname(), "training_only": True,
        "seeds": SEEDS, "replication_seeds": REPLICATION_SEEDS, "checkpoints_sha256": hashes,
        "source_sha256": {str(p.resolve().relative_to(Path.cwd())): sha256(p) for p in sources},
        "protocol_sha256": {str(p): sha256(p) for p in PROTOCOLS},
        "acceptance_registry_before": panels, "game_sha256": GAME_HASHES,
        "phi_sha256": sha256(REFERENCE), "binary_sha256": sha256(BINARY), "n_threads": 1,
        "audio_driver": "dummy", "max_concurrent_engines": 2, "wall_minutes": 90,
        "storage_limit_bytes": STORAGE_CAP, "frame_cap": FRAME_CAP, "stages": [0, 1, 2, 4, 5, 7],
        "age_decisions": 85, "max_interventions": 1, "fixed_option": 17, "scope": "stage 5 state 3 zero Bomb",
    })
    preflight(out / "preflight", actors)
    started = time.monotonic()
    audited = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        for start in range(0, len(SEEDS), 2):
            seeds = list(SEEDS[start:start+2])
            for arm, checkpoint in actors.items():
                assert sha256(checkpoint) == hashes[arm]
                check_storage(out)
                print("natural batch", arm, seeds, flush=True)
                batch_campaigns(out / arm, seeds, checkpoint, cap=FRAME_CAP)
                jobs = [pool.submit(audit_one, out, arm, seed, checkpoint) for seed in seeds]
                for job in jobs:
                    result = job.result()
                    audited.append(result)
                    save_json(out / "progress.json", {"completed_audits": audited,
                                                      "seconds": time.monotonic() - started})
    assert registry() == panels
    check_storage(out)
    result = summarize(out, list(SEEDS))
    result["acceptance_registry_after"] = panels
    result["seconds_after_preflight"] = time.monotonic() - started
    write_once(out / "verification.json", result)
    print("pilot verified", out / "verification.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

