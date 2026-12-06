"""Continue the frozen edge pixel students on original-arena difficulty two."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_pixel_distill as distill
from touhou_rl.training_arena import geometry_action
from touhou_rl.training_arena.scenarios import (
    HIGH, LOW, PLAYER_RADIUS, RADIUS, SCALE, TTL, VELOCITIES, VX, VY,
)

TEACHER_ROOTS = list(range(101000, 101024))
TRAIN_ROOTS = list(range(101100, 101196))
DAGGER_ROOTS = list(range(101200, 101248))
EVAL_ROOTS = list(range(101300, 101348))
REHEARSAL_ROOTS = list(range(101400, 101448))
PANELS = {
    "level2_train_rule": (EVAL_ROOTS, "train", 2, False),
    "level2_other_rule": (EVAL_ROOTS, "holdout", 2, False),
    "level2_perturbed": (EVAL_ROOTS, "holdout", 2, "mixed"),
    "level1_other_rule": (EVAL_ROOTS, "holdout", 1, False),
    "level1_perturbed": (EVAL_ROOTS, "holdout", 1, "mixed"),
}
INITIAL_UPDATES, CONTINUATION_UPDATES = 1200, 900
HORIZON = np.arange(1, 17, dtype=np.int32)
FIT_LR = 0.00045


def corridor_policy(entry_y, safe_y, *, future=False):
    """Score moves toward a corridor, shifting into it after reaching the marker."""

    def policy(arena):
        horizon = HORIZON[:arena.episode.duration - arena.frame]
        target = np.array((64, safe_y if arena.progress else entry_y)) * SCALE
        paths = np.clip(arena.position + VELOCITIES[:, None, :] * horizon.clip(max=6)[None, :, None],
                        LOW, HIGH)
        bullets = arena.projectiles[arena.projectiles[:, TTL] > 0]
        offsets = np.ones(len(bullets), dtype=np.int32)
        if future:
            episode = arena.episode
            times = episode.first_wave + episode.period * np.arange(len(episode.waves))
            incoming = np.flatnonzero((times > arena.frame) & (times <= arena.frame + horizon[-1]))
            if len(incoming):
                waves = episode.waves[incoming, :, :TTL + 1]
                steps = np.broadcast_to((times[incoming] - arena.frame)[:, None], waves.shape[:2])
                valid = waves[:, :, TTL] > 0
                bullets = np.concatenate((bullets, waves[valid]))
                offsets = np.concatenate((offsets, steps[valid]))
        clearance_score = np.full(len(VELOCITIES), 14.0)
        if len(bullets):
            ages = horizon[:, None] - offsets[None, :] + 1
            forecast = bullets[None, :, :2] + ages[:, :, None] * bullets[None, :, VX:VY + 1]
            clearance = (np.linalg.norm(paths[:, :, None] - forecast, axis=-1)
                         - bullets[None, None, :, RADIUS] - PLAYER_RADIUS) / SCALE
            clearance = np.where((ages > 0) & (ages <= bullets[None, :, TTL]), clearance, np.inf)
            clearance_score = np.minimum(14, clearance.min(axis=(1, 2)))
            # Prevent a good waypoint score from preferring an immediate hit.
            imminent_collision = (clearance[:, :2] <= 0).any(axis=(1, 2))
            clearance_score[imminent_collision] -= 100
        travel = np.abs(paths[:, -1] - target) / SCALE
        return int(np.argmax(4 * clearance_score - travel[:, 0] - 1.6 * travel[:, 1]))

    return policy


def load_teacher(initial):
    teacher = nn.Sequential(nn.Linear(74, 256), nn.ReLU(), nn.Linear(256, 256),
                            nn.ReLU(), nn.Linear(256, 18)).eval()
    teacher.load_state_dict(torch.load(initial / "teacher.pt", weights_only=True, map_location="cpu"))
    manifest = json.loads((initial / "results.json").read_text(encoding="utf-8"))
    if distill.b8.DAGGER.model_digest(teacher) != manifest["teacher"]["digest_chain"][-1]:
        raise ValueError("level-one teacher weight digest differs")
    return distill.b8.DAGGER.mlp_policy(teacher)


def counts(cells):
    return {key: sum(row["success"] for row in rows) for key, rows in cells.items()}


def choose_teacher(level1_teacher):
    candidates = {"previous_state": level1_teacher, "geometry": geometry_action}
    for entry_y, safe_y in ((89, 91), (91, 94), (91, 96), (92, 94)):
        for future in (False, True):
            name = f"corridor_{entry_y}_{safe_y}" + ("_forecast" if future else "")
            candidates[name] = corridor_policy(entry_y, safe_y, future=future)
    panels = {"level2_train_rule": (TEACHER_ROOTS, "train", 2, False),
              "level2_other_rule": (TEACHER_ROOTS, "holdout", 2, False),
              "level2_perturbed": (TEACHER_ROOTS, "holdout", 2, "mixed")}
    evidence = {}
    for key, policy in candidates.items():
        cells = distill.evaluate(panels, state_policy=policy)
        evidence[key] = cells
        print("Teacher screen", key, counts(cells), flush=True)
    def score(key):
        wins = counts(evidence[key])
        return (min(wins["level2_train_rule"], wins["level2_other_rule"]),
                wins["level2_train_rule"] + wins["level2_other_rule"], wins["level2_perturbed"])
    chosen = max(candidates, key=score)
    return chosen, candidates[chosen], evidence


def sample_rows(demos, size, seed):
    rng = np.random.default_rng(seed)
    return [demos[i] for i in rng.choice(len(demos), size, replace=False)]


def training_pool(regular, recovering, new, *, seed):
    count = min(len(regular), len(recovering), len(new) // 2)
    if count == 0:
        raise ValueError("the matched training pool is empty")
    return (sample_rows(regular, count, seed)
            + sample_rows(recovering, count, seed + 1)
            + sample_rows(new, 2 * count, seed + 2))


def plan_identity(device):
    return {"hostname": platform.node(), "torch": torch.__version__, "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "pixel_model_source_sha256": hashlib.sha256(Path(distill.__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True, type=Path)
    parser.add_argument("--recovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--teacher-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    source = json.loads((args.recovery / "results.json").read_text(encoding="utf-8"))
    if [cell["init"] for cell in source["visual"]] != [0, 1, 2]:
        raise RuntimeError("all three original recovery weights are required")
    weights = [cell["recovery"]["checkpoint"] for cell in source["visual"]]
    assert len(set(TEACHER_ROOTS + TRAIN_ROOTS + DAGGER_ROOTS + EVAL_ROOTS + REHEARSAL_ROOTS)) == 264
    plan = {"schema": "v900.edge_pixel_level2/1", "identity": plan_identity(device),
            "initial": str(args.initial), "recovery": str(args.recovery), "start_weights": weights,
            "teacher_roots": TEACHER_ROOTS, "level2_demos": TRAIN_ROOTS,
            "level2_rollout_roots": DAGGER_ROOTS, "level1_rehearsal_roots": REHEARSAL_ROOTS,
            "panels": PANELS, "main_panel": "level2_other_rule", "lr": FIT_LR,
            "initial_updates": INITIAL_UPDATES, "continuation_updates": CONTINUATION_UPDATES,
            "training_family": "train", "main_gain_gate": "paired 95% lower >0 in >=2/3 inits",
            "regression_tolerance": "max 5/48 losses on each L1 panel versus matched starting weight",
            "real_engine_episodes": 0, "arena_audio": "none"}
    distill.atomic_json(args.output / "plan.json", plan)
    old_teacher = load_teacher(args.initial)
    teacher_name, teacher, screen = choose_teacher(old_teacher)
    print("Selected teacher", teacher_name, flush=True)
    result = {**plan, "teacher": teacher_name, "teacher_selection": screen, "visual": []}
    distill.atomic_json(args.output / "results.json", result)
    if args.teacher_only:
        return 0

    regular_rows, regular, _ = distill.rollout(
        REHEARSAL_ROOTS, "train", 1, state_policy=old_teacher, label_policy=old_teacher)
    recovery_rows, recovering, _ = distill.rollout(
        REHEARSAL_ROOTS, "train", 1, state_policy=old_teacher, label_policy=old_teacher,
        forced_prefix=True, label_start=8)
    demo_rows, demos, _ = distill.rollout(
        TRAIN_ROOTS, "train", 2, state_policy=teacher, label_policy=teacher)
    starting_pool = training_pool(regular, recovering, demos, seed=41)
    result["training_rollouts"] = {"level1_regular": regular_rows, "level1_recovering": recovery_rows,
                                   "level2_demos": demo_rows}
    result["references"] = {
        "previous_state": distill.evaluate(PANELS, state_policy=old_teacher),
        "selected_teacher": distill.evaluate(PANELS, state_policy=teacher),
    }
    distill.atomic_json(args.output / "results.json", result)
    print("References", {key: counts(value) for key, value in result["references"].items()}, flush=True)
    for init, checkpoint in enumerate(weights):
        path = args.recovery / checkpoint["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint["sha256"]:
            raise RuntimeError(f"starting checkpoint digest mismatch at init {init}")
        model = distill.load_pixels(path, device)
        frozen = distill.evaluate(PANELS, pixels_policy=distill.pixel_actions(model, device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=FIT_LR)
        first_fit = distill.fit(model, optimizer, torch.Generator(device=device).manual_seed(init + 200),
                                starting_pool, INITIAL_UPDATES, device)
        first_weights = {name: value.clone() for name, value in model.state_dict().items()}
        rows, on_policy, _ = distill.rollout(
            DAGGER_ROOTS, "train", 2, pixels_policy=distill.pixel_actions(model, device), label_policy=teacher)
        count = min(len(on_policy), len(demos))
        if not count:
            raise RuntimeError("empty level-two student rollouts")
        added_demos = sample_rows(demos, count, 71)
        arms = {"frozen": {"assessment": frozen}}
        for name, added in (("bc", added_demos), ("dagger", sample_rows(on_policy, count, 71))):
            model.load_state_dict(first_weights)
            optimizer = torch.optim.AdamW(model.parameters(), lr=FIT_LR)
            extended = training_pool(regular, recovering, demos + added, seed=41)
            fit = distill.fit(model, optimizer, torch.Generator(device=device).manual_seed(init + 400),
                               extended, CONTINUATION_UPDATES, device)
            saved = distill.save_policy(args.output, f"{name}_{init}", model)
            reloaded = distill.load_pixels(args.output / saved["file"], device)
            assessment = distill.evaluate(PANELS, pixels_policy=distill.pixel_actions(reloaded, device))
            arms[name] = {"checkpoint": saved, "fit": fit, "assessment": assessment, "vs_frozen": {
                key: distill.paired(assessment[key], frozen[key]) for key in PANELS}}
            print(f"{name} init {init}", counts(assessment), flush=True)
        arms["dagger"]["vs_bc"] = {key: distill.paired(arms["dagger"]["assessment"][key],
                                                      arms["bc"]["assessment"][key]) for key in PANELS}
        print(f"frozen init {init}", counts(frozen), flush=True)
        result["visual"].append({"init": init, "initial_fit": first_fit, "on_policy": rows,
                                 "matched_added_rows": count, **arms})
        result["seconds"] = time.perf_counter() - started
        distill.atomic_json(args.output / "results.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
