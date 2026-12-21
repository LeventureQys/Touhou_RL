"""Collect and audit paired, natural-start Normal campaigns on the training host."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from touhou_rl.training_arena.logic import require_muted, sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


REPO = Path.cwd()
CONFIG = Path("configs/normal/phase_masked_development.json")
EXPANDED = Path("configs/normal/stability_expanded_protocol.json")
REGISTRY = Path(".tmp_v955_acceptance_registry_20261130")
RETIRED_PANEL_SHA = "c44f2511bb92f410a541f6b1e873cf5f511e5989370d3c074a9313abef3d5d91"
GROUPS = {
    "fit": tuple(range(32176, 32192)),
    "screen": tuple(range(32224, 32240)),
    "replication": tuple(range(32240, 32256)),
}
AUDIO_FIELDS = ("musicMode", "playSounds", "musicVolume", "sfxVolume")


def read(path):
    return json.loads(path.read_bytes())


def registry_shas():
    entries = {path.name: sha256(path) for path in sorted(REGISTRY.glob("panel-*.json"))}
    if entries.get("panel-000.json") != RETIRED_PANEL_SHA:
        raise RuntimeError(f"Retired panel identity is missing or changed in {REGISTRY}")
    return entries


def preflight(args):
    if os.environ.get("SDL_AUDIODRIVER") != "dummy" or not __debug__:
        raise RuntimeError("Run with SDL_AUDIODRIVER=dummy and Python assertions enabled")
    frozen = read(CONFIG)
    expanded = read(EXPANDED)
    registry = registry_shas()
    required = {
        args.binary: frozen["binary_sha256"],
        args.reference: frozen["draw_reference_sha256"],
        args.phi: frozen["checkpoint_sha256"],
        **{args.game / name: digest for name, digest in frozen["game_assets"].items()},
    }
    for path, digest in required.items():
        actual = sha256(path)
        if actual != digest:
            raise RuntimeError(f"{path} has SHA-256 {actual}, expected {digest}")
    allocated = [seed for group in GROUPS.values() for seed in group]
    pool = range(expanded["training_seed_start"],
                 expanded["training_seed_start"] + expanded["training_seed_count"])
    blocked = set(expanded["development_roots"])
    for name in registry:
        blocked.update(read(REGISTRY / name)["seeds"])
    if len(set(allocated)) != len(allocated) or set(allocated) - set(pool) or blocked.intersection(allocated):
        raise RuntimeError("Run cohorts conflict with each other, the training pool or the evaluation registry")
    sources = {name: sha256(name) for name in frozen["source_sha256"]}
    sources.update({str(path): sha256(path) for path in (CONFIG, EXPANDED, Path(__file__).resolve())})
    return {
        "host": platform.node(), "python": sys.version, "torch": torch.__version__,
        "numpy": np.__version__, "cwd": str(REPO),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "assets": {str(path): digest for path, digest in required.items()},
        "sources": sources, "seed_roles": GROUPS, "acceptance_registry": registry,
        "decision_frames": 2, "recipe": frozen["recipe"], "command": sys.argv,
    }


def campaign_batch(job):
    binary, game, out, seeds, checkpoint, recipe, cap = job
    torch.set_num_threads(1)
    results = batch_campaigns(binary, game, out, seeds, checkpoint, recipe, cap=cap,
                              env_class=PhaseLogicEnv)
    checked = []
    for row in results:
        folder = out / f"campaign-{row['seed']}"
        audio = require_muted(folder / "game")
        if min(len(row["audio"]), 3) != 3 or any(audio[key] for key in AUDIO_FIELDS):
            raise RuntimeError(f"Missing silent configuration evidence for {folder}")
        if cap == 180000 and row["end"] not in ("normal_clear", "game_over", "ending_without_verified_clear"):
            raise RuntimeError(f"Invalid native terminal in {folder}: {row['end']}")
        initial = row["reset_state"]
        if (initial["lives_remaining"], initial["bombs_remaining"], initial["player_power"]) != (2, 3, 0):
            raise RuntimeError(f"Unexpected natural starting resources in {folder}")
        check = audit(folder, checkpoint, 0)
        entries = {event["state"]["stage"]: event["state"] for event in row["events"]
                   if event.get("event") == "stage_enter"}
        entry = entries.get(7, {})
        checked.append({
            "seed": row["seed"], "end": row["end"], "normal_cleared": row["normal_cleared"],
            "frames": row["frames"], "decisions": row["decisions"], "deaths": row["deaths"],
            "visited_stages": row["visited_stages"], "final_native_status": row["final_native_status"],
            "entry_6b": {key: entry[key] for key in ("lives_remaining", "bombs_remaining", "player_power")
                         if key in entry},
            "episode": str(folder / "episode.json"), "trajectory_sha256": row["trajectory_sha256"],
            "audit": check,
        })
    return checked


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    plan = preflight(args)
    seeds = GROUPS["fit"][:1] if args.group == "smoke" else GROUPS[args.group]
    cap = 256 if args.group == "smoke" else 180000
    checkpoint = args.policy if args.policy else args.phi
    plan.update(seeds=seeds, group=args.group, checkpoint=str(checkpoint), cap=cap,
                checkpoint_sha256=sha256(checkpoint), workers=args.workers, batch=args.batch)
    save_json(args.out / "plan.json", plan)
    recipe = Recipe(**plan["recipe"])
    chunks = [seeds[i:i + args.batch] for i in range(0, len(seeds), args.batch)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(campaign_batch, (args.binary, args.game, args.out, group, checkpoint, recipe, cap))
                for group in chunks]
        for job in as_completed(jobs):
            rows.extend(job.result())
            print(f"{args.group}: {len(rows)}/{len(seeds)} audited campaigns", flush=True)
    if plan["acceptance_registry"] != registry_shas() or sorted(row["seed"] for row in rows) != list(seeds):
        raise RuntimeError("Acceptance registry changed or the panel has missing or duplicated episodes")
    save_json(args.out / "results.json", {
        "plan_sha256": sha256(args.out / "plan.json"),
        "checkpoint_sha256": plan["checkpoint_sha256"], "episodes": sorted(rows, key=lambda row: row["seed"]),
        "normal_clears": sum(row["normal_cleared"] for row in rows), "roots": len(rows),
        "decisions_audited": sum(row["audit"]["deterministic_actions_checked"] for row in rows),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("binary", "reference", "game", "phi", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--group", choices=("smoke", *GROUPS), required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    run(parser.parse_args())
