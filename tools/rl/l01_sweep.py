"""Sweep frozen Normal arms over native campaigns, then independently replay them.

Additive entry point for the 2026-12-09 stability work. It builds frozen actors
(Phi / fixed stage-five option-17 / gate-driven student / zero-Bomb risk shield),
runs natural-start campaigns in parallel process chunks and audits every campaign
with a full independent native replay. Nothing here modifies the frozen engine,
Phi weights, game data, protocols or the acceptance registry.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl import v1349_temporal_option_audit as native_audit
from tools.rl import v1352_temporal_option_campaigns as campaigns
from tools.rl import v1541_west8_trigger_endings as identity
from tools.rl.l01_actors import ShieldActor
from tools.rl.l01_report import summarize
from tools.rl.l01_seeds import check as check_seeds
from tools.rl.normal_l01_audit import CLOCK, OPTION
from tools.rl.normal_l01_gate import FEATURES, GateScorer
from tools.rl.normal_l01_runtime import PilotActor, read, write_once
from tools.rl.v1724_stage5_handoff_screen import compare, registry
from touhou_rl.training_arena.logic import sha256

ARMS = ("Phi", "fixed", "student")
FRAME_CAP = 180000
DEFAULT_BINARY = ROOT / ".tmp_v1004_phase_release_20261130/th08-sim"
EMPTY_GATE = {"features": list(FEATURES), "center": [0.0] * len(FEATURES), "scale": [1.0] * len(FEATURES),
              "weight": [0.0] * len(FEATURES), "bias": 0.0, "threshold_logit": 0.0}


def set_binary(binary):
    """Point every module that launches an engine at the deployed release copy."""
    path = Path(binary).resolve()
    identity.BINARY = path
    campaigns.BINARY = path
    native_audit.BINARY = path
    return path


def build_actors(models, gate, arms=ARMS, shield=None):
    models.mkdir(parents=True, exist_ok=False)
    paths = {}
    for arm in arms:
        path = models / f"{arm}.ts"
        if shield is not None and arm == "student":
            actor = ShieldActor(shield[0], shield[1], shield[2]).eval()
        else:
            actor = PilotActor(arm, GateScorer(gate)).eval()
        torch.jit.script(actor).save(str(path))
        paths[arm] = path
    return paths


def run_chunk(task):
    """Run one (arm, seed chunk) campaign batch in this worker process."""
    out, arm, seeds, checkpoint, cap, binary = task
    torch.set_num_threads(1)
    set_binary(binary)
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    records = campaigns.batch_campaigns(out / arm, list(seeds), Path(checkpoint), mode="student", cap=cap)
    assert {record["seed"] for record in records} == set(seeds)
    return [{"seed": record["seed"], "arm": arm, "end": record["end"], "normal_cleared": record["normal_cleared"],
             "frames": record["frames"], "decisions": record["decisions"], "deaths": record["deaths"],
             "bombs": record["bombs"], "lives": record["lives"], "seconds": record["seconds"]}
            for record in records]


def audit_chunk(task):
    """Full independent native replay of one campaign."""
    out, arm, seed, checkpoint, binary, scope = task
    torch.set_num_threads(1)
    set_binary(binary)
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    if scope == "stage5":
        return compare(out, out, arm, seed, Path(checkpoint), True)
    return native_audit.audit(out / arm / f"campaign-{seed}", Path(checkpoint),
                              out / "audit" / f"{arm}-{seed}", replay=True)


def run(args):
    assert os.environ.get("SDL_AUDIODRIVER") == "dummy" and __debug__
    torch.set_num_threads(1)
    binary = set_binary(args.binary)
    identity.identity()
    seeds = list(dict.fromkeys(args.seeds))
    arms = tuple(dict.fromkeys(args.arms))
    assert "Phi" in arms and set(arms) <= set(ARMS)
    panels = registry()
    seed_check = check_seeds(seeds, args.role)
    out = args.out
    out.mkdir(exist_ok=False)
    (out / "audit").mkdir()
    gate = EMPTY_GATE if args.gate is None else read(args.gate)
    shield = None if args.shield is None else (args.shield[0], args.shield[1], args.state3_option)
    models = build_actors(out / "models", gate, arms, shield=shield)
    hashes = {arm: sha256(path) for arm, path in models.items()}
    plan = {"ticket": "NS12-SWEEP", "host": socket.gethostname(), "training_only": args.role != "final",
            "purpose": args.purpose, "seeds": seeds, "arms": list(arms), "seed_check": seed_check,
            "checkpoints_sha256": hashes, "gate": None if args.gate is None else str(args.gate),
            "gate_sha256": None if args.gate is None else sha256(args.gate),
            "phi_sha256": sha256(identity.REFERENCE), "binary_sha256": sha256(binary),
            "game_sha256": identity.GAME_HASHES, "acceptance_registry_before": panels,
            "source_sha256": {str(Path(__file__).resolve().relative_to(ROOT)): sha256(__file__),
                              **{f"tools/rl/{name}": sha256(ROOT / "tools/rl" / name) for name in (
                                  "normal_l01_runtime.py", "normal_l01_gate.py", "normal_l01_audit.py",
                                  "l01_actors.py", "l01_report.py", "l01_seeds.py",
                                  "v1352_temporal_option_campaigns.py", "v1349_temporal_option_audit.py",
                                  "v1724_stage5_handoff_screen.py")}},
            "cap": args.cap, "frame_cap": args.cap, "decision_frames": 2, "age_decisions": CLOCK,
            "fixed_option": OPTION, "max_interventions": 1, "scope": args.scope,
            "shield": None if args.shield is None else {"threshold": args.shield[0], "gain": args.shield[1],
                                                        "state3_option": args.state3_option},
            "audio_driver": "dummy", "workers": args.workers, "batch": args.batch,
            "parallel_engines": args.workers * args.batch, "audit": args.audit,
            "audit_workers": args.audit_workers, "goal_complete": False}
    write_once(out / "plan.json", plan)
    started = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    chunks = [(arm, seeds[i:i + args.batch]) for arm in arms for i in range(0, len(seeds), args.batch)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futures = [pool.submit(run_chunk, (out, arm, list(chunk), str(models[arm]), args.cap, str(binary)))
                   for arm, chunk in chunks]
        for future in futures:
            rows.extend(future.result())
            (out / "progress.json").write_text(json.dumps(
                {"campaigns_done": len(rows), "campaigns_planned": len(seeds) * len(arms),
                 "seconds": time.monotonic() - started}, indent=2) + "\n")
            print(f"campaigns {len(rows)}/{len(seeds) * len(arms)}", flush=True)
    audited = []
    if args.audit:
        tasks = [(out, arm, seed, str(models[arm]), str(binary), args.scope) for arm in arms for seed in seeds]
        with ProcessPoolExecutor(max_workers=args.audit_workers, mp_context=ctx) as pool:
            futures = [pool.submit(audit_chunk, task) for task in tasks]
            for future in futures:
                audited.append(future.result())
                (out / "audit_progress.json").write_text(json.dumps(
                    {"audits_done": len(audited), "audits_planned": len(tasks)}, indent=2) + "\n")
                print(f"audits {len(audited)}/{len(tasks)}", flush=True)
    assert registry() == panels, "acceptance registry changed during the run"
    result = summarize(out, seeds, arms, bool(args.audit), scope=args.scope)
    result.update({"seconds": time.monotonic() - started, "registry_after": panels,
                   "private_audio_configs_muted": sum(len([cfg for cfg in row.get("replay_audio", [])
                                                            if cfg.get("muted")]) for row in audited),
                   "full_native_replays": sum(bool(row.get("all_replayed576_equal")) for row in audited),
                   "actual_controls": sum(row["decisions"] for row in audited) if audited else None,
                   "goal_complete": False, "not_final_acceptance": args.role != "final"})
    write_once(out / "results.json", result)
    print("sweep complete", json.dumps({arm: result["clears"].get(arm) for arm in arms}), flush=True)
    for arm in arms[1:]:
        print(arm, "four cells", json.dumps(result[f"{arm}_vs_Phi"]["seeds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--audit-workers", type=int, default=8)
    parser.add_argument("--cap", type=int, default=FRAME_CAP)
    parser.add_argument("--purpose", default="development sweep; not final acceptance")
    parser.add_argument("--role", default="training", choices=("training", "development", "final"))
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--scope", default="stage5", choices=("stage5", "any"))
    parser.add_argument("--shield", type=float, nargs=2, metavar=("THRESHOLD", "GAIN"))
    parser.add_argument("--state3-option", type=int, default=0)
    arguments = parser.parse_args()
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    assert not arguments.out.exists(), f"refusing to reuse {arguments.out}"
    try:
        run(arguments)
    except Exception as error:
        if arguments.out.is_dir():
            (arguments.out / "execution_failure.json").write_text(json.dumps({"error": repr(error)}) + "\n")
        raise
