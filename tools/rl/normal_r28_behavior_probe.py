"""Collect and audit fixed and segmented 6B movement from registered paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256 as digest
import multiprocessing
import os
from pathlib import Path
import shutil

import numpy as np

from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import audit, reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


DEFAULT_CASES = ("40209:118836", "40209:118804", "40226:120892", "40203:125456",
                 "40210:121510", "40206:117606", "40204:125038", "40231:124186")


def movement_arms(x, action, full_sweep):
    switch = action % 4
    assert switch % 2 == 0
    score = np.minimum(x[339:393:3], x[522:576:3])
    by_score = np.argsort(-score, kind="stable")
    # The score proposes short controls, but never filters the fixed-32 sweep.
    moves = [int(m) for m in by_score if int(m) != action // 4]
    by_direction = [next(m for m in moves if m % 9 in (2, 3, 4)),
                    next(m for m in moves if m % 9 in (6, 7, 8))]
    moves = list(dict.fromkeys([action // 4, *moves[:2], *by_direction]))
    arms = {"Phi": None}
    for m in range(18) if full_sweep else moves:
        arms[f"fixed32-{m:02d}"] = ((4 * m + switch, 16),)
    for m in moves:
        arms[f"fixed8-{m:02d}"] = 4 * m + switch
    for m in by_direction:
        following = next(next_move for next_move in moves if next_move % 9 != m % 9)
        for steps in (4, 8, 12):
            arms[f"turn{steps * 2}-{m:02d}-{following:02d}"] = (
                (4 * m + switch, steps), (4 * following + switch, 16 - steps))
    return arms


def main(args):
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    identity()
    panel = registry()
    plan = read(args.cohort / "plan.json")
    cohort = read(args.cohort / "verification.json")
    index = read(args.origins)
    assert sha256(args.origins) == "72e3ca902e5523d506d9282c1b27f26f8be0a74e96f42872b633b9cc52c2cc70"
    assert index["team"] == 0 and plan["training_only"] and cohort["training_only"]
    assert plan["registered_final_panels"] == panel
    assert sha256(args.cohort / "verification.json") == index["cohort_verification_sha256"]
    assert sha256(args.cohort / "plan.json") == index["cohort_plan_sha256"]
    roots = {r["seed"]: r for r in cohort["rows"]}
    origins = {(r["seed"], r["native_frame"]): r for r in index["origins"] if r["factor"] == "escape"}
    # Matched stage-61 origins verified in RESEARCH_R28_BOSS_WAVE_REPLICATION.md.
    origins[40209, 118804] = {
        "prefix_u16le_sha256": "74212346612509e9ff0ea3da8163fca7019c3bf1b01ccc7c700e9b46776a01b1",
        "observation_f32le_sha256": "35611a25201f82f545ef48d32bb69e7f24b739769791da6e0deca2aec318a2cb",
    }
    origins[40218, 118492] = {
        "prefix_u16le_sha256": "9c98075661087edba770901957aa411f0fe9549de50c8d295e85f41a2a37d515",
        "observation_f32le_sha256": "5ded6b2275c01271d2d10fc4e4e6d877b096f6aec3edee4436bd34430bab69df",
    }
    origins[40204, 121916] = {
        "prefix_u16le_sha256": "5087783a0f3956d3fad16f331592a8099ae7c2aa08195af28eb0d824823b85c1",
        "observation_f32le_sha256": "ec1585ba43bf535aa9a390756a2bbd8bc64db1cda5730360465fdbbd1575226f",
    }
    cases = [tuple(map(int, c.split(":"))) for c in args.cases]
    assert len(cases) == len(set(cases)) and set(cases) <= origins.keys()
    args.out.mkdir()
    for file in (Path(__file__), Path("tools/rl/v1508_early_stage_paired_endings.py"),
                 Path("tools/rl/v1509_early_stage_paired_audit.py")):
        shutil.copy2(file, args.out / file.name)
    save_json(args.out / "plan.json", {"training_only": True, "stage": 7, "cases": cases,
              "registered_final_panels": panel, "source_cohort_sha256": index["cohort_verification_sha256"],
              "origins_sha256": sha256(args.origins), "Phi_sha256": sha256(REFERENCE),
              "binary_sha256": sha256(BINARY), "SDL_AUDIODRIVER": "dummy", "full_sweep": args.full_sweep})
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed, frame in cases:
            assert seed in plan["seeds"] and seed not in plan["known_seeds_excluded_from_allocation"]
            item = roots[seed]
            source = args.cohort / "Phi" / f"campaign-{seed}"
            episode = read(source / "episode.json")
            assert sha256(source / "episode.json") == item["record_sha256"]
            assert sha256(source / "trajectory.npz") == item["trajectory_sha256"] == episode["trajectory_sha256"]
            assert episode["natural_start"] and episode["warm_prefix"] is None and not episode["continues"]
            data = source_arrays(str(source))
            i = frame // 2
            origin = origins[seed, frame]
            x = data["features"][i]
            assert int(data["frame"][i - 1]) == frame and data["stage"][i] == 7
            assert x[3] == 0 and (x[8] > .5 or x[11] > .5)
            assert digest(np.repeat(data["mask"][:i], 2).astype("<u2").tobytes()).hexdigest() == origin["prefix_u16le_sha256"]
            assert digest(x.astype("<f4").tobytes()).hexdigest() == origin["observation_f32le_sha256"]
            arms = movement_arms(x, int(data["action"][i]), args.full_sweep or seed == 40209)
            path = args.out / f"seed-{seed}-index-{i}"
            run_state(path, source, episode, data, i, reference(), arms=arms, selection="R28 fixed registered origin")
            checked = list(pool.map(audit, [(path / name, path / f"audit-{name}", True) for name in arms]))
            assert checked[0]["baseline_exact_source_suffix"]
            assert all(r["native_full576_replayed"] and r["full_final_state_status_equal"] for r in checked)
            rows.append({"seed": seed, "source_index": i, "Phi_clear": episode["normal_cleared"], "arms": checked})
            save_json(args.out / "progress.json", {"actual_origins": len(rows), "rows": rows})
    assert registry() == panel
    arms = [(row, arm) for row in rows for arm in row["arms"]]
    save_json(args.out / "verification.json", {"training_only": True, "actual_origins": len(rows),
              "actual_native_full_replays": len(arms), "actual_controls": sum(a["decisions"] for _, a in arms),
              "rescues": sum(a["normal_cleared"] and not r["Phi_clear"] for r, a in arms),
              "regressions": sum(r["Phi_clear"] and not a["normal_cleared"] for r, a in arms), "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "origins", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--full-sweep", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / "execution_failure.json", {"error": repr(error)})
        raise
