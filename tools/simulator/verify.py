"""Compare logic-only batches with the frozen engine, then measure vector speed."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.training_arena.logic import LogicEnv, LogicVector, sha256


def atomic_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def load_actions(folder):
    episode = json.loads((folder / "episode.json").read_text())
    rows = [json.loads(row) for row in (folder / "decisions.jsonl").read_text().splitlines()]
    if rows[1]["frame"] != 0 or rows[0]["reset"]["stage"] != "0":
        raise ValueError(f"expected frame-zero first-stage actions in {folder}")
    actions = []
    for row in rows[1:]:
        if row["frame"] != len(actions) or len(row["step_frames"]) != row["frames_per_decision"]:
            raise ValueError("non-contiguous source actions")
        actions.extend(row["step_frames"])
    if len(actions) != episode["frames"]:
        raise ValueError("action count differs from episode frames")
    return episode["seed"], np.array(actions, dtype=np.uint16), episode


def reference(binary, game, out, folder):
    seed, actions, historic = load_actions(folder)
    with LogicEnv(binary, game, out / "engine") as env:
        env.reset(seed)
        hashes, boundaries = [], {}
        started = time.perf_counter()
        for i, mask in enumerate(actions):
            reply = env.client.step(int(mask), 1)
            if int(reply["advanced"]) != 1 or "hash" not in reply:
                raise RuntimeError(f"reference ended unexpectedly at {i}: {reply}")
            hashes.append(int(reply["hash"], 16))
            if (i + 1) % 512 == 0:
                boundaries[i + 1] = asdict(env.hazards())
        seconds = time.perf_counter() - started
        state = env.state()
        meta = {"seed": seed, "frames": len(actions), "seconds": seconds, "end_state": state,
                "historic_end": historic["end"], "historic_deaths": historic["deaths"],
                "source": str(folder), "source_log_sha256": sha256(folder / "decisions.jsonl"),
                "reset_hash": env.reset_reply["hash"]}
    trace = np.array(hashes, dtype=np.uint64)
    np.save(out / "reference_hashes.npy", trace)
    atomic_json(out / "reference.json", meta)
    return seed, actions, trace, boundaries, meta


def verify(args):
    args.out.mkdir(parents=True, exist_ok=False)
    plan = {"simulator": str(args.binary), "simulator_sha256": sha256(args.binary),
            "reference": str(args.reference), "reference_sha256": sha256(args.reference),
            "cases": [str(path) for path in args.cases], "game_archive_sha256": sha256(args.game / "th08.dat"),
            "comparison": "all 25-field hashes every logic frame; full exported hazards every 512 frames"}
    atomic_json(args.out / "plan.json", plan)
    cases = []
    for index, folder in enumerate(args.cases):
        case = args.out / f"case-{index}"
        case.mkdir()
        seed, actions, expected, boundaries, baseline = reference(args.reference, args.game, case, folder)
        with LogicEnv(args.binary, args.game, case / "simulator") as env:
            env.reset(seed)
            if env.reset_reply["hash"] != baseline["reset_hash"]:
                raise RuntimeError("RESET hash mismatch")
            hashes, elapsed, mismatches = [], 0., []
            for start in range(0, len(actions), 512):
                _, result = env.sequence(actions[start:start+512])
                hashes.extend(result["hashes"].tolist())
                elapsed += result["seconds"]
                end = min(start + 512, len(actions))
                if end in boundaries and asdict(env.hazards()) != boundaries[end]:
                    mismatches.append(end)
            actual = np.array(hashes, dtype=np.uint64)
            difference = np.flatnonzero(expected != actual) if len(expected) == len(actual) else np.arange(1)
            state = env.state()
            record = {"seed": seed, "frames": len(actions), "hash_mismatches": len(difference),
                      "first_hash_mismatch": int(difference[0] + 1) if len(difference) else None,
                      "hazard_checks": len(boundaries), "hazard_mismatches": mismatches,
                      "final_state_equal": state == baseline["end_state"],
                      "reference_seconds": baseline["seconds"], "batch_seconds": elapsed,
                      "batch_fps": len(actions) / elapsed, "audio": env.audio}
            np.save(case / "simulator_hashes.npy", actual)
            atomic_json(case / "comparison.json", record)
        cases.append(record)
        atomic_json(args.out / "progress.json", {"cases": cases})
        print(record["seed"], record["frames"], "hash differences", record["hash_mismatches"],
              "hazard differences", mismatches, "fps", round(record["batch_fps"]), flush=True)
        if len(difference) or mismatches or not record["final_state_equal"]:
            raise RuntimeError("simulation differs from the frozen engine")
    benchmark = []
    seed, actions, _ = load_actions(args.cases[0])
    reference_hashes = np.load(args.out / "case-0/reference_hashes.npy")
    for count in (1, 2, 4, 8):
        with LogicVector(args.binary, args.game, args.out / f"vector-{count}", count) as vector:
            begin = time.perf_counter()
            vector.reset([seed] * count)
            setup = time.perf_counter() - begin
            begin = time.perf_counter()
            outputs = vector.sequences([actions] * count)
            elapsed = time.perf_counter() - begin
            for state, result in outputs:
                if not np.array_equal(result["hashes"], reference_hashes):
                    raise RuntimeError("parallel slots changed simulation results")
            benchmark.append({"workers": count, "frames": len(actions) * count, "step_seconds": elapsed,
                              "setup_seconds": setup, "fps": len(actions) * count / elapsed,
                              "fps_including_setup": len(actions) * count / (setup + elapsed),
                              "all_hashes_match": True})
            print("vector", count, benchmark[-1], flush=True)
    interactive = []
    seed, actions, _ = load_actions(args.cases[0])
    for count in (1, 4, 8):
        with LogicVector(args.binary, args.game, args.out / f"interactive-{count}", count) as vector:
            vector.reset([seed] * count)
            begin = time.perf_counter()
            for i in range(512):
                # Send each actual one-frame mask separately so release pulses stay exact.
                outputs = vector.step([int(actions[i])] * count, frames=1)
                for _, result in outputs:
                    if int(result["reply"]["hash"], 16) != int(reference_hashes[i]):
                        raise RuntimeError("interactive stepping changed simulation")
            elapsed = time.perf_counter() - begin
            interactive.append({"workers": count, "frames": count * 512, "seconds": elapsed,
                                "fps": count * 512 / elapsed, "includes_state_per_step": True})
            print("interactive", count, interactive[-1], flush=True)
    atomic_json(args.out / "results.json", {"plan": plan, "cases": cases, "benchmark": benchmark,
                                           "interactive": interactive,
                                           "all_comparisons_passed": True})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "reference", "game", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cases", type=Path, nargs="+", required=True)
    verify(p.parse_args())
