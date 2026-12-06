"""Run a vector of headless first-stage logic instances without a display."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.training_arena.logic import LogicVector, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002, 1003])
    p.add_argument("--mask", type=int, default=1)
    p.add_argument("--decisions", type=int, default=256)
    p.add_argument("--frames-per-decision", type=int, default=2)
    args = p.parse_args()
    if not 1 <= args.decisions <= 100000:
        p.error("decisions must be in 1..100000")
    args.out.mkdir(parents=True, exist_ok=False)
    with LogicVector(args.binary, args.game, args.out / "instances", len(args.seeds)) as env:
        initial = env.reset(args.seeds)
        rows = []
        started = time.perf_counter()
        for index in range(args.decisions):
            result = env.step([args.mask] * len(args.seeds), args.frames_per_decision)
            rows.append({"decision": index, "states": [state for state, _ in result],
                         "hashes": [info["reply"]["hash"] for _, info in result]})
            if any(info["terminated"] for _, info in result):
                break
        elapsed = time.perf_counter() - started
        advanced = sum(slot.frames for slot in env.envs)
    with (args.out / "states.jsonl").open("x") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    result = {"seeds": args.seeds, "initial": initial, "decisions": len(rows), "advanced_frames": advanced,
              "seconds": elapsed, "fps": advanced / elapsed, "binary_sha256": sha256(args.binary),
              "state_log_sha256": sha256(args.out / "states.jsonl")}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("advanced_frames", "seconds", "fps")}))


if __name__ == "__main__":
    main()
