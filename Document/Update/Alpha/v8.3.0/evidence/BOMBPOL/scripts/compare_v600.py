#!/usr/bin/env python3
"""Row-by-row comparison of the 36-action labels against the frozen v6.0.0 ones.

The 18 ``bomb = 0`` paths of this round are, by construction, the same experiment
v6.0.0 ran (same states, same masks, same H = 120, same engine).  This script
checks that they really land on the same numbers, which makes the 18 ``bomb = 1``
paths the *only* new information in the round.

Writes ``labels_vs_v600.json`` next to itself.  No engine, no statistics.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
V600 = REPO / ".tmp_v600_obsp" / "labels_pipe.jsonl"
MINE = ROOT / "labels_bomb36.jsonl"


def key(row: dict) -> tuple[int, int, int, int]:
    return (int(row["seed"]), int(row["round"]), int(row["window"]),
            int(row["decision"]))


def main() -> int:
    if not MINE.is_file():
        print("labels_bomb36.jsonl missing")
        return 64
    v600 = {}
    for line in V600.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            v600[key(row)] = row
    mine = {}
    for line in MINE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            mine[key(row)] = row

    same_keys = set(v600) == set(mine)
    frames = 0
    alive_all = 0
    safe_all = 0
    bomb1_differs = 0
    bomb1_alive_total = 0
    pairs = 0
    first_bad = None
    for k in sorted(mine):
        row = mine[k]
        ref = v600[k]
        frames += int(int(row["frame"]) == int(ref["frame"]))
        alive0 = [int(row["alive_frames"][a]) for a in range(36) if a % 2 == 0]
        safe0 = [int(row["safe"][a]) for a in range(36) if a % 2 == 0]
        alive_ref = [int(v) for v in ref["alive_frames"]]
        safe_ref = [int(v) for v in ref["safe"]]
        ok = alive0 == alive_ref and safe0 == safe_ref
        alive_all += int(ok)
        safe_all += int(safe0 == safe_ref)
        if not ok and first_bad is None:
            first_bad = {"key": list(k), "alive_bomb0": alive0,
                         "alive_v600": alive_ref, "safe_bomb0": safe0,
                         "safe_v600": safe_ref}
        for cand in range(18):
            a0 = int(row["alive_frames"][cand * 2])
            a1 = int(row["alive_frames"][cand * 2 + 1])
            pairs += 1
            bomb1_alive_total += a1 - a0
            if a1 != a0:
                bomb1_differs += 1

    payload = {
        "schema": "v830-bombpol-labels-vs-v600/1",
        "producer": "v830_bombpol.py's labels + .tmp_v600_obsp/labels_pipe.jsonl",
        "requirement": ("the 18 bomb=0 paths must be the v6.0.0 experiment: same "
                        "(seed,round,window,decision), same frame, same "
                        "alive_frames, same safe"),
        "v600": {"path": str(V600), "states": len(v600)},
        "mine": {"path": str(MINE), "states": len(mine)},
        "keys_identical": same_keys,
        "frames_identical": frames,
        "alive_frames_bomb0_identical": alive_all,
        "safe_bomb0_identical": safe_all,
        "states_compared": len(mine),
        "first_bomb0_mismatch": first_bad,
        "bomb1_vs_bomb0": {
            "pairs": pairs,
            "pairs_where_alive_frames_differ": bomb1_differs,
            "sum_alive_frames_delta": bomb1_alive_total,
        },
        "all_pass": bool(same_keys and frames == len(mine)
                         and alive_all == len(mine) and safe_all == len(mine)),
    }
    (ROOT / "labels_vs_v600.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("keys_identical", payload["keys_identical"],
          "frames", frames, "/", len(mine),
          "alive_frames(bomb=0) identical", alive_all, "/", len(mine),
          "safe(bomb=0) identical", safe_all, "/", len(mine))
    print("bomb1 vs bomb0:", payload["bomb1_vs_bomb0"])
    print("all_pass", payload["all_pass"])
    return 0 if payload["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
