#!/usr/bin/env python3
"""Build the **cited** L3 (80 px) reference block from the v8.1.0 work directory.

v8.2.0's re-scope dropped its own L3 arm, so the 80 px control numbers are read
from the v8.1.0 round's own per-cell summaries (`.tmp_v810_bomb/arms/
eval_A3_d<budget>_seed<k>.summary.json`) — the same script rule, the same
checkpoint, the same 4 windows / 300 episodes / PARK 8663.

This file only *reads* another round's outputs and records their sha256; it
writes nothing there.  Everything is labelled with its source path so the
citation is checkable, and cells that are missing or not `complete` are called
out instead of being silently dropped.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
SRC = REPO / ".tmp_v810_bomb" / "arms"
OUT = REPO / ".tmp_v820_bomb" / "l3_reference.json"
BUDGETS = (600, 900, 1200, 1500)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    payload = {
        "schema": "v820-bombleth-l3-reference/1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "what": ("L3 (80 px, `--bomb-rule r80` = v8.0.0's A3) is NOT run by "
                 "v8.2.0; these are the v8.1.0 round's own measured cells, read "
                 "from its work directory and cited here with sha256"),
        "source_dir": str(SRC),
        "produced_by": "tools/rl/v800_bomb.py --mode eval --bomb-rule r80 (v8.1.0)",
        "caveat": ("only cells whose summary says status=complete are pooled; if "
                   "a budget has fewer than 3 complete seeds its rate is over the "
                   "seeds that exist and is flagged as partial"),
        "cells": {}, "numbers": {}, "anomalies": [],
    }
    seed_files: dict[int, list[dict]] = {}
    for budget in BUDGETS:
        cells = {}
        nums = []
        for seed in (0, 1, 2):
            path = SRC / f"eval_A3_d{budget}_seed{seed}.summary.json"
            entry = {"seed": seed, "path": str(path), "exists": path.is_file()}
            if path.is_file():
                info = json.loads(path.read_text(encoding="utf-8"))
                entry.update({
                    "sha256": sha256_file(path),
                    "status": info.get("status"),
                    "decisions_cap": info.get("decisions_cap"),
                    "episodes": info.get("episodes_total"),
                    "survived": info.get("survived_total"),
                    "fraction": info.get("pooled_survived_fraction"),
                    "bombs_used_total": info.get("bombs_used_total"),
                    "alive_frames_mean": (info.get("per_window") or {})
                    and None,
                    "wall_s": info.get("wall_s"),
                })
                per_window = info.get("per_window") or {}
                entry["per_window_survived"] = {w: c.get("survived")
                                                for w, c in per_window.items()}
                entry["per_window_alive_mean"] = {
                    w: (c.get("alive_frames") or {}).get("mean")
                    for w, c in per_window.items()}
                if info.get("status") == "complete":
                    nums.append(entry)
            cells[str(seed)] = entry
        total_eps = sum(int(e["episodes"]) for e in nums)
        total_surv = sum(int(e["survived"]) for e in nums)
        if nums:
            payload["numbers"][str(budget)] = {
                "bomb_rule": "r80", "threshold_px": 80.0, "arm": "L3 (v8.1.0 A3)",
                "episodes": total_eps, "survived": total_surv,
                "survived_fraction": round(total_surv / total_eps, 6),
                "seeds_complete": [int(e["seed"]) for e in nums],
                "bombs_used_total": sum(int(e["bombs_used_total"] or 0) for e in nums),
                "partial": len(nums) < 3,
                "source_files": [e["path"] for e in nums],
                "source_sha256": [e["sha256"] for e in nums],
            }
        payload["cells"][str(budget)] = cells

    # the v8.1.0 d900 and d1200 seed-2 cells report identical per-window numbers
    a = (payload["cells"].get("900") or {}).get("2", {}).get("per_window_alive_mean")
    b = (payload["cells"].get("1200") or {}).get("2", {}).get("per_window_alive_mean")
    if a and b and a == b:
        payload["anomalies"].append({
            "what": "eval_A3_d900_seed2 and eval_A3_d1200_seed2 have identical "
                    "per-window alive_frames means and near-identical wall_s",
            "implication": ("the v8.1.0 d1200 cell may not have run at the 1200 "
                            "decision cap; this round therefore does not treat the "
                            "v8.1.0 1,200-decision number as a clean control"),
            "d900": a, "d1200": b,
        })
    payload["numbers_pooled_available"] = {
        k: v for k, v in payload["numbers"].items()}
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    for budget, num in payload["numbers"].items():
        print(f"L3 d{budget}: {num['survived']}/{num['episodes']} = "
              f"{100 * num['survived_fraction']:.2f}% "
              f"seeds={num['seeds_complete']} partial={num['partial']}")
    print(f"anomalies: {len(payload['anomalies'])} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
