#!/usr/bin/env python3
"""v5.1.0 LADDER-001 — the 18 x 8 constant-action table at **1,200 frames** (600
decisions).  Raw numbers only: no p-values, no intervals, no verdicts.

Inputs (both produced by ``tools/rl/v432_fork_arm.py --learner frozen --mode
constant --sweep-constants --episodes 1 --decisions 600``):

  .tmp_v510_ladder/constants_train.jsonl   18 candidates x 4 train windows
  .tmp_v510_ladder/constants_dev.jsonl     18 candidates x 4 dev windows

Output: ``.tmp_v510_ladder/constants_1200.json`` — the 144-cell grid, the
per-candidate means, the deployable constant (same selection rule as v4.3.2
``constants.json``: max mean over the four **train** windows, ties -> smallest
candidate index), the per-window oracle (descriptive only, not deployable), and a
determinism cross-check against the frozen 600-frame table.

    /root/v400-venv/bin/python .tmp_v510_ladder/build_constants.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import statistics
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v510_ladder"
TRAIN = WORK / "constants_train.jsonl"
DEV = WORK / "constants_dev.jsonl"
V432_CONSTANTS = REPO / "Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json"
OUT = WORK / "constants_1200.json"

TRAIN_WINDOWS = (13, 14, 15, 16)
DEV_WINDOWS = (11, 12, 17, 18)
WINDOWS = TRAIN_WINDOWS + DEV_WINDOWS
N_CAND = 18
DECISIONS = 600
FRAMES = 1200


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def main() -> int:
    train_rows = read_jsonl(TRAIN)
    dev_rows = read_jsonl(DEV)
    rows = train_rows + dev_rows

    problems: list[str] = []
    if len(train_rows) != N_CAND * len(TRAIN_WINDOWS):
        problems.append(f"train rows {len(train_rows)} != {N_CAND * 4}")
    if len(dev_rows) != N_CAND * len(DEV_WINDOWS):
        problems.append(f"dev rows {len(dev_rows)} != {N_CAND * 4}")
    for row in rows:
        if row.get("invalid"):
            problems.append(f"invalid cell cand={row.get('constant_cand')} "
                            f"window={row.get('window')}: {row.get('error')}")
        if int(row.get("decisions_cap") or 0) != DECISIONS:
            problems.append(f"decisions_cap {row.get('decisions_cap')} != {DECISIONS}")

    # -- the 144 cells ------------------------------------------------------
    cells: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        cand = int(row["constant_cand"])
        window = int(row["window"])
        key = (cand, window)
        if key in seen:
            problems.append(f"duplicate cell cand={cand} window={window}")
        seen.add(key)
        cells.append({
            "cand": cand, "mask": row.get("constant_mask"), "window": window,
            "split": "train" if window in TRAIN_WINDOWS else "dev",
            "return_decisions": float(row["return_decisions"]),
            "survived": bool(row["survived"]),
            "frames": int(row["frames"]),
            "first_death_offset": row["first_death_offset"],
            "wall_s": row.get("wall_s"),
        })
    cells.sort(key=lambda c: (c["window"], c["cand"]))
    missing = sorted(set((c, w) for c in range(N_CAND) for w in WINDOWS)
                     - {(c["cand"], c["window"]) for c in cells})
    if missing:
        problems.append(f"missing cells: {missing}")

    def cell(cand: int, window: int) -> dict:
        for row in cells:
            if row["cand"] == cand and row["window"] == window:
                return row
        raise KeyError((cand, window))

    # -- per candidate ------------------------------------------------------
    by_cand: dict[str, dict] = {}
    for cand in range(N_CAND):
        train_v = [cell(cand, w)["return_decisions"] for w in TRAIN_WINDOWS]
        dev_v = [cell(cand, w)["return_decisions"] for w in DEV_WINDOWS]
        by_cand[str(cand)] = {
            "mask": cell(cand, TRAIN_WINDOWS[0])["mask"],
            "train_mean": mean(train_v),
            "train_by_window": {str(w): cell(cand, w)["return_decisions"]
                                for w in TRAIN_WINDOWS},
            "dev_mean": mean(dev_v),
            "dev_by_window": {str(w): cell(cand, w)["return_decisions"]
                              for w in DEV_WINDOWS},
            "all_mean": mean(train_v + dev_v),
            "survived_train": sum(1 for w in TRAIN_WINDOWS if cell(cand, w)["survived"]),
            "survived_dev": sum(1 for w in DEV_WINDOWS if cell(cand, w)["survived"]),
            "cells": 8,
        }

    # -- deployable: v4.3.2's frozen rule (max train mean, ties -> smallest) --
    ranked = sorted(by_cand.items(),
                    key=lambda kv: (-(kv[1]["train_mean"] or 0.0), int(kv[0])))
    dep_cand = int(ranked[0][0])
    deployable = {
        "rule": "v4.3.2 constants.json's rule, re-applied at 1,200 frames: per "
                "candidate, mean over the four TRAIN windows; max wins, ties -> "
                "smallest candidate index",
        "cand": dep_cand,
        "mask": by_cand[str(dep_cand)]["mask"],
        "train_mean": by_cand[str(dep_cand)]["train_mean"],
        "dev_mean": by_cand[str(dep_cand)]["dev_mean"],
        "dev_by_window": by_cand[str(dep_cand)]["dev_by_window"],
        "train_by_window": by_cand[str(dep_cand)]["train_by_window"],
        "survived_train": by_cand[str(dep_cand)]["survived_train"],
        "survived_dev": by_cand[str(dep_cand)]["survived_dev"],
        "runner_up": {"cand": int(ranked[1][0]),
                      "train_mean": ranked[1][1]["train_mean"]},
    }
    best_dev = sorted(by_cand.items(),
                      key=lambda kv: (-(kv[1]["dev_mean"] or 0.0), int(kv[0])))[0]
    best_dev_mean_descriptive = {
        "rule": "descriptive only: the candidate with the highest mean over the "
                "four DEV windows at 1,200 frames (not the deployable rule)",
        "cand": int(best_dev[0]), "dev_mean": best_dev[1]["dev_mean"],
        "survived_dev": best_dev[1]["survived_dev"],
    }

    # -- per-window oracle (descriptive, not deployable) --------------------
    oracle = {}
    for window in WINDOWS:
        best = max((cell(cand, window) for cand in range(N_CAND)),
                   key=lambda c: (c["return_decisions"], -c["cand"]))
        oracle[str(window)] = {"split": best["split"], "cand": best["cand"],
                               "return_decisions": best["return_decisions"],
                               "survived": best["survived"]}
    dev_oracle_mean = mean([oracle[str(w)]["return_decisions"] for w in DEV_WINDOWS])

    survived_cells = [c for c in cells if c["survived"]]
    extremes = {
        "cell_max": max(cells, key=lambda c: (c["return_decisions"], -c["cand"])),
        "cell_min": min(cells, key=lambda c: (c["return_decisions"], c["cand"])),
        "survived_cells": len(survived_cells),
        "survived_cell_list": [{"cand": c["cand"], "window": c["window"]}
                               for c in survived_cells],
    }

    # -- determinism cross-check vs the frozen 600-frame table (v4.3.2) ------
    determinism = {"reference": str(V432_CONSTANTS), "checked": 0, "identical": 0,
                   "differences": [], "note": (
                       "all 144 constant cells die before decision 300 at 1,200 "
                       "frames, so the 600-decision sweep must reproduce the "
                       "600-frame (300-decision) table bit for bit; cells that die "
                       "at or after decision 300 would legitimately differ")}
    if V432_CONSTANTS.exists():
        ref = json.loads(V432_CONSTANTS.read_text(encoding="utf-8"))
        ref_cells = {(int(r["cand"]), int(r["window"])): r for r in ref["cells"]}
        for row in cells:
            key = (row["cand"], row["window"])
            other = ref_cells.get(key)
            if other is None:
                determinism["differences"].append({"cell": list(key),
                                                   "why": "absent in reference"})
                continue
            determinism["checked"] += 1
            same = (float(other["return_decisions"]) == row["return_decisions"]
                    and int(other["frames"]) == row["frames"]
                    and other["first_death_offset"] == row["first_death_offset"]
                    and bool(other["survived"]) == row["survived"])
            if same:
                determinism["identical"] += 1
            else:
                determinism["differences"].append({
                    "cell": list(key), "reference": {
                        "return_decisions": other["return_decisions"],
                        "frames": other["frames"],
                        "first_death_offset": other["first_death_offset"],
                        "survived": other["survived"]},
                    "this_round": {
                        "return_decisions": row["return_decisions"],
                        "frames": row["frames"],
                        "first_death_offset": row["first_death_offset"],
                        "survived": row["survived"]}})
        determinism["all_identical"] = (determinism["checked"] == 144
                                        and determinism["identical"] == 144)
        determinism["reference_sha256"] = sha(V432_CONSTANTS)

    payload = {
        "schema": "v510-ladder-constants/1",
        "prereg": "Document/Update/Alpha/v5.1.0/PREREGISTRATION_LADDER_001.md §1/§2",
        "segment": {"decisions": DECISIONS, "frames": FRAMES,
                    "note": "the one design factor that moved; 18 candidates, "
                            "2 frames per decision, start frame 8663"},
        "sources": {
            "train_jsonl": {"path": str(TRAIN), "sha256": sha(TRAIN),
                            "rows": len(train_rows)},
            "dev_jsonl": {"path": str(DEV), "sha256": sha(DEV),
                          "rows": len(dev_rows)},
        },
        "grid": {
            "candidates": N_CAND, "windows": list(WINDOWS),
            "train_windows": list(TRAIN_WINDOWS),
            "dev_windows": list(DEV_WINDOWS),
            "expected_cells": N_CAND * len(WINDOWS),
            "cells_present": len(cells),
            "episodes_per_cell": 1,
            "deterministic_actions": True,
            "problems": problems,
        },
        "cells": cells,
        "by_cand": by_cand,
        "deployable": deployable,
        "best_dev_mean_descriptive": best_dev_mean_descriptive,
        "oracle": {"rule": "per window, the best candidate (descriptive only, not "
                           "deployable)",
                   "per_window": oracle,
                   "dev_mean_of_oracle_choices": dev_oracle_mean},
        "extremes": extremes,
        "determinism_vs_v432_600_frame": determinism,
        "no_inference": "raw counts and descriptive means only; no test, no "
                        "interval, no P3 verdict is computed here",
    }
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"cells={len(cells)} deployable cand={dep_cand} "
          f"train_mean={deployable['train_mean']} dev_mean={deployable['dev_mean']} "
          f"survived={len(survived_cells)} "
          f"determinism={determinism.get('identical')}/{determinism.get('checked')} "
          f"problems={len(problems)} -> {OUT}")
    return 0 if not problems else 3


if __name__ == "__main__":
    sys.exit(main())
