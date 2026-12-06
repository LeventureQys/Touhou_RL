#!/usr/bin/env python3
"""v8.2.0 BOMBLETH-001 offline analysis — raw counts only, **no statistics**.

Scope (parent's 09:16 re-scope of the frozen prereg): arms **L1** (lethal3) and
**L2** (lethal5) x budgets **600** and **1,200 decisions** x seeds 0/1/2 x the 4
dev windows x 300 episodes = 12 cells, 14,400 episodes.  The 900 and 1,500
decision tiers and the L3 (80 px) control arm were **not run** by this round;
the L3 numbers are cited separately from the v8.1.0 work directory (see
``reference_l3``) and are not measurements of this round.

Only cells whose ``.summary.json`` says ``status: complete`` and whose JSONL has
exactly 1,200 rows are read; partial files of the aborted launches are ignored.

Writes ``bomb_audit.json`` (bomb-focused) and ``diagnostics.json``
(alive-frames / full-segment / first-emit-decision per (arm, budget), plus the
per-budget side-by-side).  No test statistic, no p-value, no interval
(prereg §5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import time
from typing import Any, Sequence

SCHEMA_AUDIT = "v820-bombleth-bomb-audit/1"
SCHEMA_DIAG = "v820-bombleth-diagnostics/1"
PRODUCER = "tools/rl/v800_bomb.py (live engine) + scripts/analyze.py (offline)"
ARMS = ("L1", "L2")
RULES = {"L1": "lethal3", "L2": "lethal5", "L3": "r80"}
THRESHOLDS = {"L1": 3.0, "L2": 5.0, "L3": 80.0}
BUDGETS = (600, 1200)
SEEDS = (0, 1, 2)
EPISODES_PER_CELL = 1200


def quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None,
                "min": None, "max": None}
    data = sorted(float(v) for v in values)
    if len(data) >= 2:
        q1, _q2, q3 = statistics.quantiles(data, n=4, method="inclusive")
    else:
        q1 = q3 = data[0]
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4), "q1": round(q1, 4),
            "q3": round(q3, 4), "min": round(data[0], 4), "max": round(data[-1], 4)}


def counts(values: Sequence[int]) -> dict[str, int]:
    return {str(v): sum(1 for x in values if int(x) == int(v))
            for v in sorted({int(x) for x in values})}


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def collect(root: pathlib.Path) -> tuple[dict[tuple[str, int], list[dict[str, Any]]],
                                         dict[str, Any]]:
    """Only complete 12-cell scope; returns (rows per cell, provenance)."""
    grid: dict[tuple[str, int], list[dict[str, Any]]] = {}
    provenance: dict[str, Any] = {"cells": {}, "skipped": []}
    for arm in ARMS:
        for budget in BUDGETS:
            for seed in SEEDS:
                stem = f"eval_{arm}_d{budget}_seed{seed}"
                jsonl = root / f"{stem}.jsonl"
                summary = root / f"{stem}.summary.json"
                key = f"{arm}_d{budget}_seed{seed}"
                ok = False
                if jsonl.is_file() and summary.is_file():
                    try:
                        info = json.loads(summary.read_text(encoding="utf-8"))
                    except Exception:                                     # noqa: BLE001
                        info = {}
                    rows = load(jsonl) if jsonl.is_file() else []
                    ok = (info.get("status") == "complete"
                          and int(info.get("decisions_cap") or -1) == budget
                          and len(rows) == EPISODES_PER_CELL
                          and all(int(r["decisions_cap"]) == budget for r in rows[:50]))
                    if ok:
                        for row in rows:
                            row["_file"] = jsonl.name
                        grid.setdefault((arm, budget), []).extend(rows)
                        provenance["cells"][key] = {
                            "jsonl": jsonl.name, "jsonl_sha256": sha256_file(jsonl),
                            "jsonl_bytes": jsonl.stat().st_size,
                            "summary": summary.name,
                            "summary_sha256": sha256_file(summary),
                            "episodes": len(rows),
                            "wall_s": info.get("wall_s")}
                if not ok:
                    provenance["skipped"].append(
                        {"cell": key,
                         "jsonl_exists": jsonl.is_file(),
                         "summary_exists": summary.is_file(),
                         "reason": "incomplete or absent"})
    return grid, provenance


def arm_block(arm: str, budget: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    alive = [float(r["alive_frames"]) for r in rows]
    used = [int(r["bombs_used"] or 0) for r in rows]
    emits = [int(r["bomb_emits"] or 0) for r in rows]
    honoured = sum(sum(1 for flag in (r.get("emit_decremented") or []) if flag)
                   for r in rows)
    first_emit = [int((r["bomb_decisions"] or [0])[0]) for r in rows
                  if r.get("bomb_decisions")]
    lethal_px = [px for r in rows for px in (r.get("emit_nearest_lethal_px") or [])]
    latencies: dict[str, int] = {}
    for row in rows:
        for value in row.get("emit_latency_frames") or []:
            key = "null" if value is None else str(int(value))
            latencies[key] = latencies.get(key, 0) + 1
    total = len(rows)
    per_cell: dict[str, Any] = {}
    for row in rows:
        cell = per_cell.setdefault(f"s{row['policy_seed']}-w{row['window']}",
                                   {"episodes": 0, "survived": 0,
                                    "alive_sum": 0.0, "bombs_used": 0,
                                    "emits": 0, "exhausted": 0,
                                    "episodes_that_bombed": 0})
        cell["episodes"] += 1
        cell["survived"] += 1 if row["survived"] else 0
        cell["alive_sum"] += float(row["alive_frames"])
        cell["bombs_used"] += int(row["bombs_used"] or 0)
        cell["emits"] += int(row["bomb_emits"] or 0)
        cell["exhausted"] += 1 if row["bombs_end"] == 0 else 0
        cell["episodes_that_bombed"] += 1 if row["bomb_emits"] else 0
    for cell in per_cell.values():
        cell["alive_frames_mean"] = round(cell.pop("alive_sum") / cell["episodes"], 4)
    return {
        "arm": arm, "bomb_rule": RULES[arm], "threshold_px": THRESHOLDS[arm],
        "decisions_cap": budget, "episodes": total,
        "frames_cap": budget * 2,
        "seeds": sorted({int(r["policy_seed"]) for r in rows}),
        "windows": sorted({int(r["window"]) for r in rows}),
        "decisions_caps_seen": sorted({int(r["decisions_cap"]) for r in rows}),
        "files": sorted({r["_file"] for r in rows}),
        "invalid": sum(1 for r in rows if r.get("invalid")),
        "survived": sum(1 for r in rows if r["survived"]),
        "survived_fraction": round(sum(1 for r in rows if r["survived"]) / total, 6),
        "failed": total - sum(1 for r in rows if r["survived"]),
        "alive_frames": quantiles(alive),
        "frames": quantiles([float(r["frames"]) for r in rows]),
        "return_decisions": quantiles([float(r["return_decisions"]) for r in rows]),
        "bomb_emits_total": sum(emits),
        "bomb_emits_per_episode": quantiles([float(v) for v in emits]),
        "honoured_presses": honoured,
        "ignored_presses": sum(emits) - honoured,
        "latency_frames": latencies,
        "emit_nearest_lethal_px": quantiles([float(v) for v in lethal_px]),
        "bombs_used_total": sum(used),
        "bombs_used_per_episode": quantiles([float(v) for v in used]),
        "bombs_used_counts": counts(used),
        "bombs_used_fractions": {k: round(v / total, 6)
                                 for k, v in counts(used).items()},
        "bombs_start_counts": counts([int(r["bombs_start"] or 0) for r in rows]),
        "episodes_that_bombed": sum(1 for v in emits if v > 0),
        "episodes_that_bombed_fraction": round(
            sum(1 for v in emits if v > 0) / total, 6),
        "episodes_exhausted": sum(1 for r in rows if r["bombs_end"] == 0),
        "episodes_exhausted_fraction": round(
            sum(1 for r in rows if r["bombs_end"] == 0) / total, 6),
        "first_emit_decision": quantiles([float(v) for v in first_emit]),
        "first_emit_decision_counts": counts(first_emit),
        "min_nearest_px": quantiles([float(r["min_nearest_px"]) for r in rows
                                     if r["min_nearest_px"] is not None]),
        "min_nearest_lethal_px": quantiles(
            [float(r["min_nearest_lethal_px"]) for r in rows
             if r["min_nearest_lethal_px"] is not None]),
        "decisions_measured_total": sum(int(r["decisions_measured"]) for r in rows),
        "decisions_below_threshold_total": sum(
            int(r["decisions_below_threshold"]) for r in rows),
        "decisions_below_threshold_lethal_total": sum(
            int(r["decisions_below_threshold_lethal"]) for r in rows),
        "decisions_below_threshold_all_total": sum(
            int(r.get("decisions_below_threshold_all") or 0) for r in rows),
        "decisions_below_threshold_trigger_total": sum(
            int(r.get("decisions_below_threshold_trigger") or 0) for r in rows),
        "per_seed_window": per_cell,
        "invariants": {
            "no_invalid_episodes": all(not r.get("invalid") for r in rows),
            "episode_count_complete": total == EPISODES_PER_CELL,
            "decisions_cap_matches_budget": all(
                int(r["decisions_cap"]) == budget for r in rows),
            "bomb_path_fired": sum(emits) > 0,
            "bombs_remaining_decreased": sum(used) > 0,
            "counter_bookkeeping_closes": sum(emits) > 0 and sum(used) == honoured,
            "emits_at_least_used": sum(emits) >= sum(used),
            "used_at_most_bombs_started": all(
                int(r["bombs_used"] or 0) <= int(r["bombs_start"] or 0) for r in rows),
            "trigger_distance_matches_rule": all(
                r.get("trigger_distance") == ("nearest_lethal_px" if arm in
                                              ("L1", "L2") else "nearest_all_px")
                for r in rows),
            "every_emit_below_threshold": all(
                px is not None and px < THRESHOLDS[arm] for px in lethal_px),
            "alive_frames_matches_offset": all(
                (r["alive_frames"] == r["decisions_executed"] * 2
                 if r["survived"] else r["alive_frames"] == r["first_death_offset"])
                for r in rows),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="v8.2.0 BOMBLETH-001 offline analysis")
    parser.add_argument("--arms-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--smoke-dir", default="")
    parser.add_argument("--reference-arm", default="",
                        help="JSON file describing the cited (not run) L3 numbers")
    parser.add_argument("--prereg", default="Document/Update/Alpha/v8.2.0/"
                                            "PREREGISTRATION_BOMBLETH_001.md")
    args = parser.parse_args()
    started = time.perf_counter()
    root = pathlib.Path(args.arms_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid, provenance = collect(root)
    blocks = {key: arm_block(key[0], key[1], rows) for key, rows in sorted(grid.items())}

    smoke = {}
    if args.smoke_dir:
        for path in sorted(pathlib.Path(args.smoke_dir).glob("*.json")):
            smoke[path.name] = json.loads(path.read_text(encoding="utf-8"))
    reference = None
    if args.reference_arm and pathlib.Path(args.reference_arm).is_file():
        reference = json.loads(pathlib.Path(args.reference_arm).read_text(encoding="utf-8"))

    side: dict[str, Any] = {}
    for budget in BUDGETS:
        row: dict[str, Any] = {}
        for arm in ARMS:
            block = blocks.get((arm, budget))
            if block is None:
                continue
            row[arm] = {
                "bomb_rule": block["bomb_rule"], "threshold_px": block["threshold_px"],
                "episodes": block["episodes"], "survived": block["survived"],
                "survived_fraction": block["survived_fraction"],
                "alive_frames_mean": block["alive_frames"]["mean"],
                "alive_frames_median": block["alive_frames"]["median"],
                "bombs_used_total": block["bombs_used_total"],
                "bombs_used_per_episode_mean": block["bombs_used_per_episode"]["mean"],
                "episodes_exhausted": block["episodes_exhausted"],
                "episodes_exhausted_fraction": block["episodes_exhausted_fraction"],
                "episodes_that_bombed": block["episodes_that_bombed"],
                "first_emit_decision_median": block["first_emit_decision"]["median"],
            }
        if reference:
            for arm in ("L3",):
                cell = (reference.get("numbers") or {}).get(str(budget))
                if cell:
                    row[arm] = dict(cell)
        if row:
            side[str(budget)] = row

    audit = {
        "schema": SCHEMA_AUDIT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": args.prereg + " §1/§2 P3",
        "scope": ("parent's 09:16 re-scope: L1 (lethal3) and L2 (lethal5) x "
                  "budgets {600, 1200} x seeds {0,1,2} x 4 dev windows x 300 "
                  "episodes = 12 cells / 14,400 episodes; the 900 and 1,500 "
                  "tiers and the L3 (80 px) arm were not run by this round"),
        "no_statistics": ("descriptive counts only: no test statistic, no p-value, "
                          "no confidence interval, no significance claim (prereg §5)"),
        "rule_table": {arm: {"bomb_rule": RULES[arm], "threshold_px": THRESHOLDS[arm],
                             "trigger_distance": "nearest_lethal_px"}
                       for arm in ARMS},
        "distance_definition": (
            "min over hazards.bullets of hypot(bullet.x - player_x, bullet.y - "
            "player_y) in playfield px; nearest_lethal_px is the same minimum "
            "restricted to BulletRow.lethal.  L1/L2 test nearest_lethal_px; the "
            "v8.0.0 rules r40/r60/r80 test nearest_all_px and are unchanged "
            "(60-episode A/B, ab_check.json)"),
        "smoke": smoke, "provenance": provenance, "cells": blocks,
        "reference_l3": reference,
        "all_invariants_pass": all(all(bool(v) for v in b["invariants"].values())
                                   for b in blocks.values()) if blocks else False,
        "cells_complete": len(blocks), "cells_expected": len(ARMS) * len(BUDGETS),
        "wall_s": None,
    }
    audit["wall_s"] = round(time.perf_counter() - started, 4)
    (out_dir / "bomb_audit.json").write_text(
        json.dumps(audit, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    diag = {
        "schema": SCHEMA_DIAG, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": args.prereg + " §2",
        "scope": audit["scope"],
        "no_statistics": audit["no_statistics"],
        "definitions": {
            "survived": "walked every decision of the budget ('full segment'); "
                        "2 frames per decision, so 600 decisions = 1,200 frames",
            "alive_frames": "frames executed before the first death, death frame "
                            "excluded (R24's offset rule): == first_death_offset on "
                            "a death, == 2 * decisions_cap when it survived",
            "bombs_used": "bombs_start - bombs_end; every episode starts with 3 "
                          "(the parked frame-8663 template), so the maximum is 3",
            "first_emit_decision": "index of the first decision whose first frame "
                                   "carried BTN_BOMB",
        },
        "per_arm_budget": {f"{a}_d{b}": blk for (a, b), blk in blocks.items()},
        "side_by_side": side,
        "reference_l3": reference,
        "wall_s": None,
    }
    diag["wall_s"] = round(time.perf_counter() - started, 4)
    (out_dir / "diagnostics.json").write_text(
        json.dumps(diag, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"analyze: {len(blocks)} cells -> {out_dir}/bomb_audit.json, diagnostics.json")
    for key, block in sorted(blocks.items()):
        print(f"  {key[0]}_d{key[1]}: n={block['episodes']} "
              f"survived={block['survived']} "
              f"({100.0 * block['survived_fraction']:.2f}%) "
              f"bombs={block['bombs_used_total']} "
              f"exhausted={block['episodes_exhausted']} "
              f"invariants={all(block['invariants'].values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
