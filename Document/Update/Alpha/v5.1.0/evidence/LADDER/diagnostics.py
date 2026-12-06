#!/usr/bin/env python3
"""v5.1.0 LADDER-001 — offline diagnostics at **1,200 frames (600 decisions)**.

Raw counts and descriptive statistics only.  No p-values, no Fisher, no
permutation, no confidence intervals, no P1/P2/P3 verdict: those belong to the
independent analysis pass (prereg §2 says the same).

Reads (never starts an engine):

  .tmp_v510_ladder/cfair_1200.jsonl                 1,200 C-fair episodes
  .tmp_v510_ladder/constants_1200.json              the 18 x 8 grid (build_constants.py)
  .tmp_v510_ladder/train_seed{0,1,2}.jsonl          3 x 4,000 training episodes
  .tmp_v510_ladder/eval_armA_seed{0,1,2}.jsonl      3 x 1,200 dev episodes
  .tmp_v510_ladder/work/runs/v510-*/summary.json    the live counters of each run
  .tmp_v510_ladder/work/runs/v510-*/gate.json       the §2 gate of each run
  v4.4.0 TERM / v4.3.2 FORK evidence                the 600-frame side, read-only

    /root/v400-venv/bin/python .tmp_v510_ladder/diagnostics.py
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import pathlib
import statistics
import sys
import time

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v510_ladder"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
OUT = WORK / "diagnostics.json"

DECISIONS = 600
FRAMES = 1200
BLOCK = 500                       # prereg §0/§2.3: the batch unit is 500 episodes
TRAIN_WINDOWS = (13, 14, 15, 16)
DEV_WINDOWS = (11, 12, 17, 18)
POLICY_SEEDS = (0, 1, 2)
N_CAND = 18

CFAIR = WORK / "cfair_1200.jsonl"
CONSTANTS = WORK / "constants_1200.json"
TRAIN = [WORK / f"train_seed{k}.jsonl" for k in POLICY_SEEDS]
EVAL = [WORK / f"eval_armA_seed{k}.jsonl" for k in POLICY_SEEDS]
RUNS = WORK / "work" / "runs"

# -- the 600-frame side, read-only (v4.4.0 TERM-001 and v4.3.2 FORK-001) -------
V440 = REPO / "Document/Update/Alpha/v4.4.0/evidence/TERM"
V432 = REPO / "Document/Update/Alpha/v4.3.2/evidence/FORK"
V440_TRAIN = [V440 / f"train_seed{k}.jsonl" for k in POLICY_SEEDS]
V440_EVAL = [V440 / f"eval_armA_seed{k}.jsonl" for k in POLICY_SEEDS]
V432_CFAIR = V432 / "eval_cfair.jsonl"
V432_CONSTANTS = V432 / "constants.json"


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


def load_runner():
    spec = importlib.util.spec_from_file_location("v432_fork_arm_diag", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules["v432_fork_arm_diag"] = module
    spec.loader.exec_module(module)
    return module


QUANTILES = None      # filled from the runner's own quantiles() in main()


def q(values: list[float]) -> dict:
    return QUANTILES(values)


def success_of(row: dict, decisions: int = DECISIONS) -> bool:
    """``survived`` is the runner's own success flag (no death and decisions_executed
    >= decisions); cross-checked against ``return_decisions == decisions``."""

    return bool(row.get("survived")) and float(row["return_decisions"]) == float(decisions)


def block_table(rows: list[dict], *, size: int = BLOCK, label_span: str = "",
                decisions: int = DECISIONS) -> list[dict]:
    """500-episode blocks, each labelled all_success / all_failure / mixed."""

    ordered = sorted(rows, key=lambda r: int(r["episode"]))
    blocks = []
    for start in range(0, len(ordered), size):
        chunk = ordered[start:start + size]
        if not chunk:
            continue
        wins = sum(1 for r in chunk if success_of(r, decisions))
        n = len(chunk)
        label = ("all_success" if wins == n
                 else "all_failure" if wins == 0 else "mixed")
        blocks.append({
            "episodes": f"{int(chunk[0]['episode']) + 1}-"
                        f"{int(chunk[-1]['episode']) + 1}",
            "n": n, "success": wins,
            "success_rate": round(wins / n, 6),
            "mean": round(statistics.fmean([float(r["return_decisions"])
                                            for r in chunk]), 4),
            "median": round(statistics.median([float(r["return_decisions"])
                                              for r in chunk]), 4),
            "label": label,
            "same_label": label != "mixed",
            "span": label_span,
        })
    return blocks


def degeneracy(blocks: list[dict]) -> dict:
    same = [b for b in blocks if b["same_label"]]
    return {
        "block_size": BLOCK,
        "blocks": len(blocks),
        "same_label_blocks": len(same),
        "same_label_fraction": round(len(same) / len(blocks), 6) if blocks else None,
        "all_success_blocks": sum(1 for b in same if b["label"] == "all_success"),
        "all_failure_blocks": sum(1 for b in same if b["label"] == "all_failure"),
        "same_label_ranges": [b["episodes"] for b in same],
        "episodes_in_same_label_blocks": sum(b["n"] for b in same),
        "threshold": 0.10,
        "threshold_source": "prereg §2.3 S-degenerate (block unit = batch, 500 "
                            "episodes, ≥10% of blocks all-one-label)",
    }


def per_window(rows: list[dict], windows, decisions: int = DECISIONS) -> dict:
    out = {}
    for window in windows:
        chunk = [r for r in rows if int(r["window"]) == int(window)]
        wins = sum(1 for r in chunk if success_of(r, decisions))
        out[str(window)] = {
            "n": len(chunk), "success": wins,
            "success_rate": round(wins / len(chunk), 6) if chunk else None,
            "return": q([float(r["return_decisions"]) for r in chunk]),
            "distinct_returns": len({float(r["return_decisions"]) for r in chunk}),
        }
    return out


def summarise(rows: list[dict], windows, decisions: int = DECISIONS) -> dict:
    wins = [r for r in rows if success_of(r, decisions)]
    rets = [float(r["return_decisions"]) for r in rows]
    histogram = collections.Counter(rets)
    top = histogram.most_common(3)
    return {
        "n": len(rows),
        "invalid": sum(1 for r in rows if r.get("invalid")),
        "success": len(wins),
        "success_rate": round(len(wins) / len(rows), 6) if rows else None,
        "return": q(rets),
        "distinct_returns": len(set(rets)),
        "most_common_returns": [{"value": v, "count": c} for v, c in top],
        "success_flags_agree": all(
            (bool(r.get("survived")) == (float(r["return_decisions"]) == decisions))
            for r in rows),
        "per_window": per_window(rows, windows, decisions),
    }


def summary_of(tag: str) -> dict | None:
    path = RUNS / tag / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def gate_of(tag: str) -> dict | None:
    path = RUNS / tag / "gate.json"
    if not path.exists():
        return None
    gate = json.loads(path.read_text(encoding="utf-8"))
    return {
        "all_pass": gate.get("all_pass"), "error": gate.get("error"),
        "park_reply": (gate.get("raw") or {}).get("PARK"),
        "prefix": {k: (gate.get("prefix") or {}).get(k)
                   for k in ("hash_checks", "hash_mismatches", "final_frame")},
        "assertions": {name: info.get("passed") for name, info
                       in (gate.get("assertions") or {}).items()},
        "cfg_muted": ((gate.get("data") or {}).get("cfg") or {}).get(
            "muted_four_zero"),
        "cfg_fields": ((gate.get("data") or {}).get("cfg") or {}).get("fields"),
        "r24_matched": sum(1 for row in (gate.get("r24_table") or []) if row["match"]),
        "wall_s": gate.get("wall_s"),
    }


def run_meta(tag: str) -> dict:
    summary = summary_of(tag) or {}
    gate = gate_of(tag) or {}
    return {
        "tag": tag,
        "learner": (summary.get("arm") or {}).get("learner"),
        "decisions_cap": summary.get("decisions_cap"),
        "episodes_requested": summary.get("episodes_requested"),
        "episodes_valid": summary.get("episodes_valid"),
        "episodes_invalid": summary.get("episodes_invalid"),
        "run_wall_s": summary.get("run_wall_s"),
        "mean_wall_s": summary.get("mean_wall_s"),
        "mean_frames": summary.get("mean_frames"),
        "mean_return": (summary.get("return_decisions") or {}).get("mean"),
        "median_return": (summary.get("return_decisions") or {}).get("median"),
        "survived": summary.get("survived"),
        "gate": gate,
        "terminal_counters": ((summary.get("arm") or {}).get("terminal") or None),
    }


def reference_600() -> dict:
    """The 600-frame side, recomputed from the frozen evidence (read-only)."""

    out: dict = {"source": {
        "train": [str(p) for p in V440_TRAIN],
        "eval": [str(p) for p in V440_EVAL],
        "cfair": str(V432_CFAIR),
        "constants": str(V432_CONSTANTS),
    }, "files_present": {}}
    out["files_present"] = {
        "train": all(p.exists() for p in V440_TRAIN),
        "eval": all(p.exists() for p in V440_EVAL),
        "cfair": V432_CFAIR.exists(),
        "constants": V432_CONSTANTS.exists(),
    }

    def half(rows: list[dict]) -> dict:
        wins = sum(1 for r in rows if float(r["return_decisions"]) == 300.0)
        return {"n": len(rows), "success": wins,
                "success_rate": round(wins / len(rows), 6) if rows else None}

    if out["files_present"]["eval"]:
        rows = [row for path in V440_EVAL for row in read_jsonl(path)]
        out["dev"] = half(rows)
        out["dev"]["ret"] = q([float(r["return_decisions"]) for r in rows])
    if out["files_present"]["train"]:
        per_seed = [read_jsonl(path) for path in V440_TRAIN]
        rows = [row for part in per_seed for row in part]
        out["train"] = half(rows)
        blocks = []
        for index, part in enumerate(per_seed):
            blocks.extend(block_table(part, size=BLOCK, label_span=f"seed{index}",
                                      decisions=300))
        out["train"]["block_degeneracy"] = degeneracy(blocks)
        out["train"]["episodes_with_nonzero_credit"] = out["train"]["success"]
        out["train"]["sparse_credit_fraction"] = out["train"]["success_rate"]
    if out["files_present"]["cfair"]:
        out["cfair"] = half(read_jsonl(V432_CFAIR))
    if out["files_present"]["constants"]:
        ref = json.loads(V432_CONSTANTS.read_text(encoding="utf-8"))
        out["constants"] = {
            "cells": len(ref.get("cells") or []),
            "survived_cells": sum(1 for c in (ref.get("cells") or [])
                                  if c.get("survived")),
            "deployable_cand": (ref.get("deployable") or {}).get("cand"),
            "deployable_dev_mean": (ref.get("deployable") or {}).get("dev_mean"),
        }
    out["note"] = ("the 600-frame numbers are recomputed from the frozen evidence "
                   "(read-only), not copied from a document; success at 600 frames is "
                   "return_decisions == 300")
    return out


def main() -> int:
    global QUANTILES
    runner = load_runner()
    QUANTILES = runner.quantiles

    payload: dict = {
        "schema": "v510-ladder-diagnostics/1",
        "prereg": "Document/Update/Alpha/v5.1.0/PREREGISTRATION_LADDER_001.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runner": {"path": str(RUNNER), "sha256": sha(RUNNER)},
        "definitions": {
            "segment": {"decisions": DECISIONS, "frames": FRAMES,
                        "seconds_at_60fps": 20.0},
            "success": "row['survived'] == True (the runner sets it when no death "
                       "occurred and decisions_executed >= decisions); equivalently "
                       "return_decisions == 600. Cross-checked per table "
                       "(success_flags_agree).",
            "sparse_credit": "under --learner terminal r_t = 0 on every decision and "
                             "r_T = 1 iff the full segment was walked, so the "
                             "returns-to-go are G_t = gamma^(T-t) != 0 for all 600 "
                             "decisions of a success and G_t = 0 for all decisions of "
                             "a failure. An episode that 'provides non-zero "
                             "per-decision credit' is therefore exactly a success "
                             "episode, and the fraction of decisions carrying "
                             "non-zero credit is successes*600 / total decisions.",
            "degenerate_block": "episodes of one training seed in file order, "
                                "500 per block; a block is 'same label' when it is "
                                "all successes or all failures; the stop condition "
                                "(prereg §2.3) is the fraction of such blocks.",
            "degenerate_episode": "per episode, std(G) < 1e-8. With this reward that "
                                  "is structurally the failed episodes; counted here "
                                  "for reference only (prereg §2.2 item 4: only the "
                                  "block reading enters the stop condition).",
            "quantiles": "statistics.quantiles(method='inclusive') through the "
                         "runner's own quantiles() (tools/rl/v432_fork_arm.py:217)",
            "no_inference": "raw counts and descriptive statistics only: no p-value, "
                            "no interval, no Fisher/permutation, no P1/P2/P3 or S-* "
                            "verdict in this file.",
        },
        "inputs": {},
        "missing_inputs": [],
        "constants": None,
        "cfair": None,
        "runs": {},
        "train": None,
        "dev": None,
        "decay_vs_600_frames": None,
    }

    # -- inputs -------------------------------------------------------------
    expected_runs = (["v510-cfair"] + ["v510-constants-train", "v510-constants-dev"]
                     + [f"v510-train-seed{k}" for k in POLICY_SEEDS]
                     + [f"v510-eval-seed{k}" for k in POLICY_SEEDS])
    for rel in expected_runs:
        summary = summary_of(rel)
        if summary:
            payload["runs"][rel] = run_meta(rel)
    payload["runs"]["v510-fidelity"] = run_meta("v510-fidelity")

    # -- constants ----------------------------------------------------------
    if CONSTANTS.exists():
        grid = json.loads(CONSTANTS.read_text(encoding="utf-8"))
        payload["constants"] = {
            "path": str(CONSTANTS), "sha256": sha(CONSTANTS),
            "cells": grid["grid"]["cells_present"],
            "survived_cells": grid["extremes"]["survived_cells"],
            "survived_cell_list": grid["extremes"]["survived_cell_list"],
            "cell_max": grid["extremes"]["cell_max"],
            "cell_min": grid["extremes"]["cell_min"],
            "deployable": {k: grid["deployable"][k] for k in
                           ("cand", "mask", "train_mean", "dev_mean",
                            "survived_train", "survived_dev", "dev_by_window")},
            "best_dev_mean_descriptive": grid["best_dev_mean_descriptive"],
            "oracle": grid["oracle"],
            "determinism_vs_600_frame": grid["determinism_vs_v432_600_frame"],
        }
    else:
        payload["missing_inputs"].append(str(CONSTANTS))

    # -- C-fair -------------------------------------------------------------
    if CFAIR.exists():
        rows = read_jsonl(CFAIR)
        executed = [int(r.get("decisions_executed") or 0) for r in rows]
        reached = {str(t): sum(1 for v in executed if v >= t)
                   for t in (300, 360, 420, 480, 540, DECISIONS)}
        payload["cfair"] = {
            "path": str(CFAIR), "sha256": sha(CFAIR),
            "overall": summarise(rows, DEV_WINDOWS),
            "decisions_cap_seen": sorted({int(r.get("decisions_cap") or 0)
                                          for r in rows}),
            "reached_decisions_at_least": reached,
            "survival_tail": {
                "max_decisions_executed": max(executed),
                "max_return_decisions": max(float(r["return_decisions"]) for r in rows),
                "returns_at_least_300": sorted(
                    float(r["return_decisions"]) for r in rows
                    if float(r["return_decisions"]) >= 300.0),
                "note": "descriptive only: how far down the segment the uniform-random "
                        "arm got before dying",
            },
            "rng_note": "mode cfair draws from a single random.Random(policy_seed) "
                        "stream, one randrange(18) per decision; a longer decisions "
                        "cap keeps the first 300 decisions of episode 0 identical but "
                        "shifts the stream as soon as the first episode runs past "
                        "decision 300, so this 1,200-frame sample is a fresh sample, "
                        "not an extension of the v4.3.2 600-frame one",
            "no_observation_path": "mode cfair does not read HAZARDS (the runner "
                                   "skips it when the arm needs no observation)",
        }
    else:
        payload["missing_inputs"].append(str(CFAIR))

    # -- training -----------------------------------------------------------
    train_parts = [p for p in TRAIN if p.exists()]
    for path in TRAIN:
        if not path.exists():
            payload["missing_inputs"].append(str(path))
    if train_parts:
        seeds = [read_jsonl(p) for p in train_parts]
        per_seed = {}
        blocks_per_seed: list[dict] = []
        for k, rows in zip(POLICY_SEEDS, seeds):
            blocks = block_table(rows, label_span=f"seed{k}")
            blocks_per_seed.extend(blocks)
            wins = sum(1 for r in rows if success_of(r))
            rets = [float(r["return_decisions"]) for r in rows]
            per_seed[str(k)] = {
                "path": str(TRAIN[k]), "sha256": sha(TRAIN[k]),
                "overall": summarise(rows, TRAIN_WINDOWS),
                "blocks_500": blocks,
                "block_degeneracy": degeneracy(blocks),
                "sparse_credit": {
                    "episodes_with_nonzero_credit": wins,
                    "fraction_of_episodes": round(wins / len(rows), 6),
                    "decisions_with_zero_credit": sum(
                        int(r.get("decisions_executed") or 0) for r in rows) - wins * DECISIONS,
                    "decisions_total": sum(int(r.get("decisions_executed") or 0)
                                           for r in rows),
                    "fraction_of_decisions_with_nonzero_credit": round(
                        wins * DECISIONS
                        / sum(int(r.get("decisions_executed") or 0) for r in rows), 6),
                },
                "episode_level_degenerate": {
                    "definition": "std(G) < 1e-8 == the failed episode (structural)",
                    "episodes": len(rows) - wins,
                    "fraction": round((len(rows) - wins) / len(rows), 6),
                    "reference_only": True,
                },
            }
        pooled_rows = [row for part in seeds for row in part]
        pooled_wins = sum(1 for r in pooled_rows if success_of(r))
        # v4.4.0's pooled reading: block i over all three seeds (1,500 episodes)
        pooled_blocks = []
        for index in range(0, max(len(p) for p in seeds), BLOCK):
            chunk = []
            for part in seeds:
                chunk.extend(sorted(part, key=lambda r: int(r["episode"]))[index:index + BLOCK])
            if not chunk:
                continue
            wins = sum(1 for r in chunk if success_of(r))
            label = ("all_success" if wins == len(chunk)
                     else "all_failure" if wins == 0 else "mixed")
            pooled_blocks.append({
                "episodes": f"{index + 1}-{index + BLOCK}", "n": len(chunk),
                "success": wins, "success_rate": round(wins / len(chunk), 6),
                "mean": round(statistics.fmean([float(r["return_decisions"])
                                                for r in chunk]), 4),
                "label": label, "same_label": label != "mixed"})
        payload["train"] = {
            "per_seed": per_seed,
            "pooled": {
                **summarise(pooled_rows, TRAIN_WINDOWS),
                "sparse_credit": {
                    "episodes_with_nonzero_credit": pooled_wins,
                    "fraction_of_episodes": round(pooled_wins / len(pooled_rows), 6),
                },
            },
            "blocks_500_all_seeds": blocks_per_seed,
            "block_degeneracy_pooled_over_seeds": degeneracy(blocks_per_seed),
            "blocks_pooled_by_range_1500": pooled_blocks,
            "block_degeneracy_pooled_by_range": degeneracy(pooled_blocks),
            "terminal_counters_per_seed": {
                str(k): (run_meta(f"v510-train-seed{k}").get("terminal_counters")
                         or None) for k in POLICY_SEEDS},
        }

    # -- dev evaluation -----------------------------------------------------
    eval_parts = [p for p in EVAL if p.exists()]
    for path in EVAL:
        if not path.exists():
            payload["missing_inputs"].append(str(path))
    if eval_parts:
        seeds = [read_jsonl(p) for p in eval_parts]
        per_seed = {}
        grid = {}
        for k, rows in zip(POLICY_SEEDS, seeds):
            per_seed[str(k)] = {"path": str(EVAL[k]), "sha256": sha(EVAL[k]),
                                "overall": summarise(rows, DEV_WINDOWS)}
            for window in DEV_WINDOWS:
                chunk = [r for r in rows if int(r["window"]) == int(window)]
                wins = sum(1 for r in chunk if success_of(r))
                rets = [float(r["return_decisions"]) for r in chunk]
                grid[f"{k}/{window}"] = {
                    "policy_seed": k, "window": window, "n": len(chunk),
                    "success": wins,
                    "success_rate": round(wins / len(chunk), 6) if chunk else None,
                    "mean": round(statistics.fmean(rets), 4) if rets else None,
                    "median": round(statistics.median(rets), 4) if rets else None,
                    "return": q(rets),
                    "distinct_returns": len(set(rets)),
                    "decisions_executed": q([float(r.get("decisions_executed") or 0)
                                             for r in chunk]),
                }
        pooled = [row for part in seeds for row in part]
        payload["dev"] = {
            "grid_seed_window": grid,
            "per_seed": per_seed,
            "per_window_pooled_over_seeds": per_window(pooled, DEV_WINDOWS),
            "pooled": summarise(pooled, DEV_WINDOWS),
            "survived_decisions_distribution": {
                "pooled": q([float(r.get("decisions_executed") or 0) for r in pooled]),
                "per_seed": {str(k): q([float(r.get("decisions_executed") or 0)
                                        for r in rows])
                             for k, rows in zip(POLICY_SEEDS, seeds)},
                "note": "min/Q1/median/Q3/max of the number of decisions the child "
                        "actually executed before dying or hitting the 600 cap",
            },
        }
        windows_with_success = [(k, w) for k, w in
                                ((int(key.split("/")[0]), int(key.split("/")[1]))
                                 for key in grid)
                                if grid[f"{k}/{w}"]["success"] > 0]
        payload["dev"]["counts_only"] = {
            "dev_windows_with_at_least_one_success":
                sorted({w for _k, w in windows_with_success}),
            "policy_seeds_with_at_least_one_success":
                sorted({k for k, _w in windows_with_success}),
            "cells_with_at_least_one_success": len(windows_with_success),
            "n_cells": len(grid),
            "note": "two side-by-side counts (the P1 (a)/(b) inputs); no verdict here",
        }

    # -- 600 vs 1,200 -------------------------------------------------------
    ref = reference_600()
    decay: dict = {"reference_600_frames": ref, "this_round_1200_frames": {},
                   "note": "same learner (--learner terminal), same windows, same "
                           "seed count; only the segment length moved (300 -> 600 "
                           "decisions). Different task difficulty: the two rates are "
                           "not a like-for-like comparison and no test is applied."}
    mine = {}
    if payload.get("train"):
        mine["train"] = {**payload["train"]["pooled"]["sparse_credit"],
                         "success": payload["train"]["pooled"]["success"],
                         "n": payload["train"]["pooled"]["n"],
                         "rate": payload["train"]["pooled"]["success_rate"]}
        mine["train"]["block_degeneracy"] = \
            payload["train"]["block_degeneracy_pooled_over_seeds"]
    if payload.get("dev"):
        mine["dev"] = {"n": payload["dev"]["pooled"]["n"],
                       "success": payload["dev"]["pooled"]["success"],
                       "rate": payload["dev"]["pooled"]["success_rate"]}
    if payload.get("cfair"):
        mine["cfair"] = {"n": payload["cfair"]["overall"]["n"],
                         "success": payload["cfair"]["overall"]["success"],
                         "rate": payload["cfair"]["overall"]["success_rate"]}
    if payload.get("constants"):
        mine["constants"] = {"cells": payload["constants"]["cells"],
                             "survived_cells": payload["constants"]["survived_cells"]}
    decay["this_round_1200_frames"] = mine
    decay["raw_side_by_side"] = [
        {"arm": "C-fair", "n_600": (ref.get("cfair") or {}).get("n"),
         "success_600": (ref.get("cfair") or {}).get("success"),
         "rate_600": (ref.get("cfair") or {}).get("success_rate"),
         "n_1200": (mine.get("cfair") or {}).get("n"),
         "success_1200": (mine.get("cfair") or {}).get("success"),
         "rate_1200": (mine.get("cfair") or {}).get("rate")},
        {"arm": "terminal dev pooled", "n_600": (ref.get("dev") or {}).get("n"),
         "success_600": (ref.get("dev") or {}).get("success"),
         "rate_600": (ref.get("dev") or {}).get("success_rate"),
         "n_1200": (mine.get("dev") or {}).get("n"),
         "success_1200": (mine.get("dev") or {}).get("success"),
         "rate_1200": (mine.get("dev") or {}).get("rate")},
        {"arm": "terminal train pooled", "n_600": (ref.get("train") or {}).get("n"),
         "success_600": (ref.get("train") or {}).get("success"),
         "rate_600": (ref.get("train") or {}).get("success_rate"),
         "n_1200": (mine.get("train") or {}).get("n"),
         "success_1200": (mine.get("train") or {}).get("success"),
         "rate_1200": (mine.get("train") or {}).get("rate")},
        {"arm": "18 constants x 8 windows",
         "cells_600": (ref.get("constants") or {}).get("cells"),
         "survived_600": (ref.get("constants") or {}).get("survived_cells"),
         "cells_1200": (mine.get("constants") or {}).get("cells"),
         "survived_1200": (mine.get("constants") or {}).get("survived_cells")},
    ]
    if ref.get("train", {}).get("block_degeneracy") and mine.get("train"):
        decay["raw_side_by_side"].append({
            "arm": "train block-level degeneracy (500/block)",
            "blocks_600": ref["train"]["block_degeneracy"]["blocks"],
            "same_label_600": ref["train"]["block_degeneracy"]["same_label_blocks"],
            "fraction_600": ref["train"]["block_degeneracy"]["same_label_fraction"],
            "blocks_1200": mine["train"]["block_degeneracy"]["blocks"],
            "same_label_1200": mine["train"]["block_degeneracy"]["same_label_blocks"],
            "fraction_1200": mine["train"]["block_degeneracy"]["same_label_fraction"]})
    payload["decay_vs_600_frames"] = decay

    # -- prereg §2.3 stop conditions: evaluated, never decided statistically ---
    cfair_overall = (payload.get("cfair") or {}).get("overall") or {}
    cfair_success = cfair_overall.get("success")
    stop = {
        "rules_evaluated": ["S-fork", "S-floor", "S-degenerate"],
        "s_fork": {
            "condition": "prereg §2.3: the §2 fidelity gate fails",
            "gate_all_pass": ((payload["runs"].get("v510-fidelity") or {})
                              .get("gate") or {}).get("all_pass"),
            "triggered": not bool(((payload["runs"].get("v510-fidelity") or {})
                                   .get("gate") or {}).get("all_pass")),
        },
        "s_floor": {
            "condition": "prereg §2.3: C-fair success count at 1,200 frames == 0",
            "cfair_n": cfair_overall.get("n"),
            "cfair_success": cfair_success,
            "cfair_rate": cfair_overall.get("success_rate"),
            "triggered": (cfair_success == 0),
            "action_if_triggered": "stop: there is no comparable random baseline; "
                                   "expand C-fair's n or switch baseline before "
                                   "asking whether A is better",
        },
        "s_degenerate": {
            "condition": "prereg §2.3: ≥10% of 500-episode training blocks are "
                         "all-one-label",
            "evaluable": bool(payload.get("train")),
            "blocks": None, "same_label_blocks": None, "fraction": None,
            "triggered": None,
            "note": "not evaluable without training episodes; see 'not_run'",
        },
        "not_run": [],
    }
    if stop["s_floor"]["triggered"]:
        stop["not_run"] = [
            "step 4 train: --learner terminal --mode train --seeds 13,14,15,16 "
            "--episodes 4000 --decisions 600 (3 policy seeds)",
            "step 5 eval: --learner terminal --mode eval --seeds 11,12,17,18 "
            "--episodes 1200 --decisions 600 (3 policy seeds)",
            "the 1,200-frame S-degenerate block counts, which need those training "
            "episodes; the 600-frame reference block counts are computed above from "
            "the frozen v4.4.0 evidence, so the unit is implemented and exercised",
        ]
    if payload.get("train"):
        deg = payload["train"]["block_degeneracy_pooled_over_seeds"]
        stop["s_degenerate"].update({
            "evaluable": True, "blocks": deg["blocks"],
            "same_label_blocks": deg["same_label_blocks"],
            "fraction": deg["same_label_fraction"],
            "triggered": bool((deg["same_label_fraction"] or 0.0) >= 0.10)})
    stop["verdict"] = ("S-floor" if stop["s_floor"]["triggered"]
                       else "S-fork" if stop["s_fork"]["triggered"]
                       else "S-degenerate" if stop["s_degenerate"].get("triggered")
                       else "no_stop_triggered")
    payload["stop"] = stop

    payload["ok"] = (not payload["missing_inputs"]) or bool(
        payload["stop"]["s_floor"]["triggered"])
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({"missing": payload["missing_inputs"],
                      "stop": payload["stop"]["verdict"],
                      "cfair": (payload["cfair"] or {}).get("overall"),
                      "dev_pooled": (payload.get("dev") or {}).get("pooled"),
                      "train_pooled_success":
                          ((payload.get("train") or {}).get("pooled") or {}).get("success")},
                     indent=1)[:1800])
    print(f"-> {OUT}")
    return 0 if payload["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
