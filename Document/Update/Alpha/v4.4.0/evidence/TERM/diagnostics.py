#!/usr/bin/env python3
"""v4.4.0 TERM-001 — offline diagnostics. **Raw counts and descriptive statistics
only.** No p-values, no Fisher, no permutation, no confidence intervals, no P1/P2
verdicts: those belong to the independent analysis agent.

Reads (never starts an engine):
  .tmp_v440_term/train_seed{0,1,2}.jsonl           3 x 4,000 training episodes
  .tmp_v440_term/eval_armA_seed{0,1,2}.jsonl       3 x 1,200 dev episodes
  .tmp_v440_term/work/runs/v440-*/summary.json     the live §2 counters of each run
  v4.3.2 / v4.3.3 evidence JSONLs                  the reference arms it is read against

    /root/v400-venv/bin/python .tmp_v440_term/diagnostics.py
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import pathlib
import statistics
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v440_term"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
CONSTANTS = (REPO / "Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json")
CFAIR = (REPO / "Document/Update/Alpha/v4.3.2/evidence/FORK/eval_cfair.jsonl")
V432_EVAL = [REPO / f"Document/Update/Alpha/v4.3.2/evidence/FORK/eval_armA_seed{k}.jsonl"
             for k in (0, 1, 2)]
V433_EVAL = [REPO / f"Document/Update/Alpha/v4.3.3/evidence/REPAIR/eval_armA_seed{k}.jsonl"
             for k in (0, 1, 2)]
DEV_WINDOWS = (11, 12, 17, 18)
TRAIN_WINDOWS = (13, 14, 15, 16)
POLICY_SEEDS = (0, 1, 2)
CURVE_BLOCK = 500
DEGENERATE_THRESHOLD = 0.10       # prereg §3.3 S-degenerate, reported not decided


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
    assert spec.loader is not None
    sys.modules["v432_fork_arm_diag"] = module
    spec.loader.exec_module(module)
    return module


def describe(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    data = sorted(float(v) for v in values)
    if len(data) >= 2:
        q1, _q2, q3 = statistics.quantiles(data, n=4, method="inclusive")
    else:
        q1 = q3 = data[0]
    counter = collections.Counter(data)
    modal, modal_count = counter.most_common(1)[0]
    return {"n": len(data),
            "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4),
            "q1": round(q1, 4), "q3": round(q3, 4),
            "min": round(data[0], 4), "max": round(data[-1], 4),
            "distinct": len(counter),
            "modal_value": modal, "modal_count": modal_count}


def episode_std(record: dict, R) -> dict:
    """§2's per-episode G and std, recomputed from the record alone.

    A record carries the terminal outcome (`survived`) and the number of decisions
    executed, which fixes §2's reward vector: all zeros plus a final 1.0 iff the
    child walked every decision.  ``std`` is therefore the same quantity the live
    learner used to choose between per-episode standardisation and the sliding
    baseline.
    """

    decisions = int(record["decisions_cap"])
    executed = int(record["decisions_executed"])
    survived = bool(record["survived"])
    n = decisions if survived else executed + 1
    legacy = [1.0] * executed + ([0.0] if not survived else [])
    legacy = legacy[:n] if n else legacy
    term = R.terminal_rewards(legacy, decisions)
    g = R.returns_to_go(term["rewards"])
    norm = R.normalise_returns(g)
    return {"success": bool(term["success"]), "n": n,
            "std": float(norm["std"]), "g0": float(g[0]) if g else None,
            "degenerate": bool(float(norm["std"]) < R.TERM_DEGENERATE_STD)}


def summarise_runs(records: list[dict], R, *, block: int | None = None) -> dict:
    good = [row for row in records if not row.get("invalid")]
    invalid = [row for row in records if row.get("invalid")]
    returns = [float(row["return_decisions"]) for row in good]
    success_flag = sum(1 for row in good if row["survived"])
    success_return = sum(1 for row in good
                         if float(row["return_decisions"]) == float(row["decisions_cap"]))
    stds = [episode_std(row, R) for row in good]
    degenerate = sum(1 for row in stds if row["degenerate"])
    out = {
        "n": len(good), "invalid": len(invalid),
        "success_survived_flag": success_flag,
        "success_return_equals_cap": success_return,
        "success_flags_agree": success_flag == success_return,
        "success_rate": round(success_flag / len(good), 6) if good else None,
        "return": describe(returns),
        "degenerate_std_lt_1e8": degenerate,
        "degenerate_fraction": round(degenerate / len(good), 6) if good else None,
        "s_degenerate_threshold": DEGENERATE_THRESHOLD,
        "s_degenerate_count_exceeds_threshold":
            bool(good) and (degenerate / len(good)) > DEGENERATE_THRESHOLD,
        "degenerate_note": "with §2's reward a success has G_t = gamma^(T-t) (std > "
                           "0) and a failure has G_t = 0 for every t (std = 0), so "
                           "the std<1e-8 set is exactly the failed episodes",
        "std_of_g_min": round(min((s["std"] for s in stds), default=0.0), 6),
        "std_of_g_max": round(max((s["std"] for s in stds), default=0.0), 6),
        "g0_min": round(min((s["g0"] for s in stds if s["g0"] is not None),
                            default=0.0), 8),
        "g0_max": round(max((s["g0"] for s in stds if s["g0"] is not None),
                            default=0.0), 8),
    }
    if block:
        curve = []
        for start in range(0, len(good), block):
            chunk = good[start:start + block]
            values = [float(row["return_decisions"]) for row in chunk]
            succ = sum(1 for row in chunk if row["survived"])
            curve.append({
                "episodes": f"{start + 1}-{start + len(chunk)}",
                "n": len(chunk),
                "successes": succ,
                "success_rate": round(succ / len(chunk), 6) if chunk else None,
                "mean_return": round(statistics.fmean(values), 4) if values else None,
                "median_return": round(statistics.median(values), 4) if values else None,
                "all_same_label": bool(chunk) and succ in (0, len(chunk)),
                "degenerate_std_lt_1e8": sum(
                    1 for row in chunk
                    if episode_std(row, R)["degenerate"])})
        out["curve"] = curve
        same_label = [row for row in curve if row["all_same_label"]]
        out["batch_level_degenerate"] = {
            "definition": "alternative reading of §2's note (a *batch* of episodes "
                          "where every episode has the same label): a "
                          f"{block}-episode block whose success rate is 0 or 1",
            "blocks": len(curve), "block_size": block,
            "blocks_all_one_label": len(same_label),
            "episodes_in_those_blocks": sum(row["n"] for row in same_label),
            "block_ranges": [row["episodes"] for row in same_label]}
    return out


def live_summary(tag: str) -> dict:
    path = WORK / "work" / "runs" / tag / "summary.json"
    if not path.is_file():
        return {"available": False, "path": str(path)}
    payload = json.loads(path.read_text(encoding="utf-8"))
    arm = payload.get("arm") or {}
    return {"available": True, "path": str(path), "sha256": sha(path),
            "learner": arm.get("learner"),
            "learner_config": arm.get("learner_config"),
            "terminal": arm.get("terminal"),
            "episodes_valid": payload.get("episodes_valid"),
            "episodes_invalid": payload.get("episodes_invalid"),
            "survived": payload.get("survived"),
            "return_decisions": payload.get("return_decisions"),
            "per_window": payload.get("per_window"),
            "mean_wall_s": payload.get("mean_wall_s"),
            "run_wall_s": payload.get("run_wall_s"),
            "gate_all_pass": (payload.get("gate") or {}).get("all_pass"),
            "aborted": payload.get("aborted"),
            "deviations": payload.get("deviations")}


def reference_arms() -> dict:
    out: dict = {}
    if CFAIR.is_file():
        rows = [r for r in read_jsonl(CFAIR) if not r.get("invalid")]
        succ = sum(1 for r in rows if r["survived"])
        out["cfair"] = {"file": str(CFAIR), "sha256": sha(CFAIR), "n": len(rows),
                        "successes": succ,
                        "success_rate": round(succ / len(rows), 6) if rows else None,
                        "return": describe([float(r["return_decisions"]) for r in rows])}
    for label, files in (("v432_frozen", V432_EVAL), ("v433_repair", V433_EVAL)):
        rows: list[dict] = []
        present = []
        for path in files:
            if path.is_file():
                rows.extend([r for r in read_jsonl(path) if not r.get("invalid")])
                present.append(str(path))
        if rows:
            succ = sum(1 for r in rows if r["survived"])
            out[label] = {"files": present, "n": len(rows), "successes": succ,
                          "success_rate": round(succ / len(rows), 6),
                          "return": describe([float(r["return_decisions"])
                                              for r in rows])}
    if CONSTANTS.is_file():
        payload = json.loads(CONSTANTS.read_text(encoding="utf-8"))
        cells = payload["cells"]
        deployable = payload.get("deployable") or {}
        out["deployable_constant"] = {
            "file": str(CONSTANTS), "sha256": sha(CONSTANTS),
            "deployable_cand": deployable.get("cand"),
            "deployable_rule": deployable.get("rule"),
            "deployable_dev_mean": deployable.get("dev_mean"),
            "deployable_train_mean": deployable.get("train_mean"),
            "cells": len(cells),
            "cells_survived": sum(1 for c in cells if c.get("survived")),
            "cand12_cells": 8,
            "cand12_survived": sum(1 for c in cells
                                   if int(c["cand"]) == 12 and c.get("survived")),
            "cand12_dev_by_window": deployable.get("dev_by_window")}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(WORK / "diagnostics.json"))
    args = parser.parse_args(argv)
    R = load_runner()

    payload: dict = {
        "schema": "v440-term-diagnostics/1",
        "generated_by": ".tmp_v440_term/diagnostics.py (offline: reads JSONL + "
                        "summary.json only, never starts an engine)",
        "prereg": "Document/Update/Alpha/v4.4.0/PREREGISTRATION_TERM_001.md §3",
        "note": "raw counts and descriptive statistics only; no p-values, no "
                "Fisher, no permutation, no confidence intervals, no P1/P2 "
                "verdicts — the independent analysis agent owns those",
        "sources": {},
        "training": {"per_seed": [], "pooled": None},
        "dev": {"per_seed_window": [], "per_seed": [], "per_window": [],
                "pooled": None},
        "references": reference_arms(),
    }

    # ---- training --------------------------------------------------------
    train_records_all: list[dict] = []
    for seed in POLICY_SEEDS:
        path = WORK / f"train_seed{seed}.jsonl"
        if not path.is_file():
            payload["training"]["per_seed"].append({"policy_seed": seed,
                                                    "available": False,
                                                    "path": str(path)})
            continue
        payload["sources"][str(path)] = sha(path)
        rows = read_jsonl(path)
        train_records_all.extend(rows)
        entry = {"policy_seed": seed, "available": True, "file": str(path),
                 "sha256": sha(path),
                 "stats": summarise_runs(rows, R, block=CURVE_BLOCK),
                 "per_window": {}, "live_summary": live_summary(f"v440-train-seed{seed}")}
        for window in TRAIN_WINDOWS:
            sub = [row for row in rows if int(row["window"]) == window
                   and not row.get("invalid")]
            entry["per_window"][str(window)] = {
                "n": len(sub),
                "successes": sum(1 for row in sub if row["survived"]),
                "return": describe([float(row["return_decisions"]) for row in sub])}
        payload["training"]["per_seed"].append(entry)
    if train_records_all:
        payload["training"]["pooled"] = summarise_runs(train_records_all, R,
                                                       block=CURVE_BLOCK)
    # the pooled curve is the mean of the three seeds' curves (equal weights)
    seeds_with_curve = [e for e in payload["training"]["per_seed"]
                        if e.get("available") and e["stats"].get("curve")]
    if seeds_with_curve:
        pooled_curve = []
        for index in range(len(seeds_with_curve[0]["stats"]["curve"])):
            blocks = [entry["stats"]["curve"][index] for entry in seeds_with_curve]
            n = sum(b["n"] for b in blocks)
            succ = sum(b["successes"] for b in blocks)
            pooled_curve.append({
                "episodes": blocks[0]["episodes"], "n": n, "successes": succ,
                "success_rate": round(succ / n, 6),
                "mean_return": round(statistics.fmean(
                    [b["mean_return"] for b in blocks]), 4),
                "degenerate_std_lt_1e8": sum(b["degenerate_std_lt_1e8"]
                                             for b in blocks),
                "per_seed_successes": [b["successes"] for b in blocks]})
        payload["training"]["pooled_curve"] = pooled_curve

    # ---- dev -------------------------------------------------------------
    dev_records_all: list[dict] = []
    for seed in POLICY_SEEDS:
        path = WORK / f"eval_armA_seed{seed}.jsonl"
        if not path.is_file():
            payload["dev"]["per_seed"].append({"policy_seed": seed,
                                               "available": False, "path": str(path)})
            continue
        payload["sources"][str(path)] = sha(path)
        rows = read_jsonl(path)
        dev_records_all.extend(rows)
        payload["dev"]["per_seed"].append({
            "policy_seed": seed, "available": True, "file": str(path),
            "sha256": sha(path), "stats": summarise_runs(rows, R),
            "live_summary": live_summary(f"v440-eval-seed{seed}")})
        for window in DEV_WINDOWS:
            sub = [row for row in rows if int(row["window"]) == window
                   and not row.get("invalid")]
            stats = describe([float(row["return_decisions"]) for row in sub])
            payload["dev"]["per_seed_window"].append({
                "policy_seed": seed, "window": window, "n": len(sub),
                "successes": sum(1 for row in sub if row["survived"]),
                "success_rate": (round(sum(1 for row in sub if row["survived"])
                                       / len(sub), 6) if sub else None),
                "return": stats,
                "distinct_return_decisions": stats.get("distinct"),
                "modal": [stats.get("modal_value"), stats.get("modal_count")],
                "std_lt_1e8": sum(1 for row in sub
                                  if episode_std(row, R)["degenerate"])})
    for window in DEV_WINDOWS:
        sub = [row for row in dev_records_all
               if int(row["window"]) == window and not row.get("invalid")]
        payload["dev"]["per_window"].append({
            "window": window, "n": len(sub),
            "successes": sum(1 for row in sub if row["survived"]),
            "success_rate": (round(sum(1 for row in sub if row["survived"])
                                   / len(sub), 6) if sub else None),
            "return": describe([float(row["return_decisions"]) for row in sub])})
    if dev_records_all:
        payload["dev"]["pooled"] = summarise_runs(dev_records_all, R)

    path = pathlib.Path(args.out)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"training: {len(train_records_all)} records; dev: {len(dev_records_all)}")
    if payload["dev"]["pooled"]:
        pooled = payload["dev"]["pooled"]
        print(f"dev pooled: successes {pooled['success_survived_flag']}"
              f"/{pooled['n']} = {pooled['success_rate']}, "
              f"mean {pooled['return']['mean']}, median {pooled['return']['median']}")
    for entry in payload["training"]["per_seed"]:
        if entry.get("available"):
            stats = entry["stats"]
            print(f"train seed {entry['policy_seed']}: {stats['success_survived_flag']}"
                  f"/{stats['n']} successes, degenerate std<1e-8 "
                  f"{stats['degenerate_std_lt_1e8']}/{stats['n']} "
                  f"= {stats['degenerate_fraction']}, mean {stats['return']['mean']}")
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
