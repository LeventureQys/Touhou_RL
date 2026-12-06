#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — offline diagnostics (descriptive only, no inference).

Reads the nine ``eval_frames{f}_seed{s}.jsonl`` files of the evaluation stage and
writes one ``diagnostics.json``:

* per (frames, seed, window) and pooled: **survival frames**, defined by the
  prereg's rule ``survival_frames = min(return_decisions * frames, 600)``
  (right-censored at the 600-frame budget), with mean / median / q1 / q3 /
  min / max and the count that walked all 600 frames;
* the record's own ``frames`` (frames actually executed) as an integrity check:
  ``r*frames <= frames <= r*frames + (frames-1)`` on a death, ``== 600`` on a
  survivor;
* **per-decision risk** derived from the survival distribution: the
  Kaplan-Meier hazards ``h[d] = deaths[d] / at_risk[d]`` over the decision index
  ``d``, whose product gives the probability of walking the whole cap; the
  constant-hazard equivalent ``1 - S_D**(1/D)`` is the per-decision risk, and
  ``1 - (1-rho)**(1/frames)`` its per-frame equivalent.

No test, no p-value, no permutation, no Fisher: the prereg's P1/P2 inference and
its S-null / S-ok / S-mixed decisions are deliberately **not** run here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import sys
import time

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
LEVELS = (1, 2, 4)
SEEDS = (0, 1, 2)
WINDOWS = (11, 12, 17, 18)
BUDGET_FRAMES = 600
EPISODES_PER_WINDOW = 300
REGISTERED_CKPT = {
    0: "4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc",
    1: "a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4",
    2: "c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01",
}


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values) -> dict:
    data = sorted(float(v) for v in values)
    if not data:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None,
                "min": None, "max": None}
    if len(data) >= 2:
        q1, _q2, q3 = statistics.quantiles(data, n=4, method="inclusive")
    else:
        q1 = q3 = data[0]
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4), "q1": round(q1, 4),
            "q3": round(q3, 4), "min": round(data[0], 4),
            "max": round(data[-1], 4)}


def km_risk(returns, decisions_cap: int, frames: int) -> dict:
    """Per-decision risk derived from the censored survival distribution.

    ``returns[i]`` = the number of decisions episode ``i`` walked (its
    ``return_decisions``).  A death during decision index ``d`` (0-based) is the
    event ``returns == d``; an episode with ``returns == decisions_cap`` is
    right-censored at the cap (it walked every decision).
    """

    cap = int(decisions_cap)
    at_risk = []
    deaths = []
    for d in range(cap):
        at_risk.append(sum(1 for r in returns if r >= d))
        deaths.append(sum(1 for r in returns if r == d))
    hazards = [(deaths[d] / at_risk[d]) if at_risk[d] else 0.0
               for d in range(cap)]
    log_surv = 0.0
    for d in range(cap):
        h = hazards[d]
        if h >= 1.0:
            log_surv = float("-inf")
        elif log_surv != float("-inf"):
            log_surv += math.log1p(-h)
    s_all = 0.0 if log_surv == float("-inf") else math.exp(log_surv)
    rho = 1.0 - (s_all ** (1.0 / cap)) if s_all > 0 else 1.0
    per_frame = 1.0 - (1.0 - rho) ** (1.0 / frames) if rho < 1.0 else 1.0
    n = len(returns)
    deaths_total = sum(1 for r in returns if r < cap)
    decisions_attempted = int(sum(returns)) + deaths_total
    # expected decisions walked under a constant hazard rho with a cap of `cap`
    if rho <= 0.0:
        implied_decisions = float(cap)
    elif rho >= 1.0:
        implied_decisions = 1.0
    else:
        implied_decisions = (1.0 - (1.0 - rho) ** cap) / rho
    return {
        "episodes": n,
        "deaths": deaths_total,
        "censored_at_cap": n - deaths_total,
        "decisions_cap": cap,
        "frames_per_decision": frames,
        "decisions_attempted": decisions_attempted,
        "risk_per_decision_naive": (round(deaths_total / decisions_attempted, 8)
                                    if decisions_attempted else None),
        "survival_through_cap_km": round(s_all, 8),
        "risk_per_decision_km": round(rho, 8),
        "risk_per_frame_km": round(per_frame, 8),
        "implied_mean_decisions_km": round(implied_decisions, 4),
        "implied_mean_frames_km": round(implied_decisions * frames, 4),
        "hazard_head": [round(h, 6) for h in hazards[:8]],
        "hazard_tail": [round(h, 6) for h in hazards[-8:]],
        "at_risk_head": at_risk[:8],
        "deaths_head": deaths[:8],
        "hazard_mean": round(statistics.fmean(hazards), 8) if hazards else None,
        "hazard_max": round(max(hazards), 8) if hazards else None,
    }


def survival_block(rows, frames: int) -> dict:
    rule = [min(float(row["return_decisions"]) * frames, BUDGET_FRAMES)
            for row in rows]
    executed = [float(row["frames"]) for row in rows]
    at_cap = sum(1 for row in rows
                 if float(row["return_decisions"]) * frames >= BUDGET_FRAMES)
    bad = []
    for row, s_rule, s_exec in zip(rows, rule, executed):
        r = float(row["return_decisions"])
        survived = r >= (BUDGET_FRAMES // frames)
        if survived:
            ok = s_exec == BUDGET_FRAMES
        else:
            # the dying decision's STEP advanced the engine, so the executed frame
            # count is r*frames + k with 1 <= k <= frames (the rule undercounts by
            # at most `frames` frames — it counts the frames survived *before* the
            # decision that died)
            ok = s_rule <= s_exec <= s_rule + frames
        if not ok:
            bad.append({"episode": row.get("episode"), "window": row.get("window"),
                        "return_decisions": r, "frames": s_exec,
                        "rule_frames": s_rule})
    return {
        "episodes": len(rows),
        "survival_frames_rule": quantiles(rule),
        "survival_frames_observed": quantiles(executed),
        "reached_600_frames": at_cap,
        "reached_600_rate": (round(at_cap / len(rows), 8) if rows else None),
        "invalid": sum(1 for row in rows if row.get("invalid")),
        "frames_rule_vs_observed_violations": bad[:10],
        "frames_rule_vs_observed_violation_count": len(bad),
    }


def cell(rows, frames: int) -> dict:
    decisions_cap = BUDGET_FRAMES // frames
    returns = [float(row["return_decisions"]) for row in rows]
    out = {
        "episodes": len(rows),
        "frames_per_decision": frames,
        "decisions_cap": decisions_cap,
        "decision_frames_values_in_records": sorted({row.get("decision_frames")
                                                     for row in rows}),
        "decisions_cap_values_in_records": sorted({row.get("decisions_cap")
                                                    for row in rows}),
        "ckpt_sha256_values": sorted({row.get("ckpt_sha256") for row in rows}),
        "mean_decisions_walked": round(statistics.fmean(returns), 4) if returns
        else None,
        "pooled": survival_block(rows, frames),
        "risk": km_risk(returns, decisions_cap, frames),
        "per_window": {},
    }
    for window in WINDOWS:
        subset = [row for row in rows if int(row["window"]) == int(window)]
        out["per_window"][str(window)] = survival_block(subset, frames)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    eval_dir = pathlib.Path(args.eval_dir)
    inputs: dict = {}
    cells: dict = {}
    problems: list = []
    for frames in LEVELS:
        for seed in SEEDS:
            path = eval_dir / f"eval_frames{frames}_seed{seed}.jsonl"
            if not path.is_file():
                problems.append(f"missing {path}")
                continue
            rows = [json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
            inputs[f"frames{frames}_seed{seed}"] = {
                "path": str(path), "sha256": sha256_file(path),
                "bytes": path.stat().st_size, "rows": len(rows),
                "mode_kind": sorted({row.get("mode_kind") for row in rows}),
                "split": sorted({row.get("split") for row in rows}),
                "windows": sorted({int(row["window"]) for row in rows}),
                "seed": sorted({row.get("seed") for row in rows}),
            }
            block = cell(rows, frames)
            if block["decision_frames_values_in_records"] != [frames]:
                problems.append(f"frames{frames}_seed{seed}: record decision_frames "
                                f"{block['decision_frames_values_in_records']}")
            if block["decisions_cap_values_in_records"] != [BUDGET_FRAMES // frames]:
                problems.append(f"frames{frames}_seed{seed}: record decisions_cap "
                                f"{block['decisions_cap_values_in_records']}")
            if block["ckpt_sha256_values"] != [REGISTERED_CKPT[seed]]:
                problems.append(f"frames{frames}_seed{seed}: ckpt sha256 "
                                f"{block['ckpt_sha256_values']} != registered")
            if block["pooled"]["invalid"]:
                problems.append(f"frames{frames}_seed{seed}: "
                                f"{block['pooled']['invalid']} invalid episodes")
            if len(rows) != EPISODES_PER_WINDOW * len(WINDOWS):
                problems.append(f"frames{frames}_seed{seed}: {len(rows)} episodes, "
                                f"expected {EPISODES_PER_WINDOW * len(WINDOWS)}")
            for window, wb in block["per_window"].items():
                if wb["episodes"] != EPISODES_PER_WINDOW:
                    problems.append(f"frames{frames}_seed{seed} w{window}: "
                                    f"{wb['episodes']} episodes")
                if wb["frames_rule_vs_observed_violation_count"]:
                    problems.append(f"frames{frames}_seed{seed} w{window}: frames "
                                    f"rule violated")
            cells[f"frames{frames}_seed{seed}"] = block

    pooled_by_level: dict = {}
    for frames in LEVELS:
        rows = []
        for seed in SEEDS:
            path = eval_dir / f"eval_frames{frames}_seed{seed}.jsonl"
            if path.is_file():
                rows.extend(json.loads(line)
                            for line in path.read_text(encoding="utf-8").splitlines()
                            if line.strip())
        pooled_by_level[str(frames)] = cell(rows, frames)

    side_by_side = []
    for frames in LEVELS:
        block = pooled_by_level[str(frames)]
        pooled, risk = block["pooled"], block["risk"]
        side_by_side.append({
            "frames_per_decision": frames,
            "decisions_cap": BUDGET_FRAMES // frames,
            "episodes": block["episodes"],
            "survival_frames_mean": pooled["survival_frames_rule"]["mean"],
            "survival_frames_median": pooled["survival_frames_rule"]["median"],
            "survival_frames_q1": pooled["survival_frames_rule"]["q1"],
            "survival_frames_q3": pooled["survival_frames_rule"]["q3"],
            "survival_frames_max": pooled["survival_frames_rule"]["max"],
            "reached_600_frames": pooled["reached_600_frames"],
            "reached_600_rate": pooled["reached_600_rate"],
            "mean_decisions_walked": block["mean_decisions_walked"],
            "risk_per_decision_km": risk["risk_per_decision_km"],
            "risk_per_frame_km": risk["risk_per_frame_km"],
            "risk_per_decision_naive": risk["risk_per_decision_naive"],
            "implied_mean_decisions_km": risk["implied_mean_decisions_km"],
            "implied_mean_frames_km": risk["implied_mean_frames_km"],
        })

    per_seed_by_level = {}
    for seed in SEEDS:
        per_seed_by_level[str(seed)] = []
        for frames in LEVELS:
            block = cells.get(f"frames{frames}_seed{seed}")
            if block is None:
                continue
            per_seed_by_level[str(seed)].append({
                "frames_per_decision": frames,
                "episodes": block["episodes"],
                "survival_frames_mean": block["pooled"]["survival_frames_rule"]["mean"],
                "survival_frames_median": block["pooled"]["survival_frames_rule"]["median"],
                "survival_frames_max": block["pooled"]["survival_frames_rule"]["max"],
                "reached_600_frames": block["pooled"]["reached_600_frames"],
                "risk_per_decision_km": block["risk"]["risk_per_decision_km"],
            })

    per_window_by_level = {}
    for window in WINDOWS:
        per_window_by_level[str(window)] = []
        for frames in LEVELS:
            block = pooled_by_level[str(frames)]
            wb = block["per_window"][str(window)]
            per_window_by_level[str(window)].append({
                "frames_per_decision": frames,
                "episodes": wb["episodes"],
                "survival_frames_mean": wb["survival_frames_rule"]["mean"],
                "survival_frames_median": wb["survival_frames_rule"]["median"],
                "survival_frames_max": wb["survival_frames_rule"]["max"],
                "reached_600_frames": wb["reached_600_frames"],
                "reached_600_rate": wb["reached_600_rate"],
            })

    payload = {
        "schema": "v700-cf-diagnostics/1",
        "producer": ".tmp_v700_cf/py/diagnostics.py",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v7.0.0/PREREGISTRATION_CTRLFREQ_001.md",
        "note": ("DESCRIPTIVE ONLY.  No test, no p-value, no permutation, no "
                 "Fisher, no confidence interval: this round publishes raw data "
                 "and descriptive tables.  The prereg's P1/P2 inference and its "
                 "S-null / S-ok / S-mixed decision are NOT adjudicated here."),
        "budget": {"frames_per_episode": BUDGET_FRAMES,
                   "episodes_per_window": EPISODES_PER_WINDOW,
                   "windows": list(WINDOWS), "seeds": list(SEEDS),
                   "levels": list(LEVELS),
                   "policy": "v4.5.0 S, round2.pt, frozen",
                   "action_rule": "stochastic: torch.multinomial(softmax(z / 1.0)), "
                                  "generator seed = seed * 1000 + 7 (v4.5.0's rule)"},
        "survival_frames_definition": ("min(return_decisions * frames, 600) — the "
                                       "prereg's rule; return_decisions is the "
                                       "number of decisions that paid 1.0, i.e. "
                                       "the decisions that were walked.  On a death "
                                       "this counts the frames survived *before* the "
                                       "dying decision, so it is <= the record's own "
                                       "`frames` by 1..frames frames (the dying "
                                       "decision's STEP does advance the engine); "
                                       "`survival_frames_observed` reports the "
                                       "record's `frames` beside it"),
        "risk_definition": ("per-decision risk = 1 - S_D**(1/D) where S_D is the "
                            "Kaplan-Meier product of (1 - deaths[d]/at_risk[d]) "
                            "over the episode's decision cap D; per-frame risk = "
                            "1 - (1 - risk)**(1/frames).  Descriptive, no test."),
        "cells": cells,
        "pooled_by_level": pooled_by_level,
        "side_by_side": side_by_side,
        "per_seed_by_level": per_seed_by_level,
        "per_window_by_level": per_window_by_level,
        "inputs": inputs,
        "problems": problems,
        "all_cells_present": (len(cells) == len(LEVELS) * len(SEEDS)),
        "ok": not problems,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    for row in side_by_side:
        print(f"[diagnostics] frames={row['frames_per_decision']} "
              f"mean_frames={row['survival_frames_mean']} "
              f"median={row['survival_frames_median']} "
              f"max={row['survival_frames_max']} "
              f"reached600={row['reached_600_frames']} "
              f"risk/dec={row['risk_per_decision_km']} "
              f"risk/frame={row['risk_per_frame_km']}")
    print(f"[diagnostics] cells={len(cells)} problems={len(problems)} -> {out}")
    for problem in problems[:20]:
        print(f"  PROBLEM: {problem}")
    return 0 if not problems else 3


if __name__ == "__main__":
    sys.exit(main())
