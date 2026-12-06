#!/usr/bin/env python3
"""v5.6.0 CURR-001 offline diagnostics — raw counts only, **no inference**.

Reads this round's raw JSONL (train_seed{0,1,2}.jsonl, eval_armA_seed{0,1,2}.jsonl)
and writes `.tmp_v560_curr/diagnostics.json`.  Nothing is re-run on the engine, no
row is dropped, and no test is performed: every number below is a count, a mean, a
quantile, a fraction or a number of distinct values over the rows exactly as
`tools/rl/v432_fork_arm.py` wrote them.  No p-value, no interval, no hypothesis.

Reported, per the round's checklist:
  * per (policy_seed, dev window) cell — n / mean / median / max / the number of
    episodes that reached EACH of the four marks (75 / 150 / 300 / 600) / full
    segments / number of distinct `return_decisions` values;
  * the same for the pooled dev set, plus q1/q3/min/median/invalid;
  * **degenerate fraction** (std(G) < 1e-8), one for the training stream and one
    for dev, recomputed offline with the runner's own ``curr_rewards`` /
    ``returns_to_go`` / ``normalise_returns`` (§1's declared degeneracy), plus the
    live counter each run recorded in its own `summary.json`;
  * training curve — per 500 episodes: >=300 rate and mean (plus the four marks);
  * the side-by-side reference rows (C-fair baseline, v5.3.0, v5.5.0 THRESH)
    recomputed from their own raw JSONL, never quoted.

    /root/v400-venv/bin/python .tmp_v560_curr/diagnostics.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import statistics
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
SEEDS = (0, 1, 2)
DEV_WINDOWS = (11, 12, 17, 18)
DECISIONS = 600
BLOCK = 500
MARKS = (75, 150, 300, 600)
SPARSE_THRESHOLD = 0.50          # v5.6.0 prereg §2.2, tightened from 80%
PNG_TAIL_CUTS = (150, 300, 450, 540)

# Read-only references (never modified, never published by this round).
CFAIR_1200 = REPO / ".tmp_v510_ladder" / "cfair_1200.jsonl"
V530_EVAL = [REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" /
             "T20" / f"eval_armA_seed{k}.jsonl" for k in SEEDS]
V550_EVAL = [REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" /
             "THRESH" / f"eval_armA_seed{k}.jsonl" for k in SEEDS]


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def load_rows(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def quantiles(values: list[float]) -> dict:
    """Same rule as `tools/rl/v432_fork_arm.py::quantiles` (inclusive quartiles)."""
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


def degenerate_of(row: dict, runner) -> dict:
    """Exact offline ``std(G)`` for one row, via the runner's own §1 arithmetic."""

    cap = int(row["decisions_cap"])
    walked = int(round(float(row["return_decisions"])))
    survived = bool(row["survived"])
    rewards = [1.0] * walked + ([] if survived else [0.0])
    term = runner.curr_rewards(rewards, cap)
    g = runner.returns_to_go(term["rewards"])
    norm = runner.normalise_returns(g)
    std = float(norm["std"])
    return {"walked": walked, "len_rewards": len(rewards), "n": norm["n"],
            "std": std, "degenerate": bool(std < 1e-8),
            "crossed": list(term["crossed"]),
            "n_crossed": len(term["crossed"]),
            "g_max": max(g) if g else 0.0, "g_min": min(g) if g else 0.0}


def mark_counts(values: list[float]) -> dict:
    """How many episodes reached each of the four marks (``>= mark``)."""

    out = {f"ge{mark}": sum(1 for v in values if v >= mark) for mark in MARKS}
    out.update({f"ge{mark}_rate": (round(out[f"ge{mark}"] / len(values), 6)
                                  if values else None) for mark in MARKS})
    out.update({f"ge{mark}_percent": (round(100.0 * out[f"ge{mark}"] / len(values), 4)
                                      if values else None) for mark in MARKS})
    return out


def cell(rows: list[dict], runner) -> dict:
    values = [float(row["return_decisions"]) for row in rows]
    q = quantiles(values)
    distinct = sorted({value for value in values})
    deg = [degenerate_of(row, runner) for row in rows]
    n = len(values)
    return {"n": n, "mean": q["mean"], "median": q["median"],
            "q1": q["q1"], "q3": q["q3"], "min": q["min"], "max": q["max"],
            "marks": mark_counts(values),
            "full_segment": sum(1 for row in rows if bool(row["survived"])),
            "distinct_returns": len(distinct),
            "distinct_values": distinct[:40],
            "distinct_truncated": len(distinct) > 40,
            "degenerate": sum(1 for d in deg if d["degenerate"]),
            "degenerate_fraction": (round(sum(1 for d in deg if d["degenerate"]) / n, 6)
                                    if n else None),
            "crossed_none": sum(1 for d in deg if d["n_crossed"] == 0),
            "average_marks_crossed": (round(statistics.fmean(
                [d["n_crossed"] for d in deg]), 4) if deg else None),
            "invalid": sum(1 for row in rows if row.get("invalid"))}


def pooled(rows: list[dict], runner) -> dict:
    values = [float(row["return_decisions"]) for row in rows]
    q = quantiles(values)
    deg = [degenerate_of(row, runner) for row in rows]
    degenerate = sum(1 for d in deg if d["degenerate"])
    n = len(values)
    info = {"n": n, "mean": q["mean"], "median": q["median"],
            "q1": q["q1"], "q3": q["q3"], "min": q["min"], "max": q["max"],
            "marks": mark_counts(values),
            "full_segment": sum(1 for row in rows if bool(row["survived"])),
            "distinct_returns": len({value for value in values}),
            "degenerate": degenerate,
            "degenerate_fraction": (round(degenerate / n, 6) if n else None),
            "s_sparse_threshold": SPARSE_THRESHOLD,
            "s_sparse_triggered": bool(n and degenerate / n > SPARSE_THRESHOLD),
            "crossed_none": sum(1 for d in deg if d["n_crossed"] == 0),
            "crossed_counts": {str(k): sum(1 for d in deg if d["n_crossed"] == k)
                               for k in range(len(MARKS) + 1)},
            "invalid": sum(1 for row in rows if row.get("invalid")),
            "tail": {f"ge{cut}": sum(1 for value in values if value >= cut)
                     for cut in PNG_TAIL_CUTS}}
    return info


def reference_pooled(paths: list[pathlib.Path], label: str,
                     degenerate_marks: tuple[int, ...] | None = None,
                     runner=None) -> dict:
    """Recompute a reference arm's numbers from its own raw rows."""

    rows: list[dict] = []
    files = []
    for path in paths:
        info = {"path": str(path), "exists": path.is_file()}
        if path.is_file():
            loaded = load_rows(path)
            rows.extend(loaded)
            info["sha256"] = sha256_file(path)
            info["rows"] = len(loaded)
        files.append(info)
    values = [float(row["return_decisions"]) for row in rows]
    q = quantiles(values)
    info = {"label": label, "files": files, "n": len(values),
            "mean": q["mean"], "median": q["median"], "max": q["max"],
            "marks": mark_counts(values) if values else {},
            "full_segment": sum(1 for row in rows if bool(row.get("survived")))}
    if degenerate_marks is not None and runner is not None:
        # the v5.5.0 arm's own reward: two marks {300, 600}
        degenerate = 0
        for row in rows:
            cap = int(row["decisions_cap"])
            walked = int(round(float(row["return_decisions"])))
            survived = bool(row["survived"])
            rewards = [1.0] * walked + ([] if survived else [0.0])
            out = [0.0] * len(rewards)
            for mark in degenerate_marks:
                if walked >= mark:
                    out[mark - 1] += 1.0
            norm = runner.normalise_returns(runner.returns_to_go(out))
            degenerate += int(float(norm["std"]) < 1e-8)
        info["degenerate"] = degenerate
        info["degenerate_fraction"] = (round(degenerate / len(rows), 6)
                                       if rows else None)
        info["degenerate_marks"] = list(degenerate_marks)
    return info


def live_counters(tag: str) -> dict | None:
    path = WORK / "work" / "runs" / tag / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    arm = summary.get("arm") or {}
    curr = arm.get("curr")
    return {"summary_path": str(path),
            "summary_sha256": sha256_file(path),
            "learner": arm.get("learner"),
            "learner_config_marks": (arm.get("learner_config") or {}).get(
                "reward_marks"),
            "updates": arm.get("updates"),
            "loaded_policy": arm.get("loaded_policy"),
            "episodes_requested": summary.get("episodes_requested"),
            "episodes_valid": summary.get("episodes_valid"),
            "episodes_invalid": summary.get("episodes_invalid"),
            "return_decisions": summary.get("return_decisions"),
            "survived": summary.get("survived"),
            "gate_all_pass": (summary.get("gate") or {}).get("all_pass"),
            "prefix_mismatches": (summary.get("gate") or {}).get(
                "prefix_mismatches"),
            "deviations": summary.get("deviations"),
            "learner_inert": (curr is None
                              or int((curr or {}).get("episodes") or 0) == 0),
            "curr": curr}


def main() -> int:
    runner = load_module("v432_fork_arm", RUNNER)
    payload: dict = {
        "schema": "v560-curr-diagnostics/1",
        "what": "offline recomputation over this round's raw JSONL; counts, means, "
                "quantiles and distinct-value counts only — no test, no interval, "
                "no p-value, no hypothesis, no model",
        "runner": {"path": str(RUNNER), "sha256": sha256_file(RUNNER)},
        "constants": {"seeds": list(SEEDS), "dev_windows": list(DEV_WINDOWS),
                      "decisions": DECISIONS, "block": BLOCK,
                      "marks": list(MARKS),
                      "sparse_threshold": SPARSE_THRESHOLD,
                      "gamma": runner.GAMMA,
                      "degenerate_std_threshold": runner.CURR_DEGENERATE_STD,
                      "entropy_beta": runner.ENTROPY_BETA,
                      "lr": runner.LR, "clip": runner.CLIP},
        "inputs": {}, "train": {}, "dev": {}, "references": {},
        "live_counters": {},
    }

    # ---- load this round's raw rows ------------------------------------
    train_rows: dict[int, list[dict]] = {}
    eval_rows: dict[int, list[dict]] = {}
    for seed in SEEDS:
        for name, store in (("train", train_rows), ("eval_armA", eval_rows)):
            path = WORK / f"{name}_seed{seed}.jsonl"
            info = {"path": str(path), "exists": path.is_file()}
            if path.is_file():
                rows = load_rows(path)
                store[seed] = rows
                info.update({"sha256": sha256_file(path), "rows": len(rows),
                             "bytes": path.stat().st_size})
            payload["inputs"][f"{name}_seed{seed}"] = info

    # ---- training curve ----------------------------------------------
    all_train = [row for seed in SEEDS for row in train_rows.get(seed, [])]
    blocks = []
    for start in range(0, len(all_train), BLOCK * len(SEEDS)):
        chunk = all_train[start:start + BLOCK * len(SEEDS)]
        if not chunk:
            continue
        values = [float(row["return_decisions"]) for row in chunk]
        deg = [degenerate_of(row, runner) for row in chunk]
        blocks.append({
            "episode_range": [start // len(SEEDS),
                              start // len(SEEDS) + len(chunk) // len(SEEDS) - 1],
            "n": len(values),
            "mean": round(statistics.fmean(values), 4),
            "median": round(statistics.median(values), 4),
            "marks": mark_counts(values),
            "full_segment": sum(1 for row in chunk if bool(row["survived"])),
            "degenerate": sum(1 for d in deg if d["degenerate"]),
            "degenerate_fraction": round(sum(1 for d in deg if d["degenerate"])
                                         / len(deg), 6)})
    per_seed_train = {}
    for seed in SEEDS:
        rows = train_rows.get(seed, [])
        if not rows:
            continue
        per_seed_train[str(seed)] = {"pooled": pooled(rows, runner), "blocks": []}
        for start in range(0, len(rows), BLOCK):
            chunk = rows[start:start + BLOCK]
            values = [float(row["return_decisions"]) for row in chunk]
            deg = [degenerate_of(row, runner) for row in chunk]
            per_seed_train[str(seed)]["blocks"].append({
                "episodes": [start, start + len(chunk) - 1], "n": len(values),
                "mean": round(statistics.fmean(values), 4),
                "median": round(statistics.median(values), 4),
                "marks": mark_counts(values),
                "degenerate_fraction": round(
                    sum(1 for d in deg if d["degenerate"]) / len(deg), 6)})
    payload["train"] = {"pooled": pooled(all_train, runner) if all_train else None,
                        "blocks_500": blocks, "per_seed": per_seed_train}

    # ---- dev: 12 cells + pooled + per-seed + per-window ----------------
    all_eval = [row for seed in SEEDS for row in eval_rows.get(seed, [])]
    cells = {}
    for seed in SEEDS:
        for window in DEV_WINDOWS:
            rows = [row for row in eval_rows.get(seed, [])
                    if int(row["window"]) == int(window)]
            if rows:
                cells[f"seed{seed}/w{window}"] = cell(rows, runner)
    per_seed_dev = {str(seed): pooled(eval_rows[seed], runner)
                    for seed in SEEDS if eval_rows.get(seed)}
    per_window_dev = {}
    for window in DEV_WINDOWS:
        rows = [row for row in all_eval if int(row["window"]) == int(window)]
        if rows:
            per_window_dev[f"w{window}"] = pooled(rows, runner)
    payload["dev"] = {"cells": cells,
                      "cell_count": len(cells),
                      "pooled": pooled(all_eval, runner) if all_eval else None,
                      "per_seed": per_seed_dev,
                      "per_window": per_window_dev,
                      "single_value_cells": sum(
                          1 for info in cells.values() if info["distinct_returns"] == 1),
                      "distinct_returns_per_cell": {
                          key: info["distinct_returns"] for key, info in cells.items()}}

    # ---- degeneracy, the two slices the checklist asks for separately ----
    train_pooled = payload["train"].get("pooled") or {}
    dev_pooled = payload["dev"].get("pooled") or {}
    payload["degeneracy"] = {
        "criterion": "std(G) < 1e-8 over the episode's own G (the runner's "
                     "normalise_returns std, unbiased); with §1's reward this is "
                     "exactly 'crossed no mark', i.e. return_decisions < 75",
        "train": {"n": train_pooled.get("n"),
                  "degenerate": train_pooled.get("degenerate"),
                  "fraction": train_pooled.get("degenerate_fraction"),
                  "s_sparse_threshold": SPARSE_THRESHOLD,
                  "s_sparse_triggered": train_pooled.get("s_sparse_triggered")},
        "dev": {"n": dev_pooled.get("n"),
                "degenerate": dev_pooled.get("degenerate"),
                "fraction": dev_pooled.get("degenerate_fraction"),
                "s_sparse_threshold": SPARSE_THRESHOLD,
                "s_sparse_triggered": dev_pooled.get("s_sparse_triggered")},
        "dev_cells_over_threshold": [
            key for key, info in cells.items()
            if (info["degenerate_fraction"] or 0.0) > SPARSE_THRESHOLD],
    }

    # ---- references (recomputed, never quoted) -------------------------
    payload["references"]["cfair_baseline"] = reference_pooled(
        [CFAIR_1200], "C-fair 1,200-episode baseline (600-decision budget)")
    payload["references"]["v530_armA"] = reference_pooled(
        V530_EVAL, "v5.3.0 armA (dense/repair reward, 600-decision budget)")
    # v5.5.0's degenerate fraction uses ITS OWN reward ({300, 600}).
    payload["references"]["v550_thresh"] = reference_pooled(
        V550_EVAL, "v5.5.0 armA (threshold reward, marks {300, 600}, "
                   "600-decision budget)",
        degenerate_marks=(300, 600), runner=runner)
    payload["references"]["prereg_values"] = {
        "cfair_mean": 74.8575, "cfair_ge75_percent": 33.0,
        "cfair_ge150_percent": 8.7, "cfair_ge300_percent": 1.25,
        "cfair_full_segment": 0,
        "v530_mean": 112.2333, "v530_ge300_percent": 0.5, "v530_full_segment": 0,
        "v550_mean": 93.4347, "v550_ge300_percent": 1.3611,
        "v550_degenerate_fraction": 0.9864,
        "source": "Document/Update/Alpha/v5.6.0/PREREGISTRATION_CURR_001.md §0 "
                  "and §2.2 (C-fair quantiles), plus v5.5.0's published RUN.md "
                  "§4.2 for the v5.5.0 row — the recomputation above is what this "
                  "file reports; the two are shown side by side, never merged"}

    # ---- the runner's own live counters -------------------------------
    for seed in SEEDS:
        for kind in ("train", "eval"):
            tag = f"v560-{kind}-seed{seed}"
            info = live_counters(tag)
            if info is not None:
                payload["live_counters"][tag] = info

    # ---- §2's raw gate arithmetic (reported, not decided) -------------
    cfair = payload["references"]["cfair_baseline"]
    v530 = payload["references"]["v530_armA"]
    v550 = payload["references"]["v550_thresh"]
    dm = dev_pooled.get("marks") or {}

    def g(key):
        return dm.get(key)

    payload["criteria_raw"] = {
        "note": "the numbers P1–P4 and S-sparse are written against, placed next to "
                "the frozen thresholds. No test is run here (this round does not do "
                "inference): a strict '>' comparison of two rates is a count, not a "
                "p-value, and no verdict is issued.",
        "P1_ge300_rate": g("ge300_rate"),
        "P1_ge300_percent": g("ge300_percent"),
        "P1_threshold_cfair": 0.0125, "P1_threshold_v530": 0.005,
        "P1_gt_cfair": (None if g("ge300_rate") is None
                        else bool(g("ge300_rate") > 0.0125)),
        "P1_gt_v530": (None if g("ge300_rate") is None
                       else bool(g("ge300_rate") > 0.005)),
        "P2_ge150_rate": g("ge150_rate"),
        "P2_ge150_percent": g("ge150_percent"),
        "P2_threshold": 0.087,
        "P2_gt_threshold": (None if g("ge150_rate") is None
                            else bool(g("ge150_rate") > 0.087)),
        "P3_mean": dev_pooled.get("mean"), "P3_threshold": 74.8575,
        "P3_ge_threshold": (None if dev_pooled.get("mean") is None
                            else bool(dev_pooled["mean"] >= 74.8575)),
        "P4_full_segment": dev_pooled.get("full_segment"),
        "P4_median": dev_pooled.get("median"), "P4_max": dev_pooled.get("max"),
        "S_sparse_degenerate_fraction": dev_pooled.get("degenerate_fraction"),
        "S_sparse_threshold": SPARSE_THRESHOLD,
        "S_sparse_triggered": dev_pooled.get("s_sparse_triggered"),
        "side_by_side": {
            "cfair_baseline": {"n": cfair["n"], "mean": cfair["mean"],
                               "median": cfair["median"],
                               "marks": cfair["marks"],
                               "full_segment": cfair["full_segment"]},
            "v530_armA": {"n": v530["n"], "mean": v530["mean"],
                          "median": v530["median"], "marks": v530["marks"],
                          "full_segment": v530["full_segment"]},
            "v550_thresh": {"n": v550["n"], "mean": v550["mean"],
                            "median": v550["median"], "marks": v550["marks"],
                            "full_segment": v550["full_segment"],
                            "degenerate_fraction": v550.get("degenerate_fraction")},
            "v560_curr": {"n": dev_pooled.get("n"),
                          "mean": dev_pooled.get("mean"),
                          "median": dev_pooled.get("median"),
                          "marks": dm,
                          "full_segment": dev_pooled.get("full_segment"),
                          "degenerate_fraction": dev_pooled.get(
                              "degenerate_fraction")},
        },
    }

    out = WORK / "diagnostics.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    marks = dev_pooled.get("marks") or {}
    print(f"dev pooled: n={dev_pooled.get('n')} mean={dev_pooled.get('mean')} "
          f"median={dev_pooled.get('median')} max={dev_pooled.get('max')}")
    print(f"  marks: 75={marks.get('ge75')} 150={marks.get('ge150')} "
          f"300={marks.get('ge300')} 600={marks.get('ge600')} "
          f"full={dev_pooled.get('full_segment')}")
    print(f"  degenerate={dev_pooled.get('degenerate')} "
          f"({dev_pooled.get('degenerate_fraction')}) "
          f"S-sparse(>50%)={dev_pooled.get('s_sparse_triggered')}")
    print(f"train pooled: mean={train_pooled.get('mean')} "
          f"degenerate={train_pooled.get('degenerate')} "
          f"({train_pooled.get('degenerate_fraction')})")
    print(f"cells: {payload['dev']['cell_count']}  "
          f"distinct per cell: {payload['dev']['distinct_returns_per_cell']}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
