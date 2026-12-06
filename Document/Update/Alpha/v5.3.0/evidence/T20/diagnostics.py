#!/usr/bin/env python3
"""v5.3.0 T20-001 offline diagnostics — raw counts only, **no statistical test**.

Reads this round's raw JSONL (train_seed{0,1,2}.jsonl, eval_armA_seed{0,1,2}.jsonl)
and writes `.tmp_v530_t20/diagnostics.json`.  Nothing is re-run on the engine, no
subset is dropped, no inference is performed: every number below is a count, a
mean, a quantile or a number of distinct values over the rows as written by
`tools/rl/v432_fork_arm.py`.

Reported per prereg §2:
  * per (policy_seed, dev window) cell — the 12 cells of the S-collapse rule:
    n / mean / median / Q1 / Q3 / max / #>=300 decisions / #==600 decisions /
    number of distinct `return_decisions` values / single-value flag;
  * pooled dev — mean, >=300 rate, full-segment count;
  * training curve — per 500 episodes: full-segment success rate and mean.

    /root/v400-venv/bin/python .tmp_v530_t20/diagnostics.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import statistics
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v530_t20"
SEEDS = (0, 1, 2)
DEV_WINDOWS = (11, 12, 17, 18)
DECISIONS = 600
OLD_SEGMENT = 300                      # v5.3.0's "did it cross the 600-frame segment"
BLOCK = 500                            # training-curve block size

# Read-only references (never modified, never published by this round).
CFAIR_1200 = REPO / ".tmp_v510_ladder" / "cfair_1200.jsonl"
V520_T = [REPO / ".tmp_v520_x" / f"t_T_seed{k}.jsonl" for k in SEEDS]
V520_S = [REPO / ".tmp_v520_x" / f"eval_S_stochastic_seed{k}.jsonl" for k in SEEDS]


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
            "q3": round(q3, 4), "min": round(data[0], 4),
            "max": round(data[-1], 4)}


def block_stats(rows: list[dict]) -> dict:
    values = [float(row["return_decisions"]) for row in rows]
    if not values:
        return {"n": 0, "full": 0, "full_rate": None, "mean": None,
                "median": None, "ge300": 0}
    full = sum(1 for row in rows if bool(row["survived"]))
    q = quantiles(values)
    return {"n": len(values), "full": full,
            "full_rate": round(full / len(values), 6),
            "mean": q["mean"], "median": q["median"],
            "ge300": sum(1 for value in values if value >= OLD_SEGMENT)}


def cell(rows: list[dict]) -> dict:
    values = [float(row["return_decisions"]) for row in rows]
    q = quantiles(values)
    distinct = sorted({value for value in values})
    return {"n": len(values), "mean": q["mean"], "median": q["median"],
            "q1": q["q1"], "q3": q["q3"], "min": q["min"], "max": q["max"],
            "ge300": sum(1 for value in values if value >= OLD_SEGMENT),
            "ge360": sum(1 for value in values if value >= 360),
            "eq600": sum(1 for value in values if value >= DECISIONS),
            "distinct_returns": len(distinct),
            "only_one_value": len(distinct) == 1,
            "value_if_single": distinct[0] if len(distinct) == 1 else None}


def pooled(rows: list[dict]) -> dict:
    values = [float(row["return_decisions"]) for row in rows]
    q = quantiles(values)
    ge300 = sum(1 for value in values if value >= OLD_SEGMENT)
    eq600 = sum(1 for value in values if value >= DECISIONS)
    return {"n": len(values), "mean": q["mean"], "median": q["median"],
            "q1": q["q1"], "q3": q["q3"], "min": q["min"], "max": q["max"],
            "ge300": ge300,
            "ge300_rate": round(ge300 / len(values), 6) if values else None,
            "eq600": eq600,
            "eq600_rate": round(eq600 / len(values), 6) if values else None,
            "distinct_returns": len({value for value in values}),
            "tail": {f"ge{cut}": sum(1 for value in values if value >= cut)
                     for cut in (360, 420, 480, 540)}}


def file_info(path: pathlib.Path, rows: list[dict] | None = None) -> dict:
    info = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return info
    rows = load_rows(path) if rows is None else rows
    invalid = [row for row in rows if row.get("invalid")]
    info.update({"bytes": path.stat().st_size, "sha256": sha256_file(path),
                 "lines": len(rows), "valid": len(rows) - len(invalid),
                 "invalid": len(invalid),
                 "invalid_errors": sorted({str(row.get("error"))
                                           for row in invalid})[:10]})
    return info


def per_file(paths: list[pathlib.Path], label: str) -> tuple[list[dict],
                                                            dict[str, list]]:
    """Load every file once; return (infos, rows_by_label)."""
    infos, rows_by = [], {}
    for path in paths:
        rows = load_rows(path) if path.is_file() else []
        infos.append({"label": f"{label}:{path.name}", **file_info(path, rows)})
        rows_by[path.name] = rows
    return infos, rows_by


def main() -> int:
    payload: dict = {
        "schema": "v530-t20-diagnostics/1",
        "prereg": "Document/Update/Alpha/v5.3.0/PREREGISTRATION_T20_001.md",
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
        "definitions": {
            "decisions_cap": DECISIONS,
            "decision_frames": 2,
            "return_decisions": "run_episode's sum of per-decision rewards (1 per "
                                "surviving decision, 0 on the death decision); "
                                "equals the number of decisions walked",
            "reached_300": "return_decisions >= 300 (the old 600-frame segment)",
            "full_segment_600": "return_decisions >= 600 == survived",
            "distinct_returns": "len(set(return_decisions)) inside the cell",
            "only_one_value": "that set has exactly one element (S-collapse cell)",
            "s_collapse_rule": "prereg §2.2: any (seed, window) cell whose 300 "
                               "rows take a single value, and >= 10 of the 12 "
                               "cells like that -> 'dense learner collapses at "
                               "the long budget'",
            "quantiles": "statistics.quantiles(n=4, method='inclusive'), the "
                         "runner's own rule",
            "inference": "none: no test, no interval, no p-value is computed here",
        },
        "inputs": {"train": [], "eval": [], "references": []},
    }

    # ---------------------------------------------------------------- dev eval
    eval_infos, eval_rows = per_file(
        [WORK / f"eval_armA_seed{k}.jsonl" for k in SEEDS], "eval")
    payload["inputs"]["eval"] = eval_infos
    cells, cells_by_seed = [], {}
    for seed in SEEDS:
        rows = [row for row in eval_rows[f"eval_armA_seed{seed}.jsonl"]
                if not row.get("invalid")]
        cells_by_seed[seed] = rows
        for window in DEV_WINDOWS:
            window_rows = [row for row in rows if int(row["window"]) == window]
            cells.append({"policy_seed": seed, "window": window,
                          **cell(window_rows)})
    single = [entry for entry in cells if entry["only_one_value"]]
    pooled_rows = [row for seed in SEEDS for row in cells_by_seed[seed]]
    by_window = {}
    for window in DEV_WINDOWS:
        by_window[str(window)] = pooled(
            [row for row in pooled_rows if int(row["window"]) == window])
    payload["dev"] = {
        "cells": cells,
        "cells_note": "12 cells = 3 policy seeds x 4 dev windows, 300 episodes "
                      "each (the 3,600-pooled prereg P1 sample)",
        "collapse": {
            "rule": "prereg §2.2 S-collapse",
            "cells_with_a_single_value": len(single),
            "total_cells": len(cells),
            "threshold_cells": 10,
            "triggered": len(single) >= 10,
            "cells": [{"policy_seed": entry["policy_seed"],
                       "window": entry["window"],
                       "value": entry["value_if_single"]} for entry in single],
            "single_value_counts": [entry["distinct_returns"]
                                    for entry in cells],
        },
        "pooled": pooled(pooled_rows),
        "by_policy_seed": {str(seed): pooled(cells_by_seed[seed])
                           for seed in SEEDS},
        "by_window": by_window,
        "by_cell_summary": {
            "mean_of_cell_means": round(statistics.fmean(
                [entry["mean"] for entry in cells if entry["n"]]), 4)
            if any(entry["n"] for entry in cells) else None,
            "min_cell_mean": min((entry["mean"] for entry in cells
                                  if entry["n"]), default=None),
            "max_cell_mean": max((entry["mean"] for entry in cells
                                  if entry["n"]), default=None),
            "cells_with_any_ge300": sum(1 for entry in cells if entry["ge300"]),
            "cells_with_any_full": sum(1 for entry in cells if entry["eq600"]),
        },
    }

    # ----------------------------------------------------------------- training
    train_infos, train_rows = per_file(
        [WORK / f"train_seed{k}.jsonl" for k in SEEDS], "train")
    payload["inputs"]["train"] = train_infos
    per_seed, pooled_blocks = {}, []
    block_rows: dict[int, list[dict]] = {}
    all_train = []
    for seed in SEEDS:
        rows = [row for row in train_rows[f"train_seed{seed}.jsonl"]
                if not row.get("invalid")]
        all_train.extend(rows)
        blocks = []
        for index, start in enumerate(range(0, len(rows), BLOCK)):
            chunk = rows[start:start + BLOCK]
            blocks.append({"episode_start": start,
                           "episode_end": start + len(chunk) - 1,
                           **block_stats(chunk)})
            block_rows.setdefault(index, []).extend(chunk)
            if len(pooled_blocks) <= index:
                pooled_blocks.append({"block": index,
                                      "episodes_per_seed_span":
                                          f"{blocks[-1]['episode_start']}-"
                                          f"{blocks[-1]['episode_end']}",
                                      "per_seed": []})
            pooled_blocks[index]["per_seed"].append(blocks[-1])
        per_seed[str(seed)] = {"episodes": len(rows),
                               "overall": block_stats(rows),
                               "blocks_500": blocks}
    payload["train"] = {
        "block_size": BLOCK,
        "per_seed": per_seed,
        "pooled_blocks": [
            {"block": entry["block"],
             "episodes_per_seed_span": entry["episodes_per_seed_span"],
             "n_per_seed": [row["n"] for row in entry["per_seed"]],
             "full_counts": [row["full"] for row in entry["per_seed"]],
             "full_rate_per_seed": [row["full_rate"]
                                    for row in entry["per_seed"]],
             "mean_per_seed": [row["mean"] for row in entry["per_seed"]],
             "pooled": block_stats(block_rows.get(entry["block"], []))}
            for entry in pooled_blocks],
        "pooled_overall": block_stats(all_train),
        "curve_note": "blocks are consecutive 500-episode windows inside each "
                      "seed's own 4,000-episode stream (prereg §1: 3 x 4,000); "
                      "no smoothing, no resampling",
    }

    # ------------------------------------------------------ read-only references
    refs = []
    if CFAIR_1200.is_file():
        rows = [row for row in load_rows(CFAIR_1200) if not row.get("invalid")]
        refs.append({"label": "C-fair 1,200 frames (v5.1.0 LADDER, n=1,200)",
                     "source": str(CFAIR_1200), "sha256": sha256_file(CFAIR_1200),
                     "pooled": pooled(rows)})
    for label, paths in (("v5.2.0 T (terminal ckpt, greedy, n=3,600)", V520_T),
                         ("v5.2.0 S (cf-supervision ckpt, stochastic, n=3,600)",
                          V520_S)):
        rows = [row for path in paths if path.is_file()
                for row in load_rows(path) if not row.get("invalid")]
        if rows:
            refs.append({"label": label,
                         "source": [str(path) for path in paths if path.is_file()],
                         "sha256": [sha256_file(path) for path in paths
                                    if path.is_file()],
                         "pooled": pooled(rows)})
    payload["inputs"]["references"] = refs
    payload["side_by_side"] = {
        "note": "raw pooled counts only; NO test and NO claim of a difference is "
                "made here (prereg §5 forbids reading a higher mean as a higher "
                "task success rate)",
        "rows": [{"arm": "v5.3.0 armA (dense/repair, 600-decision training)",
                  "n": payload["dev"]["pooled"]["n"],
                  "mean": payload["dev"]["pooled"]["mean"],
                  "median": payload["dev"]["pooled"]["median"],
                  "ge300": payload["dev"]["pooled"]["ge300"],
                  "ge300_rate": payload["dev"]["pooled"]["ge300_rate"],
                  "full600": payload["dev"]["pooled"]["eq600"]}]
        + [{"arm": ref["label"], "n": ref["pooled"]["n"],
            "mean": ref["pooled"]["mean"],
            "median": ref["pooled"]["median"],
            "ge300": ref["pooled"]["ge300"],
            "ge300_rate": ref["pooled"]["ge300_rate"],
            "full600": ref["pooled"]["eq600"]} for ref in refs],
    }

    out = WORK / "diagnostics.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    dev = payload["dev"]
    print(f"dev pooled: n={dev['pooled']['n']} mean={dev['pooled']['mean']} "
          f"median={dev['pooled']['median']} ge300={dev['pooled']['ge300']} "
          f"({dev['pooled']['ge300_rate']}) full600={dev['pooled']['eq600']}")
    print(f"collapse cells with a single value: "
          f"{dev['collapse']['cells_with_a_single_value']}/12 "
          f"triggered={dev['collapse']['triggered']}")
    print("distinct per cell:",
          [f"s{entry['policy_seed']}w{entry['window']}={entry['distinct_returns']}"
           for entry in dev["cells"]])
    print("train pooled overall:", payload["train"]["pooled_overall"])
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
