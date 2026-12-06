#!/usr/bin/env python3
"""v4.3.3 REPAIR-001 — offline diagnostics D1 / D2 / D4 (raw counts only).

No engine, no statistics: this script only counts and compares.  P1/P2/P3 and the
§4.4 verdicts belong to the analysis pass, not here.

    D4  §3 D4: the frozen path must reproduce v4.3.2's `constants.json` cells
        bitwise.  Primary table = the 8 windows x {cand 12, cand 15} the task
        asks for; the full 18 x 8 = 144 cells are reported as well, because they
        cost nothing and make a stricter statement.
    D1  §3 D1: per (policy_seed, dev window), how many distinct
        `return_decisions` there are.  "1 distinct value in >= 9 of 12 cells"
        is the S-collapse trigger (>= 75%).
    D2  §3 D2: fingerprint each dev record with (window, return_decisions,
        frames, first_death_offset) and score every constant candidate of
        `constants.json` on those 18 x 8 cells; report the best candidate and its
        hit rate per policy seed.

Usage (WSL):
    /root/v400-venv/bin/python .tmp_v433_repair/diagnostics.py [--d4-only]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
WORK = REPO / ".tmp_v433_repair"
CONSTANTS = REPO / "Document" / "Update" / "Alpha" / "v4.3.2" / "evidence" / "FORK" / "constants.json"
DEV_WINDOWS = (11, 12, 17, 18)
POLICY_SEEDS = (0, 1, 2)
D1_PRIMARY_CELLS = len(POLICY_SEEDS) * len(DEV_WINDOWS)      # 12
D1_TRIGGER_FRACTION = 0.75
MATCH_CANDS = (12, 15)                                       # §3 D4's two cells
TRIPLE_FIELDS = ("return_decisions", "frames", "first_death_offset")


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def triple(row: dict) -> tuple:
    return tuple(row[field] for field in TRIPLE_FIELDS)


def constants_index() -> dict[tuple[int, int], dict]:
    payload = json.loads(CONSTANTS.read_text(encoding="utf-8"))
    out = {}
    for cell in payload["cells"]:
        out[(int(cell["cand"]), int(cell["window"]))] = cell
    return out


# --------------------------------------------------------------------------- #
# D4
# --------------------------------------------------------------------------- #
def run_d4(index: dict[tuple[int, int], dict]) -> dict:
    fresh: dict[tuple[int, int], dict] = {}
    sources = []
    for name in ("d4_constants_train.jsonl", "d4_constants_dev.jsonl"):
        path = WORK / name
        rows = read_jsonl(path)
        sources.append({"file": str(path), "records": len(rows),
                        "sha256": __import__("hashlib").sha256(
                            path.read_bytes()).hexdigest()})
        for row in rows:
            fresh[(int(row["constant_cand"]), int(row["window"]))] = row

    def compare(cands) -> dict:
        rows = []
        for cand in cands:
            for window in sorted(DEV_WINDOWS + (13, 14, 15, 16)):
                key = (cand, window)
                old = index.get(key)
                new = fresh.get(key)
                if old is None or new is None:
                    rows.append({"cand": cand, "window": window,
                                 "identical": False, "missing": "old" if old is None
                                 else "new"})
                    continue
                old_t, new_t = triple(old), triple(new)
                rows.append({
                    "cand": cand, "window": window,
                    "v432_return_decisions": old_t[0],
                    "v433_return_decisions": new_t[0],
                    "v432_frames": old_t[1], "v433_frames": new_t[1],
                    "v432_first_death_offset": old_t[2],
                    "v433_first_death_offset": new_t[2],
                    "return_decisions_equal": old_t[0] == new_t[0],
                    "frames_equal": old_t[1] == new_t[1],
                    "first_death_offset_equal": old_t[2] == new_t[2],
                    "identical": old_t == new_t})
        cell_rows = [r for r in rows if "identical" in r]
        ok = [r for r in cell_rows if r["identical"]]
        return {"cells": len(cell_rows), "identical": len(ok),
                "differing": len(cell_rows) - len(ok),
                "all_identical": len(cell_rows) == len(ok) and bool(cell_rows),
                "table": rows}

    primary = compare(MATCH_CANDS)
    full = compare(range(18))
    differing = [(r["cand"], r["window"]) for r in
                 (primary["table"] + full["table"]) if not r["identical"]]
    return {
        "requirement": "prereg §3 D4: the frozen path must reproduce "
                       "constants.json bitwise (return_decisions / frames / "
                       "first_death_offset)",
        "constants_json": str(CONSTANTS),
        "fresh_sources": sources,
        "cells_fresh": len(fresh),
        "primary_grid": {"candidates": list(MATCH_CANDS),
                         "windows": list(DEV_WINDOWS + (13, 14, 15, 16)),
                         "cells": primary["cells"],
                         "identical": primary["identical"],
                         "differing": primary["differing"],
                         "all_identical": primary["all_identical"],
                         "table": primary["table"]},
        "full_grid": {"candidates": 18, "windows": 8, "cells": full["cells"],
                      "identical": full["identical"],
                      "differing": full["differing"],
                      "all_identical": full["all_identical"],
                      "table": full["table"]},
        "differing_cells": differing,
        "verdict": "PASS" if primary["all_identical"] and full["all_identical"]
                   else "FAIL: environment/binary drift (S-drift)",
    }


# --------------------------------------------------------------------------- #
# D1
# --------------------------------------------------------------------------- #
def run_d1() -> dict:
    cells = []
    for seed in POLICY_SEEDS:
        path = WORK / f"eval_armA_seed{seed}.jsonl"
        if not path.is_file():
            return {"available": False, "reason": f"missing {path}"}
        rows = [row for row in read_jsonl(path) if not row.get("invalid")]
        for window in DEV_WINDOWS:
            sub = [row for row in rows if int(row["window"]) == window]
            values = collections.Counter(float(row["return_decisions"]) for row in sub)
            triples = collections.Counter(triple(row) for row in sub)
            cells.append({
                "policy_seed": seed, "window": window, "n": len(sub),
                "distinct_return_decisions": len(values),
                "distinct_triples": len(triples),
                "top_return_counts": [[value, count] for value, count
                                      in values.most_common(5)],
                "single_value": len(values) == 1,
                "modal_return": (values.most_common(1)[0][0] if values else None),
                "modal_count": (values.most_common(1)[0][1] if values else 0),
                "mean_return": (round(sum(float(r["return_decisions"]) for r in sub)
                                      / len(sub), 4) if sub else None),
                "survived": sum(1 for r in sub if r["survived"]),
            })
    single = [c for c in cells if c["single_value"]]
    payload = {
        "requirement": "prereg §3 D1: >= 75% of the (policy_seed, dev window) "
                       "cells with exactly 1 distinct return_decisions => "
                       "S-collapse-again",
        "available": True,
        "cells": cells,
        "cells_total": len(cells),
        "cells_with_one_value": len(single),
        "cells_with_one_value_of": f"{len(single)}/{len(cells)}",
        "fraction_one_value": round(len(single) / len(cells), 4) if cells else None,
        "threshold_fraction": D1_TRIGGER_FRACTION,
        "triggered": bool(cells and len(single) / len(cells) >= D1_TRIGGER_FRACTION),
        "cells_with_one_value_list": [[c["policy_seed"], c["window"]] for c in single],
        "cells_with_more_values_list": [[c["policy_seed"], c["window"],
                                        c["distinct_return_decisions"]]
                                       for c in cells if not c["single_value"]],
    }
    payload["verdict"] = ("TRIGGERED (S-collapse-again)" if payload["triggered"]
                          else "NOT triggered")
    return payload


# --------------------------------------------------------------------------- #
# D2
# --------------------------------------------------------------------------- #
def run_d2(index: dict[tuple[int, int], dict]) -> dict:
    per_seed = []
    for seed in POLICY_SEEDS:
        path = WORK / f"eval_armA_seed{seed}.jsonl"
        if not path.is_file():
            return {"available": False, "reason": f"missing {path}"}
        rows = [row for row in read_jsonl(path) if not row.get("invalid")]
        # candidate -> window -> exact cell triple
        hits = collections.Counter()
        window_hits: dict[int, collections.Counter] = collections.defaultdict(
            collections.Counter)
        unmatched = 0
        matched_any = 0
        for row in rows:
            window = int(row["window"])
            got = triple(row)
            matched_here = False
            for cand in range(18):
                cell = index[(cand, window)]
                if triple(cell) == got:
                    hits[cand] += 1
                    window_hits[window][cand] += 1
                    matched_here = True
            matched_any += int(matched_here)
            unmatched += int(not matched_here)
        n = len(rows)
        ranked = sorted(hits.items(), key=lambda item: (-item[1], item[0]))
        best_cand, best_hits = (ranked[0] if ranked else (None, 0))
        per_window = {}
        for window in DEV_WINDOWS:
            sub = sorted(window_hits[window].items(), key=lambda kv: (-kv[1], kv[0]))
            per_window[str(window)] = {
                "best_cand": sub[0][0] if sub else None,
                "best_hits": sub[0][1] if sub else 0,
                "n": sum(1 for row in rows if int(row["window"]) == window),
            }
        per_seed.append({
            "policy_seed": seed, "n": n,
            "best_cand": best_cand,
            "best_cand_hits": best_hits,
            "best_cand_hit_rate": round(best_hits / n, 4) if n else None,
            "best_is_deployable_cand12": best_cand == 12,
            "records_matching_some_candidate": matched_any,
            "records_matching_no_candidate": unmatched,
            "hit_counts_all_candidates": {str(cand): hits[cand] for cand in range(18)},
            "per_window": per_window,
            "means": {
                "eval_mean": round(sum(float(r["return_decisions"]) for r in rows) / n, 4)
                if n else None,
                "best_cand_dev_mean_like_v432": None,
            },
        })
    # the deployable reference from constants.json
    constants = json.loads(CONSTANTS.read_text(encoding="utf-8"))
    deployable = constants.get("deployable", {})
    return {
        "requirement": "prereg §3 D2: fingerprint dev records with "
                       "(window, return_decisions, frames, first_death_offset) "
                       "against the 18x8 constant cells; a single candidate at "
                       ">= 95% means 'equivalent to that constant action'",
        "available": True,
        "threshold_hit_rate": 0.95,
        "per_seed": per_seed,
        "deployable_reference": {"cand": deployable.get("cand"),
                                 "dev_mean": deployable.get("dev_mean")},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d4-only", action="store_true")
    parser.add_argument("--out", default=str(WORK / "diagnostics.json"))
    args = parser.parse_args(argv)

    index = constants_index()
    payload: dict = {
        "schema": "v433-repair-diagnostics/1",
        "generated_by": ".tmp_v433_repair/diagnostics.py (offline: reads JSONL only)",
        "prereg": "Document/Update/Alpha/v4.3.3/PREREGISTRATION_REPAIR_001.md §3",
        "note": "raw counts only; no p-values, no P1/P2/P3 (those are the analysis "
                "agent's)",
    }
    payload["D4"] = run_d4(index)
    print(f"D4 primary {payload['D4']['primary_grid']['identical']}"
          f"/{payload['D4']['primary_grid']['cells']} identical, "
          f"full {payload['D4']['full_grid']['identical']}"
          f"/{payload['D4']['full_grid']['cells']} -> {payload['D4']['verdict']}")
    if not args.d4_only:
        payload["D1"] = run_d1()
        payload["D2"] = run_d2(index)
        if payload["D1"].get("available"):
            print(f"D1 {payload['D1']['cells_with_one_value_of']} cells with 1 "
                  f"distinct return_decisions -> {payload['D1']['verdict']}")
        if payload["D2"].get("available"):
            for row in payload["D2"]["per_seed"]:
                print(f"D2 seed {row['policy_seed']}: best cand {row['best_cand']} "
                      f"{row['best_cand_hits']}/{row['n']} "
                      f"= {row['best_cand_hit_rate']}")
    path = pathlib.Path(args.out)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"-> {path}")
    return 0 if payload["D4"]["verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
