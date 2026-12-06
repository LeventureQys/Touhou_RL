#!/usr/bin/env python3
"""v4.4.0 TERM-001 — D4: the frozen path vs v4.3.2's frozen ``constants.json``.

Pure comparison, no engine: 144 cells (18 candidates x 8 windows) of
``(return_decisions, frames, first_death_offset)``, primary table = the 16 cells
of candidates 12 and 15 the task asks for.

    /root/v400-venv/bin/python .tmp_v440_term/d4_compare.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v440_term"
CONSTANTS = (REPO / "Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json")
WINDOWS = (13, 14, 15, 16, 11, 12, 17, 18)
DEV_WINDOWS = (11, 12, 17, 18)
MATCH_CANDS = (12, 15)
FIELDS = ("return_decisions", "frames", "first_death_offset")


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


def main() -> int:
    payload = json.loads(CONSTANTS.read_text(encoding="utf-8"))
    old = {(int(c["cand"]), int(c["window"])): c for c in payload["cells"]}
    fresh: dict[tuple[int, int], dict] = {}
    sources = []
    for name in ("d4_constants_train.jsonl", "d4_constants_dev.jsonl"):
        path = WORK / name
        rows = read_jsonl(path)
        sources.append({"file": str(path), "records": len(rows), "sha256": sha(path)})
        for row in rows:
            fresh[(int(row["constant_cand"]), int(row["window"]))] = row

    mismatched_records = [r for r in read_jsonl(WORK / "d4_constants_train.jsonl")
                          + read_jsonl(WORK / "d4_constants_dev.jsonl")
                          if r.get("invalid")]
    def grid(cands) -> dict:
        rows = []
        for cand in cands:
            for window in WINDOWS:
                key = (cand, window)
                a, b = old.get(key), fresh.get(key)
                if a is None or b is None:
                    rows.append({"cand": cand, "window": window,
                                 "identical": False,
                                 "missing": "v432" if a is None else "v440"})
                    continue
                av = tuple(a[f] for f in FIELDS)
                bv = tuple(b[f] for f in FIELDS)
                rows.append({
                    "cand": cand, "window": window,
                    "v432": dict(zip(FIELDS, av)), "v440": dict(zip(FIELDS, bv)),
                    "identical": av == bv,
                    "fields_equal": {f: a[f] == b[f] for f in FIELDS}})
        cells = [r for r in rows if "identical" in r]
        ok = [r for r in cells if r["identical"]]
        return {"cells": len(cells), "identical": len(ok),
                "differing": len(cells) - len(ok),
                "all_identical": bool(cells) and len(ok) == len(cells), "table": rows}

    primary, full = grid(MATCH_CANDS), grid(range(18))
    # by-candidate means over the four dev windows, as a second read of the grid
    dev_by_cand = {}
    for cand in range(18):
        vals = [fresh[(cand, w)]["return_decisions"] for w in DEV_WINDOWS]
        dev_by_cand[str(cand)] = round(sum(vals) / len(vals), 4)
    dev_keys = [(cand, window) for cand in range(18) for window in DEV_WINDOWS]
    train_keys = [(cand, window) for cand in range(18) for window in (13, 14, 15, 16)]
    out = {
        "schema": "v440-term-d4/1",
        "requirement": "the frozen path (--learner frozen, i.e. the default) must "
                       "reproduce v4.3.2's constants.json bitwise on all 144 cells",
        "reference": {"file": str(CONSTANTS), "sha256": sha(CONSTANTS),
                      "cells": len(payload["cells"]),
                      "deployable": payload.get("deployable")},
        "fresh": sources,
        "fresh_cells": len(fresh),
        "fresh_invalid_records": len(mismatched_records),
        "pooled_means": {
            "dev_72_cells_v440": round(sum(fresh[k]["return_decisions"]
                                           for k in dev_keys) / len(dev_keys), 4),
            "dev_72_cells_v432": round(sum(old[k]["return_decisions"]
                                           for k in dev_keys) / len(dev_keys), 4),
            "train_72_cells_v440": round(sum(fresh[k]["return_decisions"]
                                             for k in train_keys) / len(train_keys), 4),
            "prereg_section1_dev_pooled_mean": 111.47,
            "note": "the prereg §1 baseline 'pool mean 111.47' is the mean over the "
                    "dev constant sweep; recomputed here from this round's own run",
        },
        "primary_grid": {**{k: v for k, v in primary.items() if k != "table"},
                         "candidates": list(MATCH_CANDS),
                         "windows": list(WINDOWS), "table": primary["table"]},
        "full_grid": {**{k: v for k, v in full.items() if k != "table"},
                      "candidates": 18, "windows": list(WINDOWS),
                      "table": full["table"]},
        "differing_cells": [[r["cand"], r["window"]] for r in
                            (primary["table"] + full["table"]) if not r["identical"]],
        "dev_mean_by_candidate_v440": dev_by_cand,
        "dev_mean_by_candidate_v432": {
            str(cand): round(sum(old[(cand, w)]["return_decisions"]
                                 for w in DEV_WINDOWS) / 4.0, 4)
            for cand in range(18)},
    }
    out["verdict"] = ("PASS" if primary["all_identical"] and full["all_identical"]
                      else "FAIL: the frozen path drifted (S-fork)")
    path = WORK / "d4_constants_compare.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"D4 primary {primary['identical']}/{primary['cells']} identical; "
          f"full {full['identical']}/{full['cells']} identical; "
          f"differing={out['differing_cells']}")
    print(f"-> {path}")
    return 0 if out["verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
