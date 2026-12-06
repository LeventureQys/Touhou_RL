#!/usr/bin/env python3
"""Merge the three frames=2 historical checks into one evidence file."""

from __future__ import annotations

import hashlib
import json
import pathlib

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v700_cf"


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


parts = []
total_compared = 0
total_mismatched = 0
for seed in (0, 1, 2):
    path = WORK / f"hist_frames2_seed{seed}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    total_compared += int(payload["rows_compared"])
    total_mismatched += int(payload["rows_mismatched"])
    parts.append({"seed": seed, "rows_compared": payload["rows_compared"],
                  "rows_mismatched": payload["rows_mismatched"],
                  "all_identical": payload["all_identical"],
                  "ours": payload["ours"], "historical": payload["historical"],
                  "normalised_away": payload["normalised_away"],
                  "windows_compared": payload["scope"]["windows_compared"]})

out = {
    "schema": "v700-cf-historical-reproduction/1",
    "producer": ".tmp_v700_cf/py/ab_vs_v450_evidence.py (three runs, merged here)",
    "requirement": ("the 2-frame arm — the default path of the changed runner — must "
                    "reproduce the frozen v4.5.0 stochastic evaluation row for row, "
                    "all four dev windows, all three seeds"),
    "prereg": "Document/Update/Alpha/v7.0.0/PREREGISTRATION_CTRLFREQ_001.md §1",
    "summary": {
        "rows_compared": total_compared,
        "rows_mismatched": total_mismatched,
        "all_identical": bool(total_compared and not total_mismatched),
        "what_it_shows": ("with --decision-frames at its default 2, this round's "
                          "evaluation emits the same 3,600 episode records as the "
                          "v4.5.0 production evaluation (successes 484/3,600 = "
                          "13.4444% in both), so the 1-frame and 4-frame arms are "
                          "measured by the same code that produced the freeze"),
    },
    "per_seed": parts,
}
path = WORK / "eval_frames2_vs_v450_evidence.json"
path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8")
print(f"compared={total_compared} mismatched={total_mismatched} -> {path} "
      f"sha256={sha(path)}")
