#!/usr/bin/env python3
"""v8.2.0 — does the lethal rule really fire?  Read the raw rows.

For one arm/budget it prints, per cell: episodes, emissions, honoured presses,
``bombs_used`` total, the distribution, and every emitting decision's
``emit_nearest_lethal_px`` (which must be <= the arm's threshold) and
``bombs_remaining`` before the press.  Read-only, no statistics.
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter


def main() -> int:
    pattern = sys.argv[1] if len(sys.argv) > 1 else "eval_L1_d600_seed*.jsonl"
    root = pathlib.Path(sys.argv[2] if len(sys.argv) > 2
                        else ".tmp_v820_bomb/arms")
    paths = sorted(root.glob(pattern))
    print(f"files: {[p.name for p in paths]}")
    grand = Counter()
    for path in paths:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        emits = sum(int(r["bomb_emits"]) for r in rows)
        honoured = sum(sum(1 for f in (r.get("emit_decremented") or []) if f)
                       for r in rows)
        used = sum(int(r["bombs_used"] or 0) for r in rows)
        used_hist = Counter(int(r["bombs_used"] or 0) for r in rows)
        firsts = [r["bomb_decisions"][0] for r in rows if r["bomb_decisions"]]
        lethal_px = [px for r in rows for px in (r["emit_nearest_lethal_px"] or [])]
        all_px = [px for r in rows for px in (r["emit_nearest_px"] or [])]
        below_lethal = sum(int(r["decisions_below_threshold_lethal"]) for r in rows)
        below_all = sum(int(r["decisions_below_threshold_all"]) for r in rows)
        measured = sum(int(r["decisions_measured"]) for r in rows)
        survived = sum(1 for r in rows if r["survived"])
        grand["episodes"] += len(rows)
        grand["emits"] += emits
        grand["used"] += used
        grand["files"] += 1
        print(f"\n{path.name}: episodes={len(rows)} survived={survived} "
              f"emits={emits} honoured={honoured} used={used} "
              f"used_hist={dict(sorted(used_hist.items()))}")
        print(f"  emitting episodes={len(firsts)} first_emit_decision "
              f"min/med/max={min(firsts) if firsts else None}/"
              f"{sorted(firsts)[len(firsts)//2] if firsts else None}/"
              f"{max(firsts) if firsts else None}")
        print(f"  emit_nearest_lethal_px: n={len(lethal_px)} "
              f"max={max(lethal_px) if lethal_px else None} "
              f"min={min(lethal_px) if lethal_px else None} "
              f"values={sorted(set(lethal_px))[:12]}")
        print(f"  emit_nearest_px       : n={len(all_px)} "
              f"max={max(all_px) if all_px else None}")
        print(f"  decisions measured={measured} below_threshold_lethal={below_lethal} "
              f"below_threshold_all={below_all}")
    print(f"\nTOTAL {dict(sorted(grand.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
