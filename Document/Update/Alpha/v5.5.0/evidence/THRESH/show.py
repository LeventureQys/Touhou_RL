#!/usr/bin/env python3
"""v5.5.0 THRESH-001 — pretty-print diagnostics.json for the operator's eyes.

    /root/v400-venv/bin/python .tmp_v550_th/show.py
"""
from __future__ import annotations

import json
import pathlib

WORK = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v550_th")


def main() -> int:
    d = json.loads((WORK / "diagnostics.json").read_text(encoding="utf-8"))
    print("== train blocks (3 seeds pooled, 1500 per block) ==")
    for b in d["train"]["blocks_500"]:
        print(f"  {b['episode_range'][0]:>4}-{b['episode_range'][1]:<4} n={b['n']:>5} "
              f"mean={b['mean']:>8} med={b['median']:>6} ge300={b['ge300']:>3} "
              f"({b['ge300_percent']}%) ge600={b['ge600']} full={b['full_segment']} "
              f"deg={b['degenerate_fraction']}")
    tp = d["train"]["pooled"]
    print(f"  TOTAL n={tp['n']} mean={tp['mean']} med={tp['median']} "
          f"ge300={tp['ge300']} ({tp['ge300_percent']}%) ge600={tp['ge600']} "
          f"full={tp['full_segment']} deg={tp['degenerate_fraction']}")
    print("== train per seed ==")
    for key, value in d["train"]["per_seed"].items():
        p = value["pooled"]
        print(f"  seed{key}: mean={p['mean']} med={p['median']} ge300={p['ge300']} "
              f"({p['ge300_percent']}%) ge600={p['ge600']} full={p['full_segment']} "
              f"deg={p['degenerate_fraction']}")
    print("== dev cells ==")
    for key, v in d["dev"]["cells"].items():
        print(f"  {key:<12} n={v['n']} mean={v['mean']:>9} med={v['median']:>7} "
              f"max={v['max']:>5} ge300={v['ge300']:>3} ge600={v['ge600']} "
              f"full={v['full_segment']} distinct={v['distinct_returns']:>4} "
              f"deg={v['degenerate_fraction']}")
    print("== dev pooled ==")
    print("  " + json.dumps(d["dev"]["pooled"], ensure_ascii=False))
    print("== dev per seed / per window ==")
    for key, option in (("per_seed", d["dev"]["per_seed"]),
                        ("per_window", d["dev"]["per_window"])):
        for name, p in option.items():
            print(f"  {key}/{name:<8} n={p['n']} mean={p['mean']:>9} "
                  f"med={p['median']:>7} max={p['max']:>5} ge300={p['ge300']:>3} "
                  f"({p['ge300_percent']}%) full={p['full_segment']} "
                  f"deg={p['degenerate_fraction']}")
    print("== live counters ==")
    for tag, v in d["live_counters"].items():
        t = v.get("thresh") or {}
        print(f"  {tag}: updates={v['updates']} thresh_episodes={t.get('episodes')} "
              f"deg={t.get('degenerate_fraction')} "
              f"nonzero={t.get('nonzero_return_rate')} "
              f"marks={t.get('crossed_marks')} "
              f"0/1/2={t.get('crossed_none')}/{t.get('crossed_one')}/"
              f"{t.get('crossed_two')} s_sparse={t.get('s_sparse_triggered')} "
              f"b_last={t.get('ema_b_last')} loaded="
              f"{(v.get('loaded_policy') or {}).get('sha256', '—')[:16]}")
    print("== criteria_raw ==")
    print("  " + json.dumps(d["criteria_raw"], ensure_ascii=False, indent=1))
    print("== references ==")
    for key in ("cfair_baseline", "v530_armA"):
        r = d["references"][key]
        print(f"  {key}: n={r['n']} mean={r['mean']} med={r['median']} "
              f"max={r['max']} ge300={r['ge300']} ({r['ge300_percent']}%) "
              f"full={r['full_segment']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
