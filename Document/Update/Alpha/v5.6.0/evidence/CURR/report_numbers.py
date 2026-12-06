#!/usr/bin/env python3
"""Read-only: print the numbers this round's report needs, straight out of
`.tmp_v560_curr/diagnostics.json` (no recomputation, no test)."""
from __future__ import annotations

import json
import pathlib

WORK = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr")
d = json.loads((WORK / "diagnostics.json").read_text(encoding="utf-8"))
dev = d["dev"]["pooled"]
train = d["train"]["pooled"]
M = ("ge75", "ge150", "ge300", "ge600")


def row(label, info):
    m = info.get("marks") or {}
    print(f"{label:12s} n={info.get('n'):5d} mean={info.get('mean'):>9.4f} "
          f"med={str(info.get('median')):>6} max={str(info.get('max')):>6} "
          f"ge75={m.get('ge75'):5d} ge150={m.get('ge150'):4d} "
          f"ge300={m.get('ge300'):4d} ge600={m.get('ge600'):3d} "
          f"full={info.get('full_segment')} distinct={info.get('distinct_returns')} "
          f"deg={info.get('degenerate_fraction')}")


print("== dev cells")
for key, info in d["dev"]["cells"].items():
    row(key, info)
print("== dev pooled")
row("pooled", dev)
print(f"   q1={dev['q1']} q3={dev['q3']} min={dev['min']} max={dev['max']} "
      f"tail={dev['tail']} crossed={dev['crossed_counts']} invalid={dev['invalid']}")
print(f"   ge300_rate={dev['marks']['ge300_rate']} ({dev['marks']['ge300_percent']}%) "
      f"ge150_rate={dev['marks']['ge150_rate']} ({dev['marks']['ge150_percent']}%) "
      f"ge75_rate={dev['marks']['ge75_rate']} ({dev['marks']['ge75_percent']}%)")
print("== dev per seed")
for seed, info in d["dev"]["per_seed"].items():
    row(f"seed{seed}", info)
print("== dev per window")
for win, info in d["dev"]["per_window"].items():
    row(win, info)
print("== train")
row("train", train)
print(f"   crossed={train['crossed_counts']}")
print("== train per seed")
for seed, info in d["train"]["per_seed"].items():
    row(f"seed{seed}", info["pooled"])
print("== train 500-episode blocks")
for b in d["train"]["blocks_500"]:
    m = b["marks"]
    print(f"{b['episode_range'][0]:4d}-{b['episode_range'][1]:4d} n={b['n']:5d} "
          f"mean={b['mean']:>9.4f} med={b['median']:>7} ge75={m['ge75']:5d} "
          f"ge150={m['ge150']:4d} ge300={m['ge300']:4d} "
          f"ge300%={m['ge300_percent']} ge600={m['ge600']:3d} "
          f"full={b['full_segment']:2d} deg={b['degenerate_fraction']}")
print("== references (recomputed from their own raw JSONL)")
for name in ("cfair_baseline", "v530_armA", "v550_thresh"):
    info = d["references"][name]
    m = info.get("marks") or {}
    print(f"{name:16s} n={info['n']:5d} mean={info['mean']:>9.4f} "
          f"med={info['median']:>6} max={info['max']:>5} "
          f"ge75={m.get('ge75')} ge150={m.get('ge150')} ge300={m.get('ge300')} "
          f"ge600={m.get('ge600')} full={info.get('full_segment')} "
          f"deg={info.get('degenerate_fraction')}")
print("== criteria_raw")
print(json.dumps(d["criteria_raw"], ensure_ascii=False, indent=1)[:2400])
print("== degeneracy")
print(json.dumps(d["degeneracy"], ensure_ascii=False, indent=1))
print("== live counters (eval arms: learner inert)")
for tag, info in d["live_counters"].items():
    curr = info.get("curr") or {}
    print(f"{tag}: learner={info.get('learner')} updates={info.get('updates')} "
          f"loaded={str((info.get('loaded_policy') or {}).get('path'))} "
          f"inert={info.get('learner_inert')} gate={info.get('gate_all_pass')} "
          f"prefix_mismatch={info.get('prefix_mismatches')} "
          f"invalid={info.get('episodes_invalid')} "
          f"curr_episodes={curr.get('episodes')} "
          f"curr_degenerate={curr.get('degenerate_fraction')} "
          f"gnorm_abs_max={curr.get('gnorm_abs_max')} "
          f"ema_b_last={curr.get('ema_b_last')}")
print("== inputs")
for name, info in d["inputs"].items():
    print(f"{name}: rows={info.get('rows')} bytes={info.get('bytes')} "
          f"sha={str(info.get('sha256'))[:16]}")
