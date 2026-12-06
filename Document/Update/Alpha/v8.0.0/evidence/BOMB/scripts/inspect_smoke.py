#!/usr/bin/env python3
"""Inspect one smoke episode's per-decision trace (bomb latency)."""
import json
import sys
import pathlib

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                    else "/mnt/d/WorkShop/Touhou_RL/.tmp_v800_bomb/bomb_audit.json")
data = json.loads(path.read_text())
rows = data["episodes_detail"]
print("checks:", json.dumps(data["checks"], ensure_ascii=False))
for row in rows:
    trace = row["trace"]
    print(f"\n=== episode {row['episode']} frames={row['frames']} "
          f"bombs {row['bombs_start']}->{row['bombs_end']} emits={row['bomb_emits']}")
    print("  emit decisions:", row["bomb_decisions"])
    print("  before      :", row["emit_remaining_before"])
    print("  after frame1:", row["emit_remaining_after_first_frame"])
    print("  after frame2:", row["emit_remaining_after_second_frame"])
    # bombs_remaining per decision around each emit
    for d in row["bomb_decisions"][:4]:
        window = [t for t in trace if d - 1 <= t["decision"] <= d + 8]
        print(f"  around decision {d}: " + " ".join(
            f"d{t['decision']}:b{t['bombs_remaining']}"
            f"{'*' if t['emitted'] else ''}({t['nearest_px']})" for t in window))
    # where the counter really drops
    prev = row["bombs_start"]
    drops = []
    for t in trace:
        if t["bombs_remaining"] < prev:
            drops.append((t["decision"], prev, t["bombs_remaining"]))
        prev = t["bombs_remaining"]
    print("  drops (decision, from, to):", drops)
