#!/usr/bin/env python3
"""Read-only inspector for the v8.2.0 L1 smoke block (no engine)."""
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                    else ".tmp_v820_bomb/smoke/bomb_smoke_L1.json")
d = json.loads(path.read_text(encoding="utf-8"))
print("status:", d.get("status"), "error:", d.get("error"),
      "wall_s:", d.get("wall_s"))
print("arm:", d.get("arm"), "rule:", d.get("bomb_rule"),
      "threshold:", d.get("threshold_px"),
      "trigger:", d.get("trigger_distance"), "window:", d.get("window"))
print("checks:", json.dumps(d.get("checks"), indent=1))
print("rows:")
for r in d.get("episodes_detail") or []:
    print(f"  ep{r['episode']} frames={r['frames']} alive={r['alive_frames']} "
          f"surv={r['survived']} bombs {r['bombs_start']}->{r['bombs_end']} "
          f"emits={r['bomb_emits']} decisions={r['bomb_decisions']} "
          f"min_lethal={r['min_nearest_lethal_px']} min_all={r['min_nearest_px']} "
          f"below_trigger={r['decisions_below_threshold']} "
          f"below_lethal={r['decisions_below_threshold_lethal']} "
          f"below_all={r.get('decisions_below_threshold_all')} "
          f"measured={r['decisions_measured']} "
          f"latency={r['emit_latency_frames']}")
