#!/usr/bin/env python3
"""Read-only dump of one run's `arm.curr` counters.

    /root/v400-venv/bin/python .tmp_v560_curr/show_curr.py v560-train-seed0 [...]
"""
from __future__ import annotations

import json
import pathlib
import sys

WORK = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr")


def main() -> int:
    for tag in sys.argv[1:]:
        path = WORK / "work" / "runs" / tag / "summary.json"
        if not path.is_file():
            print(f"{tag}: no summary.json")
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        arm = summary.get("arm") or {}
        curr = arm.get("curr") or {}
        print(f"== {tag}")
        print(f"   learner={arm.get('learner')} updates={arm.get('updates')} "
              f"loaded={arm.get('loaded_policy')}")
        print(f"   return_decisions={summary.get('return_decisions')}")
        print(f"   survived={summary.get('survived')} "
              f"invalid={summary.get('episodes_invalid')}/{summary.get('episodes_requested')}")
        print(f"   marks={curr.get('marks')} crossed_marks={curr.get('crossed_marks')}")
        print(f"   crossed_counts={curr.get('crossed_counts')} "
              f"nonzero_return_rate={curr.get('nonzero_return_rate')}")
        print(f"   degenerate={curr.get('degenerate_episodes')}/{curr.get('episodes')}"
              f" = {curr.get('degenerate_fraction')} "
              f"s_sparse(>50%)={curr.get('s_sparse_triggered')}")
        print(f"   g_std range={curr.get('g_std_min')}..{curr.get('g_std_max')} "
              f"gnorm|max|={curr.get('gnorm_abs_max')} ema_b={curr.get('ema_b_min')}"
              f"..{curr.get('ema_b_max')} last={curr.get('ema_b_last')}")
        print(f"   deviations={summary.get('deviations')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
