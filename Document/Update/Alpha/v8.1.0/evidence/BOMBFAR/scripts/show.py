#!/usr/bin/env python3
"""Compact read-only view of this round's per-cell summaries."""

from __future__ import annotations

import json
import pathlib
import sys


def main(argv: list[str]) -> int:
    root = pathlib.Path(argv[1] if len(argv) > 1 else ".")
    for path in sorted(root.glob("eval_*.summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"== {path.name}: status={data.get('status')} "
              f"cap={data.get('decisions_cap')} n={data.get('episodes_total')} "
              f"survived={data.get('survived_total')} "
              f"rate={data.get('pooled_survived_fraction')} "
              f"wall={data.get('wall_s')}s err={data.get('error')}")
        for window, cell in data.get("per_window", {}).items():
            print(f"   w{window}: n={cell['episodes']} survived={cell['survived']} "
                  f"mean_alive={cell['alive_frames']['mean']} "
                  f"median={cell['alive_frames']['median']} "
                  f"max={cell['alive_frames']['max']} "
                  f"bombs_used={cell['bombs_used_total']} "
                  f"exhausted={cell['episodes_exhausted']} "
                  f"muted={cell['cfg_muted']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
