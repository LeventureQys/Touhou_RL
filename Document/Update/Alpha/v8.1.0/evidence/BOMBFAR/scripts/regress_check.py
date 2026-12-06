#!/usr/bin/env python3
"""Field-by-field comparison of two ``eval_*.jsonl`` files (default-path check).

Timing fields (``wall_s``, ``spawn_ms``) and the engine handle are excluded — they
are per-process artefacts, not behaviour.  Everything that describes the episode
(action-independent counters, death offsets, bomb bookkeeping) must match.
"""

from __future__ import annotations

import argparse
import json
import pathlib

EXCLUDE = {"wall_s", "spawn_ms", "handle", "quit_reply"}


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    before = load(pathlib.Path(args.before))
    after = load(pathlib.Path(args.after))
    rows = []
    for index in range(max(len(before), len(after))):
        left = before[index] if index < len(before) else {}
        right = after[index] if index < len(after) else {}
        keys = (set(left) | set(right)) - EXCLUDE
        diffs = {key: {"before": left.get(key), "after": right.get(key)}
                 for key in sorted(keys) if left.get(key) != right.get(key)}
        rows.append({"episode": index, "fields_compared": len(keys),
                     "equal": not diffs, "diff": diffs})
    payload = {"schema": "v810-bombfar-default-path-equivalence/1",
               "producer": ".tmp_v810_bomb/scripts/regress_check.py",
               "requirement": ("v8.1.0 adds only --decisions (default 300) to "
                               "tools/rl/v800_bomb.py; the default path must be "
                               "unchanged, so the pre-patch and post-patch runs "
                               "with the same default arguments must agree on every "
                               "non-timing episode field"),
               "before": args.before, "after": args.after,
               "excluded_fields": sorted(EXCLUDE),
               "episodes_before": len(before), "episodes_after": len(after),
               "rows": rows,
               "all_equal": bool(len(before) == len(after)
                                 and all(row["equal"] for row in rows))}
    pathlib.Path(args.out).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[regress] episodes {len(before)}/{len(after)} "
          f"all_equal={payload['all_equal']} -> {args.out}")
    return 0 if payload["all_equal"] else 9


if __name__ == "__main__":
    raise SystemExit(main())
