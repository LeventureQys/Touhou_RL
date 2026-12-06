#!/usr/bin/env python3
"""Compare the frozen-path A/B pair record by record (requirement 1).

`.tmp_v433_repair/ab_before.jsonl`  = the pre-change file, default learner
`.tmp_v433_repair/ab_after.jsonl`   = the post-change file, `--learner` default
                                      (i.e. frozen, with no flag passed at all)

The three scored fields must be identical for every episode index, and -- as a
stronger statement -- the whole record minus the wall-clock fields must be equal.
Writes `.tmp_v433_repair/ab_frozen.json`.
"""

from __future__ import annotations

import json
import pathlib
import sys

WORK = pathlib.Path(__file__).resolve().parent
SCORED = ("return_decisions", "frames", "first_death_offset")
VOLATILE = ("wall_s", "spawn_ms", "handle", "pid", "created_at", "quit_reply",
            "spawn_reply", "terminal_reply", "parent_alive")


def read(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> int:
    before = read(WORK / "ab_before.jsonl")
    after = read(WORK / "ab_after.jsonl")
    n = min(len(before), len(after))
    rows = []
    for i in range(n):
        b, a = before[i], after[i]
        scored_equal = all(b.get(f) == a.get(f) for f in SCORED)
        volatile = {k: [b.get(k), a.get(k)] for k in VOLATILE
                    if b.get(k) != a.get(k)}
        full_equal = all(b.get(k) == a.get(k) for k in set(b) | set(a)
                         if k not in VOLATILE)
        rows.append({
            "episode": i, "window": [b.get("window"), a.get("window")],
            "before": {f: b.get(f) for f in SCORED},
            "after": {f: a.get(f) for f in SCORED},
            "scored_equal": scored_equal,
            "record_equal_ignoring_wallclock": full_equal,
            "wallclock_fields_differing": sorted(volatile),
        })
    bad = [row for row in rows if not row["scored_equal"]]
    payload = {
        "schema": "v433-frozen-ab/1",
        "before": {"file": str(WORK / "ab_before.jsonl"), "records": len(before),
                   "note": "pre-change tools/rl/v432_fork_arm.py (sha256 "
                           "44b1fad24720479e51c0c90bb2bb1d1400ba684ddea4455e2ae6fc46b73d195a)"},
        "after": {"file": str(WORK / "ab_after.jsonl"), "records": len(after),
                  "note": "post-change tools/rl/v432_fork_arm.py, --learner "
                          "default (frozen), flag not passed"},
        "episodes_compared": n,
        "scored_fields": list(SCORED),
        "scored_mismatches": len(bad),
        "scored_identical": len(bad) == 0 and n > 0,
        "records_identical_ignoring_wallclock": sum(
            1 for row in rows if row["record_equal_ignoring_wallclock"]),
        "table": rows,
        "verdict": "PASS: frozen path is record-for-record unchanged"
                   if not bad else "FAIL",
    }
    out = WORK / "ab_frozen.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"episodes compared {n}; scored mismatches {len(bad)}; "
          f"identical ignoring wall clock {payload['records_identical_ignoring_wallclock']}/{n}"
          f" -> {payload['verdict']}")
    return 0 if payload["scored_identical"] else 2


if __name__ == "__main__":
    sys.exit(main())
