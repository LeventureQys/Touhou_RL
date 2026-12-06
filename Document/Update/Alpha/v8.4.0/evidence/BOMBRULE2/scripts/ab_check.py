#!/usr/bin/env python3
"""v8.4.0 checklist item 2 — the 60-episode A/B on ``--bomb-rule r80 --decisions 600``.

Copied from v8.2.0's ``ab_check.py`` (same normalisation: only the wall clock and
the process/transport identifiers are ignored; every field that exists in both
rows must be equal, fields that exist only in the *after* rows are reported
separately as the v8.4.0 additions).

Run:
  python ab_check.py --before .../ab/before/eval_r80_d600_seed0.jsonl \
                     --after  .../ab/after/eval_r80_d600_seed0.jsonl \
                     --out    .../ab_check.json \
                     --before-producer-sha256 <pre-edit v800_bomb.py> \
                     --after-producer-sha256  <live v800_bomb.py>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time
from typing import Any

VOLATILE = {"wall_s", "spawn_ms", "handle", "quit_reply", "parent_alive"}


def load(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--before-producer-sha256", default="")
    parser.add_argument("--after-producer-sha256", default="")
    args = parser.parse_args()

    before_path, after_path = pathlib.Path(args.before), pathlib.Path(args.after)
    before, after = load(before_path), load(after_path)
    checks: list[dict[str, Any]] = []
    for index in range(min(len(before), len(after))):
        left, right = before[index], after[index]
        shared = (set(left) & set(right)) - VOLATILE
        diffs = {key: {"before": left[key], "after": right[key]}
                 for key in sorted(shared) if left[key] != right[key]}
        checks.append({"episode": index,
                       "window": left.get("window"),
                       "fields_compared": len(shared),
                       "fields_equal": not diffs, "diff": diffs,
                       "match": not diffs})
    extra_after = sorted(set().union(*[set(row) for row in after])
                         - set().union(*[set(row) for row in before])) if after else []
    missing_after = sorted(set().union(*[set(row) for row in before])
                           - set().union(*[set(row) for row in after])) if before else []
    payload = {
        "schema": "v840-bombrule2-ab/1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("checklist item 2: adding --bomb-rule conserve|delay200|"
                        "double60|wall|staged must not change any existing rule; the "
                        "same r80 / 600-decision command must produce 60/60 identical "
                        "episodes before and after the change"),
        "before": {"path": str(before_path), "sha256": sha256_file(before_path),
                   "bytes": before_path.stat().st_size, "episodes": len(before),
                   "producer_sha256": args.before_producer_sha256},
        "after": {"path": str(after_path), "sha256": sha256_file(after_path),
                  "bytes": after_path.stat().st_size, "episodes": len(after),
                  "producer_sha256": args.after_producer_sha256},
        "normalised_away": sorted(VOLATILE),
        "extra_fields_only_in_after": extra_after,
        "fields_only_in_before": missing_after,
        "episodes_compared": len(checks),
        "episodes_identical": sum(1 for row in checks if row["match"]),
        "all_pass": bool(len(checks) == len(before) == len(after) == 60
                         and all(row["match"] for row in checks)),
        "checks": checks,
    }
    pathlib.Path(args.out).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ab: {payload['episodes_identical']}/{payload['episodes_compared']} "
          f"identical; extra-in-after={extra_after}; all_pass={payload['all_pass']}")
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
