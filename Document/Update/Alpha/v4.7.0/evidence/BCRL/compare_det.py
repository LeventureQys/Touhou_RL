#!/usr/bin/env python3
"""Compare the 300 dev-window-17 episodes of RL seed 1 with their recompute.

``eval_armA_seed1.jsonl`` has 1,200 records over dev windows 11,12,17,18 with the
schedule rotating ``episode % 4``, so window 17 owns episodes 2, 6, 10, … 1198.
``detcheck_seed1_w17.jsonl`` is a fresh ``--seeds 17 --episodes 300`` run of the
same checkpoint.  Two runs can never agree on the engine pid (it is embedded in
``spawn_reply``) or on timing, so those fields are excluded; everything else —
the action sequence's consequence, i.e. ``return_decisions``, ``frames``,
``first_death_*``, ``terminal``, ``terminal_reply`` — must match record by
record if the near-deterministic dev behaviour is a property of the policy
rather than of a noisy runtime.

Writes ``.tmp_v470_bcrl/detcheck_compare.json``.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
TMP = REPO / ".tmp_v470_bcrl"
# ``episode`` is the schedule index, not an outcome: the full run rotates over
# four windows so window 17 owns episodes 2,6,10,… while the recompute numbers
# them 0..299.  Rows are paired in schedule order instead.
IGNORE = {"wall_s", "spawn_ms", "spawn_reply", "episode"}
PID = re.compile(r"pid=\d+")


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalise(row: dict[str, Any]) -> dict[str, Any]:
    out = {key: value for key, value in row.items() if key not in IGNORE}
    if "quit_reply" in out and isinstance(out["quit_reply"], str):
        out["quit_reply"] = PID.sub("pid=<engine pid>", out["quit_reply"])
    return out


def main() -> int:
    full = read_jsonl(TMP / "eval_armA_seed1.jsonl")
    w17 = [row for row in full if int(row["window"]) == 17]
    det = read_jsonl(TMP / "detcheck_seed1_w17.jsonl")
    pairs = list(zip(w17, det))
    diffs: list[dict[str, Any]] = []
    field_counts: dict[str, int] = {}
    for index, (left, right) in enumerate(pairs):
        a, b = normalise(left), normalise(right)
        keys = sorted(set(a) | set(b))
        bad = [key for key in keys if a.get(key) != b.get(key)]
        for key in bad:
            field_counts[key] = field_counts.get(key, 0) + 1
        if bad:
            diffs.append({
                "pair": index,
                "episode_full": left.get("episode"),
                "episode_det": right.get("episode"),
                "fields": bad,
                "left": {key: a.get(key) for key in bad},
                "right": {key: b.get(key) for key in bad},
            })
    payload = {
        "schema": "v470-bcrl-detcheck/1",
        "purpose": "is the near-deterministic dev behaviour a property of the "
                   "policy (recomputable) or of a noisy runtime?",
        "compared": {"left": "eval_armA_seed1.jsonl window 17 rows",
                     "right": "detcheck_seed1_w17.jsonl",
                     "n_left": len(w17), "n_right": len(det),
                     "n_pairs": len(pairs),
                     "ignored_fields": sorted(IGNORE),
                     "pid_normalisation": "pid=<n> -> pid=<engine pid> in "
                                          "quit_reply"},
        "identical_rows": len(pairs) - len(diffs),
        "differing_rows": len(diffs),
        "differing_field_counts": field_counts,
        "first_differences": diffs[:10],
        "all_identical": len(diffs) == 0 and len(w17) == len(det),
        "left_returns": {
            "distinct": len({float(row["return_decisions"]) for row in w17}),
            "min": min(float(row["return_decisions"]) for row in w17),
            "max": max(float(row["return_decisions"]) for row in w17),
            "successes": sum(1 for row in w17 if row["survived"]),
        },
        "right_returns": {
            "distinct": len({float(row["return_decisions"]) for row in det}),
            "min": min(float(row["return_decisions"]) for row in det),
            "max": max(float(row["return_decisions"]) for row in det),
            "successes": sum(1 for row in det if row["survived"]),
        },
    }
    out = TMP / "detcheck_compare.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"identical {payload['identical_rows']}/{len(pairs)} rows; "
          f"differing fields {field_counts} -> {out}")
    return 0 if payload["all_identical"] else 8


if __name__ == "__main__":
    sys.exit(main())
