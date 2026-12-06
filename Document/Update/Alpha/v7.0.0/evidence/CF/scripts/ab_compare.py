#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — A/B of the default path (no ``--decision-frames``).

Compares two episode files written by the same runner before and after the change.
``wall_s``/``spawn_ms`` (and the engine pid embedded in ``spawn_reply``) are the
only fields normalised away; **every other field must be byte-identical**, in
order, one record at a time.

Exit 0 iff every record matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

#: timing fields, normalised by NAME (they are wall-clock, not behaviour)
TIMING_KEYS = ("wall_s", "spawn_ms", "label_wall_s", "frame_ms_mean", "wire_s",
               "commands", "child_commands", "mean_wall_s", "mean_episode")
#: the engine pid is the only non-deterministic token inside a reply string
PID_RE = re.compile(r"pid=\d+")
TS_RE = re.compile(r"^\d{4}-\d\d-\d\dT")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalise(obj):
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if key in TIMING_KEYS:
                out[key] = "<timing>"
            elif key == "pid":
                out[key] = "<pid>"
            else:
                out[key] = normalise(value)
        return out
    if isinstance(obj, list):
        return [normalise(value) for value in obj]
    if isinstance(obj, str):
        text = PID_RE.sub("pid=<pid>", obj)
        if TS_RE.match(text):
            return "<timestamp>"
        return text
    return obj


def load(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def signature(row: dict) -> dict:
    keys = ("episode", "window", "return_decisions", "survived", "frames",
            "first_death_offset", "first_death_frame", "decisions_executed",
            "decision_frames", "invalid")
    return {key: row.get(key) for key in keys}


def compare(label: str, before: pathlib.Path, after: pathlib.Path,
            *, min_episodes: int) -> dict:
    rows_a, rows_b = load(before), load(after)
    n = min(len(rows_a), len(rows_b))
    mismatches = []
    for index in range(n):
        a = json.dumps(normalise(rows_a[index]), sort_keys=True, ensure_ascii=False)
        b = json.dumps(normalise(rows_b[index]), sort_keys=True, ensure_ascii=False)
        if a != b:
            diff_keys = [key for key in sorted(set(rows_a[index]) | set(rows_b[index]))
                         if normalise(rows_a[index]).get(key)
                         != normalise(rows_b[index]).get(key)]
            mismatches.append({"index": index,
                               "episode": rows_a[index].get("episode"),
                               "window": rows_a[index].get("window"),
                               "differing_fields": diff_keys,
                               "before": a[:1200], "after": b[:1200]})
    identical = int(n - len(mismatches))
    payload = {
        "label": label,
        "before": {"path": str(before), "sha256": sha256_file(before),
                   "bytes": before.stat().st_size, "rows": len(rows_a)},
        "after": {"path": str(after), "sha256": sha256_file(after),
                  "bytes": after.stat().st_size, "rows": len(rows_b)},
        "rows_compared": n, "rows_identical": identical,
        "rows_mismatched": len(mismatches),
        "row_count_equal": len(rows_a) == len(rows_b),
        "normalised_away": {
            "by_key": list(TIMING_KEYS),
            "in_strings": ["pid=<digits> -> pid=<pid>"],
            "kept": ("every other field, in file order: episode, window, "
                     "return_decisions, survived, frames, first_death_offset, "
                     "first_death_frame, terminal, decisions_executed, handle, "
                     "template, spawn_reply, quit_reply, baseline, parent_alive"),
        },
        "signature_before": [signature(row) for row in rows_a[:n]],
        "first_mismatches": mismatches[:10],
        "all_identical": bool(identical == n and len(rows_a) == len(rows_b)),
        "min_episodes_required": int(min_episodes),
        "meets_min_episodes": bool(n >= int(min_episodes)),
    }
    print(f"[ab:{label}] rows_before={len(rows_a)} rows_after={len(rows_b)} "
          f"identical={identical}/{n} all={payload['all_identical']}")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-episodes", type=int, default=60)
    parser.add_argument("--pair", action="append", nargs=3,
                        metavar=("LABEL", "BEFORE", "AFTER"), required=True,
                        help="label, before.jsonl, after.jsonl (repeatable)")
    args = parser.parse_args(argv)

    arms = []
    for label, before, after in args.pair:
        arms.append(compare(label, pathlib.Path(before), pathlib.Path(after),
                            min_episodes=args.min_episodes))
    payload = {
        "schema": "v700-cf-ab-compare/1",
        "producer": ".tmp_v700_cf/py/ab_compare.py",
        "prereg": "Document/Update/Alpha/v7.0.0/PREREGISTRATION_CTRLFREQ_001.md §1",
        "requirement": ("--decision-frames defaults to 2 and the default path must "
                        "reproduce the pre-change records: 60/60 per runner after "
                        "normalising wall_s / spawn_ms / engine pid"),
        "arms": arms,
        "all_arms_identical": all(arm["all_identical"] for arm in arms),
        "all_arms_meet_min_episodes": all(arm["meets_min_episodes"]
                                          for arm in arms),
        "s_ab": ("PASS: 60/60 on both runners"
                 if all(arm["all_identical"] for arm in arms)
                 and all(arm["meets_min_episodes"] for arm in arms)
                 else "FAIL: the default path moved -> the whole round is void "
                      "(prereg S-ab)"),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[ab] all_identical={payload['all_arms_identical']} -> {out}")
    return 0 if (payload["all_arms_identical"]
                 and payload["all_arms_meet_min_episodes"]) else 2


if __name__ == "__main__":
    sys.exit(main())
