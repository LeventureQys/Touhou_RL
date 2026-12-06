#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — extra check: does the *post-change* default path still
reproduce the **v4.5.0 production evaluation** row for row?

The A/B in ``ab_compare.json`` compares this round's before/after.  This script
adds the stronger, older anchor: the 240 stochastic rows written by the changed
runner (``ab/v450_after.jsonl``) are joined on ``(window, episode)`` against
``Document/Update/Alpha/v4.5.0/evidence/CF/eval_stochastic.jsonl`` (the frozen
v4.5.0 evidence, 1,200 rows) and compared after normalising the same timing
fields.  Only the first 60 episodes per window exist on our side.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
TIMING_KEYS = ("wall_s", "spawn_ms", "label_wall_s", "frame_ms_mean", "wire_s")
PID_RE = re.compile(r"pid=\d+")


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
            if key in TIMING_KEYS or key == "pid":
                out[key] = "<timing>"
            else:
                out[key] = normalise(value)
        return out
    if isinstance(obj, list):
        return [normalise(value) for value in obj]
    if isinstance(obj, str):
        return PID_RE.sub("pid=<pid>", obj)
    return obj


def load(path: pathlib.Path, key=None) -> dict:
    rows = {}
    total = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        total += 1
        if key is None:
            rows[len(rows)] = row
        else:
            rows[key(row)] = row
    rows["__rows__"] = total
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours", required=True)
    parser.add_argument("--historical", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--windows", default="11",
                        help="only these windows are a fair comparison: the "
                             "stochastic sampler is one torch.Generator per run, so "
                             "only the FIRST window sees the same draw stream as the "
                             "v4.5.0 300-episode-per-window run")
    args = parser.parse_args(argv)
    wanted = tuple(int(part) for part in str(args.windows).split(",") if part.strip())

    ours = load(pathlib.Path(args.ours),
                key=lambda row: (int(row["seed"]), int(row["window"]),
                                 int(row["episode"])))
    hist = load(pathlib.Path(args.historical),
                key=lambda row: (int(row["seed"]), int(row["window"]),
                                 int(row["episode"])))
    compared = 0
    mismatches = []
    by_window: dict = {}
    for key in sorted(k for k in ours if k != "__rows__"):
        bucket = by_window.setdefault(str(key[1]), {"compared": 0, "identical": 0})
        if key not in hist:
            mismatches.append({"key": list(key), "reason": "absent from historical"})
            continue
        if key[1] not in wanted:
            continue
        compared += 1
        bucket["compared"] += 1
        a = json.dumps(normalise(ours[key]), sort_keys=True, ensure_ascii=False)
        b = json.dumps(normalise(hist[key]), sort_keys=True, ensure_ascii=False)
        if a != b:
            differing = [field for field in sorted(set(ours[key]) | set(hist[key]))
                         if normalise(ours[key]).get(field)
                         != normalise(hist[key]).get(field)]
            mismatches.append({"key": list(key), "differing_fields": differing,
                               "ours": a[:800], "historical": b[:800]})
        else:
            bucket["identical"] += 1
    payload = {
        "label": "v450_after_vs_v450_evidence",
        "requirement": ("the changed runner's default path (no --decision-frames) "
                        "must reproduce the frozen v4.5.0 stochastic evaluation "
                        "row for row on the same (seed, window, episode) keys"),
        "scope": {"windows_compared": list(wanted),
                  "why": ("v4.5.0 ran 300 episodes per window with ONE "
                          "torch.Generator per run, and this round's A/B ran 60 per "
                          "window, so the draw stream of window 11 is the only one "
                          "that is identical by construction; the A/B against this "
                          "round's own before-run covers all four windows"),
                  "matched_by_window_all_windows": by_window},
        "ours": {"path": args.ours, "sha256": sha256_file(pathlib.Path(args.ours)),
                 "rows": ours["__rows__"]},
        "historical": {"path": args.historical,
                       "sha256": sha256_file(pathlib.Path(args.historical)),
                       "rows": hist["__rows__"]},
        "rows_compared": compared,
        "rows_mismatched": len(mismatches),
        "normalised_away": list(TIMING_KEYS) + ["pid=<digits>"],
        "first_mismatches": mismatches[:10],
        "all_identical": bool(compared and not mismatches),
    }
    out = pathlib.Path(args.out)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[historical] compared={compared} mismatched={len(mismatches)} "
          f"all={payload['all_identical']} -> {out}")
    return 0 if payload["all_identical"] else 2


if __name__ == "__main__":
    sys.exit(main())
