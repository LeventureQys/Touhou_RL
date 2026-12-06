#!/usr/bin/env python3
"""v4.4.0 TERM-001 — A/B: `frozen` and `repair` are record-for-record unchanged.

Reads the four JSONLs produced by `.tmp_v440_term/ab.sh` (same 60-episode command,
pre-change runner vs post-change runner), the two checkpoints of each pair, and
the runner logs' `DONE` lines.  No engine, no statistics.

    /root/v400-venv/bin/python .tmp_v440_term/compare_ab.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v440_term"
# Fields that cannot be equal across two process launches and carry no policy
# information: the wall-clock/round-trip timings, and the engine's SPAWN reply,
# which echoes the *engine process id* (`OK spawned=1 pid=… handle=… template=…`).
# The pid is still compared after normalisation, so nothing hides behind it.
TIMING_FIELDS = ("wall_s", "spawn_ms")
PID_FIELDS = ("spawn_reply",)
PID_RE = re.compile(r"pid=\d+")
DONE_RE = re.compile(r"\[v432\] DONE (?P<body>.*)")


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def strip(row: dict) -> dict:
    """Records minus timings and minus the pid, with the pid placeholder-ised."""

    out = {}
    for key, value in row.items():
        if key in TIMING_FIELDS:
            continue
        if key in PID_FIELDS and isinstance(value, str):
            out[key] = PID_RE.sub("pid=<engine pid>", value)
            continue
        out[key] = value
    return out


def compare_records(before: list[dict], after: list[dict]) -> dict:
    n = max(len(before), len(after))
    identical, differing = 0, []
    field_diffs: dict[str, int] = {}
    raw_identical = 0
    for index in range(n):
        if index >= len(before) or index >= len(after):
            differing.append({"index": index, "reason": "length"})
            continue
        raw_a = {k: v for k, v in before[index].items() if k not in TIMING_FIELDS}
        raw_b = {k: v for k, v in after[index].items() if k not in TIMING_FIELDS}
        raw_identical += int(raw_a == raw_b)
        a, b = strip(before[index]), strip(after[index])
        if a == b:
            identical += 1
            continue
        keys = set(a) | set(b)
        bad = sorted(k for k in keys if a.get(k) != b.get(k))
        for key in bad:
            field_diffs[key] = field_diffs.get(key, 0) + 1
        if len(differing) < 10:
            differing.append({"index": index, "fields": bad,
                              "before": {k: a.get(k) for k in bad},
                              "after": {k: b.get(k) for k in bad}})
    triple = ("return_decisions", "frames", "first_death_offset")
    triple_identical = sum(
        1 for a, b in zip(before, after)
        if tuple(a.get(f) for f in triple) == tuple(b.get(f) for f in triple))
    raw_field_diffs: dict[str, int] = {}
    for a, b in zip(before, after):
        ra = {k: v for k, v in a.items() if k not in TIMING_FIELDS}
        rb = {k: v for k, v in b.items() if k not in TIMING_FIELDS}
        for key in set(ra) | set(rb):
            if ra.get(key) != rb.get(key):
                raw_field_diffs[key] = raw_field_diffs.get(key, 0) + 1
    compared = min(len(before), len(after))
    return {"records_before": len(before), "records_after": len(after),
            "identical_ignoring_timing": identical,
            "identical_ignoring_timing_and_pid": identical,
            "identical_ignoring_timing_only": raw_identical,
            "records_compared": compared,
            "all_identical": identical == compared > 0,
            "differing": differing[:10], "differing_count": n - identical,
            "field_diffs": field_diffs,
            "raw_field_diffs": raw_field_diffs,
            "raw_field_diffs_note": "fields that differ when the engine pid is NOT "
                                    "normalised (i.e. the honest list of what two "
                                    "separate process launches cannot share)",
            "triple_identical": triple_identical,
            "ignored_fields": list(TIMING_FIELDS),
            "normalised_fields": list(PID_FIELDS),
            "normalisation": "pid=<engine pid> (the OS process id of the parked "
                             "parent, different on every launch by construction)"}


def compare_ckpt(before: pathlib.Path, after: pathlib.Path) -> dict:
    import zipfile

    import torch

    a = torch.load(str(before), map_location="cpu")
    b = torch.load(str(after), map_location="cpu")
    keys = sorted(set(a) | set(b))
    equal = {k: bool(torch.equal(a[k], b[k])) for k in keys if k in a and k in b}
    maxdiff = 0.0
    for key in keys:
        if key in a and key in b:
            maxdiff = max(maxdiff, float((a[key] - b[key]).abs().max()))
    # The .pt container embeds the output file name in every zip entry
    # (`<stem>/data/0`, …), so two files written to different names can never be
    # byte-identical.  Compare the payload entries by suffix instead: that is the
    # archive's actual content (pickle + tensor bytes).
    za, zb = zipfile.ZipFile(before), zipfile.ZipFile(after)
    na = {i.filename: i for i in za.infolist()}
    nb = {i.filename: i for i in zb.infolist()}
    sa = {name.split("/", 1)[1] for name in na}
    sb = {name.split("/", 1)[1] for name in nb}
    payloads = {}
    for suffix in sorted(sa & sb):
        da = za.read([n for n in na if n.split("/", 1)[1] == suffix][0])
        db = zb.read([n for n in nb if n.split("/", 1)[1] == suffix][0])
        payloads[suffix] = {"before_bytes": len(da), "after_bytes": len(db),
                            "identical": da == db}
    return {"before": str(before), "after": str(after),
            "sha256_before": sha(before), "sha256_after": sha(after),
            "bytes_identical": sha(before) == sha(after),
            "container_note": "the zip entry names embed the output file name "
                              "(<stem>/data/0 …), so container bytes differ iff the "
                              "two files were written under different names; the "
                              "payload comparison below is the content check",
            "payload_entries": payloads,
            "payloads_identical": bool(payloads) and all(
                v["identical"] for v in payloads.values()),
            "tensors": len(keys), "tensors_equal": sum(equal.values()),
            "all_equal": bool(equal) and all(equal.values()),
            "max_abs_diff": maxdiff,
            "per_tensor_equal": equal}


def done_line(label: str) -> dict | None:
    log = WORK / "logs" / f"{label}.log"
    if not log.is_file():
        return None
    for line in reversed(log.read_text(encoding="utf-8").splitlines()):
        match = DONE_RE.search(line)
        if match:
            body = match.group("body")
            return {token.split("=")[0]: token.split("=", 1)[1]
                    for token in body.split() if "=" in token}
    return None


def main() -> int:
    pairs = {}
    for learner in ("frozen", "repair"):
        before_rows = read_jsonl(WORK / "ab" / f"ab_before_{learner}.jsonl")
        after_rows = read_jsonl(WORK / "ab" / f"ab_after_{learner}.jsonl")
        pairs[learner] = {
            "learner": learner,
            "command": ("--learner <learner> --mode train --seeds 13,14 "
                        "--policy-seed 0 --episodes 60 --decisions 300"),
            "records": compare_records(before_rows, after_rows),
            "checkpoint": compare_ckpt(WORK / "ab" / f"ab_before_{learner}.pt",
                                       WORK / "ab" / f"ab_after_{learner}.pt"),
            "done_before": done_line(f"ab-before-{learner}"),
            "done_after": done_line(f"ab-after-{learner}"),
        }
        pairs[learner]["done_equal"] = (pairs[learner]["done_before"]
                                        == pairs[learner]["done_after"])
        pairs[learner]["verdict"] = (
            "PASS" if (pairs[learner]["records"]["all_identical"]
                       and pairs[learner]["checkpoint"]["all_equal"]
                       and pairs[learner]["checkpoint"]["payloads_identical"]
                       and pairs[learner]["done_equal"]) else "FAIL")

    ab_tsv = (WORK / "ab.tsv")
    runs = []
    if ab_tsv.is_file():
        for line in ab_tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 6:
                runs.append({"label": parts[0], "runner": parts[1],
                             "rc": int(parts[2]), "wall_s": float(parts[3]),
                             "runner_sha256": parts[4], "args": parts[5]})
    payload = {
        "schema": "v440-term-ab/1",
        "requirement": "v4.4.0 must not move the frozen or the repair path: the "
                       "pre-change file and the post-change file, on the same "
                       "60-episode command, must produce identical episode records "
                       "(timing fields excepted) and identical weights",
        "runner_before": str(WORK / "before_run" / "v432_fork_arm.py"),
        "runner_before_sha256": sha(WORK / "before_run" / "v432_fork_arm.py"),
        "runner_after": str(REPO / "tools" / "rl" / "v432_fork_arm.py"),
        "runner_after_sha256": sha(REPO / "tools" / "rl" / "v432_fork_arm.py"),
        "runs": runs,
        "pairs": pairs,
        "verdict": ("PASS" if all(p["verdict"] == "PASS"
                                  for p in pairs.values()) else "FAIL"),
    }
    path = WORK / "ab_compare.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    for learner, info in pairs.items():
        rec = info["records"]
        ck = info["checkpoint"]
        print(f"{learner}: records identical {rec['identical_ignoring_timing']}"
              f"/{rec['records_compared']} (timings + engine pid normalised), "
              f"triples {rec['triple_identical']}/{rec['records_compared']}, "
              f"ckpt tensors {ck['tensors_equal']}/{ck['tensors']} "
              f"maxdiff={ck['max_abs_diff']} payloads_identical="
              f"{ck['payloads_identical']} -> {info['verdict']}")
    print(f"overall {payload['verdict']} -> {path}")
    return 0 if payload["verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
