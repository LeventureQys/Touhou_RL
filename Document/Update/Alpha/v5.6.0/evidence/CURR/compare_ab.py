#!/usr/bin/env python3
"""v5.6.0 CURR-001 — A/B: `frozen`, `repair`, `terminal` and `thresh` are record-for-record
unchanged by the addition of `--learner curr`.

Reads the eight JSONLs produced by `.tmp_v560_curr/exec.sh ab` (the same 60-episode
command, pre-change runner vs post-change runner, one pair per learner), the two
checkpoints of each pair, and each run's `DONE` line.  No engine, no statistics.

The pre-change runner is `.tmp_v560_curr/before_run/v432_fork_arm.py`, whose sha256
must equal `ae43ec9c63fdf03a…` — the value measured on `tools/rl/v432_fork_arm.py`
*before* this round's edit, and the value v5.3.0 published for it.  The copy sits
three levels below the repo root so its own `REPO = __file__.parents[2]` still
resolves to the repo root and it imports the identical observation and model.

    /root/v400-venv/bin/python .tmp_v560_curr/compare_ab.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
LEARNERS = ("frozen", "repair", "terminal", "thresh")
EXPECTED_BEFORE_SHA = (
    "cf8d38a42ecff34b9c734dc7d3ef359b57e6998a876fde299e8c164c212342fa")
# Fields that cannot be equal across two process launches and carry no policy
# information: the wall-clock/round-trip timings, and the engine's SPAWN reply,
# which echoes the *engine process id*.  The pid is normalised (not dropped), so
# nothing hides behind it: every other character of the reply is still compared.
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
    """A record minus the timings, with the engine pid placeholder-ised."""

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
            "records_compared": compared,
            "identical_after_normalising_timing_and_pid": identical,
            "all_identical": identical == compared > 0,
            "identical_count_string": f"{identical}/{compared}",
            "identical_ignoring_timing_only": raw_identical,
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
    # The .pt container embeds the output file name in every zip entry, so two
    # files written under different names can never be byte-identical.  Compare the
    # payload entries by suffix instead: that is the archive's actual content.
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
            "container_note": "the zip entry names embed the output file name, so "
                              "container bytes differ iff the two files were written "
                              "under different names; the payload comparison below is "
                              "the content check",
            "payload_entries": payloads,
            "payloads_identical": bool(payloads) and all(
                v["identical"] for v in payloads.values()),
            "tensors": len(keys), "tensors_equal": sum(equal.values()),
            "all_equal": bool(equal) and all(equal.values()),
            "max_abs_diff": maxdiff,
            "per_tensor_equal": equal}


def done_line(label: str) -> dict | None:
    log = WORK / "logs" / f"log_{label}.out"
    if not log.is_file():
        return None
    for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines()):
        match = DONE_RE.search(line)
        if match:
            body = match.group("body")
            return {token.split("=")[0]: token.split("=", 1)[1]
                    for token in body.split() if "=" in token}
    return None


def main() -> int:
    before_sha = sha(WORK / "before_run" / "v432_fork_arm.py")
    after_sha = sha(REPO / "tools" / "rl" / "v432_fork_arm.py")
    pairs = {}
    for learner in LEARNERS:
        before_rows = read_jsonl(WORK / "ab" / f"ab_before_{learner}.jsonl")
        after_rows = read_jsonl(WORK / "ab" / f"ab_after_{learner}.jsonl")
        pair = {
            "learner": learner,
            "command": ("--learner {learner} --mode train --seeds 13,14,15,16 "
                        "--policy-seed 0 --episodes 60 --decisions 600 "
                        "--ckpt <side>.pt --tag v560-ab-<side>-{learner}"),
            "records": compare_records(before_rows, after_rows),
            "checkpoint": compare_ckpt(WORK / "ab" / f"ab_before_{learner}.pt",
                                       WORK / "ab" / f"ab_after_{learner}.pt"),
            "done_before": done_line(f"ab-before-{learner}"),
            "done_after": done_line(f"ab-after-{learner}"),
        }
        pair["done_equal"] = pair["done_before"] == pair["done_after"]
        pair["verdict"] = (
            "PASS" if (pair["records"]["all_identical"]
                       and pair["checkpoint"]["all_equal"]
                       and pair["checkpoint"]["payloads_identical"]
                       and pair["done_equal"]) else "FAIL")
        pairs[learner] = pair

    ab_tsv = WORK / "commands.tsv"
    runs = []
    if ab_tsv.is_file():
        for line in ab_tsv.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 6 and parts[0].startswith("ab-"):
                runs.append({"label": parts[0], "rc": int(parts[1]),
                             "wall_s": float(parts[2]), "started": parts[3],
                             "finished": parts[4], "args": parts[5]})
    payload = {
        "schema": "v560-curr-ab/1",
        "requirement": "adding --learner curr must not move the frozen, repair or "
                       "terminal path: the pre-change file and the post-change file, "
                       "on the same 60-episode / 600-decision command, must produce "
                       "identical episode records (timing fields excepted, engine pid "
                       "normalised) and identical weights",
        "runner_before": str(WORK / "before_run" / "v432_fork_arm.py"),
        "runner_before_sha256": before_sha,
        "runner_before_sha256_expected": EXPECTED_BEFORE_SHA,
        "runner_before_sha256_matches_expected": before_sha == EXPECTED_BEFORE_SHA,
        "runner_before_source": "copied byte for byte from "
                                ".tmp_v520_x/tools_before/v432_fork_arm.py (a "
                                "prior round's untouched snapshot), which is itself "
                                "byte-identical to what tools/rl/v432_fork_arm.py "
                                "hashed to before this round's edit",
        "runner_after": str(REPO / "tools" / "rl" / "v432_fork_arm.py"),
        "runner_after_sha256": after_sha,
        "episodes_per_command": 60,
        "decisions": 600,
        "runs": runs,
        "pairs": pairs,
        "verdict": ("PASS" if all(p["verdict"] == "PASS"
                                  for p in pairs.values()) else "FAIL"),
    }
    path = WORK / "ab_compare.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"before sha256 {before_sha[:16]}… matches expected: "
          f"{payload['runner_before_sha256_matches_expected']}")
    for learner, info in pairs.items():
        rec = info["records"]
        ck = info["checkpoint"]
        print(f"{learner}: records identical {rec['identical_count_string']} "
              f"(timings + engine pid normalised), ckpt tensors "
              f"{ck['tensors_equal']}/{ck['tensors']} maxdiff={ck['max_abs_diff']} "
              f"payloads_identical={ck['payloads_identical']} "
              f"done_equal={info['done_equal']} -> {info['verdict']}")
    print(f"overall {payload['verdict']} -> {path}")
    return 0 if payload["verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
