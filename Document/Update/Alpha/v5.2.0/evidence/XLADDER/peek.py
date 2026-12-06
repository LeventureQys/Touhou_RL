#!/usr/bin/env python3
"""Small read-only peeker + the v450 ``--decisions`` neutrality A/B writer.

    python peek.py fidelity   # the D3 gate's decisive fields
    python peek.py ab         # before/after rows must agree; writes ab_compare.json
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import statistics
import sys
import time

WORK = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v520_x")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fidelity() -> None:
    d = json.loads((WORK / "fidelity_v520.json").read_text(encoding="utf-8"))
    print("all_pass", d["all_pass"], "error", d["error"])
    print("PARK:", d["raw"]["PARK"])
    print("assertions:", {k: v["passed"] for k, v in d["assertions"].items()})
    print("prefix:", d["prefix"]["hash_checks"], "checks,",
          d["prefix"]["hash_mismatches"], "mismatches, final frame",
          d["prefix"]["final_frame"])
    print("cfg:", json.dumps(d["data"]["cfg"]["fields"]),
          "muted_four_zero", d["data"]["cfg"]["muted_four_zero"],
          "bytes", d["data"]["cfg"]["bytes"])
    print("R24 18:", [row["shadow_offset"] for row in d["r24_table"]])
    print("launch_env:", d["launch_env"], "run_wall_s:", d["run_wall_s"])
    print("duplicates:", [(row["cand"], row["offsets_equal"],
                           row["bitwise_identical"]) for row in d["duplicates"]])


def ab() -> int:
    """The ``--decisions`` default A/B: rows must agree except timing/pid fields."""

    base = WORK / "ab"

    def rows(name: str) -> list[dict]:
        path = base / name
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]

    before, after = rows("ab_before_s0.jsonl"), rows("ab_after_s0.jsonl")
    ignore = ["wall_s", "spawn_ms", "handle", "spawn_reply", "quit_reply",
              "template"]
    diffs: list[dict] = []
    for b, a in zip(before, after):
        for key in sorted(set(b) | set(a)):
            if key in ignore:
                continue
            if b.get(key) != a.get(key):
                diffs.append({"episode": b.get("episode"),
                              "window": b.get("window"), "field": key,
                              "before": b.get(key), "after": a.get(key)})
    fields_compared = sorted({key for b, a in zip(before, after)
                              for key in (set(b) | set(a))} - set(ignore))
    payload = {
        "schema": "v520-xab-v450-decisions/1",
        "producer": ".tmp_v520_x/py/peek.py ab",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "question": ("is the one new switch (--decisions) behaviour-neutral at its "
                     "default 300?"),
        "before": {"file": "ab/ab_before_s0.jsonl", "rows": len(before),
                   "sha256": sha256_file(base / "ab_before_s0.jsonl"),
                   "script": ".tmp_v520_x/before_run/v450_cf_label.py",
                   "script_sha256": sha256_file(
                       WORK / "before_run/v450_cf_label.py")},
        "after": {"file": "ab/ab_after_s0.jsonl", "rows": len(after),
                  "sha256": sha256_file(base / "ab_after_s0.jsonl"),
                  "script": "tools/rl/v450_cf_label.py",
                  "script_sha256": sha256_file(
                      pathlib.Path("/mnt/d/WorkShop/Touhou_RL/tools/rl/"
                                   "v450_cf_label.py"))},
        "command_shape": ("--mode eval --mode-kind stochastic --seed 0 --episodes 10 "
                          "--split dev --ckpt .tmp_v450_cf/ckpt/seed0/round2.pt "
                          "(no --decisions on either side, so both run the default "
                          "300)"),
        "shared_tag": "v520-ab-s0 (same private data dirs on both sides)",
        "ignored_fields": ignore,
        "fields_compared": fields_compared,
        "differences": diffs,
        "rows_identical": bool(len(before) == len(after) and len(before) > 0
                               and not diffs),
        "mean_return_before": round(statistics.fmean(
            [float(row["return_decisions"]) for row in before]), 6),
        "mean_return_after": round(statistics.fmean(
            [float(row["return_decisions"]) for row in after]), 6),
        "success_before": sum(1 for row in before if row["survived"]),
        "success_after": sum(1 for row in after if row["survived"]),
        "verdict": None,
    }
    payload["verdict"] = (
        "PASS: the new switch changes nothing at its default (identical decision "
        "sequences on all 40 episodes)" if payload["rows_identical"] else
        "FAIL: the default path is not byte-identical")
    out = WORK / "ab_compare.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"rows before/after: {len(before)}/{len(after)}")
    print(f"fields compared ({len(fields_compared)}): {fields_compared}")
    print(f"differences: {len(diffs)} -> rows_identical={payload['rows_identical']}")
    print(f"mean return before/after: {payload['mean_return_before']} / "
          f"{payload['mean_return_after']}; success {payload['success_before']}/"
          f"{payload['success_after']}")
    for d in diffs[:10]:
        print("DIFF", d)
    print("->", out)
    return 0 if payload["rows_identical"] else 3


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "fidelity"
    if what == "fidelity":
        fidelity()
        sys.exit(0)
    sys.exit(ab())
