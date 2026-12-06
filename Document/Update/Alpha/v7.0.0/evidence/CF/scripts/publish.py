#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — publish the evidence directory and its manifest.

Copies the raw artefacts of this round into
``Document/Update/Alpha/v7.0.0/evidence/CF/`` (never overwriting an older
version's evidence), verifies every copy's sha256 against its source, and writes
``manifest.json`` over the published files.

RUN.md and runner.diff are produced before this script runs; the manifest hashes
them like any other artefact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
import time

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")

COPY = [
    ("eval/eval_frames1_seed0.jsonl", "eval_frames1_seed0.jsonl"),
    ("eval/eval_frames1_seed1.jsonl", "eval_frames1_seed1.jsonl"),
    ("eval/eval_frames1_seed2.jsonl", "eval_frames1_seed2.jsonl"),
    ("eval/eval_frames2_seed0.jsonl", "eval_frames2_seed0.jsonl"),
    ("eval/eval_frames2_seed1.jsonl", "eval_frames2_seed1.jsonl"),
    ("eval/eval_frames2_seed2.jsonl", "eval_frames2_seed2.jsonl"),
    ("eval/eval_frames4_seed0.jsonl", "eval_frames4_seed0.jsonl"),
    ("eval/eval_frames4_seed1.jsonl", "eval_frames4_seed1.jsonl"),
    ("eval/eval_frames4_seed2.jsonl", "eval_frames4_seed2.jsonl"),
    ("ab/v432_before.jsonl", "ab_v432_before.jsonl"),
    ("ab/v432_after.jsonl", "ab_v432_after.jsonl"),
    ("ab/v450_before.jsonl", "ab_v450_before.jsonl"),
    ("ab/v450_after.jsonl", "ab_v450_after.jsonl"),
    ("ab_compare.json", "ab_compare.json"),
    ("ckpt_assertions.json", "ckpt_assertions.json"),
    ("diagnostics.json", "diagnostics.json"),
    ("fidelity_d3.json", "fidelity_d3.json"),
    ("audio_audit.json", "audio_audit.json"),
    ("commands.tsv", "commands.tsv"),
    ("py/v432.diff", "runner_v432.diff"),
    ("py/v450.diff", "runner_v450.diff"),
    ("eval_frames2_vs_v450_evidence.json", "eval_frames2_vs_v450_evidence.json"),
    # the harness and the analysis scripts, so the round can be re-run
    ("exec.sh", "scripts/exec.sh"),
    ("py/assertions.py", "scripts/assertions.py"),
    ("py/ab_compare.py", "scripts/ab_compare.py"),
    ("py/ab_vs_v450_evidence.py", "scripts/ab_vs_v450_evidence.py"),
    ("py/merge_hist.py", "scripts/merge_hist.py"),
    ("py/diagnostics.py", "scripts/diagnostics.py"),
    ("py/tables.py", "scripts/tables.py"),
    ("py/make_diff.sh", "scripts/make_diff.sh"),
    ("py/collect_facts.py", "scripts/collect_facts.py"),
    ("py/verify_publish.py", "scripts/verify_publish.py"),
    ("py/publish.py", "scripts/publish.py"),
]


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows_in(path: pathlib.Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=str(REPO / ".tmp_v700_cf"))
    parser.add_argument("--out-dir", default=str(
        REPO / "Document" / "Update" / "Alpha" / "v7.0.0" / "evidence" / "CF"))
    args = parser.parse_args(argv)

    work = pathlib.Path(args.work_dir)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    problems: list = []
    files: list = []
    for source_rel, name in COPY:
        source = work / source_rel
        if not source.is_file():
            problems.append(f"missing source {source}")
            continue
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_sha = sha256_file(source)
        target_sha = sha256_file(target)
        if source_sha != target_sha:
            problems.append(f"copy mismatch {name}")
        entry = {"name": name, "sha256": target_sha,
                 "bytes": target.stat().st_size, "source": source_rel}
        if target.suffix == ".jsonl":
            entry["rows"] = rows_in(target)
        files.append(entry)

    # ---- the nine per-cell eval summaries, merged into one small file ----
    summaries = {}
    for frames in (1, 2, 4):
        for seed in (0, 1, 2):
            path = work / "eval" / f"eval_frames{frames}_seed{seed}.summary.json"
            if path.is_file():
                summaries[f"frames{frames}_seed{seed}"] = json.loads(
                    path.read_text(encoding="utf-8"))
    merged = out / "eval_summaries.json"
    merged.write_text(json.dumps(summaries, indent=1, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    files.append({"name": merged.name, "sha256": sha256_file(merged),
                  "bytes": merged.stat().st_size,
                  "source": "eval/*.summary.json (9 files, merged)",
                  "cells": len(summaries)})

    # ---- RUN.md and the combined runner.diff are authored by hand ----
    run_md = out / "RUN.md"
    if run_md.is_file():
        files.append({"name": run_md.name, "sha256": sha256_file(run_md),
                      "bytes": run_md.stat().st_size, "source": "authored"})
    else:
        problems.append("RUN.md is missing")

    runner_diff = out / "runner.diff"
    if runner_diff.is_file():
        files.append({"name": runner_diff.name, "sha256": sha256_file(runner_diff),
                      "bytes": runner_diff.stat().st_size,
                      "source": "runner_v432.diff + runner_v450.diff (concatenated)"})
    else:
        problems.append("runner.diff is missing")

    assertions = json.loads((out / "ckpt_assertions.json").read_text(encoding="utf-8"))
    ab = json.loads((out / "ab_compare.json").read_text(encoding="utf-8"))
    diag = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
    fidelity = json.loads((out / "fidelity_d3.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "audio_audit.json").read_text(encoding="utf-8"))
    prereg = REPO / "Document" / "Update" / "Alpha" / "v7.0.0" / \
        "PREREGISTRATION_CTRLFREQ_001.md"

    manifest = {
        "schema": "v700-cf-manifest/1",
        "round": "v7.0.0 CTRLFREQ-001 — control frequency (frames per decision) "
                 "1 / 2 / 4, single factor, frozen v4.5.0 S checkpoints, zero training",
        "producer": ".tmp_v700_cf/py/publish.py",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": {"path": str(prereg.relative_to(REPO)),
                   "sha256": sha256_file(prereg),
                   "bytes": prereg.stat().st_size,
                   "status": "FROZEN"},
        "files": files,
        "file_count": len(files),
        "gates": {
            "d3_fidelity": {"all_pass": fidelity.get("all_pass"),
                            "assertions": {name: info.get("passed") for name, info
                                           in (fidelity.get("assertions") or {}).items()},
                            "r24_matched": ((fidelity.get("assertions") or {}).get(
                                "4_r24_18_constants") or {}).get("matched"),
                            "prefix_checks": (fidelity.get("prefix") or {}).get("hash_checks"),
                            "prefix_mismatches": (fidelity.get("prefix") or {}).get("hash_mismatches")},
            "s_ab": {"verdict": ab.get("s_ab"),
                     "all_arms_identical": ab.get("all_arms_identical"),
                     "arms": [{"label": arm["label"],
                               "rows_compared": arm["rows_compared"],
                               "rows_identical": arm["rows_identical"],
                               "normalised_away": arm["normalised_away"]["by_key"]}
                              for arm in ab.get("arms", [])]},
            "ckpt_assertions": {"all_pass": assertions.get("all_pass"),
                                "checkpoints": {seed: row["match"] for seed, row
                                                in assertions["checkpoints"].items()},
                                "engine": assertions["engine"]["match"]},
            "audio": {"all_muted": audit.get("all_muted"),
                      "counts": audit.get("counts")},
        },
        "runners": {
            "v432_fork_arm.py": {
                "before": assertions["runners"]["before"]["v432_fork_arm.py"]["sha256"],
                "after": assertions["runners"]["after"]["v432_fork_arm.py"]["sha256"]},
            "v450_cf_label.py": {
                "before": assertions["runners"]["before"]["v450_cf_label.py"]["sha256"],
                "after": assertions["runners"]["after"]["v450_cf_label.py"]["sha256"]},
            "flag": "--decision-frames, type=int, default 2 (DECISION_FRAMES)",
        },
        "checkpoints": {seed: row["sha256"] for seed, row
                        in assertions["checkpoints"].items()},
        "engine": {"path": assertions["engine"]["path"],
                   "sha256": assertions["engine"]["sha256"]},
        "budget": diag["budget"],
        "counts": {
            "episode_records": sum(entry.get("rows", 0) for entry in files
                                   if entry["name"].startswith("eval_frames")),
            "eval_cells": len([entry for entry in files
                               if entry["name"].startswith("eval_frames")]),
            "ab_rows_compared": sum(arm["rows_compared"]
                                    for arm in ab.get("arms", [])),
        },
        "no_statistics": diag["note"],
        "problems": problems,
        "ok": not problems,
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[publish] files={len(files)} problems={len(problems)} -> {out}")
    for problem in problems:
        print(f"  PROBLEM: {problem}")
    return 0 if not problems else 3


if __name__ == "__main__":
    sys.exit(main())
