#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — collect the facts that RUN.md quotes (read-only)."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v700_cf"


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: pathlib.Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip())


facts = {"files": {}, "commands": [], "gates": {}}
for frames in (1, 2, 4):
    for seed in (0, 1, 2):
        path = WORK / "eval" / f"eval_frames{frames}_seed{seed}.jsonl"
        facts["files"][path.name] = {"sha256": sha(path),
                                     "bytes": path.stat().st_size,
                                     "rows": rows(path)}
for name in ("ab/v432_before.jsonl", "ab/v432_after.jsonl",
             "ab/v450_before.jsonl", "ab/v450_after.jsonl",
             "ab_compare.json", "ckpt_assertions.json", "diagnostics.json",
             "fidelity_d3.json", "audio_audit.json", "ab_vs_v450_evidence.json"):
    path = WORK / name
    facts["files"][name] = {"sha256": sha(path), "bytes": path.stat().st_size,
                            **({"rows": rows(path)} if path.suffix == ".jsonl" else {})}
for line in (WORK / "commands.tsv").read_text(encoding="utf-8").splitlines()[1:]:
    parts = line.split("\t")
    if len(parts) >= 3:
        facts["commands"].append({"label": parts[0], "rc": parts[1],
                                  "wall_s": parts[2]})
prereg = REPO / "Document/Update/Alpha/v7.0.0/PREREGISTRATION_CTRLFREQ_001.md"
facts["prereg"] = {"sha256": sha(prereg), "bytes": prereg.stat().st_size}
facts["runners"] = {
    "v432_before": sha(WORK / "py" / "v432_fork_arm.py.orig"),
    "v432_after": sha(REPO / "tools/rl/v432_fork_arm.py"),
    "v432_before_bytes": (WORK / "py" / "v432_fork_arm.py.orig").stat().st_size,
    "v432_after_bytes": (REPO / "tools/rl/v432_fork_arm.py").stat().st_size,
    "v450_before": sha(WORK / "py" / "v450_cf_label.py.orig"),
    "v450_after": sha(REPO / "tools/rl/v450_cf_label.py"),
    "v450_before_bytes": (WORK / "py" / "v450_cf_label.py.orig").stat().st_size,
    "v450_after_bytes": (REPO / "tools/rl/v450_cf_label.py").stat().st_size,
}
engine = pathlib.Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern")
facts["engine"] = {"path": str(engine), "sha256": sha(engine),
                   "bytes": engine.stat().st_size}
ab = json.loads((WORK / "ab_compare.json").read_text(encoding="utf-8"))
facts["ab"] = {"s_ab": ab["s_ab"], "arms": [
    {"label": arm["label"], "rows": arm["rows_compared"],
     "identical": arm["rows_identical"],
     "before_sha256": arm["before"]["sha256"],
     "after_sha256": arm["after"]["sha256"]} for arm in ab["arms"]]}
hist = json.loads((WORK / "ab_vs_v450_evidence.json").read_text(encoding="utf-8"))
facts["historical"] = {"rows_compared": hist["rows_compared"],
                       "rows_mismatched": hist["rows_mismatched"],
                       "all_identical": hist["all_identical"],
                       "windows": hist["scope"]["windows_compared"],
                       "historical_sha256": hist["historical"]["sha256"],
                       "by_window": hist["scope"]["matched_by_window_all_windows"]}
residue = subprocess.run(["bash", "-lc",
                          "ps -eo args | grep th08-modern | grep -v grep | "
                          "grep -c -- --data-dir .tmp_v700_cf || true"],
                         capture_output=True, text=True).stdout.strip()
facts["engine_processes_with_own_data_dir"] = residue
facts["python"] = subprocess.run(
    ["/root/v400-venv/bin/python", "-c",
     "import sys, torch, numpy; print(sys.version.split()[0], torch.__version__, numpy.__version__)"],
    capture_output=True, text=True).stdout.strip()
print(json.dumps(facts, indent=1, ensure_ascii=False))
