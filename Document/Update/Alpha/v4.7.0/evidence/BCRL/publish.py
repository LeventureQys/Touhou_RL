#!/usr/bin/env python3
"""Publish the v4.7.0 BCRL-001 artifacts and write ``manifest.json``.

Copies this round's artifacts from ``.tmp_v470_bcrl/`` into
``Document/Update/Alpha/v4.7.0/evidence/BCRL/`` (the only published tree this
round is allowed to write) and records a sha256 for every published file.

Run order:
  1. ``diagnostics.py``     -> diagnostics.json
  2. ``publish.py --copy``  -> copy raw artifacts (no manifest yet)
  3. ``make_run_md.py``     -> RUN.md (reads the published tree for its own table)
  4. ``publish.py --manifest`` -> manifest.json (now includes RUN.md's sha256)

``manifest.json`` does not contain its own sha256 (it cannot).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys
import time
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
TMP = REPO / ".tmp_v470_bcrl"
OUTDIR = REPO / "Document" / "Update" / "Alpha" / "v4.7.0" / "evidence" / "BCRL"

# (source relative to .tmp_v470_bcrl, published name)
COPY = [
    ("train_seed0.jsonl", "train_seed0.jsonl"),
    ("train_seed1.jsonl", "train_seed1.jsonl"),
    ("train_seed2.jsonl", "train_seed2.jsonl"),
    ("eval_armA_seed0.jsonl", "eval_armA_seed0.jsonl"),
    ("eval_armA_seed1.jsonl", "eval_armA_seed1.jsonl"),
    ("eval_armA_seed2.jsonl", "eval_armA_seed2.jsonl"),
    ("zerostep_eval_seed0.jsonl", "zerostep_eval_seed0.jsonl"),
    ("zerostep_eval_seed1.jsonl", "zerostep_eval_seed1.jsonl"),
    ("zerostep_eval_seed2.jsonl", "zerostep_eval_seed2.jsonl"),
    ("detcheck_seed1_w17.jsonl", "detcheck_seed1_w17.jsonl"),
    ("detcheck_compare.json", "detcheck_compare.json"),
    ("init_assertions.json", "init_assertions.json"),
    ("diagnostics.json", "diagnostics.json"),
    ("fidelity_v470.json", "fidelity_v470.json"),
    ("audio_cfg_audit_self.json", "audio_cfg_audit_self.json"),
    ("commands.tsv", "commands.tsv"),
    ("final_status.txt", "final_status.txt"),
    ("v470_init_assert.py", "v470_init_assert.py"),
    ("diagnostics.py", "diagnostics.py"),
    ("make_run_md.py", "make_run_md.py"),
    ("audit_audio_self.py", "audit_audio_self.py"),
    ("make_negctl.py", "make_negctl.py"),
    ("publish.py", "publish.py"),
    ("exec.sh", "exec.sh"),
    ("run_train_all.sh", "run_train_all.sh"),
    ("run_eval_all.sh", "run_eval_all.sh"),
    ("run_e2e_init.sh", "run_e2e_init.sh"),
    ("run_negctl.sh", "run_negctl.sh"),
    ("run_controls.sh", "run_controls.sh"),
    ("check_ckpt_chain.sh", "check_ckpt_chain.sh"),
    ("compare_det.py", "compare_det.py"),
    ("verify_run_md.py", "verify_run_md.py"),
    ("progress.sh", "progress.sh"),
    ("negctl_logs.txt", "negctl_logs.txt"),
]

CKPT_NOTE = (
    "checkpoints stay in .tmp_v470_bcrl/ per prereg §4 and are registered by "
    "sha256 in RUN.md §9 / this manifest's `checkpoints_in_tmp`"
)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def do_copy() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for source_name, published_name in COPY:
        source = TMP / source_name
        if not source.is_file():
            missing.append(source_name)
            continue
        shutil.copy2(source, OUTDIR / published_name)
        print(f"copied {source_name} -> {published_name} "
              f"({source.stat().st_size} bytes)")
    if missing:
        print(f"MISSING sources: {missing}")
        return 7
    return 0


def do_manifest() -> int:
    files: dict[str, Any] = {}
    for path in sorted(OUTDIR.iterdir()):
        if not path.is_file() or path.name == "manifest.json":
            continue
        files[path.name] = {"sha256": sha256_file(path),
                            "bytes": path.stat().st_size}
    checkpoints = {}
    for path in sorted(TMP.glob("bcrl_seed*.pt")) + sorted(
            (TMP / "e2e_init").glob("ep0_seed*.pt")):
        checkpoints[str(path.relative_to(REPO))] = {
            "sha256": sha256_file(path), "bytes": path.stat().st_size}
    loaded = {}
    for seed in range(3):
        path = REPO / ".tmp_v450_cf" / "ckpt" / f"seed{seed}" / "round2.pt"
        loaded[f"seed{seed}/round2.pt"] = {
            "path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size, "read_only": True,
            "origin": "v4.5.0 CF supervision (round2)"}
    payload = {
        "schema": "v470-bcrl-manifest/1",
        "round": "v4.7.0 BCRL-001",
        "prereg": ("Document/Update/Alpha/v4.7.0/"
                   "PREREGISTRATION_BCRL_001.md"),
        "single_factor": "initialisation only: RL seed k starts from v4.5.0's "
                         "supervision checkpoint seed<k>/round2.pt; everything "
                         "else (terminal learner, lr 3e-3, 106->64->18, 18 "
                         "candidates, 300 decisions, windows 13-16 / 11,12,17,18, "
                         "frame 8663) is v4.4.0's",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "published_dir": str(OUTDIR.relative_to(REPO)),
        "files": files,
        "checkpoints_in_tmp": checkpoints,
        "checkpoint_note": CKPT_NOTE,
        "loaded_supervision_checkpoints": loaded,
        "runner": {
            "path": "tools/rl/v432_fork_arm.py",
            "sha256": sha256_file(REPO / "tools" / "rl" / "v432_fork_arm.py"),
            "modified_by_this_round": False,
            "note": "no runner edit and no new runner flag; the init-load "
                    "assertion is a standalone script that imports the runner "
                    "and calls its own make_arm()",
        },
        "engine": {
            "path": "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
            "sha256": "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6",
        },
        "no_inference": "raw counts and descriptive statistics only; no Fisher, "
                        "no permutation, no confidence interval, no P1..P4/S-* "
                        "verdict in this evidence tree",
    }
    out = OUTDIR / "manifest.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"wrote {out} ({len(files)} files, "
          f"{len(checkpoints)} checkpoints)")
    return 0


def main(argv: list[str]) -> int:
    if "--manifest" in argv:
        return do_manifest()
    return do_copy()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
