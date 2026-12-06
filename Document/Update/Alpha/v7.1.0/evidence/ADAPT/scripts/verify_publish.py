#!/usr/bin/env python3
"""Verify the published evidence is byte-identical to what the run produced.

Reads the pair list below (published name -> source path under .tmp_v710_adapt)
and re-hashes both sides.  Exit 0 only if every pair matches.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v710_adapt"
EVID = REPO / "Document/Update/Alpha/v7.1.0/evidence/ADAPT"

PAIRS = []
for seed in (0, 1, 2):
    PAIRS += [
        (f"eval_zero_seed{seed}.jsonl", WORK / "zero" / f"eval_zero_seed{seed}.jsonl"),
        (f"eval_zero_seed{seed}.summary.json",
         WORK / "zero" / f"eval_zero_seed{seed}.summary.json"),
        (f"adapt_seed{seed}.jsonl", WORK / "adapt" / f"adapt_seed{seed}.jsonl"),
        (f"adapt_seed{seed}.summary.json",
         WORK / "adapt" / f"adapt_seed{seed}.summary.json"),
        (f"eval_post_seed{seed}.jsonl", WORK / "post" / f"eval_post_seed{seed}.jsonl"),
        (f"eval_post_seed{seed}.summary.json",
         WORK / "post" / f"eval_post_seed{seed}.summary.json"),
        (f"repro_zero_seed{seed}.jsonl",
         WORK / "repro" / f"eval_zero_seed{seed}.jsonl"),
        (f"control_postfrozen_seed{seed}.jsonl",
         WORK / "control" / f"eval_postfrozen_seed{seed}.jsonl"),
    ]
PAIRS += [
    ("diagnostics.json", WORK / "diagnostics.json"),
    ("control_checks.json", WORK / "control_checks.json"),
    ("ckpt_assertions.json", WORK / "ckpt_assertions.json"),
    ("ckpt_manifest.json", WORK / "ckpt_manifest.json"),
    ("audio_audit.json", WORK / "audio_audit.json"),
    ("process_residue.json", WORK / "process_residue.json"),
    ("selftest_update.json", WORK / "selftest_update.json"),
    ("fidelity_d3.json", WORK / "fidelity_d3.json"),
    ("commands.tsv", WORK / "commands.tsv"),
]


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    rows = []
    ok = True
    for name, source in PAIRS:
        published = EVID / name
        if not published.is_file() or not source.is_file():
            rows.append({"file": name, "match": False,
                         "error": "missing on one side"})
            ok = False
            continue
        left, right = sha256(published), sha256(source)
        rows.append({"file": name, "match": left == right,
                     "sha256": left, "bytes": published.stat().st_size})
        ok = ok and left == right
    payload = {"schema": "v710-adapt-publish-verification/1",
               "evidence_dir": str(EVID), "source_dir": str(WORK),
               "files_checked": len(rows), "all_match": bool(ok), "files": rows}
    (WORK / "publish_verification.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{'OK ' if row['match'] else 'BAD'} {row['file']} {row.get('sha256','')}")
    print(f"all_match={ok} files={len(rows)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
