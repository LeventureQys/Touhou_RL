#!/usr/bin/env python3
"""v5.1.0 LADDER-001 — publish the round's artefacts to
``Document/Update/Alpha/v5.1.0/evidence/LADDER/`` and write ``manifest.json``.

Copies **new** files only: nothing that already exists in an earlier version
directory is read-modified or overwritten, and no ``.tmp_*`` asset is moved (the
sources stay where they were produced; the published copies are byte-identical).

    /root/v400-venv/bin/python .tmp_v510_ladder/publish.py [--dry-run]
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys
import time

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v510_ladder"
DEST = REPO / "Document/Update/Alpha/v5.1.0/evidence/LADDER"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"

# (source name under .tmp_v510_ladder, kind, note)
FILES = [
    ("cfair_1200.jsonl", "data",
     "C-fair, 4 dev windows x 300 episodes = 1,200 episodes, 1,200-frame cap "
     "(600 decisions), --decisions 600"),
    ("constants_1200.json", "data",
     "18 candidates x 8 windows = 144 cells at 1,200 frames, deployable/oracle/"
     "determinism-vs-600-frame"),
    ("constants_train.jsonl", "data",
     "the 72 train-window constant cells (raw JSONL behind constants_1200.json)"),
    ("constants_dev.jsonl", "data",
     "the 72 dev-window constant cells (raw JSONL behind constants_1200.json)"),
    ("fidelity_v510.json", "gate",
     "D3 fidelity gate: 5/5 assertions, PARK frame=8663, R24 18/18"),
    ("diagnostics.json", "analysis",
     "offline diagnostics: C-fair, constants, 600-frame reference, stop conditions"),
    ("RUN.md", "doc", "the round's run record (generated from these artefacts)"),
    ("commands.tsv", "provenance", "label / exit code / wall clock / argv of each command"),
    ("preflight.json", "provenance", "runner+engine sha256, data source, environment"),
    ("audio_cfg_audit_self.json", "compliance",
     "AGENTS.md §9.3 self-audit over .tmp_v510_ladder only"),
    ("status.txt", "compliance", "process snapshot at the end: th08-modern_mine = 0"),
    ("status_first.txt", "compliance",
     "process snapshot taken while the round was running (all 14 th08-modern were "
     "another agent's .tmp_v500_reg evaluation; mine = 0)"),
    ("exec.sh", "code", "execution harness (also holds the unrun `cfair-n <n>` branch)"),
    ("status.sh", "code", "process snapshot script"),
    ("preflight.py", "code", "preflight script"),
    ("build_constants.py", "code", "builds constants_1200.json from the two JSONLs"),
    ("diagnostics.py", "code", "builds diagnostics.json"),
    ("audit_audio_self.py", "code", "audio self-audit (reuses v431 decode, no main())"),
    ("publish.py", "code", "this publisher"),
    ("make_run_md.py", "code", "generates RUN.md"),
]

NOT_PRODUCED = [
    ("train_seed0.jsonl", "S-floor: prereg §2.3 stops the ladder run before step 4 "
                          "(training) because C-fair has 0 successes at 1,200 frames"),
    ("train_seed1.jsonl", "S-floor: training not run (see train_seed0.jsonl)"),
    ("train_seed2.jsonl", "S-floor: training not run (see train_seed0.jsonl)"),
    ("eval_armA_seed0.jsonl", "S-floor: dev evaluation not run (step 5 follows step 4)"),
    ("eval_armA_seed1.jsonl", "S-floor: dev evaluation not run"),
    ("eval_armA_seed2.jsonl", "S-floor: dev evaluation not run"),
    ("ladder_seed0.pt", "S-floor: no policy was trained, so there is no checkpoint"),
    ("ladder_seed1.pt", "S-floor: no checkpoint"),
    ("ladder_seed2.pt", "S-floor: no checkpoint"),
]


def sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in argv
    DEST.mkdir(parents=True, exist_ok=True)

    published = []
    for name, kind, note in FILES:
        src = WORK / name
        if not src.is_file():
            raise SystemExit(f"missing source artefact: {src}")
        dst = DEST / name
        digest = sha(src)
        if not dry:
            shutil.copy2(src, dst)
        if dst.exists() and sha(dst) != digest:
            raise SystemExit(f"publish changed bytes for {name}")
        published.append({"path": name, "kind": kind, "note": note,
                          "source": str(src), "sha256": digest,
                          "bytes": src.stat().st_size})

    manifest = {
        "schema": "v510-ladder-manifest/1",
        "prereg": "Document/Update/Alpha/v5.1.0/PREREGISTRATION_LADDER_001.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "segment": {"decisions": 600, "frames": 1200, "seconds": 20.0,
                    "start_frame": 8663},
        "runner": {"path": "tools/rl/v432_fork_arm.py", "sha256": sha(RUNNER),
                   "modified_this_round": False},
        "engine": {"sha256": json.loads((WORK / "preflight.json").read_text(
            encoding="utf-8"))["engine"]["sha256"]},
        "verdict": {
            "d3_fidelity_gate": "PASS (5/5, PARK frame=8663, R24 18/18)",
            "cfair_1200_frames": "0/1200",
            "s_floor": "TRIGGERED (prereg §2.3)",
            "stopped_before": ["train 3x4000", "eval 3x1200"],
            "training_episodes_produced": 0,
            "checkpoints_produced": 0,
        },
        "files": published,
        "not_produced": [{"path": name, "reason": reason}
                         for name, reason in NOT_PRODUCED],
        "checkpoints": [],
        "counts": {"cfair_episodes": 1200, "constant_cells": 144,
                   "train_episodes": 0, "dev_episodes": 0},
    }
    out = DEST / "manifest.json"
    if not dry:
        out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    print(f"published {len(published)} files -> {DEST}"
          f"{' (dry run)' if dry else ''}")
    for row in published:
        print(f"  {row['sha256']}  {row['bytes']:>9}  {row['path']}")
    if not dry:
        print(f"  manifest.json -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
