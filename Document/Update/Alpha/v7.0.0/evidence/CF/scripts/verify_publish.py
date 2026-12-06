#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — verify the published evidence against its manifest."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
OUT = REPO / "Document" / "Update" / "Alpha" / "v7.0.0" / "evidence" / "CF"


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
problems = []
checked = 0
for entry in manifest["files"]:
    path = OUT / entry["name"]
    if not path.is_file():
        problems.append(f"missing {entry['name']}")
        continue
    checked += 1
    got = sha256_file(path)
    if got != entry["sha256"]:
        problems.append(f"sha256 mismatch {entry['name']}: {got} != {entry['sha256']}")
    if path.stat().st_size != entry["bytes"]:
        problems.append(f"bytes mismatch {entry['name']}")
    if "rows" in entry:
        rows = sum(1 for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip())
        if rows != entry["rows"]:
            problems.append(f"rows mismatch {entry['name']}: {rows} != {entry['rows']}")

listed = {entry["name"] for entry in manifest["files"]} | {"manifest.json"}
on_disk = {str(path.relative_to(OUT)) for path in OUT.rglob("*") if path.is_file()}
unlisted = sorted(on_disk - listed)
missing_listing = sorted(listed - on_disk)
if unlisted:
    problems.append(f"files on disk but not in the manifest: {unlisted}")
if missing_listing:
    problems.append(f"files in the manifest but not on disk: {missing_listing}")

prereg = REPO / manifest["prereg"]["path"]
if sha256_file(prereg) != manifest["prereg"]["sha256"]:
    problems.append("prereg sha256 mismatch")

for name, digest in manifest["checkpoints"].items():
    path = REPO / ".tmp_v450_cf" / "ckpt" / f"seed{name}" / "round2.pt"
    if sha256_file(path) != digest:
        problems.append(f"ckpt seed{name} moved since publish")

runners = manifest["runners"]
for filename in ("v432_fork_arm.py", "v450_cf_label.py"):
    path = REPO / "tools" / "rl" / filename
    if sha256_file(path) != runners[filename]["after"]:
        problems.append(f"{filename} is not the published after-hash")

print(f"[verify] files_checked={checked} unlisted={len(unlisted)} "
      f"problems={len(problems)}")
for problem in problems:
    print(f"  PROBLEM: {problem}")
print(f"[verify] manifest gates: d3={manifest['gates']['d3_fidelity']['all_pass']} "
      f"s_ab={manifest['gates']['s_ab']['all_verdict'] if 'all_verdict' in manifest['gates']['s_ab'] else manifest['gates']['s_ab']['all_arms_identical']} "
      f"ckpt={manifest['gates']['ckpt_assertions']['all_pass']} "
      f"audio={manifest['gates']['audio']['all_muted']} "
      f"episodes={manifest['counts']['episode_records']}")
sys.exit(0 if not problems else 3)
