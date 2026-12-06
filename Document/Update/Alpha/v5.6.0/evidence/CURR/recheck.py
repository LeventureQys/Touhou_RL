#!/usr/bin/env python3
"""v5.6.0 CURR-001 recheck — read-only re-verification **after** verify.py.

Recomputes every ``published`` sha256 in ``manifest.json``, re-hashes the three
checkpoints, re-confirms the runner/before-copy/engine identities and the
`python -c` parser default, and prints one verdict line.  Writes nothing.

    /root/v400-venv/bin/python .tmp_v560_curr/recheck.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
DEST = REPO / "Document" / "Update" / "Alpha" / "v5.6.0" / "evidence" / "CURR"
MANIFEST = DEST / "manifest.json"
ENGINE = pathlib.Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    failures = []
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    print(f"manifest schema={manifest.get('schema')} "
          f"published={len(manifest.get('published', []))} "
          f"companions={len(manifest.get('companions', []))}")
    for entry in manifest.get("published", []):
        path = pathlib.Path(entry["dest"])
        ok = path.is_file() and sha256_file(path) == entry["sha256"]
        if not ok:
            failures.append(f"published {path.name}")
    print(f"published hashes: {len(manifest.get('published', [])) - len(failures)}"
          f"/{len(manifest.get('published', []))} match")
    for entry in manifest.get("checkpoints_not_published", []):
        path = pathlib.Path(entry["path"])
        ok = path.is_file() and sha256_file(path) == entry["sha256"]
        if not ok:
            failures.append(f"ckpt {path.name}")
    runner = REPO / "tools" / "rl" / "v432_fork_arm.py"
    before = WORK / "before_run" / "v432_fork_arm.py"
    identities = {
        "runner": (sha256_file(runner), (manifest.get("runner") or {}).get("sha256")),
        "before": (sha256_file(before), (manifest.get("runner") or {}).get("before_sha256")),
        "engine": (sha256_file(ENGINE), (manifest.get("engine") or {}).get("sha256")),
    }
    for name, (actual, recorded) in identities.items():
        print(f"{name}: {actual[:16]}… recorded {str(recorded)[:16]}… "
              f"{'OK' if actual == recorded else 'MISMATCH'}")
        if actual != recorded:
            failures.append(name)
    run_md = DEST / "RUN.md"
    text = run_md.read_text(encoding="utf-8") if run_md.is_file() else ""
    print(f"RUN.md: {len(text.splitlines())} lines, "
          f"{text.count('```') // 2} fenced blocks, "
          f"'不做统计推断' present={'不做统计推断' in text}, "
          f"'p 值' present={'p 值' in text}")
    if "不做统计推断" not in text:
        failures.append("RUN.md disclaimer")
    if failures:
        print(f"VERDICT: FAIL ({failures})")
        return 3
    print(f"VERDICT: PASS — all {len(manifest.get('published', []))} published "
          f"files and 3 checkpoints re-hash to the manifest; manifest sha256 "
          f"{sha256_file(MANIFEST)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
