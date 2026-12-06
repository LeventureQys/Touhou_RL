#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v8.4.0 BOMBRULE2-001 -- copy the provenance artefacts that RUN.md cites.

Copies (read-only sources, byte for byte, sha256 proven equal):
  .tmp_v840_bomb/logs/*.out            -> logs/
  .tmp_v840_bomb/smoke/bomb_smoke_R*.json -> smoke/
  .tmp_v840_bomb/ab/**                 -> ab/
  .tmp_v840_bomb/{ab_check,fidelity_d3,ckpt_assertions_start}.json,
  rulecheck.{py,txt}, v840_patch_vs_pre.diff, deviations.md,
  commands*.tsv                        -> refs/ (commands in refs/commands/)
  tools/rl/v800_bomb.py                -> refs/v800_bomb_used.py

No engine. Writes only inside this evidence directory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(r"D:\WorkShop\Touhou_RL")
TMP = ROOT / ".tmp_v840_bomb"
OUT = ROOT / "Document" / "Update" / "Alpha" / "v8.4.0" / "evidence" / "BOMBRULE2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pairs():
    for p in sorted((TMP / "logs").glob("*.out")):
        yield p, OUT / "logs" / p.name
    for p in sorted((TMP / "smoke").glob("bomb_smoke_R*.json")):
        yield p, OUT / "smoke" / p.name
    for p in sorted((TMP / "ab").rglob("*")):
        if p.is_file():
            yield p, OUT / "ab" / p.relative_to(TMP / "ab")
    for name in ("ab_check.json", "fidelity_d3.json", "ckpt_assertions_start.json",
                 "rulecheck.py", "rulecheck.txt", "v840_patch_vs_pre.diff"):
        yield TMP / name, OUT / "refs" / name
    # the executor's own scratch deviation list; renamed so it cannot be mistaken
    # for RUN.md's canonical section 7
    yield TMP / "deviations.md", OUT / "refs" / "deviations_executor_scratch.md"
    for p in sorted(TMP.glob("commands*.tsv")):
        yield p, OUT / "refs" / "commands" / p.name
    yield ROOT / "tools" / "rl" / "v800_bomb.py", OUT / "refs" / "v800_bomb_used.py"


def main() -> int:
    index, missing = [], []
    for src, dst in pairs():
        if not src.exists():
            missing.append(str(src))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        s_sha, s_len = sha256_file(src), src.stat().st_size
        shutil.copyfile(src, dst)
        d_sha, d_len = sha256_file(dst), dst.stat().st_size
        if s_sha != d_sha or s_len != d_len:
            raise SystemExit("COPY MISMATCH: %s" % src)
        index.append({
            "relpath": str(dst.relative_to(OUT)).replace("\\", "/"),
            "source": str(src.relative_to(ROOT)).replace("\\", "/"),
            "bytes": s_len,
            "sha256": s_sha,
            "copy_sha256_equals_source": True,
        })

    payload = {
        "schema": "v840-bombrule2-refs-index/1",
        "note": "provenance artefacts copied byte for byte from .tmp_v840_bomb (read-only) "
                "and tools/rl/v800_bomb.py, so that RUN.md's citations resolve inside this package",
        "engine_started": False,
        "files": index,
        "missing_sources": missing,
    }
    out = OUT / "refs" / "COPY_INDEX.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print("copied %d provenance files, %d missing sources" % (len(index), len(missing)))
    for m in missing:
        print("  MISSING: %s" % m)
    print("COPY_INDEX.json sha256 %s" % sha256_file(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
