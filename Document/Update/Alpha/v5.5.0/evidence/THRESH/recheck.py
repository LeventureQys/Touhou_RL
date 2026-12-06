#!/usr/bin/env python3
"""v5.5.0 THRESH-001 — final read-only recheck of the published directory.

Runs after `verify.sh`, so the published `verify.out` it reads is exactly the log
of that last run.  It writes nothing.

  * re-hashes every `published` entry in `manifest.json` (the same check
    `verify.sh` step 1 does, repeated here as the very last action);
  * prints the manifest's bookkeeping (what was refreshed in place, what
    supersedes what);
  * prints the last `VERDICT:` line of the published `verify.out`.

    /root/v400-venv/bin/python .tmp_v550_th/recheck.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
DEST = REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH"


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    man = json.loads((DEST / "manifest.json").read_text(encoding="utf-8"))
    published = man["published"]
    bad = []
    for row in published:
        path = pathlib.Path(row["path"])
        if not path.is_file():
            bad.append((row["label"], "missing"))
            continue
        digest = sha(path)
        if digest != row["sha256"] or path.stat().st_size != row["bytes"]:
            bad.append((row["label"], digest))
    print(f"manifest schema      : {man['schema']}")
    print(f"published re-hashed  : {len(published) - len(bad)}/{len(published)}")
    print(f"mismatches           : {len(bad)}")
    for row in bad:
        print(f"  BAD {row}")
    print(f"refreshed in place   : "
          f"{[r['label'] for r in man.get('refreshed_in_place') or []]}")
    print(f"supersedes manifest  : {man.get('supersedes_manifest_sha256')}")
    print(f"kept in tmp          : "
          f"{[r['label'] for r in man.get('kept_in_tmp') or []]}")
    print(f"read-only refs       : "
          f"{[r['label'] for r in man.get('read_only_references') or []]}")
    log = DEST / "verify.out"
    if log.is_file():
        lines = [line for line in log.read_text(encoding="utf-8",
                                                errors="replace").splitlines()
                 if line.startswith("VERDICT:") or
                 line.startswith("engine_this_round_zero")]
        print(f"published verify.out : sha256 {sha(log)}")
        for line in lines:
            print(f"  {line}")
    else:
        print("published verify.out : MISSING")
        bad.append(("verify.out", "missing"))
    print(f"RESULT: {'PASS' if not bad else 'FAIL'}")
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
