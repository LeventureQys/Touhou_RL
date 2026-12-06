#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v8.4.0 BOMBRULE2-001 -- manifest.json with per-file sha256 and a self-check.

Every regular file under this evidence directory except `manifest.json` itself is
listed with its sha256, byte size and (for .jsonl) its line count. Two checks make
the manifest self-verifying:

  aggregate_sha256
      sha256 over the sorted lines "<sha256>  <relpath>\n" -- recomputable from
      the manifest's own `files[]` array with `sha256sum -c`-style tooling.

  self_check.value
      sha256 over the canonical JSON of the manifest payload without the
      `self_check` object, so the file's own integrity can be re-derived.

No engine, no network. Writes only `manifest.json` inside this directory.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OUT = Path(r"D:\WorkShop\Touhou_RL\Document\Update\Alpha\v8.4.0\evidence\BOMBRULE2")
SELF = "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def line_count(path: Path):
    if path.suffix != ".jsonl":
        return None
    n = 0
    with path.open("rb") as fh:
        for _ in fh:
            n += 1
    return n


def main() -> int:
    diag = json.load((OUT / "diagnostics.json").open(encoding="utf-8"))
    sources = {c["relpath"]: c["source"] for c in diag["copies"]}
    source_sha = {c["relpath"]: c["sha256"] for c in diag["copies"]}

    files = []
    for path in sorted(p for p in OUT.rglob("*") if p.is_file()):
        rel = str(path.relative_to(OUT)).replace("\\", "/")
        if rel == SELF:
            continue
        entry = {
            "relpath": rel,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        lines = line_count(path)
        if lines is not None:
            entry["lines"] = lines
        if rel in sources:
            entry["copied_from"] = sources[rel]
            entry["source_sha256_equals_copy_sha256"] = source_sha[rel] == entry["sha256"]
        files.append(entry)

    aggregate = hashlib.sha256(
        "".join("%s  %s\n" % (f["sha256"], f["relpath"]) for f in files).encode("utf-8")
    ).hexdigest()

    payload = {
        "schema": "v840-bombrule2-manifest/1",
        "prereg": "Document/Update/Alpha/v8.4.0/PREREGISTRATION_BOMBRULE2_001.md",
        "generated_by": "Document/Update/Alpha/v8.4.0/evidence/BOMBRULE2/scripts/manifest_v840.py",
        "engine_started": False,
        "freeze_note": "all files are byte-for-byte copies of .tmp_v840_bomb/arms/*.jsonl or of the "
                       "provenance artefacts listed in refs/COPY_INDEX.json; the diagnostics are computed "
                       "from the published copies",
        "counts": {
            "files": len(files),
            "jsonl_d600": sum(1 for f in files if f["relpath"].startswith("eval_R") and "_d600_" in f["relpath"]),
            "jsonl_d900": sum(1 for f in files if "_d900_" in f["relpath"]),
            "bytes_total": sum(f["bytes"] for f in files),
        },
        "files": files,
        "aggregate_sha256": aggregate,
        "aggregate_definition": "sha256 of the concatenation of '<sha256>  <relpath>\\n' over files[] in the "
                                "order printed here (path separators are '/')",
        "self_check": {
            "algorithm": "sha256 over json.dumps(payload without self_check, sort_keys=True, "
                         "ensure_ascii=False, separators=(',', ':')) encoded as UTF-8",
            "value": "",
        },
    }
    # the self_check must be computed over the payload with self_check removed,
    # not over a payload that still contains its own placeholder
    body = {k: v for k, v in payload.items() if k != "self_check"}
    payload["self_check"]["value"] = canonical_sha256(body)

    path = OUT / SELF
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print("manifest: %d files, %d bytes total" % (len(files), payload["counts"]["bytes_total"]))
    print("aggregate_sha256: %s" % aggregate)
    print("self_check.value: %s" % payload["self_check"]["value"])
    print("manifest.json: %d bytes sha256 %s" % (path.stat().st_size, sha256_file(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
