#!/usr/bin/env python3
"""Verify RUN.md's sha256 tables and manifest.json against the files on disk.

Reads ``Document/Update/Alpha/v4.7.0/evidence/BCRL/RUN.md``, extracts the
backticked sha256 / path pairs from §9 and the checkpoint tables, recomputes each
hash, and also re-derives every ``manifest.json`` entry.  Writes
``.tmp_v470_bcrl/run_md_verify.json`` and exits non-zero on any mismatch.

(The one row that cannot be self-referential is ``manifest.json`` itself, which by
convention records no hash for itself; RUN.md's own hash is checked through the
manifest instead.)
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
TMP = REPO / ".tmp_v470_bcrl"
OUTDIR = REPO / "Document" / "Update" / "Alpha" / "v4.7.0" / "evidence" / "BCRL"


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    text = (OUTDIR / "RUN.md").read_text(encoding="utf-8")
    problems: list[str] = []

    # every published file table row: | `name` | sha256 | bytes |
    published = re.findall(r"^\| `([A-Za-z0-9_.\-]+)` \| ([0-9a-f]{64}) \| (\d+) \|$",
                           text, flags=re.MULTILINE)
    checked_published = []
    for name, digest, size in published:
        path = OUTDIR / name
        if not path.is_file():
            problems.append(f"RUN.md lists {name} but the file is missing")
            continue
        actual = sha256_file(path)
        ok = actual == digest and path.stat().st_size == int(size)
        checked_published.append({"file": name, "listed_sha256": digest,
                                  "actual_sha256": actual,
                                  "listed_bytes": int(size),
                                  "actual_bytes": path.stat().st_size,
                                  "match": ok})
        if not ok:
            problems.append(f"RUN.md hash/bytes mismatch for {name}")

    # checkpoint tables (paths are repo-relative, no markdown link)
    ckpt_rows = re.findall(r"^\| `(\.tmp_[A-Za-z0-9_./]+)` \| `?([0-9a-f]{64})`? "
                           r"\| (\d+) \|$", text, flags=re.MULTILINE)
    checked_ckpt = []
    for rel, digest, size in ckpt_rows:
        path = REPO / rel
        if not path.is_file():
            problems.append(f"RUN.md lists checkpoint {rel} but it is missing")
            continue
        actual = sha256_file(path)
        ok = actual == digest and path.stat().st_size == int(size)
        checked_ckpt.append({"file": rel, "listed_sha256": digest,
                             "actual_sha256": actual, "match": ok})
        if not ok:
            problems.append(f"RUN.md checkpoint hash mismatch for {rel}")

    manifest = json.loads((OUTDIR / "manifest.json").read_text(encoding="utf-8"))
    checked_manifest = []
    for name, entry in manifest["files"].items():
        path = OUTDIR / name
        if not path.is_file():
            problems.append(f"manifest lists {name} but the file is missing")
            continue
        actual = sha256_file(path)
        ok = actual == entry["sha256"] and path.stat().st_size == entry["bytes"]
        checked_manifest.append({"file": name, "match": ok})
        if not ok:
            problems.append(f"manifest hash/bytes mismatch for {name}")
    for rel, entry in manifest["checkpoints_in_tmp"].items():
        path = REPO / rel
        if not path.is_file():
            problems.append(f"manifest lists checkpoint {rel} but it is missing")
            continue
        ok = sha256_file(path) == entry["sha256"]
        checked_manifest.append({"file": rel, "match": ok})
        if not ok:
            problems.append(f"manifest checkpoint hash mismatch for {rel}")
    for key, entry in manifest["loaded_supervision_checkpoints"].items():
        path = pathlib.Path(entry["path"])
        if not path.is_file():
            problems.append(f"manifest lists loaded ckpt {key} but it is missing")
            continue
        ok = sha256_file(path) == entry["sha256"]
        checked_manifest.append({"file": str(path), "match": ok})
        if not ok:
            problems.append(f"manifest loaded-ckpt hash mismatch for {key}")

    # RUN.md must be registered by the manifest
    run_md_in_manifest = "RUN.md" in manifest["files"]
    if not run_md_in_manifest:
        problems.append("manifest.json does not register RUN.md")
    if sha256_file(OUTDIR / "RUN.md") != manifest["files"].get("RUN.md", {}).get(
            "sha256"):
        problems.append("RUN.md hash differs from the manifest entry")

    payload: dict[str, Any] = {
        "schema": "v470-bcrl-run-md-verify/1",
        "run_md": str(OUTDIR / "RUN.md"),
        "run_md_sha256": sha256_file(OUTDIR / "RUN.md"),
        "manifest_sha256": sha256_file(OUTDIR / "manifest.json"),
        "published_rows_checked": len(checked_published),
        "checkpoint_rows_checked": len(checked_ckpt),
        "manifest_entries_checked": len(checked_manifest),
        "problems": problems,
        "all_match": not problems,
        "published": checked_published,
        "checkpoints": checked_ckpt,
        "manifest": checked_manifest,
    }
    out = TMP / "run_md_verify.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"published={len(checked_published)} checkpoints={len(checked_ckpt)} "
          f"manifest={len(checked_manifest)} problems={len(problems)} "
          f"all_match={payload['all_match']} -> {out}")
    for problem in problems:
        print("  PROBLEM:", problem)
    return 0 if payload["all_match"] else 9


if __name__ == "__main__":
    sys.exit(main())
