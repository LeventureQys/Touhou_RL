#!/usr/bin/env python3
"""AGENTS.md §9.3 self-audit for v4.3.3 REPAIR-001 — **only** this round's dirs.

Reuses `tools/rl/v431_audio_cfg_audit.py::decode` (same 4 byte offsets, same
muted rule) but does **not** call its `main()`, so the existing evidence file
`Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json` is never
overwritten.  Writes `.tmp_v433_repair/audio_cfg_audit_self.json`.

Also records the read-only asset tree's mtimes so "we did not write there" is
checkable rather than asserted.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
ROOTS = [REPO / ".tmp_v433_repair"]
OUT = REPO / ".tmp_v433_repair" / "audio_cfg_audit_self.json"


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> int:
    audit = load("v431_audio_cfg_audit", REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    rows, missing = [], []
    for root in ROOTS:
        for path in sorted(root.rglob("th08.cfg")):
            row = audit.decode(path)
            rows.append(row)
    muted = [row for row in rows if row.get("muted")]
    audible = [row for row in rows if not row.get("muted")]
    payload = {
        "schema": "v433-repair-audio-audit/1",
        "roots": [str(root) for root in ROOTS],
        "decoder": "tools/rl/v431_audio_cfg_audit.py::decode (same offsets, same "
                   "muted rule); main() NOT called, R14 evidence untouched",
        "cfg_files": len(rows),
        "decoded_ok": sum(1 for row in rows if "error" not in row),
        "muted": len(muted),
        "audible": len(audible),
        "audible_paths": [row["path"] for row in audible],
        "missing_dirs": missing,
        "details": rows,
        "read_only_asset_tree": {},
    }
    # the untouched read-only source tree (we never pass it as --data-dir)
    src = pathlib.Path("/root/v400-data/game")
    if src.is_dir():
        stat_info = {}
        for name in ("th08.cfg", "score.dat", "th08.dat", "thbgm.dat",
                     "modern-files.txt"):
            path = src / name
            if path.exists():
                st = path.stat()
                stat_info[name] = {"mtime": st.st_mtime, "size": st.st_size}
        payload["read_only_asset_tree"] = {str(src): stat_info}
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"cfg files: {payload['cfg_files']}  muted: {payload['muted']}  "
          f"audible: {payload['audible']}  -> {OUT}")
    return 0 if payload["audible"] == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
