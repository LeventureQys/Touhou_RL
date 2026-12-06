#!/usr/bin/env python3
"""AGENTS.md §9.3 self-audit for v4.4.0 TERM-001 — **only** this round's dirs.

Reuses `tools/rl/v431_audio_cfg_audit.py::decode` (same 4 byte offsets, same
muted rule) but does **not** call its `main()`, so no existing evidence file
(`v4.3.1/evidence/R14/audio_cfg_audit.json` or any other) is overwritten.
Writes `.tmp_v440_term/audio_cfg_audit_self.json`.

Also records the read-only asset tree's mtimes/sizes so "we did not write there"
is checkable rather than asserted.

    /root/v400-venv/bin/python .tmp_v440_term/audit_audio_self.py [--quiet]
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
ROOTS = [REPO / ".tmp_v440_term"]
OUT = REPO / ".tmp_v440_term" / "audio_cfg_audit_self.json"


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    quiet = "--quiet" in argv
    audit = load("v431_audio_cfg_audit",
                 REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    rows = []
    for root in ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("th08.cfg")):
            rows.append(audit.decode(path))
    muted = [row for row in rows if row.get("muted")]
    audible = [row for row in rows if not row.get("muted")]
    # §9.3's rule is stricter than `decode`'s `muted` (which only requires
    # playSounds == 0 and volumes <= 0): all four bytes must be 0, and the file
    # must be exactly the 60-byte GameConfiguration.
    four_zero = [row for row in rows
                 if not row.get("error")
                 and int(row.get("musicMode") or 0) == 0
                 and int(row.get("playSounds") or 0) == 0
                 and int(row.get("musicVolume") or 0) == 0
                 and int(row.get("sfxVolume") or 0) == 0]
    payload = {
        "schema": "v440-term-audio-audit/1",
        "roots": [str(root) for root in ROOTS],
        "decoder": "tools/rl/v431_audio_cfg_audit.py::decode (same offsets, same "
                   "muted rule); main() NOT called, no existing audit JSON touched",
        "cfg_files": len(rows),
        "decoded_ok": sum(1 for row in rows if "error" not in row),
        "size_60": sum(1 for row in rows if "error" not in row),
        "size_errors": [row for row in rows if row.get("error")],
        "muted": len(muted),
        "audible": len(audible),
        "audible_paths": [row["path"] for row in audible],
        "four_bytes_zero": len(four_zero),
        "four_bytes_all_zero": len(four_zero) == len(rows) and bool(rows),
        "musicsMode_note": "musicMode is recorded and required to be 0 here; "
                           "v431's `muted` does not test it",
        "details": rows,
        "read_only_asset_tree": {},
    }
    src = pathlib.Path("/root/v400-data/game")
    if src.is_dir():
        stat_info = {}
        for name in ("th08.cfg", "score.dat", "th08.dat", "thbgm.dat",
                     "modern-files.txt"):
            path = src / name
            if path.exists():
                st = path.stat()
                stat_info[name] = {"mtime": st.st_mtime, "size": st.st_size,
                                   "mtime_iso": __import__("datetime").datetime
                                   .fromtimestamp(st.st_mtime).isoformat()}
        payload["read_only_asset_tree"] = {str(src): stat_info}
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"cfg files: {payload['cfg_files']}  muted: {payload['muted']}  "
          f"audible: {payload['audible']}  four_bytes_zero: "
          f"{payload['four_bytes_zero']}  size_errors: "
          f"{len(payload['size_errors'])}  -> {OUT}")
    return 0 if (payload["audible"] == 0 and payload["four_bytes_all_zero"]) else 3


if __name__ == "__main__":
    sys.exit(main())
