#!/usr/bin/env python3
"""AGENTS.md §9.3 self-audit, scoped to *this round's own* private data dirs.

Reuses ``tools/rl/v431_audio_cfg_audit.py::decode`` (the same byte offsets), but
**never calls its ``main()``**, so the shared audit record
``Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json`` is untouched.

``--processes-only`` writes the engine-process snapshot instead (the closing
assertion is "engine processes owned by this round == 0"); it never kills
anything — other agents' processes may legitimately be running.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
WORK = REPO / ".tmp_v520_x"
SHARED_AUDIT = "Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json"


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit(root: pathlib.Path, out: pathlib.Path) -> int:
    module = load_module("v431_audio_cfg_audit",
                         REPO / "tools/rl/v431_audio_cfg_audit.py")
    cfgs = sorted(root.rglob("th08.cfg")) if root.is_dir() else []
    rows: list[dict] = []
    for path in cfgs:
        try:
            decoded = module.decode(path)
        except OSError as exc:
            decoded = {"path": str(path), "error": str(exc)}
        if decoded:
            decoded["root"] = str(path.parent)
            rows.append(decoded)
    ok = [row for row in rows if "error" not in row]
    muted = [row for row in ok if row.get("muted")]
    audible = [row for row in ok if not row.get("muted")]
    four_zero = [row for row in ok if all(
        int(row.get(key) or 0) == 0 for key in
        ("musicMode", "playSounds", "musicVolume", "sfxVolume"))]
    by_root: dict[str, dict] = {}
    for row in ok:
        bucket = by_root.setdefault(row["root"], {"muted": 0, "audible": 0})
        bucket["muted" if row.get("muted") else "audible"] += 1
    payload = {
        "schema": "v520-xaudio-audit-self/1",
        "producer": ".tmp_v520_x/py/audit_audio_self.py",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md §9.3: every private data dir of this run must "
                        "carry musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0, "
                        "and no engine of this run may survive its command"),
        "scope": str(root),
        "scope_rule": "only this round's own .tmp_v520_x/** tree is scanned",
        "shared_audit_untouched": SHARED_AUDIT,
        "decoder": "tools/rl/v431_audio_cfg_audit.py::decode (main() never called)",
        "counts": {"cfg_files": len(rows), "decoded": len(ok),
                   "errors": len(rows) - len(ok), "muted": len(muted),
                   "audible": len(audible), "four_zero": len(four_zero)},
        "all_muted": bool(ok and not audible and len(ok) == len(rows)),
        "size_errors": [row for row in rows if "error" in row],
        "audible": audible,
        "by_root": by_root,
        "muted_paths": [row.get("path") for row in muted],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"audio audit: {payload['counts']} all_muted={payload['all_muted']} "
          f"-> {out}")
    return 0 if payload["all_muted"] else 5


def processes(root: pathlib.Path, out: pathlib.Path) -> int:
    result = subprocess.run(["pgrep", "-af", "th08-modern"], capture_output=True,
                            text=True, timeout=20)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    mine = [line for line in lines if "--data-dir" in line
            and str(root) in line]
    payload = {
        "schema": "v520-xprocess-status/1",
        "producer": ".tmp_v520_x/py/audit_audio_self.py --processes-only",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "match_rule": ("pgrep -af th08-modern | filter --data-dir ..."
                       f"{root}"),
        "th08_modern_total": len(lines),
        "th08_modern_mine": len(mine),
        "assertion": "th08_modern_mine == 0 at the end of this round",
        "passed": len(mine) == 0,
        "mine_lines": mine,
        "other_agents_lines": [line for line in lines if line not in mine],
        "note": ("other agents' engine processes are listed, never touched; no "
                 "pkill/kill was used by this round"),
    }
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"processes: total={len(lines)} mine={len(mine)} -> {out}")
    return 0 if len(mine) == 0 else 6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(WORK))
    parser.add_argument("--out", default="")
    parser.add_argument("--processes-only", action="store_true")
    args = parser.parse_args(argv)
    root = pathlib.Path(args.root)
    out = (pathlib.Path(args.out) if args.out
           else root / ("status.json" if args.processes_only
                        else "audio_cfg_audit_self.json"))
    if args.processes_only:
        return processes(root, out)
    return audit(root, out)


if __name__ == "__main__":
    sys.exit(main())
