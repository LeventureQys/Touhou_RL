#!/usr/bin/env python3
"""v4.7.0 BCRL-001 self-audit: are *this round's* private data dirs muted?

AGENTS.md §9.3 requires the audio claim to be checked, not assumed.  This walks
**only** ``.tmp_v470_bcrl/`` (this round's own work dir), reuses the exact byte
offsets of ``tools/rl/v431_audio_cfg_audit.py::decode`` (imported, its ``main()``
is never called, so ``v4.3.1/evidence/R14/audio_cfg_audit.json`` is not
overwritten), and additionally asserts AGENTS.md §9.3's stronger four-field
condition: ``musicMode == playSounds == musicVolume == sfxVolume == 0``.

Writes ``.tmp_v470_bcrl/audio_cfg_audit_self.json`` (own path, nothing else).
Exit 0 only if every cfg found is 60 bytes and every one of the four fields is 0.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
AUDIT = REPO / "tools" / "rl" / "v431_audio_cfg_audit.py"
ROOT = REPO / ".tmp_v470_bcrl"
OUT = ROOT / "audio_cfg_audit_self.json"
SIZE = 0x3C

spec = importlib.util.spec_from_file_location("v431_audio_cfg_audit_v470", AUDIT)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)


def main() -> int:
    found: list[dict[str, Any]] = []
    if ROOT.is_dir():
        for path in sorted(ROOT.rglob("th08.cfg")):
            entry: dict[str, Any] = {"path": str(path)}
            try:
                raw = path.read_bytes()
                decoded = audit.decode(path)
            except OSError as exc:                                # noqa: BLE001
                entry["error"] = str(exc)
                found.append(entry)
                continue
            entry["bytes"] = len(raw)
            entry["size_ok"] = len(raw) == SIZE
            if decoded is None:
                entry["error"] = "decode returned None"
                found.append(entry)
                continue
            entry.update({
                "musicMode": decoded.get("musicMode"),
                "playSounds": decoded.get("playSounds"),
                "musicVolume": decoded.get("musicVolume"),
                "sfxVolume": decoded.get("sfxVolume"),
                "muted_by_v431_rule": decoded.get("muted"),
            })
            entry["four_fields_zero"] = bool(
                decoded.get("musicMode") == 0
                and decoded.get("playSounds") == 0
                and decoded.get("musicVolume") == 0
                and decoded.get("sfxVolume") == 0)
            entry["muted"] = bool(entry["size_ok"] and entry["four_fields_zero"])
            found.append(entry)

    ok = [entry for entry in found if "error" not in entry]
    muted = [entry for entry in ok if entry.get("muted")]
    audible = [entry for entry in ok if not entry.get("muted")]
    sizes_bad = [entry["path"] for entry in ok if not entry.get("size_ok")]
    payload = {
        "schema": "v470-bcrl-audio-self-audit/1",
        "round": "v4.7.0 BCRL-001",
        "scope": str(ROOT),
        "scope_note": "this round's own directory only; no other evidence tree is "
                      "read or written",
        "decoder": {"script": str(AUDIT), "function": "decode",
                    "offsets": {"musicMode": "0x1F", "playSounds": "0x20",
                                "musicVolume": "0x27 (i8)", "sfxVolume": "0x28 (i8)"},
                    "size": SIZE,
                    "note": "imported and called; its main() (which writes "
                            "v4.3.1/evidence/R14/audio_cfg_audit.json) is not called"},
        "launch_environment": {
            "SDL_AUDIODRIVER": "dummy (exported by .tmp_v470_bcrl/exec.sh)",
            "DISPLAY": "unset", "WAYLAND_DISPLAY": "unset",
            "cfg_generator": "tools/rl/v400_make_cfg.py --out inside the runner's "
                             "build_private_data_dir (fail-closed: the runner "
                             "refuses to start an engine otherwise)",
        },
        "count": {"cfg_found": len(found), "decoded": len(ok),
                  "muted": len(muted), "audible": len(audible),
                  "size_not_60": len(sizes_bad)},
        "audible": audible,
        "size_bad_paths": sizes_bad,
        "errors": [entry for entry in found if "error" in entry],
        "cfg": found,
        "all_muted": bool(ok) and not audible and not sizes_bad,
    }
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"cfg_found={len(found)} muted={len(muted)} audible={len(audible)} "
          f"size_not_60={len(sizes_bad)} all_muted={payload['all_muted']} -> {OUT}")
    return 0 if payload["all_muted"] else 6


if __name__ == "__main__":
    sys.exit(main())
