#!/usr/bin/env python3
"""v8.2.0 BOMBLETH-001 -- close the AGENTS.md 9 gap left by the 09:20:20 audit.

The producer's `audio_audit.json` (refs/audio_audit.json) was taken at
2026-11-22T09:20:20+0800 and covers 85 th08.cfg files.  The narrowed pool kept
running after that instant and wrote 24 more windows, so 102 cfg files exist
now.  This script decodes every one of them with the project's own decoder
(`tools/rl/v400_make_cfg.py --inspect`, i.e. the same 60-byte GameConfiguration
layout the runner uses) and reports how many are muted.

It starts no engine and writes nothing outside evidence/BOMBLETH.
"""
import datetime
import json
import os
import subprocess
import sys

REPO = r"D:\WorkShop\Touhou_RL"
DATA = os.path.join(REPO, ".tmp_v820_bomb", "work", "data")
TOOL = os.path.join(REPO, "tools", "rl", "v400_make_cfg.py")
EVID = os.path.join(REPO, "Document", "Update", "Alpha", "v8.2.0", "evidence", "BOMBLETH")
AUDIT_AT = "2026-11-22 09:20:20"
MUTE_FIELDS = ("musicMode", "playSounds", "musicVolume", "sfxVolume")


def main():
    python = sys.executable
    cfgs = []
    for root, _dirs, files in os.walk(DATA):
        for f in files:
            if f == "th08.cfg":
                cfgs.append(os.path.join(root, f))
    cfgs.sort()

    cut = datetime.datetime.strptime(AUDIT_AT, "%Y-%m-%d %H:%M:%S")
    recs = []
    for p in cfgs:
        r = subprocess.run([python, TOOL, "--inspect", p, "--json"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if r.returncode != 0:
            recs.append({"path": p, "error": (r.stderr or r.stdout)[-400:],
                         "after_producer_audit": True})
            continue
        try:
            d = json.loads(r.stdout)
        except Exception as e:
            recs.append({"path": p, "error": "unparsable: %s" % e,
                         "after_producer_audit": True})
            continue
        f = d.get("fields", {})
        muted = all(f.get(k) == 0 for k in MUTE_FIELDS)
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(p))
        recs.append({
            "path": os.path.relpath(p, REPO).replace("\\", "/"),
            "size": os.path.getsize(p),
            "mtime": mtime.isoformat(timespec="seconds"),
            "after_producer_audit": mtime > cut,
            "fields": {k: f.get(k) for k in MUTE_FIELDS},
            "decoded_size_ok": os.path.getsize(p) == 60,
            "muted": muted,
            "problems": d.get("problems", []),
        })

    muted = [r for r in recs if r.get("muted")]
    audible = [r for r in recs if r.get("muted") is False]
    failed = [r for r in recs if "error" in r]
    out = {
        "schema": "v820-bombleth-audio-recheck/1",
        "producer": "evidence/BOMBLETH/scripts/v820_audio_recheck.py",
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "why": ("the producer audio_audit.json was taken at %s and covers 85 cfg files; "
                "the narrowed pool wrote more windows after that instant" % AUDIT_AT),
        "decoder": "tools/rl/v400_make_cfg.py --inspect (same 60-byte GameConfiguration layout)",
        "engine_started": False,
        "scope": ".tmp_v820_bomb/work/data",
        "counts": {
            "cfg_files": len(recs),
            "muted": len(muted),
            "audible": len(audible),
            "decode_failures": len(failed),
            "written_after_producer_audit": sum(1 for r in recs if r.get("after_producer_audit")),
            "muted_after_producer_audit": sum(1 for r in recs
                                              if r.get("after_producer_audit") and r.get("muted")),
        },
        "audible": audible,
        "decode_failures": failed,
        "files": recs,
    }
    dst = os.path.join(EVID, "audio_audit_recheck.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True, ensure_ascii=False)
    print("wrote", dst)
    print(json.dumps(out["counts"], indent=1))
    return 0 if not audible and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
