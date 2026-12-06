#!/usr/bin/env python3
"""v8.2.0 BOMBLETH-001 -- publish a FROZEN SNAPSHOT of .tmp_v820_bomb as evidence.

Why a snapshot script instead of `cp`:
  * six L2 cells were still being appended to when this pack was taken
    (`pool_narrow.sh` relaunched them at 09:16:44 and they were alive at 09:32);
    a plain copy could therefore capture a half-written last line;
  * this script reads each source ONCE, drops a trailing line that is not valid
    JSON (recording that it did), and hashes both the source bytes it read and
    the bytes it wrote, so the pack stays self-consistent even though the
    source directory kept growing.

Naming rule (from the brief): a file whose per-cell line count is exactly 1200
is published under its original name; anything else gets a literal `.partial`
suffix appended (`x.jsonl` -> `x.jsonl.partial`).

Read-only with respect to .tmp_v820_bomb: nothing there is created, modified or
deleted. Every output path is inside Document/Update/Alpha/v8.2.0/.
"""
import datetime
import hashlib
import json
import os
import shutil
import sys

REPO = r"D:\WorkShop\Touhou_RL"
SRC = os.path.join(REPO, ".tmp_v820_bomb")
DST = os.path.join(REPO, "Document", "Update", "Alpha", "v8.2.0", "evidence", "BOMBLETH")
V810 = os.path.join(REPO, ".tmp_v810_bomb", "arms")
EXPECTED_LINES = 1200
ARMS = ("L1", "L2", "L3")
BUDGETS = (600, 900, 1200, 1500)
SEEDS = (0, 1, 2)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iso(ts):
    return datetime.datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def copy_verbatim(src, dst):
    """Copy a small artefact byte for byte; return (bytes, written_sha, src_sha)."""
    last = None
    for _ in range(5):
        try:
            with open(src, "rb") as f:
                data = f.read()
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as g:
                g.write(data)
            return len(data), sha_bytes(data), sha_bytes(data)
        except (PermissionError, OSError) as e:  # transient sharing violation
            last = e
    raise RuntimeError("cannot copy %s: %s" % (src, last))


def copy_jsonl(src, dst):
    """Stream one JSONL file, dropping an invalid trailing line.

    Returns a dict describing what was read/written.
    """
    src_bytes = 0
    out_bytes = 0
    written_hash = hashlib.sha256()
    src_hash = hashlib.sha256()
    kept = 0
    dropped = 0
    dropped_detail = []
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as f, open(dst, "wb") as g:
        for raw in f:
            src_bytes += len(raw)
            src_hash.update(raw)
            body = raw.rstrip(b"\r\n")
            if not body:
                continue
            try:
                json.loads(body.decode("utf-8"))
            except Exception as e:
                dropped += 1
                dropped_detail.append(str(e)[:80])
                continue
            out = body + b"\n"
            g.write(out)
            written_hash.update(out)
            out_bytes += len(out)
            kept += 1
    return {
        "src_bytes": src_bytes,
        "src_sha256": src_hash.hexdigest(),
        "pub_bytes": out_bytes,
        "pub_sha256": written_hash.hexdigest(),
        "lines": kept,
        "torn_tail_dropped": dropped,
        "torn_tail_detail": dropped_detail,
    }


def main():
    manifest = []
    snapshot_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    made_dirs = ("logs", "scripts", "smoke", "ab", "refs", "refs_v810")
    for d in made_dirs:
        os.makedirs(os.path.join(DST, d), exist_ok=True)

    def add(relpub, src, kind, info, extra=None):
        rec = {
            "relpath": relpub,
            "kind": kind,
            "src": src,
            "src_mtime": iso(os.path.getmtime(src)) if os.path.exists(src) else None,
            "snapshot_at": snapshot_at,
        }
        rec.update(info)
        if extra:
            rec.update(extra)
        manifest.append(rec)

    # ---- 1. the 36 cells (jsonl + producer summary) -----------------------
    for arm in ARMS:
        for budget in BUDGETS:
            for seed in SEEDS:
                base = "eval_%s_d%d_seed%d" % (arm, budget, seed)
                src = os.path.join(SRC, "arms", base + ".jsonl")
                if not os.path.exists(src):
                    manifest.append({"relpath": None, "kind": "cell-absent", "src": src,
                                     "cell": base, "snapshot_at": snapshot_at,
                                     "note": "no jsonl on disk for this cell"})
                    continue
                probe = copy_jsonl(src, os.path.join(DST, "__probe" + base))
                complete = probe["lines"] == EXPECTED_LINES and probe["torn_tail_dropped"] == 0
                pubname = base + ".jsonl" if complete else base + ".jsonl.partial"
                os.makedirs(DST, exist_ok=True)
                os.replace(os.path.join(DST, "__probe" + base), os.path.join(DST, pubname))
                add(pubname, src, "cell-jsonl", probe,
                    {"complete": complete, "expected_lines": EXPECTED_LINES,
                     "cell": base, "arm": arm, "budget": budget, "seed": seed})

                ssrc = os.path.join(SRC, "arms", base + ".summary.json")
                if os.path.exists(ssrc):
                    try:
                        sd = json.load(open(ssrc, encoding="utf-8"))
                        status = sd.get("status")
                        sadate = sd.get("created_at")
                        sn = sd.get("episodes_total")
                        se = str(sd.get("error"))[:200] if sd.get("error") else None
                    except Exception as e:
                        status, sadate, sn, se = "unreadable:%s" % e, None, None, None
                    spub = base + ".summary.json" if (complete and status == "complete") \
                        else base + ".summary.json.partial"
                    n, wsha, _ = copy_verbatim(ssrc, os.path.join(DST, spub))
                    add(spub, ssrc, "cell-summary",
                        {"pub_bytes": n, "pub_sha256": wsha},
                        {"complete": complete and status == "complete",
                         "producer_status": status, "producer_created_at": sadate,
                         "producer_episodes_total": sn, "producer_error": se,
                         "cell": base})

    # ---- 2. run-level artefacts that exist -------------------------------
    refs = [
        ("ab_check.json", "ab_check.json"),
        ("audio_audit.json", "audio_audit.json"),
        ("ckpt_assertions_start.json", "ckpt_assertions_start.json"),
        ("fidelity_d3.json", "fidelity_d3.json"),
        ("l3_reference.json", "l3_reference.AT_0918_SUPERSEDED.json"),
        ("commands.tsv", "commands.tsv"),
    ]
    for name, out in refs:
        src = os.path.join(SRC, name)
        if not os.path.exists(src):
            manifest.append({"relpath": None, "kind": "ref-absent", "src": src,
                             "snapshot_at": snapshot_at})
            continue
        n, wsha, ssha = copy_verbatim(src, os.path.join(DST, "refs", out))
            # noqa: E501
        extra = {}
        if name == "l3_reference.json":
            extra["warning"] = ("stale: generated 2026-11-22T09:18:12+0800, before the "
                                "v8.1.0 A3 d900/d1200 seeds 0 and 1 finished; superseded by "
                                "refs_v810/ which is the snapshot actually used")
        add(os.path.join("refs", out), src, "run-ref",
            {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha}, extra)

    for b in BUDGETS:
        for arm in ARMS:
            for s in SEEDS:
                src = os.path.join(SRC, "commands-%s-d%d-s%d.tsv" % (arm, b, s))
                if not os.path.exists(src):
                    continue
                out = os.path.join("refs", "commands", os.path.basename(src))
                n, wsha, ssha = copy_verbatim(src, os.path.join(DST, out))
                add(out, src, "cell-commands",
                    {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha})

    # ---- 3. logs, smoke, ab, scripts -------------------------------------
    for name in sorted(os.listdir(os.path.join(SRC, "logs"))):
        src = os.path.join(SRC, "logs", name)
        if not os.path.isfile(src):
            continue
        out = os.path.join("logs", name)
        n, wsha, ssha = copy_verbatim(src, os.path.join(DST, out))
        add(out, src, "log", {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha})

    for name in sorted(os.listdir(os.path.join(SRC, "smoke"))):
        src = os.path.join(SRC, "smoke", name)
        if not os.path.isfile(src):
            continue
        out = os.path.join("smoke", name)
        n, wsha, ssha = copy_verbatim(src, os.path.join(DST, out))
        add(out, src, "smoke", {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha})

    for sub in ("before", "after"):
        d = os.path.join(SRC, "ab", sub)
        for name in sorted(os.listdir(d)):
            src = os.path.join(d, name)
            if not os.path.isfile(src):
                continue
            out = os.path.join("ab", "ab_%s_%s" % (sub, name))
            if name.endswith(".jsonl"):
                info = copy_jsonl(src, os.path.join(DST, out))
                add(out, src, "ab-jsonl", info)
            else:
                n, wsha, ssha = copy_verbatim(src, os.path.join(DST, out))
                add(out, src, "ab-file",
                    {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha})

    for name in sorted(os.listdir(os.path.join(SRC, "scripts"))):
        src = os.path.join(SRC, "scripts", name)
        if not os.path.isfile(src):
            continue
        out = os.path.join("scripts", name)
        n, wsha, ssha = copy_verbatim(src, os.path.join(DST, out))
        add(out, src, "script", {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha})

    bak = os.path.join(SRC, "publish", "v800_bomb_BEFORE.py.bak")
    if os.path.exists(bak):
        out = os.path.join("scripts", "v800_bomb_BEFORE.py.txt")
        n, wsha, ssha = copy_verbatim(bak, os.path.join(DST, out))
        add(out, bak, "producer-before",
            {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha})

    # ---- 4. the v8.1.0 80-px reference cells actually used ----------------
    if os.path.isdir(V810):
        for name in sorted(os.listdir(V810)):
            if not (name.startswith("eval_A3_") or name.startswith("eval_A0_")) \
                    or not name.endswith(".summary.json"):
                continue
            src = os.path.join(V810, name)
            out = os.path.join("refs_v810", name)
            n, wsha, ssha = copy_verbatim(src, os.path.join(DST, out))
            add(out, src, "v810-reference",
                {"pub_bytes": n, "pub_sha256": wsha, "src_sha256": ssha})

    with open(os.path.join(DST, "SNAPSHOT_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "v820-bombleth-snapshot-manifest/1",
                   "snapshot_at": snapshot_at,
                   "source_dir": SRC,
                   "note": ("six L2 cells were still being appended to at snapshot_at; "
                            "their published copies are the state at that instant and are "
                            "marked incomplete/partial"),
                   "expected_lines_per_cell": EXPECTED_LINES,
                   "files": manifest}, f, indent=1, sort_keys=True, ensure_ascii=False)

    print("SNAPSHOT_AT", snapshot_at)
    print("files", len([m for m in manifest if m.get("relpath")]))
    cells = [m for m in manifest if m.get("kind") == "cell-jsonl"]
    print("cells", len(cells), "complete", sum(1 for c in cells if c["complete"]))
    for c in cells:
        print("  %-24s lines=%-5s complete=%-5s torn=%s" %
              (c["relpath"], c["lines"], c["complete"], c["torn_tail_dropped"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
