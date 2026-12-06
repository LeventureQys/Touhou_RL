#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v8.4.0 BOMBRULE2-001 -- cross-check the published copies against two
independent records written by the run itself.

Sources compared, per cell:
  A. the published copy (sha256 / bytes / recomputed counts)
  B. `.tmp_v840_bomb/arms/eval_<arm>_d<budget>_seed<s>.summary.json`, written by
     the runner at the end of the cell (out_sha256, out_bytes, status,
     survived_total, bomb_emits_total, bombs_used_total)
  C. the runner's final `[v800] eval ... status=complete survived=X/1200 emits=Y`
     line in `.tmp_v840_bomb/logs/`, when the cell has one

Writes refs/CROSSCHECK.json. No engine.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"D:\WorkShop\Touhou_RL")
ARMS = ROOT / ".tmp_v840_bomb" / "arms"
LOGS = ROOT / ".tmp_v840_bomb" / "logs"
OUT = ROOT / "Document" / "Update" / "Alpha" / "v8.4.0" / "evidence" / "BOMBRULE2"
ARMS_I = ["R0", "R1", "R2", "R3", "R4", "R5"]

LOG_RE = re.compile(
    r"status=(?P<status>\w+) survived=(?P<surv>\d+)/(?P<tot>\d+) emits=(?P<emits>\d+) "
    r"wall=(?P<wall>[\d.]+)s"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    diag = json.load((OUT / "diagnostics.json").open(encoding="utf-8"))
    cells = []
    for arm in ARMS_I:
        for seed in (0, 1, 2):
            cells.append(("d600", arm, seed))
    for seed in (0, 1, 2):
        cells.append(("d900", "R5", seed))

    diag_cells = {}
    for arm in ARMS_I:
        for seed in (0, 1, 2):
            diag_cells[("d600", arm, seed)] = diag["arms_d600"][arm]["per_seed"][str(seed)]
    for seed in (0, 1, 2):
        diag_cells[("d900", "R5", seed)] = diag["d900_r5"][str(seed)]

    checks, failures = [], 0
    for track, arm, seed in cells:
        name = "eval_%s_%s_seed%d.jsonl" % (arm, track, seed)
        pub = OUT / name
        summ_path = ARMS / ("eval_%s_%s_seed%d.summary.json" % (arm, track, seed))
        summ = json.load(summ_path.open(encoding="utf-8")) if summ_path.exists() else {}
        d = diag_cells[(track, arm, seed)]
        pub_sha, pub_bytes = sha256_file(pub), pub.stat().st_size

        log_path = LOGS / ("eval-%s-%s-s%d.out" % (arm, track, seed))
        log_line = None
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            for line in reversed(tail):
                m = LOG_RE.search(line)
                if m:
                    log_line = {"status": m.group("status"), "survived": int(m.group("surv")),
                                "total": int(m.group("tot")), "emits": int(m.group("emits")),
                                "wall_s": float(m.group("wall"))}
                    break

        item = {
            "file": name,
            "track": track,
            "arm": arm,
            "seed": seed,
            "published_sha256": pub_sha,
            "published_bytes": pub_bytes,
            "recomputed_survived": d["survived"],
            "recomputed_episodes": d["episodes"],
            "recomputed_bomb_emits": d["presses"]["emits"],
            "recomputed_bombs_used": d["presses"]["bombs_used"],
            "runner_summary": {
                "present": bool(summ),
                "status": summ.get("status"),
                "episodes_total": summ.get("episodes_total"),
                "survived_total": summ.get("survived_total"),
                "bomb_emits_total": summ.get("bomb_emits_total"),
                "bombs_used_total": summ.get("bombs_used_total"),
                "wall_s": summ.get("wall_s"),
                "created_at": summ.get("created_at"),
                "out_sha256": summ.get("out_sha256"),
                "out_bytes": summ.get("out_bytes"),
                "prereg_field": summ.get("prereg"),
            },
            "runner_log_final": log_line,
            "agreement": {},
        }
        ag = item["agreement"]
        if summ:
            ag["sha256_matches_runner_out_sha256"] = summ.get("out_sha256") == pub_sha
            ag["bytes_match_runner_out_bytes"] = summ.get("out_bytes") == pub_bytes
            ag["status_complete"] = summ.get("status") == "complete"
            ag["survived_matches_runner"] = summ.get("survived_total") == d["survived"]
            ag["episodes_matches_runner"] = summ.get("episodes_total") == d["episodes"]
            ag["bomb_emits_matches_runner"] = summ.get("bomb_emits_total") == d["presses"]["emits"]
            ag["bombs_used_matches_runner"] = summ.get("bombs_used_total") == d["presses"]["bombs_used"]
        if log_line:
            ag["log_status_complete"] = log_line["status"] == "complete"
            ag["log_survived_matches_recomputed"] = log_line["survived"] == d["survived"]
            ag["log_emits_matches_recomputed"] = log_line["emits"] == d["presses"]["emits"]
        item["all_checks_pass"] = all(v is True for v in ag.values())
        if not item["all_checks_pass"]:
            failures += 1
        checks.append(item)

    payload = {
        "schema": "v840-bombrule2-crosscheck/1",
        "note": "the published copy is compared against (B) the runner's own summary.json "
                "(out_sha256 / out_bytes / status / counts) and (C) the runner's final log line; "
                "every comparison is a boolean recorded here",
        "engine_started": False,
        "cells": checks,
        "cells_checked": len(checks),
        "cells_failing": failures,
        "log_lines_missing": [c["file"] for c in checks if not c["runner_log_final"]],
        "runner_summary_missing": [c["file"] for c in checks if not c["runner_summary"]["present"]],
    }
    path = OUT / "refs" / "CROSSCHECK.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print("cells checked: %d, failing: %d" % (len(checks), failures))
    print("log lines missing: %s" % payload["log_lines_missing"])
    print("runner summaries missing: %s" % payload["runner_summary_missing"])
    for c in checks:
        if not c["all_checks_pass"]:
            print("FAIL %s -> %s" % (c["file"], json.dumps(c["agreement"])))
    print("CROSSCHECK.json sha256 %s" % sha256_file(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
