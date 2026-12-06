#!/usr/bin/env python3
"""Independent recomputation of the v8.5.0 DISTILL-001 artifacts (no statistics).

Checks, from the raw files only:

1. **rule targets** — recompute ``nearest_px`` and ``rule_bomb`` for all 5,166
   states straight from the frozen ``labels_bomb36.jsonl`` with a *separate*
   implementation and compare with ``rule_targets.jsonl`` row by row.  This is
   the check that the published targets are what R5 says, not what the trainer
   hoped.
2. **episodes** — every cell must have exactly 1,200 lines, 0 invalid, and its
   ``survived`` / ``bombs_used`` / ``exhausted`` counts must equal the cell's
   summary and the pooled ``diagnostics.json``.
3. **checkpoints** — every train report's ckpt sha256 must equal the file on disk
   and the entry in ``ckpt_manifest.json``.
4. **manifest** — every file listed in the published ``manifest.json`` must hash
   to the recorded value.

Exit 0 iff every check passes.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT.parent
BUDGETS = (300, 600, 900)
SEEDS = (0, 1, 2)
LABELS = REPO / ".tmp_v830_bombpol" / "labels_bomb36.jsonl"
THRESHOLDS = {3: 80.0, 2: 60.0, 1: 40.0}


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_targets() -> tuple[bool, dict]:
    published = read_jsonl(ROOT / "rule_targets.jsonl")
    source = read_jsonl(LABELS)
    out = {"source_states": len(source), "published_rows": len(published),
           "rows_compared": 0, "mismatches": [], "all_pass": False}
    if len(source) != len(published):
        out["error"] = f"{len(published)} published rows != {len(source)} states"
        return False, out
    for index, (row, target) in enumerate(zip(source, published)):
        state = row["obs"]["state"]
        px = float(state.get("player_x") or 0.0)
        py = float(state.get("player_y") or 0.0)
        dists = [math.hypot(float(b[0]) - px, float(b[1]) - py)
                 for b in row["obs"]["hazards"]["bullets"]]
        nearest = round(min(dists), 4) if dists else None
        bombs = int(float(state.get("bombs_remaining") or 0.0))
        threshold = THRESHOLDS.get(bombs)
        expected = int(threshold is not None and nearest is not None
                       and nearest < threshold)
        mine = {"seed": int(row["seed"]), "round": int(row["round"]),
                "window": int(row["window"]), "decision": int(row["decision"]),
                "frame": int(row["frame"]), "nearest_px": nearest,
                "bombs_remaining": bombs, "rule_bomb": expected}
        theirs = {"seed": target["seed"], "round": target["round"],
                  "window": target["window"], "decision": target["decision"],
                  "frame": target["frame"], "nearest_px": target["nearest_px"],
                  "bombs_remaining": target["bombs_remaining"],
                  "rule_bomb": target["rule_bomb"]}
        out["rows_compared"] += 1
        if mine != theirs:
            if len(out["mismatches"]) < 10:
                out["mismatches"].append({"index": index, "computed": mine,
                                          "published": theirs})
    out["rule_bomb_1_recomputed"] = sum(row["rule_bomb"] for row in published)
    out["all_pass"] = bool(not out["mismatches"]
                           and out["rows_compared"] == len(source))
    return out["all_pass"], out


def check_eval() -> tuple[bool, dict]:
    diag_path = ROOT / "diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8")) \
        if diag_path.is_file() else {}
    out = {"cells": {}, "all_pass": diag_path.is_file()}
    for budget in BUDGETS:
        pooled = {"episodes": 0, "survived": 0, "bombs_used": 0, "exhausted": 0,
                  "invalid": 0, "last_bomb_decisions": []}
        for seed in SEEDS:
            path = ROOT / "eval" / f"eval_d{budget}_seed{seed}.jsonl"
            summary_path = path.with_suffix(".summary.json")
            if not path.is_file() or not summary_path.is_file():
                out["cells"][f"d{budget}_s{seed}"] = {"missing": str(path)}
                out["all_pass"] = False
                continue
            rows = read_jsonl(path)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            survived = sum(1 for row in rows if row["survived"])
            bombs_used = sum(int(row["bombs_used"] or 0) for row in rows)
            exhausted = sum(1 for row in rows if row["bombs_end"] == 0)
            invalid = sum(1 for row in rows if row.get("invalid"))
            last = [int(row["bomb_decisions"][-1]) for row in rows
                    if row["bomb_decisions"]]
            cell = {
                "lines": len(rows), "survived": survived,
                "bombs_used": bombs_used, "exhausted": exhausted,
                "invalid": invalid,
                "summary_status": summary.get("status"),
                "summary_survived": summary.get("survived_total"),
                "summary_bombs_used": summary.get("bombs_used_total"),
                "summary_episodes": summary.get("episodes_total"),
                "out_sha256_match": (summary.get("out_sha256") == sha256(path)),
                "out_bytes_match": (summary.get("out_bytes")
                                    == path.stat().st_size),
                "last_bomb_mean": (round(sum(last) / len(last), 4) if last else None),
            }
            cell["agrees"] = bool(
                len(rows) == 1200 and invalid == 0
                and summary.get("status") == "complete"
                and survived == summary.get("survived_total")
                and bombs_used == summary.get("bombs_used_total")
                and summary.get("episodes_total") == len(rows))
            out["cells"][f"d{budget}_s{seed}"] = cell
            out["all_pass"] = out["all_pass"] and cell["agrees"]
            pooled["episodes"] += len(rows)
            pooled["survived"] += survived
            pooled["bombs_used"] += bombs_used
            pooled["exhausted"] += exhausted
            pooled["invalid"] += invalid
            pooled["last_bomb_decisions"].extend(last)
        rec = diag.get("budgets", {}).get(str(budget), {})
        pooled["diagnostics_survived"] = rec.get("survived")
        pooled["diagnostics_episodes"] = rec.get("episodes")
        pooled["diagnostics_bombs_spent"] = (rec.get("bomb") or {}).get(
            "bombs_spent_total")
        pooled["diagnostics_exhausted"] = (rec.get("bomb") or {}).get(
            "episodes_exhausted")
        pooled["diagnostics_match"] = bool(
            rec.get("survived") == pooled["survived"]
            and rec.get("episodes") == pooled["episodes"]
            and (rec.get("bomb") or {}).get("bombs_spent_total")
            == pooled["bombs_used"]
            and (rec.get("bomb") or {}).get("episodes_exhausted")
            == pooled["exhausted"])
        pooled["all_pass"] = bool(
            pooled["episodes"] == 3600 and pooled["invalid"] == 0
            and pooled["diagnostics_match"])
        out[f"pooled_d{budget}"] = pooled
        out["all_pass"] = out["all_pass"] and pooled["all_pass"]
    return out["all_pass"], out


def check_ckpts() -> tuple[bool, dict]:
    manifest_path = ROOT / "ckpt_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) \
        if manifest_path.is_file() else {"files": {}}
    out = {"seeds": {}, "all_pass": manifest_path.is_file()}
    for seed in SEEDS:
        report_path = ROOT / "train" / f"seed{seed}.json"
        if not report_path.is_file():
            out["seeds"][str(seed)] = {"missing": str(report_path)}
            out["all_pass"] = False
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        ckpt = pathlib.Path(report["ckpt"]["path"])
        digest = sha256(ckpt) if ckpt.is_file() else None
        rel = f"ckpt/seed{seed}/policy36.pt"
        entry = manifest["files"].get(rel, {})
        cell = {
            "path": str(ckpt), "exists": ckpt.is_file(), "sha256": digest,
            "report_sha256": report["ckpt"]["sha256"],
            "report_match": digest == report["ckpt"]["sha256"],
            "manifest_sha256": entry.get("sha256"),
            "manifest_match": digest == entry.get("sha256"),
            "bytes_match": (entry.get("bytes") ==
                            (ckpt.stat().st_size if ckpt.is_file() else None)),
        }
        cell["agrees"] = bool(cell["report_match"] and cell["manifest_match"]
                              and cell["bytes_match"])
        out["seeds"][str(seed)] = cell
        out["all_pass"] = out["all_pass"] and cell["agrees"]
    return out["all_pass"], out


def check_manifest(dest: pathlib.Path) -> tuple[bool, dict]:
    path = dest / "manifest.json"
    if not path.is_file():
        return False, {"missing": str(path)}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    out = {"root": str(dest), "files": len(manifest.get("files", {})),
           "bad": [], "all_pass": True}
    for rel, entry in manifest.get("files", {}).items():
        target = dest / rel
        if not target.is_file():
            out["bad"].append({"file": rel, "why": "missing"})
            continue
        if sha256(target) != entry["sha256"] or target.stat().st_size != entry["bytes"]:
            out["bad"].append({"file": rel, "why": "hash/size mismatch"})
    out["all_pass"] = bool(not out["bad"] and out["files"] > 0)
    return out["all_pass"], out


def main(argv: list[str]) -> int:
    dest = pathlib.Path(argv[1]) if len(argv) > 1 else (
        REPO / "Document" / "Update" / "Alpha" / "v8.5.0" / "evidence" / "DISTILL")
    report: dict = {"checks": {}, "all_pass": True}
    for name, fn in (("targets", check_targets), ("eval", check_eval),
                     ("ckpts", check_ckpts), ("manifest",
                                              lambda: check_manifest(dest))):
        ok, detail = fn()
        report["checks"][name] = {"all_pass": ok, "detail": detail}
        report["all_pass"] = report["all_pass"] and ok
        print(f"[verify] {name}: {'PASS' if ok else 'FAIL'}")
    out = ROOT / "verify.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(f"[verify] all_pass={report['all_pass']} -> {out}")
    return 0 if report["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
