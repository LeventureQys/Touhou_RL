#!/usr/bin/env python3
"""v4.7.0 BCRL-001 offline diagnostics: raw counts only, **no inference**.

Reads the round's own episode JSONL (``.tmp_v470_bcrl/train_seed<k>.jsonl``,
``.tmp_v470_bcrl/eval_armA_seed<k>.jsonl``) plus the parent arms' published
JSONL (read-only) and writes every number in ``RUN.md``:

  * per (seed, window): n / successes / rate / mean / median / q1 / q3 / min /
    max / distinct outcomes / most frequent outcome;
  * training success curve in blocks of 500 episodes (per seed and pooled);
  * pooled counts for train (12,000) and dev (3,600);
  * side-by-side raw counts for v4.4.0 (terminal, random init) and v4.5.0
    (CF supervision, stochastic) — counts only, no test, no interval.

What is deliberately absent: Fisher/permutation/CI, P1..P4 verdicts, S-*
verdicts.  Those belong to the independent analysis agent.
"""

from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import statistics
import sys
import time
from typing import Any, Iterable, Sequence

REPO = pathlib.Path(__file__).resolve().parents[1]
TMP = REPO / ".tmp_v470_bcrl"
EVID = REPO / "Document" / "Update" / "Alpha"

TRAIN_FILES = [TMP / f"train_seed{k}.jsonl" for k in range(3)]
EVAL_FILES = [TMP / f"eval_armA_seed{k}.jsonl" for k in range(3)]

REFERENCE_ARMS = {
    "v4.4.0_terminal_random_init_dev": [
        EVID / "v4.4.0" / "evidence" / "TERM" / f"eval_armA_seed{k}.jsonl"
        for k in range(3)],
    "v4.3.3_repair_dev": [
        EVID / "v4.3.3" / "evidence" / "REPAIR" / f"eval_armA_seed{k}.jsonl"
        for k in range(3)],
    "v4.5.0_cf_supervision_stochastic_dev": [
        EVID / "v4.5.0" / "evidence" / "CF" / "eval_stochastic.jsonl"],
    "v4.5.0_cf_supervision_greedy_dev": [
        EVID / "v4.5.0" / "evidence" / "CF" / "eval_greedy.jsonl"],
    "C-fair_uniform_random_dev": [
        EVID / "v4.3.2" / "evidence" / "FORK" / "eval_cfair.jsonl"],
}

TRAIN_WINDOWS = (13, 14, 15, 16)
DEV_WINDOWS = (11, 12, 17, 18)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def describe(values: Sequence[float]) -> dict[str, Any]:
    data = sorted(float(v) for v in values)
    if not data:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None,
                "min": None, "max": None, "distinct": 0, "most_frequent": None,
                "most_frequent_count": None}
    if len(data) >= 2:
        q1, _q2, q3 = statistics.quantiles(data, n=4, method="inclusive")
    else:
        q1 = q3 = data[0]
    counts = collections.Counter(values)
    top, top_n = max(counts.items(), key=lambda item: (item[1], item[0]))
    return {
        "n": len(data),
        "mean": round(statistics.fmean(data), 4),
        "median": round(statistics.median(data), 4),
        "q1": round(q1, 4), "q3": round(q3, 4),
        "min": round(data[0], 4), "max": round(data[-1], 4),
        "distinct": len(counts),
        "most_frequent": float(top),
        "most_frequent_count": int(top_n),
    }


def summarise_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    good = [row for row in rows if not row.get("invalid")]
    bad = [row for row in rows if row.get("invalid")]
    returns = [float(row["return_decisions"]) for row in good]
    survived = sum(1 for row in good if row["survived"])
    block = describe(returns)
    block.update({
        "episodes": len(rows),
        "valid": len(good),
        "invalid": len(bad),
        "successes": survived,
        "success_rate": (round(survived / len(good), 6) if good else None),
        "success_equals_full_300": all(
            bool(row["survived"]) == (float(row["return_decisions"]) == 300.0)
            for row in good),
        "mean_return_decisions": block["mean"],
    })
    return block


def by_key(rows: Sequence[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        out[str(row[key])].append(row)
    return out


def curve(rows: Sequence[dict[str, Any]], size: int = 500) -> list[dict[str, Any]]:
    out = []
    for start in range(0, len(rows), size):
        chunk = rows[start:start + size]
        if not chunk:
            continue
        stats = summarise_rows(chunk)
        out.append({
            "episodes": f"{start + 1}-{start + len(chunk)}",
            "start": start + 1, "end": start + len(chunk),
            "n": stats["valid"],
            "successes": stats["successes"],
            "success_rate": stats["success_rate"],
            "mean_return_decisions": stats["mean_return_decisions"],
            "median_return_decisions": stats["median"],
        })
    return out


def main() -> int:
    payload: dict[str, Any] = {
        "schema": "v470-bcrl-diagnostics/1",
        "round": "v4.7.0 BCRL-001",
        "prereg": ("Document/Update/Alpha/v4.7.0/PREREGISTRATION_BCRL_001.md "
                   "§3 (P1..P4 reported as raw counts here, not decided)"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "no_inference": "raw counts and descriptive statistics only; no Fisher, "
                        "no permutation, no confidence interval, no P1..P4/S-* verdict",
        "success_definition": "row['survived'] (== return_decisions == 300); "
                              "the agreement check is recorded per block",
        "inputs": {},
        "train": {},
        "eval_dev": {},
        "reference_arms": {},
    }

    # ---------------- training ----------------
    train_rows: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    per_seed_window: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    for seed, path in enumerate(TRAIN_FILES):
        rows = read_jsonl(path)
        train_rows.extend(rows)
        payload["inputs"][str(path.relative_to(REPO))] = {
            "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "records": len(rows)}
        per_seed[str(seed)] = summarise_rows(rows)
        per_seed_window[str(seed)] = {
            str(window): summarise_rows(group)
            for window, group in sorted(by_key(rows, "window").items(),
                                        key=lambda item: int(item[0]))}
        curves[str(seed)] = curve(rows)

    payload["train"] = {
        "per_seed": per_seed,
        "per_seed_window": per_seed_window,
        "curve_500": curves,
        "curve_500_pooled_by_block": [],
        "pooled": summarise_rows(train_rows),
        "windows": list(TRAIN_WINDOWS),
    }
    # pooled curve: block i of each seed, aggregated (same episode index range)
    block_count = max(len(item) for item in curves.values()) if curves else 0
    for index in range(block_count):
        chunks = [curves[str(seed)][index] for seed in range(3)
                  if index < len(curves[str(seed)])]
        if not chunks:
            continue
        total_n = sum(chunk["n"] for chunk in chunks)
        total_success = sum(chunk["successes"] for chunk in chunks)
        payload["train"]["curve_500_pooled_by_block"].append({
            "episodes": chunks[0]["episodes"],
            "n": total_n,
            "successes": total_success,
            "success_rate": round(total_success / total_n, 6) if total_n else None,
            "mean_of_seed_means": round(statistics.fmean(
                [chunk["mean_return_decisions"] for chunk in chunks]), 4),
            "per_seed_successes": [chunk["successes"] for chunk in chunks],
        })

    # ---------------- dev eval ----------------
    eval_rows: list[dict[str, Any]] = []
    ev_per_seed: dict[str, Any] = {}
    ev_per_seed_window: dict[str, Any] = {}
    for seed, path in enumerate(EVAL_FILES):
        rows = read_jsonl(path)
        eval_rows.extend(rows)
        payload["inputs"][str(path.relative_to(REPO))] = {
            "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "records": len(rows)}
        ev_per_seed[str(seed)] = summarise_rows(rows)
        ev_per_seed_window[str(seed)] = {
            str(window): summarise_rows(group)
            for window, group in sorted(by_key(rows, "window").items(),
                                        key=lambda item: int(item[0]))}

    ev_per_window: dict[str, Any] = {
        str(window): summarise_rows(group)
        for window, group in sorted(by_key(eval_rows, "window").items(),
                                    key=lambda item: int(item[0]))}
    payload["eval_dev"] = {
        "per_seed_window": ev_per_seed_window,
        "per_seed": ev_per_seed,
        "per_window": ev_per_window,
        "pooled": summarise_rows(eval_rows),
        "windows": list(DEV_WINDOWS),
        "windows_with_success": sorted(
            int(window) for window, stats in ev_per_window.items()
            if stats["successes"] > 0),
        "seeds_with_success": sorted(
            int(seed) for seed, stats in ev_per_seed.items()
            if stats["successes"] > 0),
        "n_seed_window_cells": len(ev_per_seed_window) * 4,
    }

    # ---------------- parent arms (raw counts, read-only) ----------------
    for arm, paths in REFERENCE_ARMS.items():
        rows: list[dict[str, Any]] = []
        sources = {}
        for path in paths:
            if not path.is_file():
                sources[str(path.relative_to(REPO))] = {"missing": True}
                continue
            part = read_jsonl(path)
            rows.extend(part)
            sources[str(path.relative_to(REPO))] = {
                "sha256": sha256_file(path), "records": len(part)}
        payload["reference_arms"][arm] = {
            "sources": sources, "pooled": summarise_rows(rows)}

    # ---------------- validity controls (not judged arms) ----------------
    controls: dict[str, Any] = {"note": "not judged arms; they exist only so the "
                                        "dev numbers can be read without guessing"}
    zerostep: dict[str, Any] = {}
    zerostep_rows: list[dict[str, Any]] = []
    for seed in range(3):
        path = TMP / f"zerostep_eval_seed{seed}.jsonl"
        if not path.is_file():
            continue
        rows = read_jsonl(path)
        zerostep_rows.extend(rows)
        zerostep[str(seed)] = summarise_rows(rows)
        payload["inputs"][str(path.relative_to(REPO))] = {
            "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "records": len(rows)}
    if zerostep:
        controls["zerostep_v450_ckpt_through_this_runner"] = {
            "what": "v4.5.0's supervision checkpoint evaluated by THIS round's "
                    "runner with --episodes 1200 and no learning (mode eval), "
                    "i.e. the same harness as the fine-tuned arms",
            "per_seed": zerostep,
            "pooled": summarise_rows(zerostep_rows),
        }
    det_path = TMP / "detcheck_compare.json"
    if det_path.is_file():
        det = json.loads(det_path.read_text(encoding="utf-8"))
        controls["determinism_recompute"] = {
            "what": det["purpose"],
            "compared": det["compared"],
            "identical_rows": det["identical_rows"],
            "differing_rows": det["differing_rows"],
            "differing_field_counts": det["differing_field_counts"],
            "all_identical": det["all_identical"],
            "left_returns": det["left_returns"],
            "right_returns": det["right_returns"],
        }
    payload["controls"] = controls

    out = TMP / "diagnostics.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"train pooled {payload['train']['pooled']['successes']}"
          f"/{payload['train']['pooled']['valid']}  "
          f"dev pooled {payload['eval_dev']['pooled']['successes']}"
          f"/{payload['eval_dev']['pooled']['valid']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
