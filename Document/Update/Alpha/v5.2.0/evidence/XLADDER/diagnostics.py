#!/usr/bin/env python3
"""v5.2.0 XLADDER-001 offline diagnostics — raw counts and descriptive statistics.

**No statistical inference.**  No Fisher, no permutation, no interval, no P1/P2
verdict: the prereg keeps those for the analysis pass.  This file only reduces the
round's own ``*.jsonl`` rows to

* per (arm, seed, window) cells: n / mean / median / Q1 / Q3 / min / max /
  count(>=300) / count(>=360) / count(>=420) / count(>=480) / count(=600);
* per seed, pooled, and per-arm pooled versions of the same;
* the raw count differences against the frozen ``C-fair`` baseline (recomputed
  here from its own file, never copied out of a document);
* the frozen 600-decision reference numbers, also recomputed from their own files;
* the integrity checks that make the above readable (cap, row counts, invalid,
  checkpoint sha256 per row).

``quantiles()`` is the runner's own function (imported, not re-implemented), so
"Q1/Q3" here is the same arithmetic the runner writes into every ``summary.json``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import statistics
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
WORK = REPO / ".tmp_v520_x"
EVID = REPO / "Document/Update/Alpha"
sys.path.insert(0, str(REPO))

WINDOWS = (11, 12, 17, 18)
SEEDS = (0, 1, 2)
CAP = 600
TAILS = (300, 360, 420, 480, 540, 600)


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M432 = load_module("v432_fork_arm_for_stats", REPO / "tools/rl/v432_fork_arm.py")
QUANT = M432.quantiles


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def describe(values: list[float]) -> dict:
    """Quantiles from the runner's own function + tail counts (raw integers)."""

    out = dict(QUANT(values))
    out["counts"] = {f"ge{threshold}": int(sum(1 for v in values if v >= threshold))
                     for threshold in TAILS}
    out["count_eq_cap"] = int(sum(1 for v in values if v == CAP))
    out["counts"]["survived"] = out["count_eq_cap"]
    out["distinct"] = len({float(v) for v in values})
    return out


def rows_of(rows: list[dict], window: int) -> list[float]:
    return [float(row["return_decisions"]) for row in rows
            if int(row["window"]) == int(window)]


def main() -> int:
    created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    arm_files = {
        "T": [(seed, WORK / f"t_T_seed{seed}.jsonl") for seed in SEEDS],
        "S_stochastic": [(seed, WORK / f"eval_S_stochastic_seed{seed}.jsonl")
                         for seed in SEEDS],
        "S_greedy": [(seed, WORK / f"eval_S_greedy_seed{seed}.jsonl")
                     for seed in SEEDS],
    }

    payload: dict = {
        "schema": "v520-xdiagnostics/1",
        "producer": ".tmp_v520_x/py/diagnostics.py",
        "created_at": created,
        "prereg": "Document/Update/Alpha/v5.2.0/PREREGISTRATION_XLADDER_001.md",
        "no_inference": ("raw counts and descriptive statistics only: no Fisher, "
                         "no permutation, no confidence interval, no P1/P2 verdict"),
        "conventions": {
            "unit": "decisions (2 frames each; the 600-decision cap = 1,200 frames)",
            "return_decisions": ("number of surviving decisions; right-censored at "
                                 f"{CAP}"),
            "success_at_300": ("return_decisions >= 300, i.e. the old 600-frame "
                               "segment length was survived inside the new budget"),
            "quantiles": ("tools/rl/v432_fork_arm.py::quantiles (statistics."
                          "quantiles, n=4, method=inclusive) — the runner's own "
                          "arithmetic, imported not re-implemented"),
            "cells": "each (seed, window) cell is 300 episodes",
        },
        "arms": {}, "cells": {}, "per_seed": {}, "pooled": {}, "files": {},
        "integrity": {"problems": []},
    }

    pooled_values: dict[str, list[float]] = {}
    for arm, entries in arm_files.items():
        arm_rows: list[dict] = []
        arm_files_info: list[dict] = []
        cells: dict[str, dict] = {}
        per_seed: dict[str, dict] = {}
        for seed, path in entries:
            if not path.is_file():
                payload["integrity"]["problems"].append(
                    {"arm": arm, "seed": seed, "problem": "missing file",
                     "path": str(path)})
                continue
            rows = read_rows(path)
            caps = {int(row.get("decisions_cap") or -1) for row in rows}
            sha = sha256_file(path)
            ckpts = {row.get("ckpt_sha256") for row in rows
                     if row.get("ckpt_sha256")}
            seeds_in_rows = {int(row.get("seed", row.get("policy_seed", -1)))
                             for row in rows}
            windows_in_rows = sorted({int(row["window"]) for row in rows})
            invalid = [row for row in rows if row.get("invalid")]
            arm_files_info.append({
                "arm": arm, "seed": seed, "path": str(path), "sha256": sha,
                "bytes": path.stat().st_size, "rows": len(rows),
                "invalid": len(invalid),
                "decisions_cap_set": sorted(caps),
                "seeds_in_rows": sorted(seeds_in_rows),
                "windows": windows_in_rows,
                "ckpt_sha256_in_rows": sorted(c for c in ckpts if c),
            })
            if caps != {CAP}:
                payload["integrity"]["problems"].append(
                    {"arm": arm, "seed": seed, "problem": "decisions_cap",
                     "got": sorted(caps), "expected": CAP})
            if len(rows) != 300 * len(WINDOWS):
                payload["integrity"]["problems"].append(
                    {"arm": arm, "seed": seed, "problem": "row count",
                     "got": len(rows), "expected": 300 * len(WINDOWS)})
            if invalid:
                payload["integrity"]["problems"].append(
                    {"arm": arm, "seed": seed, "problem": "invalid episodes",
                     "n": len(invalid),
                     "errors": [row.get("error") for row in invalid][:5]})
            if seeds_in_rows != {seed}:
                payload["integrity"]["problems"].append(
                    {"arm": arm, "seed": seed, "problem": "seed column",
                     "got": sorted(seeds_in_rows)})

            seed_cells: dict[str, dict] = {}
            for window in WINDOWS:
                values = rows_of(rows, window)
                cell = describe(values)
                cell["n"] = len(values)
                seed_cells[str(window)] = cell
                cells[f"{seed}/{window}"] = {"arm": arm, "seed": seed,
                                             "window": window, **cell}
            per_seed[str(seed)] = {
                "n": len(rows),
                "cell_n": {str(w): seed_cells[str(w)]["n"] for w in WINDOWS},
                "return_decisions": describe([float(row["return_decisions"])
                                              for row in rows]),
                "per_window": seed_cells,
            }
            arm_rows.extend(rows)
        arm_values = [float(row["return_decisions"]) for row in arm_rows]
        pooled_values[arm] = arm_values
        payload["files"][arm] = arm_files_info
        payload["cells"][arm] = cells
        payload["per_seed"][arm] = per_seed
        payload["pooled"][arm] = {"n": len(arm_values),
                                  "return_decisions": describe(arm_values)}

    # ---- frozen C-fair baseline: recomputed from its own 1,200 rows -----------
    cfair_path = EVID / "v5.1.0/evidence/LADDER/cfair_1200.jsonl"
    cfair_rows = read_rows(cfair_path)
    cfair_values = [float(row["return_decisions"]) for row in cfair_rows]
    cfair = describe(cfair_values)
    cfair["n"] = len(cfair_values)
    cfair["per_window"] = {str(window): describe(rows_of(cfair_rows, window))
                           for window in WINDOWS}
    payload["cfair_reference"] = {
        "source": str(cfair_path.relative_to(REPO)),
        "sha256": sha256_file(cfair_path),
        "note": ("the frozen 1,200-frame C-fair sample from v5.1.0, read-only and "
                 "NOT re-run this round; recomputed here so the comparison uses the "
                 "same statistic definitions"),
        "return_decisions": cfair,
        "counts": cfair["counts"],
    }

    # ---- raw count differences vs C-fair (no test) ---------------------------
    def diff_block(values: list[float]) -> dict:
        return {
            "n": len(values),
            "count_differences": {
                f"ge{threshold}": int(sum(1 for v in values if v >= threshold))
                - int(cfair["counts"][f"ge{threshold}"]) for threshold in TAILS},
            "count_differences_note": ("raw integer difference (arm count minus "
                                       "C-fair count); no test, no interval"),
            "descriptive_differences": {
                key: (None if cfair.get(key) is None or QUANT(values).get(key) is None
                      else round(float(QUANT(values)[key]) - float(cfair[key]), 4))
                for key in ("mean", "median", "q1", "q3", "max")},
            "descriptive_differences_note": ("arithmetic difference of the two "
                                             "descriptive statistics; not a test "
                                             "statistic and not an effect size"),
        }

    payload["vs_cfair"] = {arm: diff_block(values)
                           for arm, values in pooled_values.items()}
    payload["vs_cfair"]["note"] = (
        "C-fair has n=1,200 episodes over the same four dev windows and the same "
        "600-decision budget; the arms have n=3,600.  Every number here is a raw "
        "count or a difference of two descriptive statistics.")

    # ---- frozen 600-decision (300-decision cap) reference, recomputed --------
    reference: dict = {}
    t_files = [EVID / f"v4.4.0/evidence/TERM/eval_armA_seed{k}.jsonl" for k in SEEDS]
    t_rows: list[dict] = []
    for path in t_files:
        if path.is_file():
            t_rows.extend(read_rows(path))
    if t_rows:
        values = [float(row["return_decisions"]) for row in t_rows]
        cells_with_success = 0
        for index, path in enumerate(t_files):
            if not path.is_file():
                continue
            rows = read_rows(path)
            for window in WINDOWS:
                if any(float(row["return_decisions"]) >= 300 for row in rows
                       if int(row["window"]) == window):
                    cells_with_success += 1
        reference["T_300_cap"] = {
            "source": [str(p.relative_to(REPO)) for p in t_files],
            "n": len(values), "success": int(sum(1 for v in values if v >= 300)),
            "cells_with_at_least_one_success": cells_with_success,
            "return_decisions": describe(values)}
    for kind, name in (("stochastic", "S_stochastic_300_cap"),
                       ("greedy", "S_greedy_300_cap")):
        path = EVID / f"v4.5.0/evidence/CF/eval_{kind}.jsonl"
        if not path.is_file():
            continue
        rows = read_rows(path)
        values = [float(row["return_decisions"]) for row in rows]
        cells_with_success = 0
        for seed in SEEDS:
            for window in WINDOWS:
                if any(float(row["return_decisions"]) >= 300 for row in rows
                       if int(row["seed"]) == seed
                       and int(row["window"]) == window):
                    cells_with_success += 1
        reference[name] = {
            "source": str(path.relative_to(REPO)),
            "n": len(values), "success": int(sum(1 for v in values if v >= 300)),
            "cells_with_at_least_one_success": cells_with_success,
            "return_decisions": describe(values)}
    payload["reference_300_cap"] = reference
    payload["reference_300_cap_note"] = (
        "the frozen 600-frame (300-decision cap) numbers, recomputed from the "
        "v4.4.0/v4.5.0 evidence files; they are a different task length and are "
        "listed side by side only, never compared as equivalent")

    # ---- checkpoint assertions (recorded, not re-derived) --------------------
    ck = WORK / "ckpt_assertions.json"
    if ck.is_file():
        ck_payload = json.loads(ck.read_text(encoding="utf-8"))
        payload["ckpt_assertions"] = {"all_match": ck_payload["all_match"],
                                      "rows": ck_payload["rows"]}

    # ---- cross-check: every row's ckpt matches the assertion -----------------
    matches = {(row["arm"], row["seed"]): row.get("actual_sha256")
               for row in payload.get("ckpt_assertions", {}).get("rows", [])}
    for arm, infos in payload["files"].items():
        for info in infos:
            expected = matches.get((("S" if arm.startswith("S") else "T"),
                                    info["seed"]))
            got = info.get("ckpt_sha256_in_rows") or []
            info["ckpt_matches_assertion"] = (
                None if not got else bool(expected) and got == [expected])

    # ---- runner summaries: the runner's own numbers, cross-checked ----------
    summary_rows: list[dict] = []
    for arm in arm_files:
        for seed in SEEDS:
            if arm == "T":
                path = WORK / f"work/runs/v520-t-seed{seed}/summary.json"
                kind = "v432-fork-run/1"
            else:
                mode_kind = ("stochastic" if arm.endswith("stochastic")
                             else "greedy")
                path = WORK / f"eval_S_{mode_kind}_seed{seed}.summary.json"
                kind = "v450-cf-eval-summary/1"
            if not path.is_file():
                summary_rows.append({"arm": arm, "seed": seed,
                                     "path": str(path), "exists": False})
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            mine = payload["per_seed"].get(arm, {}).get(str(seed), {}).get(
                "return_decisions", {})
            if arm == "T":
                theirs_n = summary.get("episodes_valid")
                theirs_mean = (summary.get("return_decisions") or {}).get("mean")
                theirs_survived = summary.get("survived")
                theirs_cap = summary.get("decisions_cap")
                theirs_ckpt = ((summary.get("arm") or {}).get("loaded_policy")
                               or {}).get("sha256")
                status = ("complete" if summary.get("aborted") is None else
                          "aborted")
                invalid = summary.get("episodes_invalid")
            else:
                theirs_n = summary.get("episodes_total")
                theirs_survived = summary.get("survived_total")
                theirs_cap = summary.get("decisions_cap")
                theirs_ckpt = (summary.get("ckpt") or {}).get("sha256")
                status = summary.get("status")
                invalid = 0
                means = [(window.get("return_decisions") or {}).get("mean")
                         for window in (summary.get("per_window") or {}).values()]
                weighted = sum(float(value) * 300 for value in means
                               if value is not None) / max(len(means), 1) / 300.0
                theirs_mean = round(weighted, 4) if means else None
            summary_rows.append({
                "arm": arm, "seed": seed, "path": str(path), "exists": True,
                "schema": summary.get("schema"), "expected_schema": kind,
                "status": status, "decisions_cap": theirs_cap,
                "n": theirs_n, "invalid": invalid,
                "survived": theirs_survived,
                "mean_return_summary": theirs_mean,
                "mean_return_recomputed": mine.get("mean"),
                "n_matches": theirs_n == mine.get("n"),
                "mean_matches": (theirs_mean is not None
                                 and abs(float(theirs_mean)
                                         - float(mine.get("mean") or 0)) < 1e-4),
                "survived_matches": theirs_survived == mine.get("count_eq_cap"),
                "cap_matches": theirs_cap == CAP,
                "ckpt_sha256": theirs_ckpt,
                "ckpt_matches_assertion": (
                    None if not theirs_ckpt else
                    theirs_ckpt == matches.get((("S" if arm.startswith("S")
                                                 else "T"), seed))),
            })
    payload["runner_summaries"] = summary_rows
    payload["runner_summaries_all_agree"] = bool(
        summary_rows and all(row.get("n_matches") and row.get("mean_matches")
                             and row.get("survived_matches")
                             and row.get("cap_matches")
                             and row.get("ckpt_matches_assertion") in (True, None)
                             for row in summary_rows))

    # ---- greedy determinism: 12 distinct trajectories, not 3,600 samples ----
    greedy_rows = [row for info in payload["files"].get("S_greedy", [])
                   for row in read_rows(pathlib.Path(info["path"]))]
    outcomes = {(int(row["seed"]), int(row["window"]),
                 float(row["return_decisions"]), bool(row["survived"]),
                 row["first_death_offset"]) for row in greedy_rows}
    per_cell_distinct = {
        f"{seed}/{window}": len({(float(row["return_decisions"]),
                                  bool(row["survived"]),
                                  row["first_death_offset"])
                                 for row in greedy_rows
                                 if int(row["seed"]) == seed
                                 and int(row["window"]) == window})
        for seed in SEEDS for window in WINDOWS}
    payload["greedy_determinism"] = {
        "rows": len(greedy_rows),
        "distinct_outcomes": len(outcomes),
        "per_cell_distinct": per_cell_distinct,
        "cells": 12,
        "note": ("greedy is argmax on a deterministic engine from a fixed start "
                 "state, so each (seed, window) cell repeats ONE trajectory 300 "
                 "times: the 3,600 greedy rows are 12 distinct outcomes, not "
                 "3,600 independent samples (prereg §6)"),
    }

    out = WORK / "diagnostics.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print("integrity problems:", json.dumps(payload["integrity"]["problems"]))
    for arm in payload["pooled"]:
        rd = payload["pooled"][arm]["return_decisions"]
        print(f"{arm}: n={rd['n']} mean={rd['mean']} median={rd['median']} "
              f"q1={rd['q1']} q3={rd['q3']} max={rd['max']} "
              f"ge300={rd['counts']['ge300']} ge360={rd['counts']['ge360']} "
              f"ge420={rd['counts']['ge420']} ge480={rd['counts']['ge480']} "
              f"eq600={rd['count_eq_cap']}")
    print("C-fair:", json.dumps(payload["cfair_reference"]["counts"]),
          "mean", payload["cfair_reference"]["return_decisions"]["mean"],
          "median", payload["cfair_reference"]["return_decisions"]["median"])
    print("->", out)
    return 0 if not payload["integrity"]["problems"] else 3


if __name__ == "__main__":
    sys.exit(main())
