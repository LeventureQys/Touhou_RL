#!/usr/bin/env python3
"""Print the per-cell compact view of diagnostics.json (all three arms + C-fair)."""

from __future__ import annotations

import json
import pathlib

WORK = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v520_x")
ARMS = ["T", "S_stochastic", "S_greedy"]


def main() -> int:
    diag = json.loads((WORK / "diagnostics.json").read_text(encoding="utf-8"))
    for arm in ARMS:
        print(f"== {arm}")
        print("  seed win   n distinct  mean    median  max  >=300 >=360 >=420 >=480 =600")
        for seed in (0, 1, 2):
            for window in (11, 12, 17, 18):
                cell = diag["cells"][arm][f"{seed}/{window}"]
                counts = cell["counts"]
                print(f"  {seed}   {window:2d}  {cell['n']:4d} {cell['distinct']:6d} "
                      f"{cell['mean']:8.4f} {cell['median']:7.1f} {cell['max']:5.0f} "
                      f"{counts['ge300']:5d} {counts['ge360']:5d} {counts['ge420']:5d} "
                      f"{counts['ge480']:5d} {cell['count_eq_cap']:4d}")
        pooled = diag["pooled"][arm]["return_decisions"]
        print(f"  pooled n={pooled['n']} distinct={pooled['distinct']} "
              f"mean={pooled['mean']} median={pooled['median']} max={pooled['max']}")
    print("== C-fair")
    cfair = diag["cfair_reference"]["return_decisions"]
    for window in (11, 12, 17, 18):
        cell = cfair["per_window"][str(window)]
        counts = cell["counts"]
        print(f"  win {window:2d} n={cell['n']} mean={cell['mean']:.4f} "
              f"median={cell['median']:.1f} max={cell['max']:.0f} "
              f"ge300={counts['ge300']} ge360={counts['ge360']} "
              f"ge420={counts['ge420']} ge480={counts['ge480']} "
              f"eq600={cell['count_eq_cap']}")
    print("== vs C-fair raw count differences")
    for arm in ARMS:
        print(f"  {arm}: {json.dumps(diag['vs_cfair'][arm]['count_differences'])} "
              f"desc={json.dumps(diag['vs_cfair'][arm]['descriptive_differences'])}")
    print("== reference (frozen 300-decision cap)")
    for key, value in diag["reference_300_cap"].items():
        rd = value["return_decisions"]
        print(f"  {key}: n={value['n']} success(>=300)={value['success']} "
              f"mean={rd['mean']} median={rd['median']} max={rd['max']} "
              f"cells_with_success={value.get('cells_with_at_least_one_success')}")
    print("== files")
    for arm in ARMS:
        for info in diag["files"][arm]:
            print(f"  {arm} seed{info['seed']}: rows={info['rows']} "
                  f"invalid={info['invalid']} cap={info['decisions_cap_set']} "
                  f"ckpt_ok={info['ckpt_matches_assertion']}")
    print("== runner summaries vs recomputation "
          f"(all_agree={diag['runner_summaries_all_agree']})")
    for row in diag["runner_summaries"]:
        print(f"  {row['arm']} seed{row['seed']}: status={row['status']} "
              f"n={row['n']}/{row['mean_return_recomputed']} "
              f"mean={row['mean_return_summary']} "
              f"survived={row['survived']} cap={row['decisions_cap']} "
              f"n_ok={row['n_matches']} mean_ok={row['mean_matches']} "
              f"surv_ok={row['survived_matches']} cap_ok={row['cap_matches']} "
              f"ckpt_ok={row['ckpt_matches_assertion']}")
    print("== greedy determinism:",
          json.dumps(diag["greedy_determinism"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
