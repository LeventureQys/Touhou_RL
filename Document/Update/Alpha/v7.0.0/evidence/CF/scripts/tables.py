#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — render the diagnostics tables as markdown.

Reads ``diagnostics.json`` and prints the tables used verbatim in ``RUN.md``.
No number is recomputed here: everything is read from the diagnostics file.
"""

from __future__ import annotations

import argparse
import json
import pathlib

LEVELS = (1, 2, 4)
SEEDS = (0, 1, 2)
WINDOWS = (11, 12, 17, 18)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", required=True)
    args = parser.parse_args(argv)
    data = json.loads(pathlib.Path(args.diagnostics).read_text(encoding="utf-8"))
    cells = data["cells"]
    pooled = data["pooled_by_level"]

    print("### T1 pooled by level\n")
    print("| frames/decision | decisions cap | episodes | survival frames mean | median | q1 | q3 | max | at 600 frames | rate |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in data["side_by_side"]:
        print(f"| **{row['frames_per_decision']}** | {row['decisions_cap']} | "
              f"{row['episodes']} | {row['survival_frames_mean']} | "
              f"{row['survival_frames_median']} | {row['survival_frames_q1']} | "
              f"{row['survival_frames_q3']} | {row['survival_frames_max']} | "
              f"{row['reached_600_frames']} | {row['reached_600_rate']} |")
    print()

    print("### T2 per-decision / per-frame risk (descriptive)\n")
    print("| frames/decision | deaths | censored at 600 | decisions attempted | risk / decision (KM) | risk / frame (KM) | naive deaths/decision | implied mean decisions | implied mean frames | observed mean decisions | observed mean frames |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for level in LEVELS:
        risk = pooled[str(level)]["risk"]
        row = next(r for r in data["side_by_side"]
                   if r["frames_per_decision"] == level)
        print(f"| **{level}** | {risk['deaths']} | {risk['censored_at_cap']} | "
              f"{risk['decisions_attempted']} | {risk['risk_per_decision_km']} | "
              f"{risk['risk_per_frame_km']} | {risk['risk_per_decision_naive']} | "
              f"{risk['implied_mean_decisions_km']} | "
              f"{risk['implied_mean_frames_km']} | {row['mean_decisions_walked']} | "
              f"{pooled[str(level)]['pooled']['survival_frames_observed']['mean']} |")
    print()

    print("### T3 per seed (pooled over the four dev windows; 1,200 episodes each)\n")
    print("| seed | frames/decision | survival frames mean | median | max | at 600 | risk / decision |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for seed in SEEDS:
        for row in data["per_seed_by_level"][str(seed)]:
            print(f"| {seed} | {row['frames_per_decision']} | "
                  f"{row['survival_frames_mean']} | {row['survival_frames_median']} | "
                  f"{row['survival_frames_max']} | {row['reached_600_frames']} | "
                  f"{row['risk_per_decision_km']} |")
    print()

    print("### T4 per window (pooled over the three seeds; 900 episodes each)\n")
    print("| window | frames/decision | survival frames mean | median | max | at 600 | rate |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for window in WINDOWS:
        for row in data["per_window_by_level"][str(window)]:
            print(f"| {window} | {row['frames_per_decision']} | "
                  f"{row['survival_frames_mean']} | {row['survival_frames_median']} | "
                  f"{row['survival_frames_max']} | {row['reached_600_frames']} | "
                  f"{row['reached_600_rate']} |")
    print()

    for label, key in (("T5 mean survival frames", "mean"),
                       ("T6 median survival frames", "median"),
                       ("T7 episodes that walked all 600 frames", "at600")):
        print(f"### {label}: window x seed, one row per frames level\n")
        print("| frames/decision | " + " | ".join(
            f"w{w} s{s}" for w in WINDOWS for s in SEEDS) + " |")
        print("| --- | " + " | ".join("---" for _ in WINDOWS for _ in SEEDS) + " |")
        for level in LEVELS:
            values = []
            for window in WINDOWS:
                for seed in SEEDS:
                    cell = cells[f"frames{level}_seed{seed}"]["per_window"][str(window)]
                    if key == "mean":
                        values.append(str(cell["survival_frames_rule"]["mean"]))
                    elif key == "median":
                        values.append(str(cell["survival_frames_rule"]["median"]))
                    else:
                        values.append(str(cell["reached_600_frames"]))
            print(f"| **{level}** | " + " | ".join(values) + " |")
        print()

    print("### T8 full per-cell table (frames x seed x window, 300 episodes per cell)\n")
    print("| frames | seed | window | mean | median | q1 | q3 | max | at 600 | rate |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for level in LEVELS:
        for seed in SEEDS:
            for window in WINDOWS:
                cell = cells[f"frames{level}_seed{seed}"]["per_window"][str(window)]
                q = cell["survival_frames_rule"]
                print(f"| {level} | {seed} | {window} | {q['mean']} | {q['median']} | "
                      f"{q['q1']} | {q['q3']} | {q['max']} | "
                      f"{cell['reached_600_frames']} | {cell['reached_600_rate']} |")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
