#!/usr/bin/env python3
"""Print the markdown tables of RUN.md from the diagnostics + control JSON."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v710_adapt")


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def pct(value) -> str:
    return "n/a" if value is None else f"{100.0 * float(value):.2f}%"


def num(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def main() -> int:
    diag = load("diagnostics.json")
    control = load("control_checks.json")

    print("## per-cell table\n")
    print("| seed | window | group | zero survived/n | zero rate | zero mean | "
          "zero median | post survived/n | post rate | post mean | post median | "
          "adapt mean | updates |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
          "--- | --- |")
    for cell in diag["per_cell"]:
        z, p, a = cell["zero"], cell["post"], cell["adapt"]
        print(f"| {cell['seed']} | w{cell['window']} | {cell['split']} | "
              f"{z['survived']}/{z['n']} | {pct(z['success_rate'])} | "
              f"{num(z['return_decisions']['mean'])} | "
              f"{num(z['return_decisions']['median'])} | "
              f"{p['survived']}/{p['n']} | {pct(p['success_rate'])} | "
              f"{num(p['return_decisions']['mean'])} | "
              f"{num(p['return_decisions']['median'])} | "
              f"{num(a['return_decisions']['mean'])} | {a['updates']} |")

    print("\n## pooled\n")
    for stage in ("zero", "post"):
        d = diag["pooled"][stage]
        print(f"- {stage}: {d['survived']}/{d['n']} = {pct(d['success_rate'])}; "
              f"mean {num(d['return_decisions']['mean'])}; "
              f"median {num(d['return_decisions']['median'])}")
    print(f"- descriptive difference: {diag['pooled']['descriptive_difference']}")

    print("\n## weak windows (11, 18)\n")
    for stage in ("zero", "adapt", "post"):
        d = diag["weak_windows"][stage]
        print(f"- {stage}: {d['survived']}/{d['n']} = {pct(d['success_rate'])}; "
              f"mean {num(d['return_decisions']['mean'])}; "
              f"median {num(d['return_decisions']['median'])}")
    print("\n## strong windows (12, 17)\n")
    for stage in ("zero", "adapt", "post"):
        d = diag["strong_windows"][stage]
        print(f"- {stage}: {d['survived']}/{d['n']} = {pct(d['success_rate'])}; "
              f"mean {num(d['return_decisions']['mean'])}; "
              f"median {num(d['return_decisions']['median'])}")

    print("\n## adaptation curve, pooled over the 12 cells\n")
    print("| block | episodes | mean survived decisions | mean success rate | "
          "mean policy entropy |")
    print("| --- | --- | --- | --- | --- |")
    for row in diag["adapt_curves"]["pooled_by_block"]:
        print(f"| {row['block']} | {row['episodes']} | {num(row['mean_return'])} | "
              f"{pct(row['mean_success_rate'])} | {num(row['mean_entropy'])} |")

    print("\n## adaptation curve, per cell\n")
    print("| cell | block 0 | block 1 | block 2 | block 3 |")
    print("| --- | --- | --- | --- | --- |")
    for key, curve in diag["adapt_curves"]["per_cell"].items():
        cells = []
        for entry in curve:
            cells.append(f"{num(entry['mean_return'])} (H {num(entry['entropy_mean'])})")
        while len(cells) < 4:
            cells.append("n/a")
        print(f"| {key} | " + " | ".join(cells) + " |")

    print("\n## raw counts side by side\n")
    print("| seed | window | zero survived | zero n | post survived | post n | "
          "delta survived | delta pp |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in diag["raw_counts_side_by_side"]["cells"]:
        print(f"| {row['seed']} | w{row['window']} | {row['zero']['survived']} | "
              f"{row['zero']['n']} | {row['post']['survived']} | {row['post']['n']} | "
              f"{row['delta_survived']:+d} | {row['delta_success_rate_pp']:+.2f} |")
    pooled = diag["raw_counts_side_by_side"]["pooled"]
    print(f"| — | pooled | {pooled['zero']['survived']} | "
          f"{pooled['zero']['survived'] + pooled['zero']['failed']} | "
          f"{pooled['post']['survived']} | "
          f"{pooled['post']['survived'] + pooled['post']['failed']} | "
          f"{pooled['delta_survived']:+d} | "
          f"{diag['pooled']['descriptive_difference']['success_rate_pp']:+.2f} |")

    print("\n## controls\n")
    for seed, row in control["reproducibility"].items():
        print(f"- repro seed {seed}: {row['episodes_identical']}/"
              f"{row['episodes_compared']} identical ({row['status']})")
    for seed, row in control["post_protocol_control"].items():
        f = row["post_protocol_with_frozen_ckpt"]
        z = row["zero_block"]
        p = row["post_block"]
        print(f"- seed {seed}: post protocol + frozen ckpt "
              f"{f['survived']}/{f['n']} = {pct(f['success_rate'])} | "
              f"adapt-post {p['survived']}/{p['n']} = {pct(p['success_rate'])} | "
              f"zero {z['survived']}/{z['n']} = {pct(z['success_rate'])}")

    integrity = diag["integrity"]
    print("\n## integrity\n")
    print(f"- episodes: {integrity['episodes']}")
    print(f"- updates total: {integrity['updates_total']}")
    print(f"- episode indices all disjoint: "
          f"{integrity['episode_indices_all_disjoint']}")
    print(f"- ckpt chain all ok: {integrity['ckpt_chain_all_ok']}")
    for path, info in integrity["files"].items():
        print(f"- {pathlib.Path(path).name}: {info['sha256'][:16]}… "
              f"{info['lines']} lines ({info['episodes']} episodes, "
              f"{info['blocks']} blocks), {info['bytes']} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
