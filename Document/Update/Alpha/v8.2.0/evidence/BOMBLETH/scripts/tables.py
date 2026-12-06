#!/usr/bin/env python3
"""v8.2.0 BOMBLETH-001 — render the markdown tables of RUN.md from the JSON.

Reads ``bomb_audit.json`` + ``diagnostics.json`` (+ ``commands.tsv``,
``ab_check.json``) and prints the tables, so every number in RUN.md is copied
from a generated artefact rather than typed by hand.  No statistics.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

ARMS = ("L1", "L2", "L3")
BUDGETS = (600, 900, 1200, 1500)


def load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="the evidence directory")
    args = parser.parse_args()
    root = pathlib.Path(args.dir)
    audit = load(root / "bomb_audit.json")
    diag = load(root / "diagnostics.json")
    cells = audit["cells"]
    out: list[str] = []

    # ---- table 1: per (arm, budget) -------------------------------------
    out.append("| arm | budget | n | full segment | rate | alive mean | alive median "
               "| alive max | bombs used /ep | 1 | 2 | 3 | exhausted | first bomb dec "
               "min / med / max | emits | honoured |")
    out.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
               "---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for budget in BUDGETS:
        for arm in ARMS:
            block = cells.get(f"{arm}_d{budget}")
            if not block:
                out.append(f"| {arm} | {budget} | — | — | — | — | — | — | — | — | — "
                           f"| — | — | — | — | — |")
                continue
            used = block["bombs_used_counts"]
            fes = block["first_emit_decision"]
            fmt = (lambda v: "—" if v is None else f"{v:g}")
            out.append(
                f"| {arm} | {budget} | {block['episodes']} | {block['survived']} | "
                f"{100.0 * block['survived_fraction']:.2f}% | "
                f"{block['alive_frames']['mean']:g} | "
                f"{block['alive_frames']['median']:g} | "
                f"{block['alive_frames']['max']:g} | "
                f"{block['bombs_used_per_episode']['mean']:g} | "
                f"{used.get('1', 0)} | {used.get('2', 0)} | {used.get('3', 0)} | "
                f"{block['episodes_exhausted']} "
                f"({100.0 * block['episodes_exhausted_fraction']:.2f}%) | "
                f"{fmt(fes['min'])} / {fmt(fes['median'])} / {fmt(fes['max'])} | "
                f"{block['bomb_emits_total']} | {block['honoured_presses']} |")
    print("\n".join(out))
    out = []

    # ---- table 2: side by side per budget -------------------------------
    out.append("| budget | arm | rule | thr px | n | full segment | rate | "
               "alive mean | alive median | bombs used total | exhausted |")
    out.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for budget in BUDGETS:
        row = diag["side_by_side"].get(str(budget)) or {}
        for arm in ARMS:
            cell = row.get(arm)
            if not cell:
                continue
            out.append(
                f"| {budget} | {arm} | `{cell['bomb_rule']}` | "
                f"{cell['threshold_px']:g} | {cell['episodes']} | "
                f"{cell['survived']} | {100.0 * cell['survived_fraction']:.2f}% | "
                f"{cell['alive_frames_mean']:g} | {cell['alive_frames_median']:g} | "
                f"{cell['bombs_used_total']} | {cell['episodes_exhausted']} |")
    print("\n" + "\n".join(out))
    out = []

    # ---- table 3: bombs-used distribution detail + per-cell survivors ---
    out.append("| arm | budget | bombs_used counts {0,1,2,3} | episodes that bombed "
               "| latency frames | decisions below thr (all / lethal) |")
    out.append("| --- | ---: | --- | ---: | --- | --- |")
    for budget in BUDGETS:
        for arm in ARMS:
            block = cells.get(f"{arm}_d{budget}")
            if not block:
                continue
            c = block["bombs_used_counts"]
            out.append(
                f"| {arm} | {budget} | "
                f"{c.get('0', 0)} / {c.get('1', 0)} / {c.get('2', 0)} / {c.get('3', 0)} | "
                f"{block['episodes_that_bombed']} | {block['latency_frames']} | "
                f"{block['decisions_below_threshold_all_total']} / "
                f"{block['decisions_below_threshold_lethal_total']} |")
    print("\n" + "\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
