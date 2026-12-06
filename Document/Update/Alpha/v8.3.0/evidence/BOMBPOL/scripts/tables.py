#!/usr/bin/env python3
"""Markdown tables for the v8.3.0 BOMBPOL-001 RUN.md. Read-only, no engine.

    python numbers.py [section]

Sections: labels train eval refs contention all (default).  Everything printed
here is a count, a rate, a mean, a median or a quantile — **no test, no
interval, no p-value** (prereg §5).
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent


def load(name: str):
    path = ROOT / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{100.0 * float(value):.2f}%"


def f4(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{float(value):.4f}"


def section_labels() -> None:
    stats = load("labels_bomb36_stats.json")
    if stats is None:
        print("labels_bomb36_stats.json missing")
        return
    print("## labels (§3)\n")
    print("| item | bomb=0 (18 actions) | bomb=1 (18 actions) |")
    print("| --- | --- | --- |")
    b0, b1 = stats["bomb0"], stats["bomb1"]
    print(f"| labels | {b0['labels']:,} | {b1['labels']:,} |")
    print(f"| safe labels | {b0['safe_labels']:,} | {b1['safe_labels']:,} |")
    print(f"| **safe rate** | **{pct(b0['safe_rate'])}** | **{pct(b1['safe_rate'])}** |")
    print(f"| alive_frames mean | {f4(b0['alive_frames']['mean'])} | "
          f"{f4(b1['alive_frames']['mean'])} |")
    print(f"| alive_frames median | {f4(b0['alive_frames']['median'])} | "
          f"{f4(b1['alive_frames']['median'])} |")
    print(f"| states where ALL of this arm is safe | {b0['states_all_safe']} | "
          f"{b1['states_all_safe']} |")
    print(f"| states where NONE is safe | {b0['states_all_unsafe']} | "
          f"{b1['states_all_unsafe']} |")
    print(f"| bomb actions that ever spent a bomb (of 18) | "
          f"{b0['bomb_labels_that_spent_a_bomb']} | "
          f"{b1['bomb_labels_that_spent_a_bomb']} |")
    print(f"| bombs spent (total) | - | {b1.get('bombs_spent_total')} |\n")
    print(f"states: {stats['states']:,}, rows with 36 labels: "
          f"{stats['rows_with_36_labels']:,} "
          f"({pct(stats['complete_fraction'])}), H = {stats['H']}, "
          f"labels total: {stats['labels_total']:,}\n")
    contrast = stats["contrast"]
    print(f"per (state, candidate) pair, n = {contrast['unit']}: "
          f"bomb=1 keeps you alive **longer** on {contrast['bomb1_alive_gt_bomb0']:,}, "
          f"**equal** on {contrast['bomb1_alive_eq_bomb0']:,}, "
          f"**shorter** on {contrast['bomb1_alive_lt_bomb0']:,}; "
          f"safe-rate delta = {pct(contrast['safe_rate_delta_bomb1_minus_bomb0'])} "
          f"points\n")
    print("| alive_frames bucket | bomb=0 | bomb=1 |")
    print("| --- | --- | --- |")
    for key in b0["alive_frames_histogram"]:
        print(f"| {key} | {b0['alive_frames_histogram'][key]:,} | "
              f"{b1['alive_frames_histogram'][key]:,} |")
    print()


def section_train() -> None:
    rec = load("train_summary.json")
    if rec is None:
        print("train_summary.json missing")
        return
    print("## train (§4)\n")
    print("| seed | states | labels | loss epoch 0 | loss epoch 199 | final BCE | "
          "train acc | mean p(bomb=0) | mean p(bomb=1) | ckpt sha256 | wall s |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for seed, block in sorted(rec["seeds"].items()):
        print(f"| {seed} | {block['states']:,} | {block['labels']:,} | "
              f"{f4(block['loss_first_epoch'])} | {f4(block['loss_last_epoch'])} | "
              f"{f4(block['final_train_bce'])} | {pct(block['train_accuracy'])} | "
              f"{f4(block.get('mean_predicted_prob_bomb0'))} | "
              f"{f4(block.get('mean_predicted_prob_bomb1'))} | "
              f"`{block['ckpt']['sha256'][:16]}…` | {block['wall_s']:.1f} |")
    print()


def section_eval() -> None:
    diag = load("diagnostics.json")
    if diag is None:
        print("diagnostics.json missing")
        return
    print("## eval (§5)\n")
    print("| budget (decisions) | episodes | survived | full-rate | alive mean | "
          "alive median | q1 | q3 | min | max |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        a = block["alive_frames"]
        print(f"| {budget} | {block['episodes']:,} | {block['survived']:,} | "
              f"**{pct(block['survived_fraction'])}** | {f4(a['mean'])} | "
              f"{f4(a['median'])} | {f4(a['q1'])} | {f4(a['q3'])} | {a['min']:.0f} | "
              f"{a['max']:.0f} |")
    print()
    print("| budget | seeds that bombed | bombs spent | bombs/ep mean | median | "
          "max | histogram {bombs/ep: episodes} | exhaustion | never bombed |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        b = block["bomb"]
        u = b["bombs_used_per_episode"]
        hist = ", ".join(f"{k}: {v:,}" for k, v in
                         sorted(b["bombs_used_histogram"].items(),
                                key=lambda kv: int(kv[0])))
        print(f"| {budget} | {b['episodes_that_pressed_bomb']:,} / "
              f"{block['episodes']:,} | {b['bombs_spent_total']:,} | "
              f"{f4(u['mean'])} | {f4(u['median'])} | {u['max']:.0f} | {hist} | "
              f"{pct(b['exhaustion_fraction'])} | {b['episodes_never_bombed']:,} |")
    print()
    print("| budget | first-bomb decision | mean | median | min | max |")
    print("| --- | --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        fb = block["bomb"]["first_bomb_decision"]
        hist = block["bomb"]["first_bomb_decision_histogram"]
        cells = ", ".join(f"{k}: {v:,}" for k, v in hist.items())
        print(f"| {budget} | {cells} | {f4(fb.get('mean'))} | "
              f"{f4(fb.get('median'))} | {fb.get('min', 0):.0f} | "
              f"{fb.get('max', 0):.0f} |")
    print()
    print("| budget | seed | episodes | survived | full-rate | alive mean | "
          "alive median | bombs used |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        for seed, cell in sorted(block["per_seed"].items()):
            a = cell["alive_frames"]
            print(f"| {budget} | {seed} | {cell['episodes']:,} | "
                  f"{cell['survived']:,} | {pct(cell['survived'] / cell['episodes'])}"
                  f" | {f4(a['mean'])} | {f4(a['median'])} | "
                  f"{cell['bombs_used_total']:,} |")
    print()
    print("| budget | seed/window | episodes | survived | alive mean | alive "
          "median | bombs used | exhausted |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        for key, cell in sorted(block["per_seed_window"].items()):
            a = cell["alive_frames"]
            print(f"| {budget} | {key} | {cell['episodes']:,} | "
                  f"{cell['survived']:,} | {f4(a['mean'])} | {f4(a['median'])} | "
                  f"{cell['bombs_used_total']:,} | {cell['episodes_exhausted']:,} |")
    print()


def section_bomb() -> None:
    diag = load("diagnostics.json")
    if diag is None:
        print("diagnostics.json missing")
        return
    print("## bomb behaviour (§7)\n")
    print("| budget | episodes that pressed bomb | bomb presses | admitted by the "
          "game | presses ignored | bombs spent | bombs/ep (mean / median / max) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        b = block["bomb"]
        u = b["bombs_used_per_episode"]
        print(f"| {budget} | {b['episodes_that_pressed_bomb']:,} / "
              f"{block['episodes']:,} | {b['bomb_emits_total']:,} | "
              f"{b['bombs_spent_total']:,} | "
              f"{b['bombs_ignored_emits_total']:,} | {b['bombs_spent_total']:,} | "
              f"{f4(u['mean'])} / {f4(u['median'])} / {u['max']:.0f} |")
    print()
    print("| budget | bombs/ep histogram | episodes that ended on 0 bombs | "
          "exhaustion | episodes that never bombed |")
    print("| --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        b = block["bomb"]
        hist = ", ".join(f"{k}: {v:,}" for k, v in
                         sorted(b["bombs_used_histogram"].items(),
                                key=lambda kv: int(kv[0])))
        print(f"| {budget} | {hist} | {b['episodes_exhausted']:,} | "
              f"{pct(b['exhaustion_fraction'])} | {b['episodes_never_bombed']:,} |")
    print()
    print("| budget | first-bomb decision histogram | mean | median | min | max |")
    print("| --- | --- | --- | --- | --- | --- |")
    for budget, block in sorted(diag["budgets"].items(), key=lambda kv: int(kv[0])):
        b = block["bomb"]
        fb = b["first_bomb_decision"]
        hist = ", ".join(f"{k}: {v:,}" for k, v in
                         b["first_bomb_decision_histogram"].items())
        print(f"| {budget} | {hist} | {f4(fb.get('mean'))} | "
              f"{f4(fb.get('median'))} | {fb.get('min', 0):.0f} | "
              f"{fb.get('max', 0):.0f} |")
    print()


def section_refs() -> None:
    diag = load("diagnostics.json")
    if diag is None:
        print("diagnostics.json missing")
        return
    print("## side by side (§6, no test)\n")
    refs = diag["references"]
    print("| arm | 300 decisions | 600 decisions | 900 decisions | source |")
    print("| --- | --- | --- | --- | --- |")
    print(f"| no bomb at all (v4.5.0 `S`, 18 actions) | "
          f"{pct(refs['nobomb']['rate'])} ({refs['nobomb']['survived']}/"
          f"{refs['nobomb']['episodes']:,}) | not run at this budget | not run at "
          f"this budget | v8.0.0 BOMB RUN.md §4 |")
    rule = refs["rule_80px"]
    print(f"| script rule, 80 px | {pct(rule['rate']['300'])} | "
          f"{pct(rule['rate']['600'])} | {pct(rule['rate']['900'])} | "
          f"v8.0.0 (300) + v8.3.0 prereg §0 (600/900, quoted) |")
    row = ["| **v8.3.0 36-action policy (this round)**"]
    for budget in ("300", "600", "900"):
        block = diag["budgets"].get(budget)
        row.append(f" **{pct(block['survived_fraction'])}** "
                   f"({block['survived']:,}/{block['episodes']:,})" if block else " -")
    row.append("| this round |")
    print(" ".join(row) + " |")
    print()


def section_contention() -> None:
    path = ROOT / "contention.tsv"
    if not path.is_file():
        print("contention.tsv missing")
        return
    rows = [line.split("\t") for line in
            path.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    if not rows:
        print("contention.tsv empty")
        return
    print("## contention record\n")
    print(f"samples: {len(rows)}, from {rows[0][0]} to {rows[-1][0]}\n")
    print("| timestamp | states collected | load1 | load5 | th08 processes | "
          "this round's |")
    print("| --- | --- | --- | --- | --- | --- |")
    step = max(1, len(rows) // 24)
    for row in rows[::step]:
        print(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} |")
    if rows[-1] is not rows[::step][-1]:
        row = rows[-1]
        print(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} |")
    print()


def main() -> int:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    table = {"labels": section_labels, "train": section_train,
             "eval": section_eval, "refs": section_refs,
             "bomb": section_bomb, "contention": section_contention}
    if what == "all":
        for name in ("labels", "train", "eval", "bomb", "refs"):
            table[name]()
            print()
        return 0
    action = table.get(what)
    if action is None:
        print("usage: numbers.py [%s|all]" % "|".join(sorted(table)))
        return 64
    action()
    return 0


if __name__ == "__main__":
    sys.exit(main())
