#!/usr/bin/env python3
"""Format the v8.5.0 DISTILL-001 artifacts as markdown tables (no statistics).

Reads only files this round wrote under ``.tmp_v850_distill/``; prints tables on
stdout so RUN.md can quote them verbatim.  Counts, rates, means, medians,
quantiles and distributions only — no test, no interval (prereg §5).
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUDGETS = (300, 600, 900)


def load(name: str) -> dict:
    path = ROOT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * float(value):.2f}%"


def num(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):.{digits}f}"


def main(argv: list[str]) -> int:
    what = argv[1] if len(argv) > 1 else "all"
    diag = load("diagnostics.json")
    train = load("train_summary.json")
    targets = load("rule_target_stats.json")
    side = diag.get("side_by_side", {})

    if what in ("all", "targets"):
        print("### rule targets (R5 on the frozen 5,166 states)\n")
        print("| item | value |")
        print("| --- | ---: |")
        print(f"| states | {num(targets.get('states'))} |")
        print(f"| `rule_bomb = 1` | {num(targets.get('rule_bomb_1'))} "
              f"({pct(targets.get('rule_bomb_1_fraction'))}) |")
        print(f"| `rule_bomb = 0` | {num((targets.get('states') or 0) - (targets.get('rule_bomb_1') or 0))} "
              f"({pct(targets.get('rule_bomb_0_fraction'))}) |")
        print()
        print("| `bombs_remaining` | states | threshold | `rule_bomb = 1` | fraction | nearest px mean | nearest px median |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for key, row in sorted(targets.get("by_bombs_remaining", {}).items()):
            near = row.get("nearest_px", {})
            threshold = {"3": "80 px", "2": "60 px", "1": "40 px"}.get(key, "—")
            print(f"| {key} | {num(row['states'])} | {threshold} | "
                  f"{num(row['rule_bomb_1'])} | {pct(row['rule_bomb_1_fraction'])} | "
                  f"{num(near.get('mean'))} | {num(near.get('median'))} |")
        print()

    if what in ("all", "train"):
        print("### training (BCE36 + 0.5 * BCE_bomb)\n")
        print("| seed | total loss e0 → e199 | BCE36 e0 → e199 | BCE_bomb e0 → e199 | final BCE36 | final BCE_bomb | final total | 36-way acc | bomb-decision acc vs R5 | ckpt sha256 |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for seed, row in sorted(train.get("seeds", {}).items()):
            print(f"| {seed} | {num(row['loss_first_epoch'])} → "
                  f"{num(row['loss_last_epoch'])} | {num(row['bce36_first_epoch'])} → "
                  f"{num(row['bce36_last_epoch'])} | {num(row['bce_bomb_first_epoch'])} → "
                  f"{num(row['bce_bomb_last_epoch'])} | {num(row['final_train_bce36'])} | "
                  f"{num(row['final_train_bce_bomb'])} | {num(row['final_train_total'])} | "
                  f"{pct(row['train_accuracy'])} | "
                  f"{pct(row['bomb_decision_accuracy_vs_rule'])} | "
                  f"`{row['ckpt']['sha256'][:16]}…` |")
        print()

    if what in ("all", "eval"):
        print("### evaluation — 3 budgets x 3 seeds x 4 windows x 300 episodes\n")
        print("| budget | episodes | survived | full-rate | alive mean | alive median | q1 | q3 | min | max |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for budget in BUDGETS:
            rec = diag.get("budgets", {}).get(str(budget))
            if not rec:
                continue
            al = rec["alive_frames"]
            print(f"| {budget} | {num(rec['episodes'])} | {num(rec['survived'])} | "
                  f"**{pct(rec['survived_fraction'])}** | {num(al['mean'])} | "
                  f"{num(al['median'])} | {num(al['q1'])} | {num(al['q3'])} | "
                  f"{num(al['min'])} | {num(al['max'])} |")
        print()
        print("| budget | episodes that pressed | bomb presses | bombs spent (honoured) | ignored presses | bombs/ep mean | median | max | histogram | exhaustion | never bombed |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
        for budget in BUDGETS:
            rec = diag.get("budgets", {}).get(str(budget))
            if not rec:
                continue
            b = rec["bomb"]
            per = b["bombs_used_per_episode"]
            hist = ", ".join(f"{k}: {v:,}" for k, v in
                             b["bombs_used_histogram"].items())
            print(f"| {budget} | {num(b['episodes_that_pressed_bomb'])} | "
                  f"{num(b['bomb_emits_total'])} | {num(b['bombs_spent_total'])} | "
                  f"{num(b['bombs_ignored_emits_total'])} | "
                  f"{num(per.get('mean'))} | {num(per.get('median'))} | "
                  f"{num(per.get('max'))} | {hist} | "
                  f"{pct(b['exhaustion_fraction'])} | {num(b['episodes_never_bombed'])} |")
        print()
        print("| budget | first-bomb decision histogram | first mean | first median | last-bomb decision histogram | last mean | last median |")
        print("| ---: | --- | ---: | ---: | --- | ---: | ---: |")
        for budget in BUDGETS:
            rec = diag.get("budgets", {}).get(str(budget))
            if not rec:
                continue
            b = rec["bomb"]
            first_h = ", ".join(f"{k}: {v:,}" for k, v in
                                b["first_bomb_decision_histogram"].items())
            last_h = ", ".join(f"{k}: {v:,}" for k, v in
                               b["last_bomb_decision_histogram"].items())
            print(f"| {budget} | {first_h} | "
                  f"{num(b['first_bomb_decision'].get('mean'))} | "
                  f"{num(b['first_bomb_decision'].get('median'))} | {last_h} | "
                  f"{num(b['last_bomb_decision'].get('mean'))} | "
                  f"{num(b['last_bomb_decision'].get('median'))} |")
        print()

    if what in ("all", "side"):
        print("### beside v8.3.0 and R5 (no test, no interval)\n")
        print("| budget | v8.5.0 full-rate | v8.3.0 | Δ vs v8.3.0 | R5 | Δ vs R5 |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for budget in BUDGETS:
            rec = side.get(str(budget))
            if not rec:
                continue
            d = rec["delta"]
            print(f"| {budget} | **{pct(rec['v850']['rate'])}** "
                  f"({num(rec['v850']['survived'])}/{num(rec['v850']['episodes'])}) | "
                  f"{pct(rec['v830']['rate'])} | {d['vs_v830_rate_pp']:+.2f} pp | "
                  f"{pct(rec['r5']['rate'])} | {d['vs_r5_rate_pp']:+.2f} pp |")
        print()
        print("| budget | alive mean (v8.5.0 / v8.3.0) | alive median (v8.5.0 / v8.3.0) | bombs/ep (v8.5.0 / v8.3.0) | first-bomb decision mean (v8.5.0 / v8.3.0) | last-bomb mean (v8.5.0) | exhaustion (v8.5.0 / v8.3.0) |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for budget in BUDGETS:
            rec = side.get(str(budget))
            if not rec:
                continue
            mine, ref = rec["v850"], rec["v830"]
            print(f"| {budget} | {num(mine['alive_mean'])} / {num(ref['alive_mean'])} | "
                  f"{num(mine['alive_median'])} / {num(ref['alive_median'])} | "
                  f"{num(mine['bombs_used_per_episode'])} / "
                  f"{num(ref['bombs_used_per_episode'])} | "
                  f"{num(mine['first_bomb_decision_mean'])} / — | "
                  f"{num(mine['last_bomb_decision_mean'])} | "
                  f"{pct(mine['exhaustion_fraction'])} / "
                  f"{pct(ref['exhaustion_fraction'])} |")
        print()

    if what in ("all", "cell"):
        print("### per (seed, window) cell\n")
        print("| budget | cell | episodes | survived | full-rate | alive mean | alive median | bombs used | exhausted | first-bomb mean | last-bomb mean |")
        print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for budget in BUDGETS:
            rec = diag.get("budgets", {}).get(str(budget))
            if not rec:
                continue
            for key, cell in rec["per_seed_window"].items():
                print(f"| {budget} | {key} | {num(cell['episodes'])} | "
                      f"{num(cell['survived'])} | {pct(cell['survived_fraction'])} | "
                      f"{num(cell['alive_frames']['mean'])} | "
                      f"{num(cell['alive_frames']['median'])} | "
                      f"{num(cell['bombs_used_total'])} | "
                      f"{num(cell['episodes_exhausted'])} | "
                      f"{num(cell['first_bomb_decision_mean'])} | "
                      f"{num(cell['last_bomb_decision_mean'])} |")
        print()

    if what in ("all", "bombs"):
        print("### predicted bomb probability by `bombs_remaining` (train-time, per seed)\n")
        for seed in sorted((train.get("seeds") or {}).keys()):
            path = ROOT / "train" / f"seed{seed}.json"
            if not path.is_file():
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            print(f"seed {seed}:")
            print()
            print("| `bombs_remaining` | states | R5 threshold | R5 positive rate | mean p(bomb) | share predicted bomb |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: |")
            for key, row in sorted(rec["bomb_probability_by_bombs_remaining"].items()):
                thr = row.get("threshold_px")
                print(f"| {key} | {num(row['states'])} | "
                      f"{'—' if thr is None else f'{thr:g} px'} | "
                      f"{pct(row['rule_bomb_1_fraction'])} | "
                      f"{num(row['mean_p_bomb'])} | "
                      f"{pct(row['share_predicted_bomb'])} |")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
