#!/usr/bin/env python3
"""v8.26.0 URGENCY -- read-only extra numbers (never writes eval data).

Produces ``extra_numbers.json`` and ``extra_numbers.md`` from
``.tmp_v8r0_urgency/eval/*.jsonl`` + ``summary.json``:

* the P2 tables with an **exact** (``fractions.Fraction``) one-sided Fisher tail;
* arm-vs-arm Fisher at each tier (is alpha=0.50 significantly better than 1.0?);
* per-window and per-seed tables **with distinct**;
* bomb usage split into survivors / deaths (§35.12);
* the realised threshold schedule and the emit-level urgency / scale / thr;
* the partial-sampling discipline table (what a half-read would have said);
* the monotonicity read-out of alpha.
"""

from __future__ import annotations

import json
import pathlib
import statistics
from fractions import Fraction
from math import comb

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v8r0_urgency"
EVAL = WORK / "eval"
ARMS = ("G1", "G2", "G3")
ALPHA = {"G1": 0.50, "G2": 1.00, "G3": 1.50}
TIERS = (600, 900, 1200)
SEEDS = (0, 1, 2)
WINDOWS = (11, 12, 17, 18)
BAR = {600: (237, 240), 900: (117, 240), 1200: (30, 240)}


def exact_greater(k1: int, n1: int, k2: int, n2: int) -> Fraction:
    """One-sided Fisher ``P(X >= k1)`` for ``[[k1, n1-k1], [k2, n2-k2]]``."""

    m_pos = k1 + k2
    total = n1 + n2
    numerator = sum(comb(m_pos, x) * comb(total - m_pos, n1 - x)
                    for x in range(k1, min(n1, m_pos) + 1))
    return Fraction(numerator, comb(total, n1))


def rows_of(arm: str, tier: int) -> list[dict]:
    out = []
    for seed in SEEDS:
        for window in WINDOWS:
            path = EVAL / f"eval_{arm}_d{tier}_w{window}_seed{seed}.jsonl"
            out.extend(json.loads(line) for line in
                       path.read_text().splitlines() if line.strip())
    return out


def head(rows: list[dict]) -> tuple[int, int]:
    return sum(1 for r in rows if r["survived"]), len(rows)


def pct(pair: tuple[int, int]) -> float:
    return 100.0 * pair[0] / pair[1] if pair[1] else float("nan")


def bomb_stats(rows: list[dict]) -> dict:
    def one(cell: list[dict]) -> dict:
        used = [int(r["bombs_used"] or 0) for r in cell]
        return {"n": len(cell),
                "mean": round(statistics.fmean(used), 4) if used else None,
                "median": round(statistics.median(used), 4) if used else None,
                "counts": {str(k): sum(1 for v in used if v == k)
                           for k in (0, 1, 2, 3)}}
    survived = [r for r in rows if r["survived"]]
    died = [r for r in rows if not r["survived"]]
    return {"all": one(rows), "survived": one(survived), "died": one(died)}


def main() -> int:
    json.loads((WORK / "summary.json").read_text())     # must exist
    lines: list[str] = []
    out: dict = {"arms": {}, "pairwise": {}, "partial_read": {},
                 "monotonicity": {},
                 "bars": {str(k): list(v) for k, v in BAR.items()}}

    lines.append("")
    lines.append("## Extra numbers (read-only re-derivation, `extra.py`)")
    lines.append("")

    # -- 1. P2 tables with the exact tail ---------------------------------- #
    lines.append("### P2: adaptive vs the best fixed threshold of the tier "
                 "(one-sided Fisher, exact)")
    lines.append("")
    lines.append("| arm | tier | adaptive | fixed bar | Δpp | exact p(>) | "
                 "exact fraction | p < 0.05 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for tier in TIERS:
            k, n = head(rows_of(arm, tier))
            bk, bn = BAR[tier]
            p = exact_greater(k, n, bk, bn)
            out["pairwise"][f"{arm}_vs_bar_d{tier}"] = {
                "arm": arm, "tier": tier, "adaptive": [k, n],
                "bar": [bk, bn],
                "delta_pp": round(100.0 * (k / n - bk / bn), 4),
                "p_greater": float(p), "fraction": str(p),
                "significant": bool(float(p) < 0.05)}
            lines.append(
                f"| {arm} (a{ALPHA[arm]:.2f}) | {tier} | {k}/{n} = "
                f"{100.0 * k / n:.4f}% | {bk}/{bn} = {100.0 * bk / bn:.2f}% | "
                f"{100.0 * (k / n - bk / bn):+.4f} | {float(p):.10f} | "
                f"`{str(p)[:26]}` | {'YES' if float(p) < 0.05 else 'no'} |")
    lines.append("")

    # -- 2. arm vs arm ------------------------------------------------------ #
    lines.append("### Arm vs arm at the same tier (is alpha=0.50 the reason?)")
    lines.append("")
    lines.append("| tier | A | B | A rate | B rate | Δpp | exact p(A > B) | "
                 "significant |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tier in TIERS:
        for left, right in (("G1", "G2"), ("G1", "G3"), ("G2", "G3")):
            lk, ln = head(rows_of(left, tier))
            rk, rn = head(rows_of(right, tier))
            p = exact_greater(lk, ln, rk, rn)
            out["pairwise"][f"{left}_vs_{right}_d{tier}"] = {
                "tier": tier, left: [lk, ln], right: [rk, rn],
                "delta_pp": round(100.0 * (lk / ln - rk / rn), 4),
                "p_greater": float(p), "fraction": str(p),
                "significant": bool(float(p) < 0.05)}
            lines.append(
                f"| {tier} | {left} | {right} | {lk}/{ln} = "
                f"{100.0 * lk / ln:.2f}% | {rk}/{rn} = {100.0 * rk / rn:.2f}% | "
                f"{100.0 * (lk / ln - rk / rn):+.2f} | {float(p):.10f} | "
                f"{'YES' if float(p) < 0.05 else 'no'} |")
    lines.append("")

    # -- 3. per window / per seed with distinct ---------------------------- #
    lines.append("### Per window (rate + distinct)")
    lines.append("")
    lines.append("| arm | tier | w11 | w12 | w17 | w18 | distinct w11/w12/w17/w18 |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for tier in TIERS:
            rows = rows_of(arm, tier)
            cells, dists = [], []
            for window in WINDOWS:
                cell = [r for r in rows if int(r["window"]) == window]
                k, n = head(cell)
                cells.append(f"{k}/{n}")
                dists.append(f"{statistics.fmean(int(r['distinct_cands']) for r in cell):.2f}")
            lines.append(f"| {arm} | {tier} | " + " | ".join(cells) + " | " +
                         "/".join(dists) + " |")
    lines.append("")
    lines.append("### Per seed (rate + distinct)")
    lines.append("")
    lines.append("| arm | tier | seed0 | seed1 | seed2 | distinct s0/s1/s2 | "
                 "spread pp |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for tier in TIERS:
            rows = rows_of(arm, tier)
            cells, dists, rates = [], [], []
            for seed in SEEDS:
                cell = [r for r in rows if int(r["policy_seed"]) == seed]
                k, n = head(cell)
                cells.append(f"{k}/{n}")
                rates.append(100.0 * k / n)
                dists.append(f"{statistics.fmean(int(r['distinct_cands']) for r in cell):.2f}")
            lines.append(f"| {arm} | {tier} | " + " | ".join(cells) + " | " +
                         "/".join(dists) + " | "
                         f"{max(rates) - min(rates):.2f} |")
    lines.append("")

    # -- 4. bomb usage split by outcome ------------------------------------ #
    lines.append("### Bomb usage, survivors reported apart (§35.12)")
    lines.append("")
    lines.append("| arm | tier | mean all | mean survived | mean died | "
                 "survived n | died n | bombs=0/1/2/3 (all) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for tier in TIERS:
            rows = rows_of(arm, tier)
            node = bomb_stats(rows)
            out["arms"].setdefault(arm, {})[str(tier)] = {"bombs": node}
            counts = node["all"]["counts"]
            lines.append(
                f"| {arm} | {tier} | {node['all']['mean']} | "
                f"{node['survived']['mean']} | {node['died']['mean']} | "
                f"{node['survived']['n']} | {node['died']['n']} | "
                f"{counts['0']}/{counts['1']}/{counts['2']}/{counts['3']} |")
    lines.append("")

    # -- 5. the realised threshold schedule -------------------------------- #
    lines.append("### Realised threshold schedule")
    lines.append("")
    lines.append("| arm | tier | thr@open (B=3) | thr@emit mean | "
                 "urgency@emit mean | nearest@emit mean | emits | "
                 "first-bomb decision mean / median |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for tier in TIERS:
            rows = rows_of(arm, tier)
            opens = [r["thr_at_open"] for r in rows if r.get("thr_at_open")]
            open3 = statistics.fmean(float(o["3"]) for o in opens)
            thr = [float(v) for r in rows for v in (r["emit_threshold_px"] or [])]
            urg = [float(v) for r in rows for v in (r["emit_urgency"] or [])]
            near = [float(v) for r in rows for v in (r["emit_nearest_px"] or [])
                    if v is not None]
            firsts = [int(r["first_bomb_decision"]) for r in rows
                      if r.get("first_bomb_decision") is not None]
            node = {"thr_at_open_B3": round(open3, 4),
                    "emit_thr_mean": round(statistics.fmean(thr), 4) if thr else None,
                    "emit_urgency_mean": (round(statistics.fmean(urg), 4)
                                          if urg else None),
                    "emit_nearest_mean": (round(statistics.fmean(near), 4)
                                          if near else None),
                    "emits": len(thr),
                    "first_bomb_mean": (round(statistics.fmean(firsts), 4)
                                        if firsts else None),
                    "first_bomb_median": (round(statistics.median(firsts), 4)
                                          if firsts else None)}
            out["arms"][arm][str(tier)].update(node)
            if thr and firsts:
                lines.append(
                    f"| {arm} | {tier} | {open3:.2f} | "
                    f"{node['emit_thr_mean']:.2f} | "
                    f"{node['emit_urgency_mean']:.2f} | "
                    f"{node['emit_nearest_mean']:.2f} | {node['emits']} | "
                    f"{node['first_bomb_mean']:.2f} / "
                    f"{node['first_bomb_median']:.2f} |")
            else:
                lines.append(f"| {arm} | {tier} | {open3:.2f} | n/a | n/a | "
                             f"n/a | 0 | n/a |")
    lines.append("")

    # -- 6. partial-sampling discipline ------------------------------------ #
    lines.append("### Measurement discipline: what a partial read would have said")
    lines.append("")
    lines.append("| arm | tier | after w11 | after w11+w12 | after 3 windows | "
                 "full 4 windows | swing pp |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for tier in TIERS:
            rows = rows_of(arm, tier)
            readings = []
            for upto in range(1, 5):
                cell = [r for r in rows if int(r["window"]) in WINDOWS[:upto]]
                readings.append(pct(head(cell)))
            swing = max(readings) - min(readings)
            out["partial_read"][f"{arm}_d{tier}"] = {
                "after": [round(v, 4) for v in readings],
                "swing_pp": round(swing, 4)}
            lines.append(f"| {arm} | {tier} | " +
                         " | ".join(f"{v:.2f}%" for v in readings) +
                         f" | {swing:.2f} |")
    lines.append("")

    # -- 7. monotonicity in alpha ------------------------------------------ #
    lines.append("### Monotonicity in alpha (per tier)")
    lines.append("")
    lines.append("| tier | G1 (0.50) | G2 (1.00) | G3 (1.50) | non-increasing in "
                 "alpha? | G2 vs G3 exact p |")
    lines.append("|---|---|---|---|---|---|")
    for tier in TIERS:
        values = [pct(head(rows_of(arm, tier))) for arm in ARMS]
        k2, n2 = head(rows_of("G2", tier))
        k3, n3 = head(rows_of("G3", tier))
        p23 = exact_greater(k2, n2, k3, n3)
        is_mono = all(values[i] >= values[i + 1]
                      for i in range(len(values) - 1))
        out["monotonicity"][str(tier)] = {
            "values_pct": [round(v, 4) for v in values],
            "non_increasing": bool(is_mono),
            "g2_vs_g3_p": float(p23)}
        lines.append(
            f"| {tier} | {values[0]:.4f}% | {values[1]:.4f}% | "
            f"{values[2]:.4f}% | {'YES' if is_mono else 'NO'} | "
            f"{float(p23):.6f} |")
    lines.append("")

    (WORK / "extra_numbers.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (WORK / "extra_numbers.md").write_text("\n".join(lines) + "\n",
                                           encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
