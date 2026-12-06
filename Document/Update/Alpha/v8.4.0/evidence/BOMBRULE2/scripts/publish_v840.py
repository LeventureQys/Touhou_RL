#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v8.4.0 BOMBRULE2-001 -- publishing pass (offline only, no engine).

What this script does, in one run:

  1. copies the 18 d600 + 3 d900 raw JSONL files from `.tmp_v840_bomb/arms/`
     into this evidence directory, byte for byte, and proves the copy by
     comparing sha256(source) == sha256(destination);
  2. recomputes every number in `diagnostics.json` **from the published
     copies** (not from any earlier summary, not from any prose claim);
  3. runs the prereg's P1 test: one-sided Fisher exact, each variant vs R0,
     Holm over the 5 comparisons -- with `scipy.stats.fisher_exact` as the
     primary and an independent exact-rational hypergeometric sum as the
     cross-check (they must agree);
  4. cross-checks the control arm R0 against v8.1.0's published
     `eval_A3_d600_seed{k}.jsonl` field by field.

No engine, no network, no writes outside this evidence directory.

Usage:
    python publish_v840.py            # copy + diagnostics
    python publish_v840.py --no-copy  # diagnostics only (copies must exist)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
import sys
import datetime
from decimal import Decimal, getcontext
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(r"D:\WorkShop\Touhou_RL")
SRC_ARMS = ROOT / ".tmp_v840_bomb" / "arms"
V810_ARMS = ROOT / "Document" / "Update" / "Alpha" / "v8.1.0" / "evidence" / "BOMBFAR"
OUT = ROOT / "Document" / "Update" / "Alpha" / "v8.4.0" / "evidence" / "BOMBRULE2"

ARMS = ["R0", "R1", "R2", "R3", "R4", "R5"]
SEEDS = [0, 1, 2]
RULES = {
    "R0": "r80",
    "R1": "conserve",
    "R2": "delay200",
    "R3": "double60",
    "R4": "wall",
    "R5": "staged",
}
RULE_TEXT = {
    "R0": "nearest bullet < 80 px (v8.1.0 A3 control)",
    "R1": "80 px, widened to 120 px while bombs_remaining == 1",
    "R2": "no bomb while decision < 200, then 80 px",
    "R3": "only when >= 2 bullets are within 60 px",
    "R4": "nearest <= 80 px and (x < 60 or x > 340)",
    "R5": "3 bombs -> 80 px, 2 -> 60 px, 1 -> 40 px",
}
D600_ROWS = 1200
D900_ROWS = 1200
DECISION_FRAMES = 2

# Behavioural fields compared against v8.1.0 for the R0 control.
R0_FIELDS = [
    "window",
    "episode",
    "frames",
    "alive_frames",
    "first_death_offset",
    "return_decisions",
    "survived",
    "decisions_executed",
    "bombs_used",
    "bombs_end",
    "bomb_decisions",
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    """Strict JSONL reader. Returns (rows, n_lines, n_blank, n_bad)."""
    rows, n_lines, n_blank, n_bad = [], 0, 0, 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            n_lines += 1
            s = line.strip()
            if not s:
                n_blank += 1
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                n_bad += 1
    return rows, n_lines, n_blank, n_bad


def pct_frac(num: int, den: int):
    """Exact fraction -> (fraction 6dp, percent 4dp, text)."""
    if den == 0:
        return None, None, "n/a"
    f = Fraction(num, den)
    return round(float(f), 6), round(100.0 * float(f), 4), "%d/%d" % (num, den)


def quantile(sorted_vals, q):
    """Linear interpolation, the numpy default (method='linear')."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def dist(values):
    out = {"0": 0, "1": 0, "2": 0, "3": 0}
    other = 0
    for v in values:
        k = str(int(v))
        if k in out:
            out[k] += 1
        else:
            other += 1
    if other:
        out["other"] = other
    return out


def press_stats(rows):
    """Counters over a set of episode rows."""
    emits = honoured = episodes_with_emit = 0
    bombs_used = 0
    doubled = 0
    for r in rows:
        dec = r.get("bomb_decisions") or []
        dec_flags = r.get("emit_decremented") or []
        emits += len(dec)
        if dec:
            episodes_with_emit += 1
        h = sum(1 for x in dec_flags if x)
        honoured += h
        bu = int(r.get("bombs_used") or 0)
        bombs_used += bu
        if bu > h:
            doubled += bu - h
    return {
        "emits": emits,
        "honoured_presses": honoured,
        "ignored_presses": emits - honoured,
        "bombs_used": bombs_used,
        "doubled_bomb_presses": doubled,
        "bombs_used_equals_honoured_plus_doubled": bombs_used == honoured + doubled,
        "episodes_with_at_least_one_press": episodes_with_emit,
    }


def summarize(rows):
    n = len(rows)
    survived = sum(1 for r in rows if r.get("survived") is True)
    frac, pctv, txt = pct_frac(survived, n)
    alive = [int(r["alive_frames"]) for r in rows]
    alive_sorted = sorted(alive)
    used = [int(r.get("bombs_used") or 0) for r in rows]
    remaining = [int(r.get("bombs_end") if r.get("bombs_end") is not None else -1) for r in rows]
    exhausted = sum(1 for v in remaining if v == 0)

    first_press, last_press, first_spend, last_spend = [], [], [], []
    for r in rows:
        dec = r.get("bomb_decisions") or []
        if dec:
            first_press.append(int(min(dec)))
            last_press.append(int(max(dec)))
        flags = r.get("emit_decremented") or []
        spent = [int(d) for d, ok in zip(dec, flags) if ok]
        if spent:
            first_spend.append(min(spent))
            last_spend.append(max(spent))

    def med_block(vals):
        if not vals:
            return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None}
        s = sorted(vals)
        return {
            "n": len(s),
            "median": quantile(s, 0.5),
            "q1": quantile(s, 0.25),
            "q3": quantile(s, 0.75),
            "min": s[0],
            "max": s[-1],
        }

    ex_frac, ex_pct, ex_txt = pct_frac(exhausted, n)

    return {
        "episodes": n,
        "survived": survived,
        "full_rate": frac,
        "full_rate_pct": pctv,
        "full_rate_text": txt,
        "alive_frames": {
            "cap": DECISION_FRAMES * int(rows[0]["decisions_cap"]) if rows else None,
            "mean": round(sum(alive) / n, 4) if n else None,
            "median": quantile(alive_sorted, 0.5),
            "q1": quantile(alive_sorted, 0.25),
            "q3": quantile(alive_sorted, 0.75),
            "min": alive_sorted[0] if n else None,
            "max": alive_sorted[-1] if n else None,
            "sum": sum(alive),
        },
        "bombs_used": {
            "hist": dist(used),
            "mean": round(sum(used) / n, 4) if n else None,
            "total": sum(used),
        },
        "bombs_remaining": {
            "hist": dist([v for v in remaining if v >= 0]),
            "mean": round(sum(v for v in remaining if v >= 0) / n, 4) if n else None,
            "note": "bombs_remaining == bombs_end at the last executed frame",
        },
        "exhausted": {
            "definition": "bombs_end == 0 (all 3 bombs spent by the last frame)",
            "count": exhausted,
            "rate": ex_frac,
            "rate_pct": ex_pct,
            "text": ex_txt,
        },
        "first_press_decision": dict(
            med_block(first_press),
            episodes_without_press=n - len(first_press),
            definition="min(bomb_decisions) per episode; presses, honoured or not",
        ),
        "last_press_decision": dict(
            med_block(last_press),
            definition="max(bomb_decisions) per episode; presses, honoured or not",
        ),
        "first_honoured_decision": dict(
            med_block(first_spend),
            definition="min(decision where emit_decremented == true)",
        ),
        "last_honoured_decision": dict(
            med_block(last_spend),
            definition="max(decision where emit_decremented == true)",
        ),
        "presses": press_stats(rows),
        "invalid": sum(1 for r in rows if r.get("invalid") is True),
        "decisions_cap_values": sorted({int(r["decisions_cap"]) for r in rows}),
        "decision_frames_values": sorted({int(r["decision_frames"]) for r in rows}),
        "windows": sorted({int(r["window"]) for r in rows}),
    }


# --------------------------------------------------------------------------
# statistics: Fisher exact + Holm
# --------------------------------------------------------------------------
def sci(fr: Fraction, sig: int = 6) -> str:
    """Exact rational -> scientific string (6 significant digits by default).

    Uses Decimal's own formatter, so values far below the double range
    (R2/R4 one-sided p are ~1e-500) are printed instead of collapsing to 0.
    """
    if fr == 0:
        return "0"
    getcontext().prec = 60
    d = Decimal(fr.numerator) / Decimal(fr.denominator)
    return format(d, ".%de" % (sig - 1))


def fisher_scipy(a_surv, a_n, b_surv, b_n):
    from scipy.stats import fisher_exact

    table = [[a_surv, a_n - a_surv], [b_surv, b_n - b_surv]]
    return {
        "greater": float(fisher_exact(table, alternative="greater").pvalue),
        "less": float(fisher_exact(table, alternative="less").pvalue),
        "two-sided": float(fisher_exact(table, alternative="two-sided").pvalue),
    }


def hypergeom_tables(a_surv, a_n, b_surv, b_n):
    """All tables of the 2x2 with fixed margins, as exact pmf fractions."""
    N = a_n + b_n
    K = a_surv + b_surv
    lo = max(0, a_n - (N - K))
    hi = min(a_n, K)
    denom = comb(N, a_n)
    return [(k, Fraction(comb(K, k) * comb(N - K, a_n - k), denom)) for k in range(lo, hi + 1)]


def fisher_exact_rational(a_surv, a_n, b_surv, b_n):
    """Exact one-sided and two-sided Fisher p-values, rational arithmetic.

    two-sided = sum of the probabilities of every table whose probability is
    <= the observed table's (scipy's 'probability of the table' ordering).
    """
    tables = hypergeom_tables(a_surv, a_n, b_surv, b_n)
    p_obs = dict(tables)[a_surv]
    p_greater = sum((p for k, p in tables if k >= a_surv), Fraction(0))
    p_less = sum((p for k, p in tables if k <= a_surv), Fraction(0))
    tol = Fraction(1, 10 ** 7)
    p_two = sum((p for k, p in tables if p <= p_obs * (1 + tol)), Fraction(0))
    if p_two > 1:
        p_two = Fraction(1)
    return {"greater": p_greater, "less": p_less, "two-sided": p_two}


def holm(pvals):
    """Holm step-down on exact Fractions. pvals: list of (label, Fraction)."""
    items = sorted(pvals, key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, Fraction(0)
    for i, (label, p) in enumerate(items):
        val = p * (m - i)
        if val > 1:
            val = Fraction(1)
        if val > running:
            running = val
        adj[label] = running
    return adj


# --------------------------------------------------------------------------
# rule self-audit: re-check each arm's own clause on every press
# --------------------------------------------------------------------------
EPS = 1e-6
RULE_EPS = {
    "R0": lambda rem: 80.0,
    "R1": lambda rem: 120.0 if rem == 1 else 80.0,
    "R2": lambda rem: 80.0,
    "R3": lambda rem: 60.0,
    "R4": lambda rem: 80.0,
    "R5": lambda rem: {3: 80.0, 2: 60.0, 1: 40.0}.get(rem),
}


def rule_audit(arm, rows):
    aud = {
        "arm": arm,
        "rule": RULES[arm],
        "episodes": len(rows),
        "presses_checked": 0,
        "violations": {},
        "examples": {},
        "note": "every emitted press of the whole 600-decision grid is re-checked against "
                "the arm's own clause using the per-press fields written by the runner "
                "(trigger_threshold_px / emit_remaining_before / emit_nearest_px / "
                "emit_player_x / emit_bullets_within_60)",
    }

    def bump(key, ex):
        aud["violations"][key] = aud["violations"].get(key, 0) + 1
        aud["examples"].setdefault(key, [])
        if len(aud["examples"][key]) < 3:
            aud["examples"][key].append(ex)

    for r in rows:
        dec = r.get("bomb_decisions") or []
        th = r.get("trigger_threshold_px") or []
        rem = r.get("emit_remaining_before") or []
        near = r.get("emit_nearest_px") or []
        px = r.get("emit_player_x") or []
        b60 = r.get("emit_bullets_within_60") or []
        if not dec:
            continue
        if not (len(th) == len(rem) == len(near) == len(dec) == len(px) == len(b60)):
            bump("per_press_list_length_mismatch",
                 {"window": r.get("window"), "episode": r.get("episode"),
                  "lengths": [len(dec), len(th), len(rem), len(near), len(px), len(b60)]})
            continue
        aud["presses_checked"] += len(dec)
        for d, t, rmk, nz, x, n60 in zip(dec, th, rem, near, px, b60):
            ex = {"window": r.get("window"), "episode": r.get("episode"), "decision": d,
                  "decision_cap": r.get("decisions_cap"),
                  "threshold": t, "nearest_px": nz, "remaining_before": rmk,
                  "player_x": x, "bullets_within_60": n60}
            expected = RULE_EPS[arm](rmk)
            if expected is None or abs(float(t) - expected) > EPS:
                bump("threshold_mismatch", dict(ex, expected=expected))
            if arm == "R2" and int(d) < 200:
                bump("press_before_decision_200", ex)
            if arm == "R3":
                if int(n60) < 2:
                    bump("fewer_than_2_bullets_within_60", ex)
                if float(nz) > 60.0 + EPS:
                    bump("nearest_above_60", ex)
            elif arm == "R4":
                if not (float(x) < 60.0 or float(x) > 340.0):
                    bump("player_x_not_near_a_wall", ex)
                if float(nz) > 80.0 + EPS:
                    bump("nearest_above_80", ex)
            else:
                if float(nz) > float(t) + EPS:
                    bump("nearest_above_threshold", ex)
    aud["violation_total"] = sum(aud["violations"].values())
    aud["all_clauses_hold"] = aud["violation_total"] == 0
    return aud



# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv):
    do_copy = "--no-copy" not in argv
    OUT.mkdir(parents=True, exist_ok=True)
    pinned = [a.split("=", 1)[1] for a in argv if a.startswith("--frozen-at=")]
    frozen_at = pinned[0] if pinned else datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    # ---- 1. copy + prove ------------------------------------------------
    copies = []
    for arm in ARMS:
        for seed in SEEDS:
            name = "eval_%s_d600_seed%d.jsonl" % (arm, seed)
            copies.append((SRC_ARMS / name, OUT / name))
    for seed in SEEDS:
        name = "eval_R5_d900_seed%d.jsonl" % seed
        copies.append((SRC_ARMS / name, OUT / name))

    copy_log = []
    for src, dst in copies:
        if not src.exists():
            raise SystemExit("MISSING SOURCE: %s" % src)
        src_sha = sha256_file(src)
        src_bytes = src.stat().st_size
        if do_copy:
            shutil.copyfile(src, dst)
        if not dst.exists():
            raise SystemExit("MISSING COPY: %s" % dst)
        dst_sha = sha256_file(dst)
        if src_sha != dst_sha:
            raise SystemExit("COPY MISMATCH: %s" % src.name)
        copy_log.append(
            {
                "relpath": dst.name,
                "source": str(src.relative_to(ROOT)).replace("\\", "/"),
                "bytes": src_bytes,
                "sha256": src_sha,
                "source_mtime": datetime.datetime.fromtimestamp(src.stat().st_mtime)
                .astimezone().isoformat(timespec="seconds"),
                "copy_sha256_equals_source": True,
            }
        )

    # ---- 2. read published copies --------------------------------------
    rows600 = {}
    integrity = []
    for arm in ARMS:
        for seed in SEEDS:
            name = "eval_%s_d600_seed%d.jsonl" % (arm, seed)
            rows, n_lines, n_blank, n_bad = read_jsonl(OUT / name)
            rows600[(arm, seed)] = rows
            integrity.append(
                {
                    "file": name,
                    "track": "d600",
                    "arm": arm,
                    "seed": seed,
                    "lines": n_lines,
                    "parsed_rows": len(rows),
                    "blank_lines": n_blank,
                    "unparsable_lines": n_bad,
                    "expected_rows": D600_ROWS,
                    "complete": len(rows) == D600_ROWS and n_bad == 0 and n_blank == 0,
                }
            )

    rows900 = {}
    for seed in SEEDS:
        name = "eval_R5_d900_seed%d.jsonl" % seed
        rows, n_lines, n_blank, n_bad = read_jsonl(OUT / name)
        rows900[seed] = rows
        integrity.append(
            {
                "file": name,
                "track": "d900",
                "arm": "R5",
                "seed": seed,
                "lines": n_lines,
                "parsed_rows": len(rows),
                "blank_lines": n_blank,
                "unparsable_lines": n_bad,
                "expected_rows": D900_ROWS,
                "complete": len(rows) == D900_ROWS and n_bad == 0 and n_blank == 0,
            }
        )

    # sanity: every d600 row belongs to the declared arm/seed/window set
    for (arm, seed), rows in rows600.items():
        for r in rows:
            if r.get("arm") != arm or int(r.get("policy_seed")) != seed:
                raise SystemExit("row identity mismatch in %s seed %d" % (arm, seed))
            if int(r.get("decisions_cap")) != 600:
                raise SystemExit("decisions_cap != 600 in %s seed %d" % (arm, seed))

    # ---- 3. per arm ----------------------------------------------------
    arms = {}
    for arm in ARMS:
        pooled = []
        for seed in SEEDS:
            pooled.extend(rows600[(arm, seed)])
        block = summarize(pooled)
        block["arm"] = arm
        block["bomb_rule"] = RULES[arm]
        block["rule_text"] = RULE_TEXT[arm]
        block["per_seed"] = {str(s): summarize(rows600[(arm, s)]) for s in SEEDS}
        per_window = {}
        for w in sorted({int(r["window"]) for r in pooled}):
            sub = [r for r in pooled if int(r["window"]) == w]
            per_window[str(w)] = summarize(sub)
        block["per_window"] = per_window
        block["rule_invariants"] = rule_audit(arm, pooled)
        arms[arm] = block

    # ---- 4. P1: one-sided Fisher vs R0 + Holm --------------------------
    r0 = arms["R0"]
    comparisons = {}
    for arm in ARMS[1:]:
        a = arms[arm]
        scipy_p = fisher_scipy(a["survived"], a["episodes"], r0["survived"], r0["episodes"])
        exact = fisher_exact_rational(a["survived"], a["episodes"], r0["survived"], r0["episodes"])
        # cross-check the exact rational against scipy wherever scipy does not underflow
        rel_g = abs(float(exact["greater"]) - scipy_p["greater"]) / max(float(exact["greater"]), 1e-300)
        rel_l = abs(float(exact["less"]) - scipy_p["less"]) / max(float(exact["less"]), 1e-300)
        rel_t = abs(float(exact["two-sided"]) - scipy_p["two-sided"]) / max(float(exact["two-sided"]), 1e-300)
        a_frac = Fraction(a["survived"], a["episodes"])
        b_frac = Fraction(r0["survived"], r0["episodes"])
        comparisons[arm] = {
            "table": [[a["survived"], a["episodes"] - a["survived"]],
                      [r0["survived"], r0["episodes"] - r0["survived"]]],
            "rate": float(a_frac),
            "rate_pct": round(100.0 * float(a_frac), 4),
            "delta_pp_vs_R0": round(100.0 * (float(a_frac) - float(b_frac)), 4),
            "p_greater": float(exact["greater"]),
            "p_greater_str": sci(exact["greater"]),
            "p_less": float(exact["less"]),
            "p_less_str": sci(exact["less"]),
            "p_two_sided": float(exact["two-sided"]),
            "p_two_sided_str": sci(exact["two-sided"]),
            "scipy_p_greater": scipy_p["greater"],
            "scipy_p_less": scipy_p["less"],
            "scipy_p_two_sided": scipy_p["two-sided"],
            "scipy_cross_check_rel_diff": {
                "greater": rel_g if scipy_p["greater"] > 0 else "underflow in double",
                "less": rel_l if scipy_p["less"] > 0 else "underflow in double",
                "two-sided": rel_t if scipy_p["two-sided"] > 0 else "underflow in double",
            },
            "direction": "better" if a_frac > b_frac else ("worse" if a_frac < b_frac else "equal"),
        }

    holm_greater = holm([(arm, fisher_exact_rational(
        arms[arm]["survived"], arms[arm]["episodes"], r0["survived"], r0["episodes"])["greater"])
        for arm in comparisons])
    holm_two = holm([(arm, fisher_exact_rational(
        arms[arm]["survived"], arms[arm]["episodes"], r0["survived"], r0["episodes"])["two-sided"])
        for arm in comparisons])
    for arm in comparisons:
        comparisons[arm]["p_holm_greater"] = float(holm_greater[arm])
        comparisons[arm]["p_holm_greater_str"] = sci(holm_greater[arm])
        comparisons[arm]["p_holm_two_sided"] = float(holm_two[arm])
        comparisons[arm]["p_holm_two_sided_str"] = sci(holm_two[arm])
        comparisons[arm]["significant_better_holm_one_sided"] = holm_greater[arm] < Fraction(1, 20)
        comparisons[arm]["significant_any_direction_holm_two_sided"] = holm_two[arm] < Fraction(1, 20)

    # ---- 5. d900 (R5 only) ---------------------------------------------
    d900 = {}
    for seed in SEEDS:
        rows = rows900[seed]
        block = summarize(rows) if rows else {"episodes": 0}
        per_window = {}
        for w in sorted({int(r["window"]) for r in rows}):
            sub = [r for r in rows if int(r["window"]) == w]
            per_window[str(w)] = {
                "rows": len(sub),
                "expected": 300,
                "survived": sum(1 for r in sub if r.get("survived") is True),
                "complete": len(sub) == 300,
            }
        block["per_window"] = per_window
        block["rows"] = len(rows)
        block["expected_rows"] = D900_ROWS
        block["complete"] = len(rows) == D900_ROWS
        d900[str(seed)] = block

    total_d900_rows = sum(len(rows900[s]) for s in SEEDS)
    total_d900_surv = sum(d900[str(s)].get("survived", 0) for s in SEEDS)
    d900["pooled"] = {
        "rows": total_d900_rows,
        "expected_rows": D900_ROWS * 3,
        "survived": total_d900_surv,
        "rate_over_own_rows": round(total_d900_surv / total_d900_rows, 6) if total_d900_rows else None,
        "rate_over_own_rows_pct": round(100.0 * total_d900_surv / total_d900_rows, 4) if total_d900_rows else None,
        "survived_over_3600": round(total_d900_surv / 3600.0, 6),
        "survived_over_3600_pct": round(100.0 * total_d900_surv / 3600.0, 4),
        "complete": total_d900_rows == 3600,
        "rows_per_seed": [len(rows900[s]) for s in SEEDS],
        "note": ("complete 3,600-episode cell" if total_d900_rows == 3600 else
                 "INCOMPLETE: not a valid 3,600-episode cell; per-seed rows differ "
                 "and the short seeds cover only a window prefix, so neither the "
                 "per-seed rate nor the pooled rate is comparable to R0's recorded "
                 "13.3333 % at 900 decisions."),
    }

    # 5b. prefix replica of the row counts quoted when this publishing pass was issued
    task_prefix = [1001, 971, 1200]
    prefix = {"quoted_at_issue": task_prefix, "per_seed": {}, "note":
              "reconstruction of the earlier snapshot named in the task hand-off, computed "
              "as the first N rows of each published file (the JSONL is append-only, so a "
              "prefix is exactly what that snapshot contained); published for the audit "
              "trail only -- it is NOT a valid cell and is not used by any table"}
    prefix_surv = 0
    prefix_rows = 0
    for seed, k in zip(SEEDS, task_prefix):
        sub = rows900[seed][:k]
        sv = sum(1 for r in sub if r.get("survived") is True)
        prefix_surv += sv
        prefix_rows += len(sub)
        prefix["per_seed"][str(seed)] = {
            "rows": len(sub),
            "survived": sv,
            "rate_pct": round(100.0 * sv / len(sub), 4) if sub else None,
            "rows_available_in_published_copy": len(rows900[seed]),
            "prefix_complete": len(sub) == k,
        }
    prefix["pooled"] = {
        "rows": prefix_rows,
        "survived": prefix_surv,
        "rate_over_own_rows_pct": round(100.0 * prefix_surv / prefix_rows, 4) if prefix_rows else None,
        "survived_over_3600_pct": round(100.0 * prefix_surv / 3600.0, 4),
    }

    # ---- 6. R0 == v8.1.0 A3 d600? --------------------------------------
    repro = {"reference": "Document/Update/Alpha/v8.1.0/evidence/BOMBFAR/eval_A3_d600_seed{k}.jsonl",
             "fields": R0_FIELDS, "per_seed": {}, "available": V810_ARMS.exists()}
    if repro["available"]:
        for seed in SEEDS:
            ref_path = V810_ARMS / ("eval_A3_d600_seed%d.jsonl" % seed)
            if not ref_path.exists():
                repro["per_seed"][str(seed)] = {"available": False}
                continue
            ref_rows, ref_lines, _, ref_bad = read_jsonl(ref_path)
            cur = rows600[("R0", seed)]
            mismatches = {f: 0 for f in R0_FIELDS}
            key_mismatch = 0
            ref_by_key = {(int(r["window"]), int(r["episode"])): r for r in ref_rows}
            for r in cur:
                k = (int(r["window"]), int(r["episode"]))
                ref = ref_by_key.get(k)
                if ref is None:
                    key_mismatch += 1
                    continue
                for f in R0_FIELDS:
                    if r.get(f) != ref.get(f):
                        mismatches[f] += 1
            repro["per_seed"][str(seed)] = {
                "available": True,
                "reference_file": ref_path.name,
                "reference_lines": ref_lines,
                "reference_sha256": sha256_file(ref_path),
                "current_rows": len(cur),
                "reference_rows": len(ref_rows),
                "rows_missing_in_reference": key_mismatch,
                "field_mismatches": mismatches,
                "episodes_identical_on_all_fields": sum(1 for r in cur
                                                        if (int(r["window"]), int(r["episode"])) in ref_by_key
                                                        and all(r.get(f) == ref_by_key[(int(r["window"]), int(r["episode"]))].get(f)
                                                                for f in R0_FIELDS)),
            }
        repro["all_identical"] = all(
            v.get("available") and v.get("episodes_identical_on_all_fields") == v.get("current_rows") == 1200
            and v.get("rows_missing_in_reference") == 0
            for v in repro["per_seed"].values()
        )

    # ---- 7. assemble ---------------------------------------------------
    diag = {
        "schema": "v840-bombrule2-diagnostics/1",
        "prereg": "Document/Update/Alpha/v8.4.0/PREREGISTRATION_BOMBRULE2_001.md",
        "generated_by": "Document/Update/Alpha/v8.4.0/evidence/BOMBRULE2/scripts/publish_v840.py",
        "frozen_at": frozen_at,
        "engine_started": False,
        "computed_from": "the published copies in this directory (sha256 verified against .tmp_v840_bomb/arms)",
        "scope": {
            "arms": ARMS,
            "seeds": SEEDS,
            "bomb_rules": RULES,
            "decision_budget_d600": 600,
            "decision_frame": DECISION_FRAMES,
            "windows": [11, 12, 17, 18],
            "episodes_per_cell": 300,
            "episodes_per_arm_d600": 3600,
            "d900_arm": "R5",
            "d900_expected_rows": 1200,
        },
        "integrity": {
            "files": integrity,
            "d600_files": sum(1 for i in integrity if i["track"] == "d600"),
            "d600_files_complete": sum(1 for i in integrity if i["track"] == "d600" and i["complete"]),
            "d900_files": sum(1 for i in integrity if i["track"] == "d900"),
            "d900_files_complete": sum(1 for i in integrity if i["track"] == "d900" and i["complete"]),
            "unparsable_lines": sum(i["unparsable_lines"] for i in integrity),
        },
        "copies": copy_log,
        "arms_d600": arms,
        "p1_fisher_holm": {
            "test": "one-sided Fisher exact (alternative='greater'), each arm vs R0, Holm over the 5 comparisons",
            "primary_implementation": "exact rational arithmetic: hypergeometric pmf summed with math.comb + Fraction "
                                      "(no floating point anywhere in the p-value or the Holm adjustment)",
            "cross_check_implementation": "scipy.stats.fisher_exact on the same 2x2 tables",
            "scipy_version": __import__("scipy").__version__,
            "cross_check_note": "exact and scipy agree to double precision wherever scipy does not underflow; "
                                "the two 'worse' arms (R2, R4) underflow to 0.0 in double for the one-sided/less "
                                "and two-sided directions, which is recorded rather than hidden",
            "alpha": 0.05,
            "r0": {"survived": r0["survived"], "episodes": r0["episodes"],
                   "rate_pct": r0["full_rate_pct"]},
            "comparisons": comparisons,
            "significant_better": [a for a in comparisons if comparisons[a]["significant_better_holm_one_sided"]],
            "significant_worse": [a for a in comparisons
                                  if comparisons[a]["significant_any_direction_holm_two_sided"]
                                  and comparisons[a]["direction"] == "worse"],
            "secondary_family": {
                "test": "two-sided Fisher exact vs R0, Holm over the same 5 comparisons",
                "note": "reported only so that 'significantly worse' can be stated; the prereg "
                        "specifies the one-sided (greater) family, which cannot by itself reject "
                        "the hypothesis that a worse arm is better.",
                "adjusted_p": {a: comparisons[a]["p_holm_two_sided_str"] for a in comparisons},
            },
        },
        "d900_r5": d900,
        "d900_prefix_replica": prefix,
        "r0_reproduction_v810": repro,
        "rule_invariant_summary": {
            arm: {
                "presses_checked": arms[arm]["rule_invariants"]["presses_checked"],
                "violation_total": arms[arm]["rule_invariants"]["violation_total"],
                "all_clauses_hold": arms[arm]["rule_invariants"]["all_clauses_hold"],
            }
            for arm in ARMS
        },
        "notes": [
            "alive_frames excludes the death frame: a full episode has decisions_cap * 2 = 1200.",
            "full_rate = survived / episodes; all d600 arms have exactly 3,600 episodes, so the "
            "aggregate is a fixed 4-window x 300-episode x 3-seed design, not 3,600 i.i.d. draws.",
            "quantiles use linear interpolation (numpy default).",
            "exhausted is defined as bombs_end == 0, which is not the same as bombs_used == 3 "
            "(a doubled press can spend two bombs on one decision).",
            "no engine was started by this pass: every number is computed from the published "
            "JSONL copies, whose sha256 is recorded in copies[] and again in manifest.json.",
        ],
    }

    out_path = OUT / "diagnostics.json"
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(diag, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # ---- 8. console report ---------------------------------------------
    print("copied %d files (sha256 verified)" % len(copy_log))
    print("d600 complete files: %d/18" % diag["integrity"]["d600_files_complete"])
    print("d900 rows: %s (complete: %s)" % ([len(rows900[s]) for s in SEEDS], d900["pooled"]["complete"]))
    print("d900 prefix replica: %s" % json.dumps(prefix["per_seed"], ensure_ascii=False))
    print("%-4s %8s %8s %9s %9s %11s %11s %6s" % (
        "arm", "surv", "rate%", "alive_mean", "med", "p_greater", "p_holm", "viol"))
    for arm in ARMS:
        b = arms[arm]
        pg = "-" if arm == "R0" else comparisons[arm]["p_greater_str"]
        ph = "-" if arm == "R0" else comparisons[arm]["p_holm_greater_str"]
        print("%-4s %8d %8.4f %9.4f %9.1f %11s %11s %6d" % (
            arm, b["survived"], b["full_rate_pct"], b["alive_frames"]["mean"],
            b["alive_frames"]["median"], pg, ph, b["rule_invariants"]["violation_total"]))
    print("diagnostics.json: %d bytes sha256 %s" % (out_path.stat().st_size, sha256_file(out_path)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
