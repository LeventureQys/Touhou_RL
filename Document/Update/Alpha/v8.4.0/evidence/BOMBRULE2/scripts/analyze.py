#!/usr/bin/env python3
"""v8.4.0 BOMBRULE2-001 — offline diagnostics and bomb audit (descriptive only).

Prereg: ``Document/Update/Alpha/v8.4.0/PREREGISTRATION_BOMBRULE2_001.md`` §2.
**No statistics**: no test statistic, no p-value, no interval, no significance
claim (§2 P1's Fisher/Holm comparisons belong to the analysis pass, not here).

Inputs (raw per-episode JSONL written by ``tools/rl/v800_bomb.py --mode eval``):
  ``<arms>/eval_R{0..5}_d600_seed{0,1,2}.jsonl``
  ``<arms>/eval_<best>_d900_seed{k}.jsonl``   (P3, optional)
  ``<smoke>/bomb_smoke_R{1..5}.json``
  ``<ref>/eval_A3_d600_seed{k}.jsonl``        (v8.1.0's d600 control, for §4)

Outputs: ``diagnostics.json`` and ``bomb_audit.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import time
from typing import Any

ARMS: dict[str, tuple[str, str]] = {
    "R0": ("r80", "nearest bullet < 80 px (v8.1.0 A3 control)"),
    "R1": ("conserve", "80 px, widened to 120 px while bombs_remaining == 1"),
    "R2": ("delay200", "no bomb while decision < 200, then 80 px"),
    "R3": ("double60", ">= 2 bullets within 60 px"),
    "R4": ("wall", "nearest <= 80 px AND (x < 60 or x > 340)"),
    "R5": ("staged", "3 bombs -> 80 px, 2 -> 60 px, 1 -> 40 px"),
}
BASE_RATE = 2560 / 3600          # v8.1.0 A3 d600 = 71.1111 % (prereg §1 R0)
BASE_RATE_D900 = 480 / 3600      # v8.1.0 A3 d900 = 13.3333 % (prereg §2 P3)
STAGED = {3: 80.0, 2: 60.0, 1: 40.0}


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def quantiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None,
                "min": None, "max": None}
    data = sorted(float(v) for v in values)
    if len(data) >= 2:
        q1, _q2, q3 = statistics.quantiles(data, n=4, method="inclusive")
    else:
        q1 = q3 = data[0]
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4), "q1": round(q1, 4),
            "q3": round(q3, 4), "min": round(data[0], 4), "max": round(data[-1], 4)}


def histogram(values: list[int], width: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        lo = (int(value) // width) * width
        key = f"{lo}-{lo + width - 1}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0].split("-")[0])))


def dist(values: list[int]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(int(value))] = counts.get(str(int(value)), 0) + 1
    return {"distinct": sorted(int(k) for k in counts),
            "counts": dict(sorted(counts.items(), key=lambda kv: int(kv[0])))}


# --------------------------------------------------------------------------- #
# per-arm block
# --------------------------------------------------------------------------- #
def analyse_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    survived = sum(1 for r in rows if r["survived"])
    alive = [float(r["alive_frames"]) for r in rows]
    decision_cap = int(rows[0]["decisions_cap"]) if rows else None
    first_emit = [int(r["bomb_decisions"][0]) for r in rows if r["bomb_decisions"]]
    last_emit = [int(r["bomb_decisions"][-1]) for r in rows if r["bomb_decisions"]]
    used = [int(r["bombs_used"] or 0) for r in rows]
    emits = [int(r["bomb_emits"]) for r in rows]
    exhausted = sum(1 for r in rows if r["bombs_end"] == 0)
    bombs_used_total = sum(used)
    emits_total = sum(emits)
    honoured = sum(sum(1 for flag in r["emit_decremented"] if flag) for r in rows)
    thresholds = [t for r in rows for t in (r.get("trigger_threshold_px") or [])]
    return {
        "episodes": total,
        "decisions_cap": decision_cap,
        "survived": survived,
        "survived_fraction": round(survived / total, 6) if total else None,
        "failed": total - survived,
        "alive_frames": quantiles(alive),
        "frames": quantiles([float(r["frames"]) for r in rows]),
        "return_decisions": quantiles([float(r["return_decisions"]) for r in rows]),
        "bomb_emits_total": emits_total,
        "bombs_used_total": bombs_used_total,
        "honoured_presses": honoured,
        "ignored_presses": emits_total - honoured,
        "emits_per_episode": quantiles([float(v) for v in emits]),
        "bombs_used_per_episode": quantiles([float(v) for v in used]),
        "bombs_used_distribution": dist(used),
        "emits_distribution": dist(emits),
        "episodes_that_bombed": sum(1 for v in emits if v),
        "episodes_that_bombed_fraction": (round(sum(1 for v in emits if v) / total, 6)
                                          if total else None),
        "episodes_exhausted": exhausted,
        "episodes_exhausted_fraction": round(exhausted / total, 6) if total else None,
        "first_emit_decision": quantiles([float(v) for v in first_emit]),
        "last_emit_decision": quantiles([float(v) for v in last_emit]),
        "first_emit_decision_histogram": histogram(first_emit, 50),
        "last_emit_decision_histogram": histogram(last_emit, 50),
        "trigger_threshold_distribution": dist([int(t) for t in thresholds
                                                 if t is not None]),
    }


def bookkeeping(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measured bomb-counter bookkeeping (v8.0.0's identity, re-measured).

    v8.0.0 reported ``bombs_used == honoured presses`` as an exact identity over
    16,902 presses, every one of them pressing on the very first frame of the
    episode.  It is **not** an identity here: a single honoured press can spend
    two bombs (observed).  So this reports the counts instead of asserting them,
    and lists the presses that spent more than one bomb.
    """

    honoured = 0
    used = 0
    extra = 0
    doubled: list[dict[str, Any]] = []
    for row in rows:
        used += int(row["bombs_used"] or 0)
        honoured += sum(1 for flag in row["emit_decremented"] if flag)
        before = row["emit_remaining_before"]
        after = row["emit_remaining_after_last_frame"]
        for index, flag in enumerate(row["emit_decremented"]):
            if not flag:
                continue
            if after[index] is None:
                continue
            spent = int(before[index]) - int(after[index])
            if spent > 1:
                extra += spent - 1
                doubled.append({
                    "policy_seed": row.get("policy_seed"), "window": row.get("window"),
                    "episode": row.get("episode"),
                    "decision": row["bomb_decisions"][index],
                    "bombs_before": int(before[index]),
                    "bombs_after": int(after[index]), "spent": spent,
                    "nearest_px": row["emit_nearest_px"][index]})
    nearests = [float(r["nearest_px"]) for r in doubled
                if r["nearest_px"] is not None]
    return {"bombs_used": used, "honoured_presses_in_decision": honoured,
            "extra_bombs_from_multi_bomb_presses": extra,
            "difference": used - honoured,
            "closes_with_multi_bomb_presses": used - honoured == extra,
            "presses_that_spent_more_than_one_bomb": len(doubled),
            "multi_bomb_press_nearest_px": {
                "n": len(nearests),
                "min": round(min(nearests), 4) if nearests else None,
                "median": round(statistics.median(nearests), 4) if nearests else None,
                "max": round(max(nearests), 4) if nearests else None},
            "doubled_press_examples": doubled[:10],
            "note": ("descriptive: a press can spend 1 or 2 bombs; with that term "
                     "``bombs_used == honoured presses + extra`` holds exactly, while "
                     "v8.0.0's plain identity (every press spends exactly one bomb) "
                     "held only because every v8.0.0 press was on decision 0. The "
                     "cause of the 2-bomb press is not established here")}


def semantics(arm: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule's own semantics, checked on every emitted press of the grid.

    ``flag(key, violation)`` counts *violations*: a rule passes when nothing is
    counted.  Each rule is checked only against its own clause of prereg §1.
    """

    rule = ARMS[arm][0]
    bad: dict[str, int] = {}

    def flag(key: str, violation: bool) -> None:
        if violation:
            bad[key] = bad.get(key, 0) + 1

    emits = 0
    early = 0
    widened_zone = 0
    for row in rows:
        decisions = [int(d) for d in row["bomb_decisions"]]
        thresholds = row.get("trigger_threshold_px") or []
        before = [int(b) for b in row["emit_remaining_before"]]
        nearest = list(row["emit_nearest_px"])
        xs = row.get("emit_player_x") or []
        within = row.get("emit_bullets_within_60") or []
        emits += len(decisions)
        if len(thresholds) != len(decisions) and rule != "r80":
            flag("missing_trigger_threshold_px", True)
        for index, decision in enumerate(decisions):
            if rule == "delay200":
                flag("emit_before_decision_200", decision < 200)
                early += 1 if decision < 200 else 0
            if rule == "conserve":
                want = 120.0 if before[index] == 1 else 80.0
                flag("conserve_threshold", float(thresholds[index]) != want)
                if before[index] == 1 and nearest[index] is not None \
                        and 80.0 <= float(nearest[index]) < 120.0:
                    widened_zone += 1
            if rule == "staged":
                want = STAGED.get(before[index], 80.0)
                flag("staged_threshold", float(thresholds[index]) != want)
            if rule == "double60":
                flag("double60_count", int(within[index]) < 2)
                flag("double60_distance",
                     nearest[index] is None or float(nearest[index]) >= 60.0)
            if rule == "wall":
                x = float(xs[index])
                flag("wall_position", not (x < 60.0 or x > 340.0))
                flag("wall_distance",
                     nearest[index] is None or float(nearest[index]) > 80.0)
    return {"rule": rule, "emits_checked": emits, "violations": bad,
            "all_pass": not bad,
            "emits_before_decision_200": early if rule == "delay200" else None,
            "last_bomb_emits_in_the_80_120px_widened_zone":
                widened_zone if rule == "conserve" else None}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", required=True, help="dir with eval_*.jsonl")
    parser.add_argument("--smoke", required=True)
    parser.add_argument("--ref-v810", default="", help="v8.1.0 BOMBFAR dir")
    parser.add_argument("--out-diagnostics", required=True)
    parser.add_argument("--out-audit", required=True)
    parser.add_argument("--best", default="", help="arm chosen for the 900-decision run")
    args = parser.parse_args()

    arms_dir = pathlib.Path(args.arms)
    smoke_dir = pathlib.Path(args.smoke)
    started = time.perf_counter()

    diagnostics: dict[str, Any] = {
        "schema": "v840-bombbrule2-diagnostics/1",
        "producer": "tools/rl/v800_bomb.py (live engine run) + this script",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v8.4.0/PREREGISTRATION_BOMBRULE2_001.md §2",
        "no_statistics": ("descriptive counts only: no test statistic, no p-value, "
                          "no confidence interval, no significance claim; the "
                          "Fisher/Holm comparisons of §2 P1 were not run here"),
        "definitions": {
            "alive_frames": "frames executed before the first death, death frame "
                            "excluded; == 1200 when the episode walked all 600 "
                            "decisions",
            "survived": "walked all 600 decisions (1,200 frames)",
            "episodes_exhausted": "bombs_end == 0 (every bomb spent)",
            "first/last_emit_decision": "decision index of the first/last BTN_BOMB "
                                        "press of the episode",
        },
        "rule_table": {arm: {"bomb_rule": rule, "rule": note}
                       for arm, (rule, note) in ARMS.items()},
        "baseline": {"source": "v8.1.0 BOMBFAR eval_A3_d600_seed{0,1,2}",
                     "survived": 2560, "episodes": 3600,
                     "survived_fraction": round(BASE_RATE, 6)},
        "arms": {}, "pooled": {}, "semantics": {}, "r0_reproduction": {},
        "d900": {}, "status": "failed", "error": None, "wall_s": None,
    }
    audit: dict[str, Any] = {
        "schema": "v840-bombrule2-audit/1",
        "producer": "tools/rl/v800_bomb.py (live engine run) + this script",
        "created_at": diagnostics["created_at"],
        "prereg": "Document/Update/Alpha/v8.4.0/PREREGISTRATION_BOMBRULE2_001.md §2 P2",
        "requirement": ("P2 (descriptive): does each variant actually bomb less / "
                        "later? first/last emit decision, bombs spent, exhaustion — "
                        "plus the invariants that prove the rule fired as specified"),
        "arms": {}, "smoke": {}, "status": "failed", "error": None, "wall_s": None,
    }
    try:
        pooled_all: dict[str, list[dict[str, Any]]] = {}
        for arm in ARMS:
            files = sorted(arms_dir.glob(f"eval_{arm}_d600_seed*.jsonl"))
            rows: list[dict[str, Any]] = []
            per_seed: dict[str, Any] = {}
            for path in files:
                seed_rows = load(path)
                seed = str(seed_rows[0]["policy_seed"]) if seed_rows else path.stem
                rows.extend(seed_rows)
                per_seed[seed] = {
                    "file": path.name, "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    **analyse_rows(seed_rows),
                    "per_window": {
                        str(window): analyse_rows(
                            [r for r in seed_rows if int(r["window"]) == int(window)])
                        for window in sorted({int(r["window"]) for r in seed_rows})
                    },
                }
            if not rows:
                continue
            pooled_all[arm] = rows
            block = {"arm": arm, "bomb_rule": ARMS[arm][0], "rule": ARMS[arm][1],
                     "seeds": per_seed, "pooled": analyse_rows(rows)}
            diagnostics["arms"][arm] = block
            diagnostics["pooled"][arm] = block["pooled"]
            diagnostics["semantics"][arm] = semantics(arm, rows)
            bk = bookkeeping(rows)
            audit["arms"][arm] = {
                "arm": arm, "bomb_rule": ARMS[arm][0], "rule": ARMS[arm][1],
                "files": {name: {"sha256": info["sha256"], "episodes": info["episodes"],
                                 "bytes": info["bytes"]}
                          for name, info in per_seed.items()},
                "episodes": block["pooled"]["episodes"],
                "emits": block["pooled"]["bomb_emits_total"],
                "bombs_used": block["pooled"]["bombs_used_total"],
                "honoured_presses": block["pooled"]["honoured_presses"],
                "ignored_presses": block["pooled"]["ignored_presses"],
                "episodes_that_bombed": block["pooled"]["episodes_that_bombed"],
                "episodes_exhausted": block["pooled"]["episodes_exhausted"],
                "exhaustion_fraction": block["pooled"]["episodes_exhausted_fraction"],
                "bombs_used_distribution": block["pooled"]["bombs_used_distribution"],
                "first_emit_decision": block["pooled"]["first_emit_decision"],
                "last_emit_decision": block["pooled"]["last_emit_decision"],
                "trigger_threshold_distribution":
                    block["pooled"]["trigger_threshold_distribution"],
                "bookkeeping": bk,
                "invariants": {
                    "never_more_emits_than_decisions": all(
                        int(r["bomb_emits"]) <= int(r["decisions_executed"]) + 1
                        for r in rows),
                    "bombs_used_le_three": all(int(r["bombs_used"] or 0) <= 3 for r in rows),
                    "bombs_used_at_least_honoured_presses":
                        block["pooled"]["bombs_used_total"] >=
                        block["pooled"]["honoured_presses"],
                    "counter_bookkeeping_closes_with_multi_bomb_presses":
                        bk["closes_with_multi_bomb_presses"],
                    "rule_semantics_hold": diagnostics["semantics"][arm]["all_pass"],
                    "no_invalid_episode": not any(r.get("invalid") for r in rows),
                },
            }

        # ---- P1's raw counts (no test: the Fisher/Holm pass is not run here) --
        diagnostics["p1_raw"] = {
            "baseline": {"arm": "R0 / v8.1.0 A3, 80 px", "survived": 2560,
                         "episodes": 3600,
                         "survived_fraction": round(BASE_RATE, 6)},
            "arms": {arm: {
                "survived": block["survived"],
                "episodes": block["episodes"],
                "survived_fraction": block["survived_fraction"],
                "delta_pp_vs_baseline": (
                    round((block["survived_fraction"] - BASE_RATE) * 100, 4)
                    if block["survived_fraction"] is not None else None),
                "exceeds_baseline_raw": bool(
                    block["survived_fraction"] is not None
                    and block["survived_fraction"] > BASE_RATE),
            } for arm, block in diagnostics["pooled"].items()},
            "no_test_run": True,
            "note": ("raw comparison only; prereg §2 P1's one-sided Fisher with Holm "
                     "correction over the 5 comparisons was NOT run in this round"),
        }

        # ---- smoke: the five new rules, 4 episodes x 600 decisions each ------
        for arm in ("R1", "R2", "R3", "R4", "R5"):
            path = smoke_dir / f"bomb_smoke_{arm}.json"
            if not path.is_file():
                continue
            block = json.loads(path.read_text())
            detail = block["episodes_detail"]
            emits = [d for row in detail for d in row["bomb_decisions"]]
            thresholds = [t for row in detail for t in row["trigger_threshold_px"]]
            before = [b for row in detail for b in row["emit_remaining_before"]]
            nearest = [n for row in detail for n in row["emit_nearest_px"]]
            xs = [x for row in detail for x in row["emit_player_x"]]
            within = [w for row in detail for w in row["emit_bullets_within_60"]]
            rule = block["bomb_rule"]
            checks: dict[str, Any] = {
                "episodes": len(detail),
                "decisions_cap": (detail[0].get("decisions_cap") if detail else None),
                "emits": len(emits),
                "bombs_used": sum(int(row["bombs_used"] or 0) for row in detail),
                "status": block["status"],
            }
            if rule == "delay200":
                checks["min_emit_decision"] = min(emits) if emits else None
                checks["emits_before_decision_200"] = sum(1 for d in emits if d < 200)
                checks["zero_emits_before_200"] = checks["emits_before_decision_200"] == 0
            if rule == "staged":
                checks["threshold_by_bombs_remaining"] = [
                    {"bombs_remaining": b, "threshold_px": t}
                    for b, t in sorted(zip(before, thresholds))]
                checks["three_stage_thresholds_seen"] = sorted(
                    {(b, t) for b, t in zip(before, thresholds)})
                checks["thresholds_match_prereg"] = all(
                    float(t) == STAGED.get(int(b), 80.0)
                    for b, t in zip(before, thresholds))
            if rule == "conserve":
                checks["last_bomb_emits"] = sum(1 for b in before if int(b) == 1)
                checks["last_bomb_emits_widened_to_120"] = sum(
                    1 for b, t in zip(before, thresholds) if int(b) == 1 and float(t) == 120.0)
                checks["widened_zone_emits_80_to_120_px"] = sum(
                    1 for b, n in zip(before, nearest)
                    if int(b) == 1 and n is not None and 80.0 <= float(n) < 120.0)
                checks["threshold_by_bombs_remaining"] = sorted(
                    {(int(b), float(t)) for b, t in zip(before, thresholds)})
            if rule == "double60":
                checks["min_bullets_within_60_at_emit"] = min(within) if within else None
                checks["max_nearest_px_at_emit"] = max(nearest) if nearest else None
                checks["all_emits_have_2_within_60"] = all(w >= 2 for w in within)
            if rule == "wall":
                checks["emit_x_min"] = min(xs) if xs else None
                checks["emit_x_max"] = max(xs) if xs else None
                checks["all_emits_wall_side"] = all(
                    x < 60.0 or x > 340.0 for x in xs)
                checks["all_emits_within_80px"] = all(
                    n is not None and float(n) <= 80.0 for n in nearest)
            per_rule_ok = True
            if rule == "delay200":
                per_rule_ok = bool(checks.get("zero_emits_before_200"))
            elif rule == "staged":
                per_rule_ok = bool(checks.get("thresholds_match_prereg"))
            elif rule == "conserve":
                per_rule_ok = bool(checks.get("last_bomb_emits_widened_to_120"))
            elif rule == "double60":
                per_rule_ok = bool(checks.get("all_emits_have_2_within_60"))
            elif rule == "wall":
                per_rule_ok = bool(checks.get("all_emits_wall_side")
                                   and checks.get("all_emits_within_80px"))
            checks["all_pass"] = bool(block["status"] == "complete"
                                      and len(detail) == 4 and checks["emits"] > 0
                                      and per_rule_ok)
            audit["smoke"][arm] = {"file": path.name, "sha256": sha256_file(path),
                                   "checks": checks}

        # ---- §4: is R0 the frozen v8.1.0 d600 control? ----------------------
        ref_root = pathlib.Path(args.ref_v810) if args.ref_v810 else None
        if ref_root is not None and ref_root.is_dir():
            for seed in (0, 1, 2):
                mine_path = arms_dir / f"eval_R0_d600_seed{seed}.jsonl"
                ref_path = ref_root / f"eval_A3_d600_seed{seed}.jsonl"
                entry: dict[str, Any] = {
                    "seed": seed, "reference": str(ref_path),
                    "reference_exists": ref_path.is_file(),
                    "r0_file": str(mine_path), "r0_exists": mine_path.is_file()}
                if ref_path.is_file() and mine_path.is_file():
                    ref, mine = load(ref_path), load(mine_path)
                    keys = ("window", "episode", "frames", "first_death_offset",
                            "return_decisions", "survived", "decisions_executed")
                    diffs = 0
                    for left, right in zip(ref, mine):
                        if any(left.get(k) != right.get(k) for k in keys):
                            diffs += 1
                    entry.update({"reference_episodes": len(ref),
                                  "r0_episodes": len(mine),
                                  "same_length": len(ref) == len(mine),
                                  "episodes_with_differences": diffs,
                                  "identical": bool(len(ref) == len(mine) and diffs == 0)})
                diagnostics["r0_reproduction"][str(seed)] = entry

        # ---- P3: the best arm at 900 decisions ------------------------------
        best = args.best or ""
        if not best and diagnostics["pooled"]:
            best = max(diagnostics["pooled"],
                       key=lambda a: (diagnostics["pooled"][a]["survived_fraction"] or 0.0,
                                      diagnostics["pooled"][a]["alive_frames"]["mean"] or 0.0))
        diagnostics["best_arm"] = {"arm": best,
                                   "criterion": ("highest survived_fraction at 600 "
                                                 "decisions, ties broken by mean "
                                                 "alive frames (raw counts, no test)")}
        for payload_name, payload in (("diagnostics", diagnostics), ("audit", audit)):
            payload["best_arm"] = {"arm": best,
                                   "criterion": ("highest survived_fraction at 600 "
                                                 "decisions, ties broken by mean "
                                                 "alive frames (raw counts, no test)")}
        if best:
            files = sorted(arms_dir.glob(f"eval_{best}_d900_seed*.jsonl"))
            rows900: list[dict[str, Any]] = []
            per_seed900: dict[str, Any] = {}
            for path in files:
                seed_rows = load(path)
                seed = str(seed_rows[0]["policy_seed"]) if seed_rows else path.stem
                rows900.extend(seed_rows)
                per_seed900[seed] = {"file": path.name, "sha256": sha256_file(path),
                                     "bytes": path.stat().st_size,
                                     **analyse_rows(seed_rows)}
            if rows900:
                diagnostics["d900"] = {
                    "arm": best, "bomb_rule": ARMS[best][0],
                    "episodes": len(rows900),
                    "seeds": per_seed900,
                    "pooled": analyse_rows(rows900),
                    "baseline_r0_d900": {"source": "v8.1.0 BOMBFAR eval_A3_d900_seed{0,1,2}",
                                         "survived": 480, "episodes": 3600,
                                         "survived_fraction": round(BASE_RATE_D900, 6)},
                    "note": ("prereg §2 P3 is descriptive: the 900-decision number is "
                             "reported next to R0's recorded 13.3333 %, not tested"),
                }
        diagnostics["status"] = "complete"
        audit["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        diagnostics["error"] = f"{type(exc).__name__}: {exc}"
        audit["error"] = diagnostics["error"]
        print(f"ANALYSIS FAILED: {diagnostics['error']}")
    wall = round(time.perf_counter() - started, 3)
    diagnostics["wall_s"] = wall
    audit["wall_s"] = wall
    audit["all_pass"] = bool(
        audit["status"] == "complete" and audit["arms"]
        and all(all(bool(v) for v in block["invariants"].values())
                for block in audit["arms"].values()))
    diagnostics["all_semantics_pass"] = bool(
        diagnostics["semantics"]
        and all(block["all_pass"] for block in diagnostics["semantics"].values()))
    pathlib.Path(args.out_diagnostics).write_text(
        json.dumps(diagnostics, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pathlib.Path(args.out_audit).write_text(
        json.dumps(audit, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"analysis: {len(diagnostics['arms'])} arm(s), "
          f"semantics_pass={diagnostics['all_semantics_pass']}, "
          f"audit_all_pass={audit['all_pass']} -> {args.out_diagnostics}")
    return 0 if diagnostics["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
