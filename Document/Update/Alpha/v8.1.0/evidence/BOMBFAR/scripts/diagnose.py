#!/usr/bin/env python3
"""v8.1.0 BOMBFAR-001 — offline diagnostics (descriptive only, no statistics).

Prereg: ``Document/Update/Alpha/v8.1.0/PREREGISTRATION_BOMBFAR_001.md`` §2
(FROZEN).  Reads the JSONL files this round's runner wrote and reports:

* per budget (600 / 900 / 1200 decisions = 1200 / 1800 / 2400 frames):
  ``n``, episodes that walked the whole segment (``survived``), the rate,
  ``alive_frames`` mean/median/max, the per-episode bomb-use distribution
  (0/1/2/3 bombs, and the 1/2/3 triple v8.0.0's table used), and the
  bomb-exhaustion (``bombs_end == 0``) count/rate;
* the no-bomb baseline at 1200 decisions (A0, seed 0);
* a **rates-only** cross-budget table (same denominators are printed next to
  every rate; means are deliberately *not* compared across budgets — the
  censoring cap differs, prereg §2 P3 / §5);
* the reproduction check against v8.0.0's 300-decision A3 arm (read-only).

No test statistic, no p-value, no confidence interval, no significance claim
(prereg §5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import statistics
import time
from typing import Any, Sequence

SCHEMA = "v810-bombfar-diagnostics/1"
PRODUCER = "tools/rl/v800_bomb.py --mode eval (live engine) + .tmp_v810_bomb/scripts/diagnose.py (offline)"
FILE_RE = re.compile(r"^eval_(A\d+)_d(\d+)_seed(\d+)\.jsonl$")
REF_RE = re.compile(r"^eval_(A\d+)_seed(\d+)\.jsonl$")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values: Sequence[float]) -> dict[str, Any]:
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


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def counts(values: Sequence[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        key = str(int(value))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda item: int(item[0])))


def block(rows: Sequence[dict[str, Any]], *, decisions: int) -> dict[str, Any]:
    """One budget's descriptive block (pooled over seeds and windows)."""

    total = len(rows)
    survived = sum(1 for row in rows if row["survived"])
    used = [int(row.get("bombs_used") or 0) for row in rows]
    exhausted = [row for row in rows if int(row.get("bombs_end") or 0) == 0]
    exhausted_survived = sum(1 for row in exhausted if row["survived"])
    last_bomb = [int(row["bomb_decisions"][-1]) for row in rows
                 if row.get("bomb_decisions")]
    first_bomb = [int(row["bomb_decisions"][0]) for row in rows
                  if row.get("bomb_decisions")]
    remaining = [int(decisions) - 1 - value for value in last_bomb]
    per_seed: dict[str, Any] = {}
    for seed in sorted({int(row["policy_seed"]) for row in rows}):
        cell = [row for row in rows if int(row["policy_seed"]) == seed]
        cell_survived = sum(1 for row in cell if row["survived"])
        per_seed[str(seed)] = {
            "n": len(cell), "survived": cell_survived,
            "survived_fraction": round(cell_survived / len(cell), 6) if cell else None,
            "alive_frames": quantiles([float(row["alive_frames"]) for row in cell]),
            "bombs_used_counts": counts([int(row.get("bombs_used") or 0)
                                         for row in cell]),
            "exhausted": sum(1 for row in cell
                             if int(row.get("bombs_end") or 0) == 0),
        }
    per_window: dict[str, Any] = {}
    for window in sorted({int(row["window"]) for row in rows}):
        cell = [row for row in rows if int(row["window"]) == window]
        cell_survived = sum(1 for row in cell if row["survived"])
        per_window[str(window)] = {
            "n": len(cell), "survived": cell_survived,
            "survived_fraction": round(cell_survived / len(cell), 6) if cell else None,
            "alive_frames": quantiles([float(row["alive_frames"]) for row in cell]),
            "bombs_used_counts": counts([int(row.get("bombs_used") or 0)
                                         for row in cell]),
            "exhausted": sum(1 for row in cell
                             if int(row.get("bombs_end") or 0) == 0),
        }
    used_counts = counts(used)
    return {
        "budget_decisions": int(decisions),
        "budget_frames": int(decisions) * 2,
        "n": total,
        "survived": survived,
        "survived_fraction": round(survived / total, 6) if total else None,
        "alive_frames": quantiles([float(row["alive_frames"]) for row in rows]),
        "frames": quantiles([float(row["frames"]) for row in rows]),
        "decisions_executed": quantiles([float(row["decisions_executed"])
                                         for row in rows]),
        "decisions_cap_values": sorted({int(row["decisions_cap"]) for row in rows}),
        "survivors_executed_full_budget": all(
            int(row["decisions_executed"]) == int(decisions)
            for row in rows if row["survived"]),
        "bomb_usage": {
            "counts_by_bombs_used": used_counts,
            "fractions_by_bombs_used": {
                key: round(value / total, 6) for key, value in used_counts.items()}
            if total else {},
            "one_two_three_counts": [used_counts.get("1", 0),
                                     used_counts.get("2", 0),
                                     used_counts.get("3", 0)],
            "per_episode": quantiles([float(value) for value in used]),
        },
        "bomb_emits": {
            "total": sum(int(row.get("bomb_emits") or 0) for row in rows),
            "per_episode": quantiles([float(row.get("bomb_emits") or 0)
                                      for row in rows]),
            "episodes_that_bombed": sum(1 for row in rows if row.get("bomb_emits")),
        },
        "exhaustion": {
            "episodes_bombs_end_zero": len(exhausted),
            "fraction": round(len(exhausted) / total, 6) if total else None,
            "survived_among_exhausted": exhausted_survived,
            "survived_fraction_among_exhausted": (
                round(exhausted_survived / len(exhausted), 6) if exhausted else None),
        },
        "last_bomb_decision": quantiles([float(value) for value in last_bomb]),
        "first_bomb_decision": quantiles([float(value) for value in first_bomb]),
        "remaining_decisions_after_last_bomb": quantiles(
            [float(value) for value in remaining]),
        "per_seed": per_seed,
        "per_window": per_window,
    }


def bomb_audit_block(rows: Sequence[dict[str, Any]], *, arm: str) -> dict[str, Any]:
    """Per-tier bomb bookkeeping (the prereg §4 ``bomb_audit.json`` analogue).

    Same invariants v8.0.0's ``--mode audit`` checked, computed from the JSONL this
    round's runner wrote instead of from a differently named file set.
    """

    episodes = len(rows)
    emits = sum(int(row.get("bomb_emits") or 0) for row in rows)
    used = sum(int(row.get("bombs_used") or 0) for row in rows)
    decremented = sum(1 for row in rows
                      for flag in row.get("emit_decremented") or [] if flag)
    without = sum(1 for row in rows
                  for flag in row.get("emit_decremented") or [] if not flag)
    latency: dict[str, int] = {}
    without_latency = 0
    for row in rows:
        for value in row.get("emit_latency_frames") or []:
            if value is None:
                without_latency += 1
            else:
                key = str(int(value))
                latency[key] = latency.get(key, 0) + 1
    used_values = [int(row.get("bombs_used") or 0) for row in rows]
    blocks: dict[str, Any] = {
        "arm": arm, "episodes": episodes, "emits": emits, "bombs_used": used,
        "emits_decremented": decremented,
        "emits_without_decrement": without, "emits_without_latency": without_latency,
        "decrement_latency_frames": dict(sorted(latency.items(),
                                                key=lambda item: int(item[0]))),
        "bombs_start_histogram": counts([int(row.get("bombs_start") or 0)
                                        for row in rows]),
        "bombs_used_per_episode": quantiles([float(value) for value in used_values]),
        "episodes_that_bombed": sum(1 for row in rows if row.get("bomb_emits")),
        "episodes_exhausted": sum(1 for row in rows
                                  if int(row.get("bombs_end") or 0) == 0),
    }
    if arm == "A0":
        blocks["invariants"] = {
            "no_bomb_emitted": emits == 0,
            "bombs_used_zero": used == 0,
            "bombs_untouched": blocks["episodes_exhausted"] == 0,
        }
    else:
        blocks["invariants"] = {
            "bomb_path_fired": emits > 0,
            "bombs_remaining_decreased": used > 0,
            "counter_bookkeeping_closes": bool(emits > 0 and used == decremented),
            "emits_at_least_used": emits >= used,
            "used_at_most_three_per_episode": all(v <= 3 for v in used_values),
            "rule_fired_somewhere": blocks["episodes_that_bombed"] > 0,
        }
    blocks["all_pass"] = all(bool(value) for value in blocks["invariants"].values())
    return blocks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v8.1.0 BOMBFAR offline diagnostics")
    parser.add_argument("--arms", required=True, help="directory of eval_*.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit-out", default="",
                        help="optional bomb_audit.json path (per-tier bookkeeping)")
    parser.add_argument("--v800-arms", default="",
                        help="read-only v8.0.0 arms dir for the reproduction check")
    args = parser.parse_args(argv)

    arms = pathlib.Path(args.arms)
    out_path = pathlib.Path(args.out)
    files: dict[str, dict[str, Any]] = {}
    rows_by_tier: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for path in sorted(arms.glob("eval_*.jsonl")):
        match = FILE_RE.match(path.name)
        if not match:
            continue
        arm, decisions, seed = match.group(1), int(match.group(2)), int(match.group(3))
        rows = load_jsonl(path)
        files[path.name] = {
            "arm": arm, "budget_decisions": decisions, "seed": seed,
            "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "rows": len(rows),
            "invalid_rows": sum(1 for row in rows if row.get("invalid")),
            "windows": sorted({int(row["window"]) for row in rows}),
            "decisions_cap_values": sorted({int(row["decisions_cap"])
                                            for row in rows}),
            "survived": sum(1 for row in rows if row["survived"]),
        }
        rows_by_tier.setdefault((arm, decisions), []).extend(rows)

    payload: dict[str, Any] = {
        "schema": SCHEMA, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v8.1.0/PREREGISTRATION_BOMBFAR_001.md §1/§2",
        "no_statistics": ("descriptive counts only: no test statistic, no p-value, "
                          "no confidence interval, no significance claim (prereg §5); "
                          "cross-budget means are not compared (censoring cap differs, "
                          "prereg §2 P3)"),
        "definitions": {
            "alive_frames": ("frames executed before the first death; the death frame "
                            "is excluded (R24's offset rule), so a survivor reports "
                            "exactly budget_frames"),
            "survived": "walked the whole decision budget without a first death",
            "bombs_used": "bombs_start - bombs_end for the episode (0..3; a bomb is a "
                          "finite per-episode resource)",
            "exhausted": "bombs_end == 0, i.e. all three bombs were spent",
            "one_two_three_counts": ("episodes that spent exactly 1 / 2 / 3 bombs "
                                     "(v8.0.0 §0's column, same numerator)"),
            "remaining_decisions_after_last_bomb": (
                "decisions_cap - 1 - (decision index of the last bomb emitted); 0 "
                "means the last bomb was emitted on the final decision"),
        },
        "inputs": {"dir": str(arms), "files": files, "file_count": len(files)},
        "budgets": {}, "control_d300": {}, "baseline": {}, "cross_budget_rates": {},
        "status": "failed", "error": None,
    }
    try:
        for (arm, decisions), rows in sorted(rows_by_tier.items()):
            if arm != "A3" or int(decisions) == 300:
                continue
            payload["budgets"][str(decisions)] = block(rows, decisions=decisions)
        for (arm, decisions), rows in sorted(rows_by_tier.items()):
            if arm != "A3" or int(decisions) != 300:
                continue
            payload["control_d300"] = block(rows, decisions=decisions)
        for (arm, decisions), rows in sorted(rows_by_tier.items()):
            if arm != "A0":
                continue
            payload["baseline"][f"A0_d{decisions}"] = block(rows, decisions=decisions)

        # ---- same-denominator rates only (prereg §2 P3 / §5) ----------------
        payload["cross_budget_rates"] = {
            "note": ("rates only; every rate carries its own n. Means/medians are "
                     "kept in each budget's own block and are NOT compared across "
                     "budgets (the 1200-frame tier's cap is twice the 600-frame "
                     "tier's, prereg §2 P3)"),
            "A3": {
                tier: {"n": data["n"], "survived": data["survived"],
                       "survived_fraction": data["survived_fraction"],
                       "exhausted_fraction": data["exhaustion"]["fraction"]}
                for tier, data in payload["budgets"].items()},
            "A3_per_window": {
                tier: {window: {"n": cell["n"], "survived": cell["survived"],
                                "survived_fraction": cell["survived_fraction"]}
                       for window, cell in data["per_window"].items()}
                for tier, data in payload["budgets"].items()},
            "A3_per_seed": {
                tier: {seed: {"n": cell["n"], "survived": cell["survived"],
                              "survived_fraction": cell["survived_fraction"]}
                       for seed, cell in data["per_seed"].items()}
                for tier, data in payload["budgets"].items()},
            "baseline": {
                key: {"n": data["n"], "survived": data["survived"],
                      "survived_fraction": data["survived_fraction"]}
                for key, data in payload["baseline"].items()},
        }

        # ---- the frozen 600-decision criterion (prereg §2 P1) ---------------
        a0_600_rate = 0.134444
        tier600 = payload["budgets"].get("600")
        payload["p1_criterion"] = {
            "endpoint": "survived_fraction at 600 decisions (prereg §2 P1)",
            "frozen_comparison_value": a0_600_rate,
            "frozen_comparison_source": ("v8.0.0 §0: A0 (no bomb) 484/3,600 = "
                                         "13.4444%"),
            "observed": tier600["survived_fraction"] if tier600 else None,
            "observed_n": tier600["n"] if tier600 else None,
            "observed_survived": tier600["survived"] if tier600 else None,
            "observed_exceeds_frozen_value": (
                None if not tier600 else
                bool(tier600["survived_fraction"] > a0_600_rate)),
            "note": "a deterministic count/rate comparison, not a significance test",
        }

        # ---- reproduction check against v8.0.0's A3 (300 decisions) ---------
        ref_root = pathlib.Path(args.v800_arms) if args.v800_arms else None
        repro: dict[str, Any] = {"reference_dir": str(ref_root) if ref_root else None,
                                 "reference_seed": {}, "reference_pooled": None,
                                 "note": ("v8.0.0 ran a 300-decision cap, so only "
                                          "the survival rate is comparable; the "
                                          "per-episode RNG stream differs because "
                                          "the episode length differs")}
        ref_rows: list[dict[str, Any]] = []
        if ref_root is not None and ref_root.is_dir():
            for path in sorted(ref_root.glob("eval_A3_seed*.jsonl")):
                if not REF_RE.match(path.name):
                    continue
                rows = load_jsonl(path)
                ref_rows.extend(rows)
                repro["reference_seed"][path.name] = {
                    "rows": len(rows),
                    "survived": sum(1 for row in rows if row["survived"]),
                    "survived_fraction": round(
                        sum(1 for row in rows if row["survived"]) / len(rows), 6)
                    if rows else None,
                    "bombs_used_counts": counts([int(row.get("bombs_used") or 0)
                                                 for row in rows]),
                }
            if ref_rows:
                survived = sum(1 for row in ref_rows if row["survived"])
                repro["reference_pooled"] = {
                    "n": len(ref_rows), "survived": survived,
                    "survived_fraction": round(survived / len(ref_rows), 6),
                    "budget_decisions": sorted({int(row["decisions_cap"])
                                                for row in ref_rows}),
                }
        payload["reproduction_v800"] = repro

        # ---- bomb bookkeeping (the prereg §4 ``bomb_audit.json`` analogue) ---
        payload["bomb_audit"] = {
            f"{arm}_d{decisions}": bomb_audit_block(rows, arm=arm)
            for (arm, decisions), rows in sorted(rows_by_tier.items())}
        payload["status"] = "complete"
    except Exception as exc:                                              # noqa: BLE001
        payload["error"] = f"{type(exc).__name__}: {exc}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    audit_rc = 0
    if args.audit_out:
        tiers = payload.get("bomb_audit") or {}
        audit = {
            "schema": "v810-bombfar-bomb-audit/1", "producer": PRODUCER,
            "created_at": payload["created_at"],
            "prereg": "Document/Update/Alpha/v8.1.0/PREREGISTRATION_BOMBFAR_001.md §4",
            "requirement": ("per (arm, budget): the bomb bookkeeping and the invariants "
                            "that prove the bomb path really fired (emits decrement a "
                            "bomb, used == decremented, at most three per episode) and "
                            "that A0 never emitted one"),
            "inputs": payload["inputs"],
            "tiers": tiers,
            "all_pass": bool(payload["status"] == "complete" and tiers
                             and all(block["all_pass"] for block in tiers.values())),
        }
        audit_path = pathlib.Path(args.audit_out)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
        print(f"[diagnose] bomb audit all_pass={audit['all_pass']} -> {audit_path}")
        audit_rc = 0 if audit["all_pass"] else 5
        payload["bomb_audit_all_pass"] = audit["all_pass"]
    print(f"[diagnose] status={payload['status']} files={len(files)} "
          f"tiers={sorted(payload['budgets'])} -> {out_path}")
    return 0 if payload["status"] == "complete" and audit_rc == 0 else 4


if __name__ == "__main__":
    raise SystemExit(main())
