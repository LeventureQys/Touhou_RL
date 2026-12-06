#!/usr/bin/env python3
"""The **same** honoured-bomb derivation applied to v8.3.0's published episodes.

v8.3.0 (BOMBPOL-001) published its raw evaluation episodes in
``.tmp_v830_bombpol/eval/eval_d{300,600,900}_seed{0,1,2}.jsonl``.  Its RUN.md §7
reports the *press* rate (54.5 % of decisions) and the exhaustion rate, but not
the decisions on which the game **actually spent** a bomb.  This script derives
that from the published rows with the identical rule used for v8.5.0
(``v850_distill.honoured_bomb_decisions``: a press is honoured iff the counter
seen by the next press — or the episode's ``bombs_end`` — is one lower), so the
two rounds' effective bomb timing can be placed side by side.

Read-only: it never writes into ``.tmp_v830_bombpol``.  Counts, means, medians and
quantiles only — no test, no interval.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT.parent
V830 = REPO / ".tmp_v830_bombpol" / "eval"
BUDGETS = (300, 600, 900)
SEEDS = (0, 1, 2)


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def quantiles(values):
    import statistics
    if not values:
        return {"n": 0}

    ordered = sorted(float(v) for v in values)

    def pick(q):
        if len(ordered) == 1:
            return ordered[0]
        index = q * (len(ordered) - 1)
        low, high = int(index // 1), int(-(-index // 1))
        if low == high:
            return ordered[low]
        return ordered[low] + (ordered[high] - ordered[low]) * (index - low)

    return {"n": len(ordered), "mean": round(statistics.fmean(ordered), 4),
            "median": round(statistics.median(ordered), 4),
            "q1": round(pick(0.25), 4), "q3": round(pick(0.75), 4),
            "min": round(ordered[0], 4), "max": round(ordered[-1], 4)}


def histogram(values):
    edges = ((0, 0), (1, 4), (5, 9), (10, 24), (25, 49), (50, 99), (100, 199),
             (200, 10 ** 9))
    out = {}
    for low, high in edges:
        label = (str(low) if low == high else
                 (f">={low}" if high >= 10 ** 9 else f"{low}-{high}"))
        out[label] = sum(1 for v in values if low <= int(v) <= high)
    return out


def honoured(row: dict) -> list[int]:
    decisions = [int(v) for v in (row.get("bomb_decisions") or [])]
    before = row.get("bombs_remaining_at_emit") or []
    if not decisions or len(before) != len(decisions):
        return []
    out = []
    for index, decision in enumerate(decisions):
        after = (int(before[index + 1]) if index + 1 < len(before)
                 else row.get("bombs_end"))
        if after is not None and int(after) < int(before[index]):
            out.append(int(decision))
    return out


def main(argv: list[str]) -> int:
    out_path = pathlib.Path(argv[1]) if len(argv) > 1 else ROOT / "v830_honoured.json"
    payload = {
        "schema": "v850-distill-v830-honoured-bombs/1",
        "producer": "tools/rl/v850_distill.py's work dir: scripts/v830_honoured.py",
        "created_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": (
            "place v8.3.0's *effective* bomb timing beside v8.5.0's: its RUN.md "
            "reports press counts only, and 98.2 % of those presses were ignored "
            "because a bomb was already burning"),
        "derivation": ("a press is honoured iff the counter seen by the next press "
                       "(or the episode's bombs_end) is one lower — the identical "
                       "rule v850_distill.honoured_bomb_decisions applies to this "
                       "round's episodes"),
        "source": {"dir": str(V830), "read_only": True,
                   "reference": "Document/Update/Alpha/v8.3.0/evidence/BOMBPOL/"
                                "RUN.md §7"},
        "budgets": {}, "all_pass": True,
    }
    for budget in BUDGETS:
        rows = []
        per_seed = {}
        for seed in SEEDS:
            path = V830 / f"eval_d{budget}_seed{seed}.jsonl"
            if not path.is_file():
                payload["all_pass"] = False
                payload["budgets"][str(budget)] = {"missing": str(path)}
                continue
            seed_rows = read_jsonl(path)
            rows.extend(seed_rows)
            values = [honoured(row) for row in seed_rows]
            per_seed[str(seed)] = {
                "episodes": len(seed_rows),
                "survived": sum(1 for row in seed_rows if row["survived"]),
                "bombs_used_total": sum(int(row["bombs_used"] or 0)
                                        for row in seed_rows),
                "honoured_derived_total": sum(len(v) for v in values),
                "bomb_presses_total": sum(int(row["bomb_emits"] or 0)
                                          for row in seed_rows),
                "decisions_measured_total": sum(int(row["decisions_measured"] or 0)
                                                for row in seed_rows),
            }
        if not rows:
            continue
        values = [honoured(row) for row in rows]
        first = [v[0] for v in values if v]
        last = [v[-1] for v in values if v]
        used = sum(int(row["bombs_used"] or 0) for row in rows)
        payload["budgets"][str(budget)] = {
            "budget_decisions": budget,
            "episodes": len(rows),
            "survived": sum(1 for row in rows if row["survived"]),
            "survived_fraction": round(
                sum(1 for row in rows if row["survived"]) / len(rows), 6),
            "bombs_used_total": used,
            "honoured_derived_total": sum(len(v) for v in values),
            "episodes_where_derived_differs_from_bombs_used": sum(
                1 for v, row in zip(values, rows)
                if len(v) != int(row["bombs_used"] or 0)),
            "first_honoured_decision": quantiles(first),
            "first_honoured_decision_histogram": histogram(first),
            "last_honoured_decision": quantiles(last),
            "last_honoured_decision_histogram": histogram(last),
            "bomb_presses_total": sum(int(row["bomb_emits"] or 0) for row in rows),
            "bomb_press_rate_per_decision": round(
                sum(int(row["bomb_emits"] or 0) for row in rows)
                / sum(int(row["decisions_measured"] or 0) for row in rows), 6),
            "per_seed": per_seed,
        }
        rec = payload["budgets"][str(budget)]
        print(f"d{budget}: v8.3.0 first_honoured median="
              f"{rec['first_honoured_decision'].get('median')} last_honoured "
              f"median={rec['last_honoured_decision'].get('median')} "
              f"mean={rec['last_honoured_decision'].get('mean')} "
              f"derived={rec['honoured_derived_total']} used="
              f"{rec['bombs_used_total']} mismatched_eps="
              f"{rec['episodes_where_derived_differs_from_bombs_used']}")
        print(f"   last hist: {rec['last_honoured_decision_histogram']}")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    print(f"-> {out_path}")
    return 0 if payload["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
