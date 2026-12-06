#!/usr/bin/env python3
"""v8.2.0 BOMBLETH-001 -- offline diagnostics computed ONLY from the published
snapshot (evidence/BOMBLETH/**), never from the live .tmp_v820_bomb directory.

Produces diagnostics.json:
  * per-cell counts from the published jsonl (authoritative line counts);
  * the L1 "does it ever fire" evidence (rows with bombs_used == 0 vs > 0, and
    the smallest lethal distance attached to each emitting row);
  * a WINDOW-PAIRED comparison against the v8.1.0 A3 (80 px) reference cells,
    because partial cells cover only a prefix of the frozen window order
    (11, 12, 17, 18) and pooling across different window sets is not a
    like-for-like comparison;
  * a COMPLETE-CELL-ONLY comparison for the cells that are actually complete.

No engine is started; no statistics beyond counts and exact binomial-free
fractions are produced (the round is partial, so no test is run).
"""
import datetime
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.dirname(HERE)
EXPECTED_LINES = 1200
WINDOWS = (11, 12, 17, 18)


def load_cell(path):
    per = {}
    n = 0
    bad = 0
    bombs = 0
    b0 = 0
    emits = 0
    emit_rows = 0
    emit_px = []
    mins = []
    exhausted = 0
    invalid = 0
    caps = set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            bad += 1
            continue
        n += 1
        caps.add(d.get("decisions_cap"))
        w = d.get("window")
        s = per.setdefault(w, {"episodes": 0, "survived": 0, "bombs_used": 0,
                               "rows_bombs_used_0": 0, "episodes_exhausted": 0})
        s["episodes"] += 1
        if d.get("survived"):
            s["survived"] += 1
        bu = d.get("bombs_used") or 0
        s["bombs_used"] += bu
        bombs += bu
        if bu == 0:
            b0 += 1
            s["rows_bombs_used_0"] += 1
        if d.get("bombs_end") == 0:
            exhausted += 1
            s["episodes_exhausted"] += 1
        be = d.get("bomb_emits") or 0
        if be:
            emits += be
            emit_rows += 1
        for v in (d.get("emit_nearest_lethal_px") or []):
            if isinstance(v, (int, float)):
                emit_px.append(round(float(v), 4))
        ml = d.get("min_nearest_lethal_px")
        if isinstance(ml, (int, float)):
            mins.append(float(ml))
        if d.get("invalid"):
            invalid += 1
    tot = sum(s["episodes"] for s in per.values())
    surv = sum(s["survived"] for s in per.values())
    return {
        "lines": n,
        "bad_lines": bad,
        "complete": (n == EXPECTED_LINES and bad == 0),
        "decisions_cap": sorted(c for c in caps if c is not None),
        "episodes": tot,
        "survived": surv,
        "survived_fraction": round(surv / tot, 6) if tot else None,
        "per_window": {str(k): v for k, v in sorted(per.items(), key=lambda x: str(x[0]))},
        "bombs_used_total": bombs,
        "bomb_emits_total": emits,
        "rows_bomb_emits_gt0": emit_rows,
        "rows_bombs_used_0": b0,
        "episodes_exhausted": exhausted,
        "rows_invalid": invalid,
        "emit_nearest_lethal_px": {
            "n": len(emit_px),
            "min": min(emit_px) if emit_px else None,
            "max": max(emit_px) if emit_px else None,
        },
        "min_nearest_lethal_px_global": round(min(mins), 4) if mins else None,
    }


def main():
    out = {
        "schema": "v820-bombleth-diagnostics/1",
        "producer": "evidence/BOMBLETH/scripts/v820_analyze_snapshot.py",
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": "the published snapshot in evidence/BOMBLETH (frozen at SNAPSHOT_MANIFEST.json.snapshot_at)",
        "engine_started": False,
        "expected_lines_per_cell": EXPECTED_LINES,
        "window_order_frozen": list(WINDOWS),
        "cells": {},
        "cells_absent": [],
    }

    for p in sorted(glob.glob(os.path.join(EVID, "eval_*.jsonl*"))):
        name = os.path.basename(p)
        if name.endswith(".partial"):
            base = name[:-len(".jsonl.partial")]
        else:
            base = name[:-len(".jsonl")]
        rec = load_cell(p)
        rec["published_as"] = name
        out["cells"][base] = rec

    for arm in ("L1", "L2", "L3"):
        for budget in (600, 900, 1200, 1500):
            for seed in (0, 1, 2):
                k = "eval_%s_d%d_seed%d" % (arm, budget, seed)
                if k not in out["cells"]:
                    out["cells_absent"].append(k)

    # ---- v8.1.0 A3 (80 px) reference, from refs_v810/ --------------------
    ref = {}
    for p in sorted(glob.glob(os.path.join(EVID, "refs_v810", "eval_A*.summary.json"))):
        d = json.load(open(p, encoding="utf-8"))
        key = os.path.basename(p).replace(".summary.json", "")
        per = {}
        for w, r in (d.get("per_window") or {}).items():
            per[str(w)] = {"episodes": r.get("episodes"), "survived": r.get("survived"),
                           "bombs_used": r.get("bombs_used_total")}
        ref[key] = {
            "arm": d.get("arm"), "decisions_cap": d.get("decisions_cap"),
            "status": d.get("status"), "episodes": d.get("episodes_total"),
            "survived": d.get("survived_total"),
            "pooled_survived_fraction": d.get("pooled_survived_fraction"),
            "bombs_used_total": d.get("bombs_used_total"),
            "created_at": d.get("created_at"), "per_window": per,
        }
    out["v810_reference_cells"] = ref

    # ---- window-paired comparison (window 11 is complete in every cell) --
    def wsum(cells, w, arm_prefix):
        n = s = 0
        used = []
        for k, v in cells.items():
            if not k.startswith("eval_" + arm_prefix + "_d"):
                continue
            d = v.get("per_window", {}).get(str(w))
            if not d:
                continue
            n += d["episodes"]
            s += d["survived"]
            used.append(k)
        return n, s, used

    paired = {}
    for budget in (600, 900, 1200, 1500):
        row = {}
        for w in WINDOWS:
            for arm in ("L1", "L2"):
                cells = {k: v for k, v in out["cells"].items()
                         if k.startswith("eval_%s_d%d_" % (arm, budget))}
                n, s, used = wsum(cells, w, arm)
                row["%s_d%d_w%d" % (arm, budget, w)] = {
                    "episodes": n, "survived": s,
                    "fraction": round(s / n, 6) if n else None,
                    "cells_contributing": len(used),
                }
            n = s = 0
            used = 0
            for k, v in ref.items():
                if not k.startswith("eval_A3_d%d_" % budget):
                    continue
                d = v["per_window"].get(str(w))
                if not d:
                    continue
                n += d["episodes"]
                s += d["survived"]
                used += 1
            row["A3_d%d_w%d" % (budget, w)] = {
                "episodes": n, "survived": s,
                "fraction": round(s / n, 6) if n else None,
                "cells_contributing": used,
            }
        paired[str(budget)] = row
    out["window_paired"] = paired

    # ---- complete-cell-only comparison -----------------------------------
    comp = {}
    for budget in (600, 900, 1200, 1500):
        entry = {}
        for arm in ("L1", "L2"):
            seeds = []
            for seed in (0, 1, 2):
                k = "eval_%s_d%d_seed%d" % (arm, budget, seed)
                v = out["cells"].get(k)
                if v and v["complete"]:
                    seeds.append(seed)
            entry[arm] = {
                "complete_seeds": seeds,
                "episodes": sum(out["cells"]["eval_%s_d%d_seed%d" % (arm, budget, s)]["episodes"]
                                for s in seeds),
                "survived": sum(out["cells"]["eval_%s_d%d_seed%d" % (arm, budget, s)]["survived"]
                                for s in seeds),
            }
            e = entry[arm]
            e["fraction"] = round(e["survived"] / e["episodes"], 6) if e["episodes"] else None
        a3_seeds = [s for s in (0, 1, 2)
                    if ("eval_A3_d%d_seed%d" % (budget, s)) in ref
                    and ref["eval_A3_d%d_seed%d" % (budget, s)]["status"] == "complete"]
        eps = sv = 0
        for s in a3_seeds:
            v = ref["eval_A3_d%d_seed%d" % (budget, s)]
            eps += v["episodes"]
            sv += v["survived"]
        entry["A3_80px"] = {
            "complete_seeds": a3_seeds,
            "episodes": eps,
            "survived": sv,
            "fraction": round(sv / eps, 6) if eps else None,
        }
        # a seed-matched pair is only possible against A3; each arm is paired
        # on the seeds that are complete in BOTH that arm and A3.
        for arm in ("L1", "L2"):
            common = [s for s in a3_seeds if s in entry[arm]["complete_seeds"]]
            entry[arm]["seeds_paired_with_A3"] = common
            if common:
                eps = sv = 0
                for s in common:
                    v = out["cells"]["eval_%s_d%d_seed%d" % (arm, budget, s)]
                    eps += v["episodes"]
                    sv += v["survived"]
                entry[arm]["paired_episodes"] = eps
                entry[arm]["paired_survived"] = sv
                entry[arm]["paired_fraction"] = round(sv / eps, 6) if eps else None
                eps2 = sv2 = 0
                for s in common:
                    v = ref["eval_A3_d%d_seed%d" % (budget, s)]
                    eps2 += v["episodes"]
                    sv2 += v["survived"]
                entry[arm]["A3_on_same_seeds"] = {
                    "seeds": common, "episodes": eps2, "survived": sv2,
                    "fraction": round(sv2 / eps2, 6) if eps2 else None,
                }
            else:
                entry[arm]["paired_fraction"] = None
                entry[arm]["A3_on_same_seeds"] = None
        comp[str(budget)] = entry
    out["complete_cell_comparison"] = comp

    # ---- L1 firing evidence ---------------------------------------------
    l1 = {}
    for k, v in out["cells"].items():
        if not k.startswith("eval_L1_"):
            continue
        l1[k] = {
            "lines": v["lines"], "complete": v["complete"],
            "rows_bombs_used_0": v["rows_bombs_used_0"],
            "rows_bomb_emits_gt0": v["rows_bomb_emits_gt0"],
            "bombs_used_total": v["bombs_used_total"],
            "emit_nearest_lethal_px": v["emit_nearest_lethal_px"],
            "survived": v["survived"],
        }
    out["l1_firing_evidence"] = l1

    # ---- trigger observability: is the condition ever SAMPLED? -----------
    # Every decision covers `decision_frames` frames, so the lethal distance is
    # only observed at decision boundaries.  If an episode dies while its
    # minimum observed lethal distance never came near the threshold, the rule
    # was structurally blind for that episode -- that is the evidence for the
    # "2-frame decision granularity makes lethal-only too late" claim.
    obs = {}
    for p, base in sorted(((os.path.join(EVID, n), n) for n in os.listdir(EVID)
                           if n.startswith("eval_L1_") or n.startswith("eval_L2_"))):
        if not base.endswith(".jsonl") and not base.endswith(".partial"):
            continue
        if not (base.endswith(".jsonl") or base.endswith(".jsonl.partial")):
            continue
        key = base.replace(".jsonl.partial", "").replace(".jsonl", "")
        thr = 3.0 if key.startswith("eval_L1_") else 5.0
        vals = []
        fired = 0
        fired_surv = 0
        died = 0
        died_far = 0
        frames = set()
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            frames.add(d.get("decision_frames"))
            ml = d.get("min_nearest_lethal_px")
            be = d.get("bomb_emits") or 0
            if be:
                fired += 1
                if d.get("survived"):
                    fired_surv += 1
            if not d.get("survived"):
                died += 1
                if isinstance(ml, (int, float)) and ml > thr:
                    died_far += 1
            if isinstance(ml, (int, float)):
                vals.append(float(ml))
        vals.sort()
        n = len(vals)
        obs[key] = {
            "threshold_px": thr,
            "decision_frames_observed": sorted(f for f in frames if f is not None),
            "episodes": n,
            "episodes_that_fired": fired,
            "of_fired_episodes_survived": fired_surv,
            "episodes_that_died": died,
            "died_with_min_distance_above_threshold": died_far,
            "died_with_min_distance_above_threshold_fraction":
                round(died_far / died, 6) if died else None,
            "min_nearest_lethal_px_quantiles": {
                "p10": round(vals[int(0.10 * (n - 1))], 4) if n else None,
                "p25": round(vals[int(0.25 * (n - 1))], 4) if n else None,
                "p50": round(vals[int(0.50 * (n - 1))], 4) if n else None,
                "p90": round(vals[int(0.90 * (n - 1))], 4) if n else None,
                "min": round(vals[0], 4) if n else None,
                "max": round(vals[-1], 4) if n else None,
            },
        }
    out["trigger_observability"] = obs

    dst = os.path.join(EVID, "diagnostics.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True, ensure_ascii=False)
    print("wrote", dst)
    print("cells", len(out["cells"]), "absent", out["cells_absent"])
    print("--- window 11 paired ---")
    for b in ("600", "900", "1200", "1500"):
        r = paired[b]
        print(" d%-5s L1 %s/%s (%s)  L2 %s/%s (%s)  A3 %s/%s (%s)" % (
            b, r["L1_d%s_w11" % b]["survived"], r["L1_d%s_w11" % b]["episodes"],
            r["L1_d%s_w11" % b]["fraction"],
            r["L2_d%s_w11" % b]["survived"], r["L2_d%s_w11" % b]["episodes"],
            r["L2_d%s_w11" % b]["fraction"],
            r["A3_d%s_w11" % b]["survived"], r["A3_d%s_w11" % b]["episodes"],
            r["A3_d%s_w11" % b]["fraction"]))
    print("--- complete cells ---")
    for b in ("600", "900", "1200", "1500"):
        print(" d%-5s %s" % (b, json.dumps(comp[b], sort_keys=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
