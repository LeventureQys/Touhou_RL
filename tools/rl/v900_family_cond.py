"""V900-04 b7 -- family-conditioned policy: can one network hold both families' rules?

b6 mixed both generation rules into one set and both sides got worse (train 9.33 -> 7.67, holdout 0.33 -> 3.67; the
reverse arm is 0/12 on train).  Coverage is not the obstacle (13.47x -> 0.91x) and a classifier recovers the family
from the 74-dim state at 0.9954, so "which family am I in" is usable information.  This batch feeds it in: 75 dims =
the frozen 74-dim state plus one family bit.  Question: does an explicit condition let one network reach both
single-family levels at once (train 9.33, holdout 5.00), or is the conflict inside the representation?  Arms
(lure/1, panel 9100-9111, three inits): ``matched_repro`` (control, replays b6 family_matched), ``cond`` (75 dims,
[256,256]), ``cond_wide`` (75 dims, [512,512], refits cond's snapshots), ``single_best`` (train only, replays b6
train_only).  The bit is 0 for train and 1 for holdout: the generation rule at training time, the panel family at
evaluation time, never inferred from content.  Arena only: zero TH08 episodes, no engine, no asset, one torch thread,
one 120,000-decision ledger that also books an aborted run.
"""
from __future__ import annotations
import argparse, importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))
SCHEMA, BATCH, TOOL = "v900.family_cond/1", "V900-04/b7", "tools/rl/v900_family_cond.py"
CONFIG_PATH = REPO / "configs/v900/v900_04b7_family_cond.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
ARM_SPEC = {a: (str(s["pool"]), int(s["features"]), tuple(int(h) for h in s["hidden"]), int(s["updates_per_fit"]))
            for a, s in CONFIG["arms"].items()}
EXPECTED_ARM_SPEC = {"matched_repro": ("matched", 74, (256, 256), 2400), "cond": ("cond", 75, (256, 256), 2400),
                     "cond_wide": ("cond", 75, (512, 512), 2400), "single_best": ("train", 74, (256, 256), 2400)}
ARM_ORDER, PRIORITY_ARMS = tuple(CONFIG["arm_order"]), tuple(CONFIG["priority_arms"])
POOL_DRIVER = {str(k): str(v) for k, v in CONFIG["pool_driver"].items()}
POOL_FAMILIES = {str(k): tuple(v) for k, v in CONFIG["pool_families"].items()}
POOL_FEATURES = {str(k): int(v) for k, v in CONFIG["pool_features"].items()}
BC_POOL = {"matched": "matched", "cond": "matched", "train": "train"}
TASK, DIFFICULTY, FAMILIES, FAMILY_BIT = "lure", 1, ("train", "holdout"), {"train": 0.0, "holdout": 1.0}
INITS = tuple(int(i) for i in CONFIG["learner"]["inits"])
ROOTS = {k: tuple(range(CONFIG["roots"][k][0], CONFIG["roots"][k][1] + 1)) for k in ("train", "holdout", "eval")}
TRAIN_ROOTS, HOLDOUT_ROOTS, EVAL_ROOTS = ROOTS["train"], ROOTS["holdout"], ROOTS["eval"]
FEATURES_BASE, FEATURES_COND = int(CONFIG["learner"]["base_features"]), int(CONFIG["learner"]["features"])
FIT_LR, FIT_BATCH = float(CONFIG["learner"]["lr"]), int(CONFIG["learner"]["batch"])
DAGGER_ROUNDS, ROLLOUT_ROOTS = int(CONFIG["learner"]["dagger_rounds"]), int(CONFIG["learner"]["rollout_roots_per_round"])
TOTAL_DECISIONS, CPU_MINUTES = int(CONFIG["budget"]["limit_decisions"]), int(CONFIG["budget"]["limit_cpu_minutes"])
OPTIONAL_INITS = {k: tuple(int(i) for i in v) for k, v in CONFIG["optional_arm_inits"].items() if isinstance(v, list)}
REFERENCES, PREREG, FROZEN = CONFIG["expected_references"], CONFIG["preregistration"], CONFIG["frozen_reproduction"]
BC_SPEC, CLASS_VIEWS, CONDITIONING = CONFIG["bc_only"], CONFIG["class_views"], CONFIG["conditioning"]
BC_HIDDEN, BC_UPDATES = tuple(BC_SPEC["hidden"]), int(BC_SPEC["updates_per_fit"])
BIT_SWAP_FLOOR = 2 * len(FAMILIES) * 12 * 109  # two panels of the frozen evaluation set
FREEZE_CHECKS = [ARM_SPEC == EXPECTED_ARM_SPEC, ARM_ORDER == tuple(EXPECTED_ARM_SPEC), tuple(INITS) == (0, 1, 2),
                 PRIORITY_ARMS == ("matched_repro", "cond"), POOL_FEATURES == {"matched": 74, "cond": 75, "train": 74},
                 (TRAIN_ROOTS, HOLDOUT_ROOTS, EVAL_ROOTS) == (tuple(range(9000, 9016)), tuple(range(9032, 9100)), tuple(range(9100, 9112))),
                 (FEATURES_BASE, FEATURES_COND, int(CONDITIONING["bit_index"])) == (74, 75, 74),
                 (FIT_LR, FIT_BATCH, DAGGER_ROUNDS, ROLLOUT_ROOTS) == (.003, 128, 3, 6), TOTAL_DECISIONS == 120000, CPU_MINUTES == 90,
                 POOL_DRIVER == {"matched": "matched_repro", "cond": "cond", "train": "single_best"},
                 POOL_FAMILIES == {"matched": ("train", "holdout"), "cond": ("train", "holdout"), "train": ("train",)},
                 FAMILY_BIT == {"train": 0.0, "holdout": 1.0} == {k: float(v) for k, v in CONDITIONING["definition"].items()}]
CONFIG_FREEZE = {"matches": bool(all(FREEZE_CHECKS)), "checks": [bool(c) for c in FREEZE_CHECKS],
                 "arms": {a: {"pool": p, "features": f, "hidden": list(h), "updates_per_fit": u} for a, (p, f, h, u) in ARM_SPEC.items()},
                 "conditioning": CONDITIONING, "teacher": CONFIG["teacher"], "pool_sharing": CONFIG["pool_sharing"],
                 "panel": CONFIG["panel"], "optional_arm_inits": {k: list(v) for k, v in OPTIONAL_INITS.items()},
                 "config_path": CONFIG_PATH.relative_to(REPO).as_posix()}

def _load(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# the frozen b6 module is imported, never modified: its fit is the frozen optimiser and its reference block is the
# exact code path that produced the b6 references, so the two control arms can only drift by accident.
B6 = _load("v900_family_cond_b6", REPO / "tools/rl/v900_family_matched.py")
DAGGER, CURRICULUM, SMOKE, SMOKE_ERROR = B6.DAGGER, B6.CURRICULUM, B6.SMOKE, B6.SMOKE_ERROR
DAGGER.TASK_NAME, ACTIONS, CAP = TASK, int(DAGGER.ACTIONS), int(DAGGER.EPISODE_DECISION_CAP)

def floors(roots, pool: str = None, rounds: int = None) -> int:
    """Decision floor of a panel, or of a chain when ``pool`` is given."""
    return (len(FAMILIES) * len(roots) * CAP if pool is None
            else int(rounds) * ROLLOUT_ROOTS * len(POOL_FAMILIES[pool]) * CAP)

def matrix(pool: str, data: dict) -> tuple:
    """Pool training matrix: 74 dims, or 75 with the family bit appended per family block."""
    blocks = []
    for family in POOL_FAMILIES[pool]:
        states = data[family]["states"]
        if POOL_FEATURES[pool] == FEATURES_COND:  # the only difference between matched_repro and cond
            states = np.concatenate((states, np.full((len(states), 1), FAMILY_BIT[family], dtype=np.float32)), axis=1)
        blocks.append(states)
    return np.concatenate(blocks, axis=0), np.concatenate([data[f]["labels"] for f in POOL_FAMILIES[pool]])

def policy(model, features: int, bit: float = 0.0):
    """Conditional student: the frozen 74 dims plus one family indicator bit."""
    if int(features) == FEATURES_BASE:
        return DAGGER.mlp_policy(model, "base")
    def conditional(arena) -> int:
        with torch.inference_mode():
            state = np.concatenate((DAGGER.encode_current(arena), np.asarray([bit], dtype=np.float32)))
            return int(model(torch.from_numpy(state)).argmax().item())
    return conditional

def chain(pool: str, init: int, base: dict, budget, parity: dict, rounds: int, quick: bool) -> dict:
    """One on-policy chain; ``pools[k]`` is the shared 74-dim state/label snapshot after fit ``k``."""
    _pool, features, hidden, updates = ARM_SPEC[POOL_DRIVER[pool]]
    families, effective = POOL_FAMILIES[pool], (min(20, updates) if quick else updates)
    data = {f: {"states": base[f]["states"].copy(), "labels": base[f]["labels"].copy()} for f in families}
    def snapshot(index: int) -> dict:
        states, labels = matrix(pool, data)
        return {"round": int(index), "rows": int(len(labels)), "features": int(states.shape[1]),
                "counts": {f: int(len(data[f]["labels"])) for f in families},
                "bit_rows": ({f"bit_{int(FAMILY_BIT[f])}": int(len(data[f]["labels"])) for f in families}
                             if features == FEATURES_COND else None),
                "data": {f: {"states": data[f]["states"], "labels": data[f]["labels"]} for f in families}}
    model, record = B6.fit(*B6.tensors(*matrix(pool, data)), hidden=hidden, seed=init, updates=effective)
    pools, fits, rollouts = [snapshot(0)], [record], [None]
    for index in range(1, rounds + 1):
        collected = {}
        for family in families:
            batch = B6.run_states(family, CURRICULUM.rollout_roots(index, (ROLLOUT_ROOTS,) * 3, ROOTS[family]),
                                  policy(model, features, FAMILY_BIT[family]), budget,
                                  f"rollout:{pool}@{init}:r{index}:{family}", parity)
            data[family]["states"] = np.concatenate((data[family]["states"], batch["states"]))
            data[family]["labels"] = np.concatenate((data[family]["labels"], batch["labels"]))
            collected[family] = {key: batch[key] for key in ("decisions", "agreement")}
        model, record = B6.fit(*B6.tensors(*matrix(pool, data)), hidden=hidden, seed=init, updates=effective)
        pools.append(snapshot(index)), fits.append(record), rollouts.append(collected)
    mixture = [{"round": int(p["round"]), "rows": int(p["rows"]), "bit_rows": p["bit_rows"],
                "new_decisions": {f: int(v["decisions"]) for f, v in (rollout or {}).items()},
                **{f"{f}_rows": int(p["counts"].get(f, 0)) for f in FAMILIES}} for p, rollout in zip(pools, rollouts)]
    return {"pool": pool, "driver": POOL_DRIVER[pool], "features": int(features), "pools": pools, "fits": fits, "rollouts": rollouts,
            "model": model, "mixture": mixture, "updates_per_fit": int(effective), "families": list(families)}

def refit(chain_record: dict, arm: str, init: int, budget) -> tuple:
    """Same snapshots, this arm's width: only capacity may differ from the driver."""
    _pool, _features, hidden, updates = ARM_SPEC[arm]
    with budget.phases(f"fit:{arm}@{init}"):
        rows = [B6.fit(*B6.tensors(*matrix(chain_record["pool"], snap["data"])), hidden=hidden, seed=init, updates=updates)
                for snap in chain_record["pools"]]
    return rows[-1][0], [record for _, record in rows]

def bit_report(trace: dict, cells: dict, expected: dict) -> dict:
    """The bit actually injected versus the generation family of that episode (metadata only)."""
    if not trace or not trace["bits"]:
        return {"status": "no_conditional_panel"}
    pairs = list(zip(trace["families"], trace["bits"]))
    agree = sum(1 for family, bit in pairs if float(expected[family]) == float(bit))
    per = {f: {"decisions_recorded": int(sum(1 for family, _ in pairs if family == f)), "bits_expected": float(expected[f]),
               "bits_injected": sorted({float(b) for family, b in pairs if family == f}),
               "panel_decisions": int(((cells or {}).get(f) or {}).get("decisions") or 0)} for f in FAMILIES}
    return {"definition": "column 75 injected at evaluation time versus the generation family of that episode",
            "decisions": len(pairs), "agreement_rate": agree / len(pairs), "per_family": per,
            "distribution": {str(float(b)): int(sum(1 for _, x in pairs if float(x) == float(b))) for b in sorted({float(x) for _, x in pairs})},
            "one_constant_value_per_family": bool(all(len(v["bits_injected"]) == 1 for v in per.values())),
            "counts_match_panel": bool(all(v["decisions_recorded"] == v["panel_decisions"] for v in per.values()))}

def bit_sensitivity(model, base: dict, limit: int = 1500) -> dict:
    """Zero-episode diagnostic: does column 75 change the decision, and does the correct bit help?"""
    output = {"column": FEATURES_BASE, "limit_states_per_family": int(limit), "by_family": {}}
    with torch.inference_mode():
        for family in FAMILIES:
            states = np.asarray(base[family]["states"][:limit], dtype=np.float32)
            labels = np.asarray(base[family]["labels"][:limit], dtype=np.int64)
            if not len(states):
                output["by_family"][family] = {"status": "no_states"}
                continue
            seen = {bit: model(torch.from_numpy(np.concatenate((states, np.full((len(states), 1), bit, dtype=np.float32)), axis=1))
                               ).argmax(dim=-1).numpy() for bit in (0.0, 1.0)}
            correct = float(FAMILY_BIT[family])
            output["by_family"][family] = {"states": int(len(states)), "correct_bit": correct,
                                           "teacher_top1_bit0": float((seen[0.0] == labels).mean()), "teacher_top1_bit1": float((seen[1.0] == labels).mean()),
                                           "teacher_top1_correct_bit": float((seen[correct] == labels).mean()),
                                           "teacher_top1_wrong_bit": float((seen[1.0 - correct] == labels).mean()),
                                           "prediction_flip_share": float((seen[0.0] != seen[1.0]).mean())}
    return output

def panel(init: int, model, features: int, budget, roots, tag: str, bit_override: float = None) -> tuple:
    """Closed loop on the frozen panel; a conditional arm injects its bit and records every value."""
    trace = {"bits": [], "families": []} if int(features) == FEATURES_COND else None
    def policy_for(root, family):
        bit = FAMILY_BIT[family] if bit_override is None else float(bit_override)
        if trace is None:
            return DAGGER.mlp_policy(model, "base")
        def inner(arena, _bit=bit, _family=family) -> int:
            trace["bits"].append(float(_bit)), trace["families"].append(_family)
            with torch.inference_mode():
                state = np.concatenate((DAGGER.encode_current(arena), np.asarray([_bit], dtype=np.float32)))
                return int(model(torch.from_numpy(state)).argmax().item())
        return inner
    with budget.phases(f"panel:{tag}@{init}"):
        cells, status = DAGGER.safe_panel(policy_for, budget=budget, roots=roots, families=FAMILIES)
    return cells, status, trace

def gate(cells, reference, *, init: int, label: str) -> dict:
    if not cells or not reference:
        return {"status": "no_reference"}
    try:
        return CURRICULUM.strict_gate(DAGGER, cells, reference, task=TASK, init=init, label=label)
    except Exception as error:  # pragma: no cover - defensive
        return {"status": f"error: {type(error).__name__}: {error}"}

def arm_cell(arm: str, init: int, cells: dict, status: str, fits: list, model, chain_record: dict, refs: dict,
             trace, base: dict) -> dict:
    """One arm x init: closed loop, both strict gates, 18/17 views, bit report, fit and pool accounting."""
    pool, features, hidden, updates = ARM_SPEC[arm]
    last, views = fits[-1], {f: B6.view17(c) for f, c in (cells or {}).items()}
    cell = {"arm": arm, "init": int(init), "task": TASK, "status": status, "pool": pool, "features": int(features),
            "hidden": list(hidden), "driver": bool(POOL_DRIVER[pool] == arm), "fit_rounds": len(fits),
            "pool_families": list(POOL_FAMILIES[pool]), "updates_per_fit": int(updates), "updates_total": int(sum(r["updates"] for r in fits)),
            "parameters": int(last["parameters"]), "pool_rows": [int(r["rows"]) for r in chain_record["pools"]],
            "pool_bit_rows": (chain_record["pools"][-1]["bit_rows"] if features == FEATURES_COND else None),
            "pool_mixture": chain_record["mixture"], "model_digest": DAGGER.model_digest(model),
            "fit_wall_clock_seconds": round(float(sum(r["wall_clock_seconds"] for r in fits)), 4),
            "fit": {"top1_17": float(last["after"]["top1_17"]), "top1_18": float(last["after"]["top1_18"]),
                    "rows": int(last["rows"]), "loss": float(last["after"]["loss"]), "majority_share_17": float(last["after"]["majority_share_17"]),
                    "weights_sha256_chain": [str(r["weights_sha256"]) for r in fits]},
            "bit_report": (bit_report(trace, cells, FAMILY_BIT) if trace else {"status": "unconditional_arm", "column": None}),
            "bit_sensitivity": (bit_sensitivity(model, base) if features == FEATURES_COND else None)}
    names = ("strict_gate", "strict_gate_practical", "strict_gate_vs_same_family_bc_only", "strict_gate_vs_matched_repro")
    if not cells or status != "ok":
        cell.update({"successes": None, **{name: {"status": "no_panel"} for name in names}})
        return cell
    cell.update({
        "successes": {f: int(c["successes"]) for f, c in cells.items()},
        "mean_frames": {f: round(float(c["mean_frames"]), 3) for f, c in cells.items()},
        "median_frames": {f: round(float(c["median_frames"]), 3) for f, c in cells.items()},
        "dominant": {f: {"action_18": int(c["dominant_action"]), "share_18": round(float(c["dominant_share"]), 4),
                         "action_17": views[f]["dominant_action_17"], "share_17": round(views[f]["dominant_share_17"], 4),
                         "zero_nine_share_18": round(views[f]["zero_nine_share_18"], 4)} for f, c in cells.items()},
        "decisions": int(sum(c["decisions"] for c in cells.values())),
        "strict_gate": gate(cells, refs.get("no_goal"), init=init, label=f"{arm}:vs_no_goal_ceiling"),
        "strict_gate_practical": gate(cells, refs.get("full"), init=init, label=f"{arm}:vs_geometry_full"),
        "strict_gate_vs_same_family_bc_only": gate(cells, refs.get("bc"), init=init, label=f"{arm}:vs_bc_only_{BC_POOL[pool]}"),
        "strict_gate_vs_matched_repro": ({"status": "self_reference", "label": "matched_repro is the reference"}
                                         if arm == "matched_repro" else
                                         gate(cells, refs.get("matched_repro"), init=init, label=f"{arm}:vs_matched_repro"))})
    return cell

def land(land_dir: Path, name: str, cell: dict, meta: dict) -> None:
    """Write ``<name>.json`` the moment that init lands, keeping earlier cells (incremental)."""
    path = Path(land_dir) / f"{name}.json"
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else
               {"schema": "v900.family_cond.arm/1", "batch": BATCH, "arm": name, **meta, "cells": {}, "status": "partial"})
    payload["cells"][str(cell["init"])] = cell
    landed = sorted(int(key) for key in payload["cells"])
    payload.update({"landed_inits": landed, "parameters": cell.get("parameters"), "updates_total": cell.get("updates_total"),
                    "status": "complete" if len(landed) >= int(meta.get("planned_inits") or 0) else "partial"})
    B6.write_json(path, payload)

def run_bc_only(pools, inits, base: dict, budget, land_dir: Path, roots, quick: bool) -> dict:
    """Same 74-dim state and zero DAgger rounds: the same-family BC-only reference for the dual gate."""
    output, updates = {}, min(20, BC_UPDATES) if quick else BC_UPDATES
    for pool in pools:
        states, labels = matrix(pool, {f: {"states": base[f]["states"], "labels": base[f]["labels"]} for f in POOL_FAMILIES[pool]})
        output[pool] = {}
        for init in inits:
            if budget.remaining < floors(roots):
                output[pool][str(init)] = {"status": "skipped_budget", "pool": pool, "hidden": list(BC_HIDDEN)}
                continue
            with budget.phases(f"bc_fit:{pool}@{init}"):
                model, record = B6.fit(*B6.tensors(states, labels), hidden=BC_HIDDEN, seed=init, updates=updates)
            cells, status, _trace = panel(init, model, FEATURES_BASE, budget, roots, f"bc_only_{pool}")
            output[pool][str(init)] = {"arm": f"bc_only_{pool}", "init": int(init), "pool": pool, "driver": False,
                                       "features": FEATURES_BASE, "fit_rounds": 1, "pool_families": list(POOL_FAMILIES[pool]),
                                       "hidden": list(BC_HIDDEN), "updates_per_fit": int(updates), "updates_total": int(record["updates"]),
                                       "parameters": int(record["parameters"]), "status": status, "model_digest": DAGGER.model_digest(model),
                                       "pool_rows": [int(len(labels))], "fit_wall_clock_seconds": round(float(record["wall_clock_seconds"]), 4),
                                       "successes": {f: int(c["successes"]) for f, c in cells.items()},
                                       "dominant": {f: {"action_18": int(c["dominant_action"]), "share_18": round(float(c["dominant_share"]), 4)}
                                                    for f, c in cells.items()},
                                       "fit": {"top1_17": float(record["after"]["top1_17"]), "rows": int(record["rows"]),
                                               "weights_sha256_chain": [str(record["weights_sha256"])]}, "cells": cells}
            land(land_dir, f"bc_only_{pool}", output[pool][str(init)],
                 {"planned_inits": len(inits), "hidden": list(BC_HIDDEN), "pool": pool, "updates_per_fit": int(updates)})
    return output

def reproduction(records: dict, inits) -> dict:
    """Do both control arms land bitwise on the frozen b6 artifacts (rows, digests, closed loop)?"""
    output = {"comparable": list(inits) == list(INITS), "per_arm": {}}
    for arm, spec in (("matched_repro", FROZEN["matched_repro"]), ("single_best", FROZEN["single_best"])):
        rows = {}
        for init in inits:
            cell, expected = (records.get(arm) or {}).get(str(init)) or {}, spec["per_init"].get(str(init))
            if not cell or not expected:
                rows[str(init)] = {"status": "missing"}
                continue
            digests = (cell.get("fit") or {}).get("weights_sha256_chain") or []
            rows[str(init)] = {"expected_rows": expected["rows"], "measured_rows": cell.get("pool_rows"),
                               "rows_match": cell.get("pool_rows") == expected["rows"], "digests_match": digests == expected["digests"],
                               "measured_successes": cell.get("successes"), "expected_successes": expected["successes"],
                               "successes_match": (cell.get("successes") == expected["successes"])}
        output["per_arm"][arm] = {"reference_path": spec["path"], "reference_arm": spec["arm"], "per_init": rows,
                                  "reproduced": bool(rows and all(r.get("rows_match") and r.get("digests_match") for r in rows.values()))}
    output["reproduced"] = bool(output["comparable"] and output["per_arm"] and all(v["reproduced"] for v in output["per_arm"].values()))
    return output

def verdict(records: dict, inits) -> dict:
    """The frozen P1/P2 rule, read on the cond arm; everything else is reported only."""
    m = lambda arm, family: B6.success_mean(records, arm, family, inits)  # noqa: E731
    cond, wide = {f: m("cond", f) for f in FAMILIES}, {f: m("cond_wide", f) for f in FAMILIES}
    repro, single = {f: m("matched_repro", f) for f in FAMILIES}, {f: m("single_best", f) for f in FAMILIES}
    bars = {k: float(v) for k, v in PREREG["P1_conditioning_resolves"]["thresholds"].items()}
    lift_threshold = float(PREREG["P2_conditioning_ineffective"]["threshold"])
    def meets(cell: dict) -> bool:
        return bool(cell["train"] is not None and cell["holdout"] is not None
                    and cell["train"] >= bars["train"] and cell["holdout"] >= bars["holdout"])
    known = cond["train"] is not None and cond["holdout"] is not None
    lift = round(cond["holdout"] - repro["holdout"], 3) if (cond["holdout"] is not None and repro["holdout"] is not None) else None
    harm = round(cond["train"] - repro["train"], 3) if (cond["train"] is not None and repro["train"] is not None) else None
    reading = ("incomplete" if not known else "P1_conditioning_resolves" if meets(cond)
               else "P2_conditioning_ineffective" if (lift is not None and lift < lift_threshold) else "partial_conditioning_lift")
    targets = {k: float(v) for k, v in PREREG["targets"].items() if isinstance(v, (int, float))}
    sentence = (f"核定量：cond lure train 均值 {cond['train']}/12、holdout 均值 {cond['holdout']}/12"
                f"（预注册门槛 {bars['train']}/{bars['holdout']}）；matched_repro {repro['train']}/{repro['holdout']}、"
                f"single_best {single['train']}/{single['holdout']}、cond_wide {wide['train']}/{wide['holdout']} → {reading}。"
                ) if known else "核定量缺失：cond 没有落地面板。"
    return {"reading": reading, "cond": cond, "cond_wide": wide, "matched_repro": repro, "single_best": single,
            "cond_meets_both_bars": meets(cond), "cond_wide_meets_both_bars": meets(wide), "all_conditional_arms_meet": bool(meets(cond) and meets(wide)),
            "lift_over_matched_repro_holdout": lift, "train_side_vs_matched_repro": harm,
            "train_side_not_harmed": (None if harm is None else bool(harm >= -1.0)),
            "gap_to_single_family_targets": {f: (round(targets.get("train_single_family" if f == "train" else "holdout_single_family", 0.0) - cond[f], 3)
                                                 if cond[f] is not None else None) for f in FAMILIES},
            "targets": {k: targets.get(f"{k}_single_family") for k in FAMILIES} | {"source": PREREG["targets"]["source"]},
            "thresholds": {"P1": bars, "P2_lift": lift_threshold}, "one_sentence": sentence}

def execute(args, inits, arms, train_roots, holdout_roots, eval_roots, rounds, optional, budget, land_dir) -> dict:
    skipped, notes = [], []
    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "available": SMOKE is not None, "states_checked": 0,
              "array_equal": True, "max_abs_diff": None}  # element-wise parity of the first 74 dims, on every visited state
    families = [f for f in FAMILIES if any(f in POOL_FAMILIES[ARM_SPEC[a][0]] for a in arms)]
    base = {f: B6.run_states(f, train_roots if f == "train" else holdout_roots, B6.teacher_action, budget, f"collect:{f}", parity)
            for f in families}
    references = B6.reference_block(budget, eval_roots)
    coverage_report = B6.coverage(references["queries"], base) if set(FAMILIES) <= set(base) else {"status": "holdout pool unused"}
    bc = run_bc_only(sorted({BC_POOL[ARM_SPEC[a][0]] for a in arms}), optional.get("bc_only", INITS), base, budget, land_dir, eval_roots, args.quick)
    records, chains, raw = {arm: {} for arm in arms}, {}, {}
    for init in inits:
        for pool in ("matched", "cond", "train"):
            pool_arms = [a for a in arms if ARM_SPEC[a][0] == pool]
            if not pool_arms:
                continue
            if budget.remaining < floors(eval_roots, pool, rounds) + floors(eval_roots):
                skipped.append(f"pool {pool}@{init}: budget")
                continue
            try:
                chain_record = chain(pool, init, base, budget, parity, rounds, args.quick)
            except DAGGER.BudgetExceeded:
                skipped.append(f"chain {pool}@{init}: budget exhausted mid-chain")
                continue
            chains[(pool, init)] = chain_record
            for arm in pool_arms:
                if budget.remaining < floors(eval_roots):
                    skipped.append(f"{arm}@{init}: budget")
                    continue
                model, fits = ((chain_record["model"], list(chain_record["fits"])) if POOL_DRIVER[pool] == arm
                               else refit(chain_record, arm, init, budget))
                cells, status, trace = panel(init, model, ARM_SPEC[arm][1], budget, eval_roots, arm)
                raw[(arm, init)] = cells
                refs = {"no_goal": references["no_goal"], "full": references["full"],
                        "bc": (bc.get(BC_POOL[pool], {}).get(str(init)) or {}).get("cells"), "matched_repro": raw.get(("matched_repro", init))}
                records[arm][str(init)] = arm_cell(arm, init, cells, status, fits, model, chain_record, refs, trace, base)
                land(land_dir, arm, records[arm][str(init)], {"planned_inits": len(inits), "pool": pool, "features": int(ARM_SPEC[arm][1]),
                                                              "hidden": list(ARM_SPEC[arm][2]), "updates_per_fit": int(ARM_SPEC[arm][3])})
    bit_swap = None
    swap = [i for i in optional.get("bit_swap", ()) if ((records.get("cond") or {}).get(str(i)) or {}).get("status") == "ok" and ("cond", i) in chains]
    if swap and budget.remaining >= BIT_SWAP_FLOOR:
        model, panels = chains[("cond", swap[0])]["model"], {}
        for bit, name in ((0.0, "forced_train_bit"), (1.0, "forced_holdout_bit")):
            cells, status, trace = panel(swap[0], model, FEATURES_COND, budget, eval_roots, f"bit_swap_{name}", bit_override=bit)
            panels[name] = {"forced_bit": float(bit), "status": status, "decisions": int(sum(c["decisions"] for c in cells.values())) if cells else 0,
                            "successes": {f: int(c["successes"]) for f, c in cells.items()} if cells else None,
                            "mean_frames": {f: round(float(c["mean_frames"]), 3) for f, c in cells.items()} if cells else None,
                            "bit_report": bit_report(trace, cells, {f: bit for f in FAMILIES})}
        bit_swap = {"init": int(swap[0]), "model_digest": DAGGER.model_digest(model), "panels": panels}
        notes.append(f"bit swap counterfactual on init {swap[0]}: the same network with column 75 forced to 0 and to 1")
    elif swap:
        skipped.append("bit_swap: budget")
    probe = chains.get(("cond", inits[0])) or chains.get(("matched", inits[0])) or chains.get(("train", inits[0]))
    equivalence = ({"status": "skipped: no student"} if not probe else CURRICULUM.equivalence_probe(
        DAGGER, TASK, budget, (train_roots[0],),
        (("geometry_no_goal", B6.teacher_action), ("student", policy(probe["model"], probe["features"], FAMILY_BIT["train"])))))
    if parity["max_abs_diff"] is None:
        parity["max_abs_diff"] = 0.0 if parity["array_equal"] and SMOKE is not None else None
    bit_rates = [float((c.get("bit_report") or {}).get("agreement_rate")) for arm in ("cond", "cond_wide")
                 for c in (records.get(arm) or {}).values() if (c.get("bit_report") or {}).get("agreement_rate") is not None]
    trained, rows, phase_sum_ok = set(train_roots) | set(holdout_roots), *budget.report_phases()
    hard = {"config_freeze_matches": bool(CONFIG_FREEZE["matches"]),
            "encoder_elementwise_equal": bool(parity["array_equal"] and parity["max_abs_diff"] == 0.0),
            "encoder_max_abs_diff": parity["max_abs_diff"], "encoder_states_checked": int(parity["states_checked"]),
            "first_74_dims_identical_to_smoke_encode": bool(parity["array_equal"]),
            "family_bit_definition_frozen": bool(FAMILY_BIT == {"train": 0.0, "holdout": 1.0}),
            "family_bit_eval_consistency_is_one": bool(bit_rates and min(bit_rates) == 1.0),
            "zero_intervention_equivalence": bool((equivalence or {}).get("passed")),
            "phases_decisions_sum_equals_used": bool(sum(int(r["decisions"]) for r in rows) == budget.used),
            "budget_reports_phase_sum_ok": bool(phase_sum_ok),
            "training_roots_disjoint_from_panel": bool(not (trained & set(EVAL_ROOTS))),
            "train_and_holdout_roots_disjoint": bool(not (set(TRAIN_ROOTS) & set(HOLDOUT_ROOTS))),
            "panel_roots_never_trained": bool(not ((set(EVAL_ROOTS) & set(TRAIN_ROOTS)) | (set(EVAL_ROOTS) & set(HOLDOUT_ROOTS)))),
            "panel_is_the_frozen_full_panel": bool(tuple(eval_roots) == EVAL_ROOTS),
            "goal_free_teacher_sweeps_lure": references["records"].get("geometry_no_goal", {}).get("successes") == {"train": 12, "holdout": 12},
            "reference_values_match_prior_batches": {n: r["matches_expected"] for n, r in references["records"].items()},
            "real_engine_episodes": 0, "torch_threads": 1,
            "optimiser_equivalence": "asserted by tests/test_v900_family_cond.py against the import-reused b6 fit, which is itself "
                                     "asserted against tools/rl/v900_state_smoke.py::fit"}
    return {"parity": parity, "base": base, "references": references, "coverage": coverage_report, "bc": bc, "phases": rows,
            "records": records, "chains": chains, "raw": raw, "equivalence": equivalence, "bit_swap": bit_swap, "families": families,
            "skipped": skipped, "notes": notes, "hard": hard, "inits": inits, "arms": arms, "train_roots": train_roots,
            "holdout_roots": holdout_roots, "eval_roots": eval_roots, "rounds": rounds, "optional": optional}

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, spec in {"--out": {"required": True}, "--max-decisions": {"type": int, "default": TOTAL_DECISIONS},
                       "--carried-decisions": {"type": int, "default": 0}, "--ledger": {"default": None}, "--stage": {"default": "main"},
                       "--inits": {"default": None}, "--arms": {"default": None}, "--land-dir": {"default": None}}.items():
        parser.add_argument(flag, **spec)
    parser.add_argument("--quick", action="store_true"), parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    started, out_path = time.perf_counter(), Path(args.out)
    land_dir = Path(args.land_dir) if args.land_dir else out_path.parent
    land_dir.mkdir(parents=True, exist_ok=True), out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger) if args.ledger else out_path.parent / "ledger.json"
    inits = (0,) if args.quick else tuple(int(p) for p in (args.inits or "0,1,2").split(",") if p.strip())
    arms = PRIORITY_ARMS if args.quick else tuple(a for a in (args.arms.split(",") if args.arms else ARM_ORDER) if a)
    train_roots, holdout_roots, eval_roots = ((TRAIN_ROOTS[:2], HOLDOUT_ROOTS[:3], EVAL_ROOTS[:2]) if args.quick
                                              else (TRAIN_ROOTS, HOLDOUT_ROOTS, EVAL_ROOTS))
    rounds = 1 if args.quick else DAGGER_ROUNDS
    optional = {name: ((0,) if args.quick else allowed) for name, allowed in OPTIONAL_INITS.items()}
    prior = (json.loads(ledger_path.read_text(encoding="utf-8")).get("entries") or []) if ledger_path.exists() else []
    carried = int(sum(int(e.get("decisions") or 0) for e in prior)) + max(0, int(args.carried_decisions))
    ceiling = max(0, int(args.max_decisions))
    budget = DAGGER.Budget(max(0, ceiling - carried))
    payload, aborted = None, None
    try:
        payload = execute(args, inits, arms, train_roots, holdout_roots, eval_roots, rounds, optional, budget, land_dir)
    except Exception as error:  # a broken or aborted run is still booked below
        aborted = f"{type(error).__name__}: {error}"
    elapsed = time.perf_counter() - started
    entry = {"stage": str(args.stage), "out": out_path.name, "decisions": int(budget.used), "episodes": int(budget.episodes),
             "wall_clock_seconds": round(elapsed, 3), "inits": [int(i) for i in inits], "arms": list(arms), "quick": bool(args.quick),
             "aborted": aborted, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    entries = prior + [entry]
    B6.write_json(ledger_path, {"schema": "v900.family_cond.ledger/1", "entries": entries, "decisions_total": int(sum(int(e.get("decisions") or 0) for e in entries)),
                                "note": "one ledger per batch: pilot, delivery and any aborted run are booked here"})
    budget_block = {"limit_decisions": ceiling, "carried_decisions": carried, "decisions_used": int(budget.used),
                    "episodes": int(budget.episodes), "cumulative_decisions": int(carried + budget.used), "decisions_remaining": int(budget.remaining),
                    "carried_entries": prior, "entry": entry, "ledger_path": str(ledger_path),
                    "ledger_decisions_total": int(sum(int(e.get("decisions") or 0) for e in entries)),
                    "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())}, "wall_clock_seconds": round(elapsed, 3),
                    "cpu_minutes_limit": CPU_MINUTES}
    if payload is None:
        B6.write_json(out_path, {"schema": SCHEMA, "batch": BATCH, "tool": TOOL, "aborted": aborted, "budget": budget_block,
                                 "landed": sorted(p.stem for p in land_dir.glob("*.json"))})
        if not args.quiet:
            print(json.dumps({"out": str(out_path), "aborted": aborted, "decisions_used": budget.used, "carried": carried}, ensure_ascii=False, indent=1))
        return 1
    records, references, base = payload["records"], payload["references"], payload["base"]
    table = {arm: {str(init): dict((records[arm].get(str(init)) or {}).get("successes") or {}) for init in inits} for arm in arms}
    verdict_report, replay = verdict(records, inits), reproduction(records, inits)
    conditional = {arm: {str(i): c.get("bit_report") for i, c in records[arm].items()} for arm in arms if ARM_SPEC[arm][1] == FEATURES_COND}
    hard = {**payload["hard"], "cumulative_decisions_within_limit": bool(carried + budget.used <= ceiling)}
    result = {"schema": SCHEMA, "batch": BATCH, "tool": TOOL, "preregistration": PREREG, "config_freeze": CONFIG_FREEZE,
              "design": CONFIG, "generated_utc": entry["generated_utc"],
              "host": {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
                       "numpy": np.__version__, "torch_threads": 1},
              "run": {"inits": [int(i) for i in inits], "arms": list(arms), "rounds": rounds, "difficulty": DIFFICULTY,
                      "train_roots": [int(r) for r in train_roots], "holdout_roots": [int(r) for r in holdout_roots],
                      "eval_roots": [int(r) for r in payload["eval_roots"]], "quick": bool(args.quick), "notes": payload["notes"],
                      "optional_inits": {k: list(v) for k, v in optional.items()}},
              "arms": {arm: {"pool": ARM_SPEC[arm][0], "features": int(ARM_SPEC[arm][1]), "hidden": list(ARM_SPEC[arm][2]),
                             "updates_per_fit": int(ARM_SPEC[arm][3]), "cells": records[arm],
                             "updates_total": next((int(c["updates_total"]) for c in records[arm].values()), None),
                             "parameters": next((int(c["parameters"]) for c in records[arm].values()), None)} for arm in arms},
              "table": table, "pool_mixture": {f"{p}@{i}": c["mixture"] for (p, i), c in payload["chains"].items()},
              "references": references["records"], "bullet_density": references["bullets"], "coverage": payload["coverage"],
              "bc_only": payload["bc"], "verdict": verdict_report, "b6_reproduction": replay,
              "conditioning": {"definition": FAMILY_BIT, "bit_index": FEATURES_BASE, "features": FEATURES_COND, "spec": CONDITIONING,
                               "bit_swap": payload["bit_swap"], "eval_consistency": conditional,
                               "training_bit_rows": {arm: {str(i): (c.get("pool_bit_rows") or {}) for i, c in records[arm].items()}
                                                     for arm in arms if ARM_SPEC[arm][1] == FEATURES_COND}},
              "equivalence": payload["equivalence"], "encoder": payload["parity"], "encoder_error": SMOKE_ERROR,
              "base_datasets": {f: {"rows": int(len(base[f]["labels"])), "decisions": int(base[f]["decisions"]), "roots": len(base[f]["roots"]),
                                    "agreement": base[f]["agreement"], "labels": DAGGER.label_view(base[f]["labels"])} for f in payload["families"]},
              "majority_floor": {"frozen_18_class_reference": float(DAGGER.MAJORITY_FLOOR_REFERENCE),
                                 "source": "V900-01 18-class label prior over the demonstration set",
                                 "measured_17_class": {f: {k: (round(float(v), 4) if k.endswith("share_17") else int(v))
                                                           for k, v in DAGGER.label_view(base[f]["labels"]).items()
                                                           if k in ("majority_action_17", "majority_share_17")} for f in base},
                                 "note": "best_constant(5) and constant 0 are both 0/12 on both families: no closed-loop headroom"},
              "class_views": CLASS_VIEWS, "hard_conditions": hard, "phases": payload["phases"],
              "blocks_skipped_for_budget": payload["skipped"], "budget": budget_block}
    B6.write_json(out_path, result)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "reading": verdict_report.get("reading"), "table": table, "reproduced": replay.get("reproduced"),
                          "decisions_used": budget.used, "carried": carried, "cumulative": carried + budget.used,
                          "skipped": payload["skipped"], "wall_seconds": round(elapsed, 2)}, ensure_ascii=False, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
