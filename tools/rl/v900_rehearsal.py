"""V900-04 b2 -- replay-style mixed training (rehearsal) versus sequential transfer.

Offline in the in-repo original arena only: zero real TH08 episodes, no engine, no network.  The
74-dim encoder, [64, 64] MLP, Adam lr 3e-3, batch 128, 600 updates per fit, 3 DAgger rounds and
the 3 inits come from ``tools/rl/v900_dagger_arena.py``; the bootstrap / exact sign test, the
frozen V900-02/b2 rollout rotation and the zero-intervention probe come from
``tools/rl/v900_curriculum.py`` (the V900-04/b1 runner), so the strict gate is the instrument that
produced b1.  Arms change one mechanism at a time: ``sequential`` (b1 control), ``rehearsal``
(mixed gate+lure state set every round), ``lure_no_goal_teacher`` (lure only, goal-free teacher),
``task_switch_label`` (rehearsal plus one task bit, 75 dims) and
``rehearsal_updates_diagnostic`` (rehearsal at 4x per-fit updates, separating "replay cannot do
both" from "replay is compute-starved").  Gate labels are always ``geometry_action``, lure labels
``geometry_no_goal``.  Every arm is scored closed-loop on both tasks per init, paired root by root
against that task's ``geometry_no_goal`` control and its same-init BC-only baseline.
``geometry_no_goal`` is 12/12 on lure, so the strict gate there is an unpassable ceiling by
construction and the BC-only pairing is the practical lure criterion; both are reported
separately.  Per-unit detail lands in ``stage_*.json``; the ``--out`` report carries the verdicts.
"""

from __future__ import annotations

import argparse, contextlib, importlib.util, json, platform, sys, time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))

SCHEMA, BATCH = "v900.rehearsal/1", "V900-04/b2"
CURRICULUM_PATH = REPO / "tools" / "rl" / "v900_curriculum.py"
B1_DIR = REPO / ".tmp_v900_V900-04_b1"
TRAIN_ROOTS, EVAL_ROOTS = tuple(range(9000, 9016)), tuple(range(9100, 9112))
FAMILIES, TASKS, DIFFICULTY = ("train", "holdout"), ("gate", "lure"), 1
FEATURES, TASK_FEATURES = 74, 75
DAGGER_ROUNDS, UPDATES, DIAGNOSTIC_FACTOR = 3, 600, 4
SEQUENTIAL_ROLLOUTS = (16, 16, 8)      # frozen V900-02/b2 rotation, kept for the reproduction
MIXED_ROLLOUT_ROOTS = 6                # per task per round in the mixed arms
BEST_CONSTANT_ACTION, MERGED_ACTION = 5, 9
TOTAL_DECISIONS = 120000
GATE_TEACHER, LURE_TEACHER = "geometry_full", "no_goal"
ARM_NAMES = ("sequential", "rehearsal", "lure_no_goal_teacher", "task_switch_label",
             "rehearsal_updates_diagnostic")
GATE_TARGETS = {"0": {"train": 12, "holdout": 8}, "1": {"train": 7, "holdout": 6},
                "2": {"train": 11, "holdout": 11}}
LURE_TARGETS = {"0": {"train": 8, "holdout": 1}, "1": {"train": 8, "holdout": 0},
                "2": {"train": 8, "holdout": 1}}
DEGRADED_TARGETS = {"0": 5, "1": 12, "2": 15}
UNIT_ESTIMATE = {"references": 18500, "bc_only": 2600, "bc_no_goal": 2000, "sequential": 12600,
                 "rehearsal": 7500, "lure_no_goal_teacher": 5500, "task_switch_label": 7500,
                 "rehearsal_updates_diagnostic": 5600}


def load_curriculum():
    spec = importlib.util.spec_from_file_location("v900_rehearsal_curriculum", CURRICULUM_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def task_scope(dagger, name):
    previous, dagger.TASK_NAME = dagger.TASK_NAME, name
    try:
        yield
    finally:
        dagger.TASK_NAME = previous


def teacher_label(dagger, arena, teacher):
    if teacher == LURE_TEACHER:
        return int(dagger.geometry_no_goal(dagger.NoGoalView(arena)))
    return int(dagger.geometry_full(arena))


def rotating_roots(index, count, roots=TRAIN_ROOTS):
    """Constant-cost rotation: round k visits roots [(k-1) * count % len(roots) ...]."""
    offset = ((int(index) - 1) * int(count)) % len(roots)
    return [roots[(offset + step) % len(roots)] for step in range(int(count))]


def policy_of(dagger, model, features, bit=None):
    def policy(arena):
        state = dagger.encode_current(arena)
        if int(features) == TASK_FEATURES:
            state = np.concatenate((state, np.asarray([float(bit or 0)], dtype=np.float32)))
        with torch.inference_mode():
            return int(model(torch.from_numpy(np.asarray(state, dtype=np.float32))).argmax())
    return policy


def attach(states, features, bit):
    states = np.asarray(states, dtype=np.float32)
    if int(features) != TASK_FEATURES:
        return states
    return np.concatenate((states, np.full((len(states), 1), float(bit or 0), np.float32)), axis=1)


def compare(dagger, curriculum, cells, reference, *, task, init, label, seed_offset=0):
    """Root-level paired difference of one arm against one reference cell set."""
    output = {"task": task, "reference": label, "init": int(init)}
    for family in FAMILIES:
        cell, ref = (cells or {}).get(family), (reference or {}).get(family)
        if cell is None or ref is None:
            output[family] = {"status": "missing_cell"}
            continue
        paired = dagger.paired_difference({family: cell}, {family: ref})[family]
        diffs = [row["success_diff"] for row in paired["per_root"]]
        boot = curriculum.bootstrap_interval(diffs, seed=curriculum.BOOTSTRAP_SEED + 17 * int(init)
                                             + int(seed_offset) + (family == "holdout"))
        degraded = [int(r["seed"]) for r in paired["per_root"] if r["success_diff"] < 0]
        improved = [int(r["seed"]) for r in paired["per_root"] if r["success_diff"] > 0]
        output[family] = {
            "successes": int(cell["successes"]), "reference_successes": int(ref["successes"]),
            "denominator": int(cell["denominator"]), "roots": int(paired["roots"]),
            "wins": int(paired["wins"]), "losses": int(paired["losses"]),
            "ties": int(paired["ties"]), "direction": paired["direction"],
            "degraded_roots": len(degraded), "degraded_seeds": degraded,
            "improved_roots": len(improved), "improved_seeds": improved,
            "mean_frames_delta": float(paired["mean_frames_diff"]), "bootstrap": boot,
            "sign_test": curriculum.exact_sign_test(diffs),
            "lower_gt_zero": bool(boot["lower_gt_zero"])}
    families = [output.get(f) for f in FAMILIES]
    output["degraded_roots_total"] = sum(r.get("degraded_roots", 0) for r in families if r)
    output["improved_roots_total"] = sum(r.get("improved_roots", 0) for r in families if r)
    output["passes_both_families"] = bool(all(isinstance(r, dict) and r.get("lower_gt_zero")
                                              for r in families))
    return output


def view17(cell):
    """18-class histogram collapsed onto the 17-class view (action 9 merges into 0)."""
    histogram = np.asarray(cell["action_histogram"], dtype=np.int64)
    merged = histogram.copy()
    merged[0] += merged[MERGED_ACTION]
    merged[MERGED_ACTION] = 0
    decisions = int(histogram.sum())
    return {"histogram_17": merged.tolist(), "dominant_action_17": int(merged.argmax()),
            "dominant_share_17": float(merged.max() / decisions) if decisions else 0.0,
            "zero_nine_share_18": float((histogram[0] + histogram[MERGED_ACTION]) / decisions)
            if decisions else 0.0}


def check_parity(smoke, arena, state, parity):
    if smoke is None:
        return
    reference = smoke.encode(arena)
    parity["states_checked"] += 1
    equal = reference.shape == state.shape and np.array_equal(reference, state)
    parity["array_equal"] = bool(parity["array_equal"] and equal)
    if not equal:
        gap = np.max(np.abs(reference.astype(np.float64) - state.astype(np.float64)))
        parity["max_abs_diff"] = max(float(parity["max_abs_diff"]), float(gap))


def run_roots(dagger, task, policy, roots, budget, phase, label_fn, smoke=None, parity=None):
    """Rollouts on train roots: state before each step, teacher label and student agreement."""
    states, labels, episodes, agreement = [], [], [], 0
    with task_scope(dagger, task), budget.phases(phase):
        for root in roots:
            def on_decision(arena, action):
                nonlocal agreement
                state = dagger.encode_current(arena)
                label = int(label_fn(arena))
                states.append(state)
                labels.append(label)
                agreement += int(int(action) == label)
                if smoke is not None:
                    check_parity(smoke, arena, state, parity)
            result = dagger.run_episode(root, "train", policy, budget=budget,
                                        on_decision=on_decision)
            episodes.append({k: result[k] for k in ("seed", "outcome", "frames", "decisions",
                                                    "dominant_action", "dominant_share")})
    decisions = int(sum(row["decisions"] for row in episodes))
    return {"task": task, "roots": [int(r) for r in roots], "episodes": episodes,
            "decisions": decisions, "agreement": (agreement / decisions) if decisions else None,
            "states": (np.stack(states) if states else np.zeros((0, FEATURES), np.float32)),
            "labels": np.asarray(labels, dtype=np.int64)}


def collect(dagger, smoke, task, teacher, roots, budget, phase, parity):
    label_fn = lambda arena: teacher_label(dagger, arena, teacher)  # noqa: E731
    return run_roots(dagger, task, label_fn, roots, budget, phase, label_fn, smoke, parity)


def rollout(dagger, model, features, task, teacher, roots, budget, phase, bit=None):
    return run_roots(dagger, task, policy_of(dagger, model, features, bit), roots, budget, phase,
                     lambda arena: teacher_label(dagger, arena, teacher))


def fit_model(dagger, data, init, features, updates):
    return dagger.fit(torch.from_numpy(np.ascontiguousarray(np.asarray(data["states"],
                                                                   dtype=np.float32))),
                      torch.tensor(np.asarray(data["labels"], dtype=np.int64)),
                      features=int(features), seed=int(init), updates=int(updates))


def eval_task(dagger, budget, tag, model, features, task, bit, ctx, init, with_sequential):
    """Closed-loop panel on one task plus every paired comparison reported for it."""
    policy = policy_of(dagger, model, features, bit)
    with task_scope(dagger, task), budget.phases(f"panel:{tag}"):
        cells, status = dagger.safe_panel(lambda root, family: policy, budget=budget,
                                          roots=ctx["plan"]["eval_roots"], families=FAMILIES)
    cells, records = cells or {}, ctx["records"]
    reference = records["references"]["controls"][task]["geometry_no_goal"]["cells"]
    bc_cells = (((records.get("bc_only") or {}).get(str(init)) or {}).get("stages")
                or {}).get(task, {}).get("cells")
    block = {"task": task, "status": status, "features": int(features), "cells": cells,
             "successes": {f: int(cells[f]["successes"]) for f in cells},
             "class_view_17": {f: view17(cells[f]) for f in cells},
             "reference_geometry_no_goal_saturated": bool(reference and all(
                 int(reference[f]["successes"]) == int(reference[f]["denominator"])
                 for f in reference)),
             "vs_geometry_no_goal": compare(dagger, ctx["curriculum"], cells, reference, task=task,
                                            init=init, label="geometry_no_goal"),
             "vs_bc_only": (compare(dagger, ctx["curriculum"], cells, bc_cells, task=task,
                                    init=init, label="bc_only", seed_offset=7)
                            if bc_cells else {"status": "no_bc_baseline"})}
    sequential = (((records.get("sequential") or {}).get("per_init") or {}).get(str(init))
                  or {}).get("gate_stage_a" if task == "gate" else "lure_final") or {}
    if with_sequential and sequential.get("cells"):
        block[f"vs_sequential_{task}_student"] = compare(
            dagger, ctx["curriculum"], cells, sequential["cells"], task=task, init=init,
            label="sequential_student", seed_offset=13)
    return block


def round_record(dagger, index, gate_rows, lure_rows, labels, fit, collected):
    total = int(gate_rows) + int(lure_rows)
    return {"round": int(index), "rows": total, "gate_rows": int(gate_rows),
            "lure_rows": int(lure_rows), "gate_share": (gate_rows / total) if total else None,
            "lure_share": (lure_rows / total) if total else None,
            "labels": dagger.label_view(labels), "fit": fit, "rollout": collected}


def train(dagger, init, budget, sources, features, plan, tag, updates):
    """One DAgger chain.  ``sources``: list of (task, teacher, roots_for_round, bit, data)."""
    datasets = {task: {"states": data["states"].copy(), "labels": data["labels"].copy()}
                for task, _teacher, _roots, _bit, data in sources}

    def build():
        return (np.concatenate([attach(datasets[t]["states"], features, b)
                                for t, _te, _r, b, _d in sources], axis=0),
                np.concatenate([datasets[t]["labels"] for t, _te, _r, _b, _d in sources]))

    def counts():
        return {task: int(len(datasets[task]["labels"])) for task in datasets}

    model, fit = fit_model(dagger, {"states": build()[0], "labels": build()[1]}, init, features,
                          updates)
    history = [round_record(dagger, 0, counts().get("gate", 0), counts().get("lure", 0),
                            build()[1], fit, None)]
    for index in range(1, plan["rounds"] + 1):
        collected = {}
        for task, teacher, roots_for_round, bit, _data in sources:
            batch = rollout(dagger, model, features, task, teacher, roots_for_round(index), budget,
                            f"rollout:{tag}@{init}:r{index}:{task}", bit)
            datasets[task]["states"] = np.concatenate((datasets[task]["states"], batch["states"]))
            datasets[task]["labels"] = np.concatenate((datasets[task]["labels"], batch["labels"]))
            collected[task] = {k: batch[k] for k in ("decisions", "agreement", "episodes")}
        states, labels = build()
        model, fit = fit_model(dagger, {"states": states, "labels": labels}, init, features,
                               updates)
        history.append(round_record(dagger, index, counts().get("gate", 0),
                                    counts().get("lure", 0), labels, fit, collected))
    return {"model": model, "features": int(features), "rows": counts(),
            "history": history, "label_view": dagger.label_view(build()[1]),
            "updates": int(updates)}


def control_policies(dagger, inits):
    def random_for(root, family):
        generator = np.random.default_rng([int(inits[0]), int(root)])
        return lambda _arena: int(generator.integers(dagger.ACTIONS))
    no_goal = lambda arena: dagger.geometry_no_goal(dagger.NoGoalView(arena))  # noqa: E731
    return (("geometry_full", lambda root, family: dagger.geometry_full),
            ("geometry_no_goal", lambda root, family: no_goal),
            ("best_constant", lambda root, family: (lambda _arena: BEST_CONSTANT_ACTION)),
            ("constant_0", lambda root, family: (lambda _arena: 0)), ("random", random_for))


def run_references(dagger, budget, ctx, init):
    plan, curriculum, smoke = ctx["plan"], ctx["curriculum"], ctx["smoke"]
    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "available": smoke is not None,
              "states_checked": 0, "array_equal": True, "max_abs_diff": 0.0}
    base, meta = {}, {}
    for name, task, teacher in (("gate_geo", "gate", GATE_TEACHER),
                                ("lure_geo", "lure", GATE_TEACHER),
                                ("lure_nogoal", "lure", LURE_TEACHER)):
        collected = collect(dagger, smoke, task, teacher, plan["train_roots"], budget,
                            f"collect:{name}", parity)
        base[name] = {"states": collected["states"], "labels": collected["labels"]}
        meta[name] = {"task": task, "teacher": teacher, "roots": collected["roots"],
                      "rows": int(len(collected["labels"])), "decisions": collected["decisions"],
                      "labels": dagger.label_view(collected["labels"]),
                      "episodes": collected["episodes"]}
    controls = {}
    for task in TASKS:
        controls[task] = {}
        for control_name, policy_for in control_policies(dagger, plan["inits"]):
            with task_scope(dagger, task), budget.phases(f"control:{task}:{control_name}"):
                cells, status = dagger.safe_panel(policy_for, budget=budget,
                                                  roots=plan["eval_roots"], families=FAMILIES)
            controls[task][control_name] = {
                "status": status, "cells": cells,
                "successes": {f: int(cells[f]["successes"]) for f in cells},
                "class_view_17": {f: view17(cells[f]) for f in cells}}
    ctx["data"]["base"] = base
    equivalence = {task: curriculum.equivalence_probe(
        dagger, task, budget, plan["equivalence_roots"],
        (("geometry_no_goal", lambda arena: dagger.geometry_no_goal(dagger.NoGoalView(arena))),))
        for task in TASKS}
    return {"encoder": parity, "base": meta, "controls": controls, "equivalence": equivalence,
            "status": "complete"}


def run_baseline(dagger, budget, ctx, init, tasks, arm, description):
    record = {"arm": arm, "init": int(init), "features": FEATURES, "stages": {},
              "description": description}
    for task, name in tasks:
        data = ctx["data"]["base"][name]
        model, fit = fit_model(dagger, data, init, FEATURES, ctx["plan"]["updates"])
        block = eval_task(dagger, budget, f"{arm}@{init}:{task}", model, FEATURES, task, None,
                          ctx, init, with_sequential=False)
        block.update({"rows": int(len(data["labels"])), "fit": fit})
        record["stages"][task] = block
    return record


def arm_sequential(dagger, budget, ctx, init):
    plan, base = ctx["plan"], ctx["data"]["base"]
    roots = lambda index: ctx["curriculum"].rollout_roots(  # noqa: E731
        index, plan["sequential_rollouts"], plan["train_roots"])
    record = {"arm": "sequential", "init": int(init), "features": FEATURES, "stages": {},
              "description": "gate DAgger then lure DAgger, no replay (V900-04/b1 control)"}
    for task, name in (("gate", "gate_geo"), ("lure", "lure_geo")):
        trained = train(dagger, init, budget, [(task, GATE_TEACHER, roots, None, base[name])],
                        FEATURES, plan, f"sequential.{task}", plan["updates"])
        record["stages"][task] = {"history": trained["history"], "rows": trained["rows"]}
        record["gate_stage_a" if task == "gate" else "lure_final"] = eval_task(
            dagger, budget, f"sequential@{init}:{task}", trained["model"], FEATURES, task, None,
            ctx, init, False)
        if task == "lure":
            record["gate_backtest"] = eval_task(
                dagger, budget, f"sequential@{init}:gate:backtest", trained["model"], FEATURES,
                "gate", None, ctx, init, False)
    record["gate_forgetting"] = compare(dagger, ctx["curriculum"], record["gate_backtest"]["cells"],
                                        record["gate_stage_a"]["cells"], task="gate", init=init,
                                        label="sequential_stage_a_gate_student", seed_offset=31)
    return record


def arm_learned(dagger, budget, ctx, arm, init, factor=1):
    """rehearsal / task_switch_label / the 4x-updates diagnostic / lure_no_goal_teacher."""
    plan, base = ctx["plan"], ctx["data"]["base"]
    features = TASK_FEATURES if arm == "task_switch_label" else FEATURES
    bits = (0, 1) if features == TASK_FEATURES else (None, None)
    roots = lambda index: rotating_roots(index, plan["mixed_roots"], plan["train_roots"])  # noqa
    if arm == "lure_no_goal_teacher":
        sources = [("lure", LURE_TEACHER, roots, bits[1], base["lure_nogoal"])]
        description = "lure only, goal-free clearance teacher, 3 DAgger rounds"
    else:
        sources = [("gate", GATE_TEACHER, roots, bits[0], base["gate_geo"]),
                   ("lure", LURE_TEACHER, roots, bits[1], base["lure_nogoal"])]
        description = ("rehearsal plus one task bit (gate=0, lure=1) in the input"
                       if features == TASK_FEATURES else
                       "every DAgger round trains on the mixed gate+lure state set")
        if factor != 1:
            description += f"; {factor}x per-fit update budget (compute diagnostic)"
    trained = train(dagger, init, budget, sources, features, plan, arm,
                    int(plan["updates"]) * int(factor))
    record = {"arm": arm, "init": int(init), "features": int(features),
              "updates_per_fit": trained["updates"], "description": description,
              "stage": {"history": trained["history"], "rows": trained["rows"],
                        "final_labels": trained["label_view"]}}
    for index, task in enumerate(TASKS):
        record[task] = eval_task(dagger, budget, f"{arm}@{init}:{task}", trained["model"],
                                 features, task, bits[index], ctx, init, with_sequential=True)
    return record


RUNNERS = {
    "references": run_references,
    "bc_only": lambda d, b, c, i: run_baseline(d, b, c, i, (("gate", "gate_geo"),
                                                            ("lure", "lure_geo")), "bc_only",
                                               "BC-only: one fit per task, no aggregation"),
    "bc_no_goal": lambda d, b, c, i: run_baseline(d, b, c, i, (("lure", "lure_nogoal"),),
                                                  "bc_no_goal",
                                                  "BC-only on the goal-free lure teacher"),
    "sequential": arm_sequential,
    "lure_no_goal_teacher": lambda d, b, c, i: arm_learned(d, b, c, "lure_no_goal_teacher", i),
    "rehearsal": lambda d, b, c, i: arm_learned(d, b, c, "rehearsal", i),
    "task_switch_label": lambda d, b, c, i: arm_learned(d, b, c, "task_switch_label", i),
    "rehearsal_updates_diagnostic": lambda d, b, c, i: arm_learned(
        d, b, c, "rehearsal_updates_diagnostic", i, factor=DIAGNOSTIC_FACTOR),
}


def units_for(plan):
    """Priority order: a budget stop truncates the tail, never the sequential control."""
    if plan["quick"]:
        return tuple((name, 0) for name in ("references", "bc_only", "sequential", "rehearsal",
                                            "lure_no_goal_teacher", "task_switch_label"))
    inits = tuple(plan["inits"])
    return tuple([("references", None), *[("bc_only", i) for i in inits],
                  *[("sequential", i) for i in inits], *[("rehearsal", i) for i in inits[:2]],
                  *[("lure_no_goal_teacher", i) for i in inits[:2]],
                  *[("task_switch_label", i) for i in inits[:1]],
                  *[("rehearsal", i) for i in inits[2:]],
                  *[("bc_no_goal", i) for i in inits[:1]],
                  *[("lure_no_goal_teacher", i) for i in inits[2:]],
                  *[("task_switch_label", i) for i in inits[1:2]],
                  *[("rehearsal_updates_diagnostic", i) for i in inits[:2]]])


def paired_of(record):
    """One paired-comparison record reduced to the numbers a verdict needs."""
    record = record or {}
    return {"per_family": {f: {k: (record.get(f) or {}).get(k) for k in
                               ("successes", "reference_successes", "denominator",
                                "degraded_roots", "improved_roots", "lower_gt_zero")}
                           for f in FAMILIES},
            "degraded_roots_total": record.get("degraded_roots_total"),
            "improved_roots_total": record.get("improved_roots_total"),
            "passes_both_families": record.get("passes_both_families"),
            "p_two_sided": {f: ((record.get(f) or {}).get("sign_test") or {}).get("p_two_sided")
                            for f in FAMILIES},
            "bootstrap_lower": {f: ((record.get(f) or {}).get("bootstrap") or {}).get("lower")
                                for f in FAMILIES}}


def arm_row(name, record):
    """Per-init evidence of one arm: successes plus the paired verdicts of each task."""
    if name == "sequential":
        return {"successes": {"gate_stage_a": (record.get("gate_stage_a") or {}).get("successes"),
                              "lure_final": (record.get("lure_final") or {}).get("successes"),
                              "gate_after_lure": (record.get("gate_backtest") or {}).get(
                                  "successes")},
                "gate_degraded_vs_stage_a": (record.get("gate_forgetting") or {}).get(
                    "degraded_roots_total"),
                "gate_stage_a_vs_geometry_no_goal": paired_of(
                    (record.get("gate_stage_a") or {}).get("vs_geometry_no_goal")),
                "lure_final_vs_geometry_no_goal": paired_of(
                    (record.get("lure_final") or {}).get("vs_geometry_no_goal")),
                "lure_final_vs_bc_only": paired_of(
                    (record.get("lure_final") or {}).get("vs_bc_only")),
                "gate_after_lure_vs_bc_only": paired_of(
                    (record.get("gate_backtest") or {}).get("vs_bc_only"))}
    row = {"successes": {}, "updates_per_fit": record.get("updates_per_fit")}
    for task in TASKS:
        block = record.get(task) or {}
        row["successes"][task] = block.get("successes")
        row[task] = {"vs_geometry_no_goal": paired_of(block.get("vs_geometry_no_goal")),
                     "vs_bc_only": paired_of(block.get("vs_bc_only")),
                     "vs_sequential": paired_of(block.get(f"vs_sequential_{task}_student")),
                     "saturated_reference": block.get("reference_geometry_no_goal_saturated"),
                     "status": block.get("status")}
    return row


def reproduction_check(records):
    store = (records.get("sequential") or {}).get("per_init") or {}
    measured, matches = {}, {}
    for init in ("0", "1", "2"):
        record = store.get(init)
        measured[init] = None if not record else {
            "gate_stage_a": (record.get("gate_stage_a") or {}).get("successes"),
            "lure_final": (record.get("lure_final") or {}).get("successes"),
            "gate_after_lure": (record.get("gate_backtest") or {}).get("successes"),
            "gate_degraded": int((record.get("gate_forgetting") or {}).get(
                "degraded_roots_total") or 0)}
        row = measured[init] or {}
        matches[init] = {"ran": bool(record),
                         "gate": row.get("gate_stage_a") == GATE_TARGETS[init],
                         "lure": row.get("lure_final") == LURE_TARGETS[init],
                         "degraded": row.get("gate_degraded") == DEGRADED_TARGETS[init]}
    b1 = {"path": B1_DIR.name}
    try:
        conclusion = json.loads((B1_DIR / "curriculum.json").read_text(encoding="utf-8"))[
            "conclusion"]
        b1.update({"gate": conclusion["gate_reproduction"],
                   "lure": conclusion["lure_transfer"]["successes"],
                   "gate_after_lure": conclusion["gate_regression"]["lure_students_on_gate"],
                   "degraded_roots_total": conclusion["gate_regression"]["degraded_roots_total"],
                   "targets_agree": conclusion["gate_reproduction"] == GATE_TARGETS})
    except Exception as error:  # pragma: no cover - evidence may be absent
        b1["error"] = f"{type(error).__name__}: {error}"
    return {"targets": {"gate_stage_a": GATE_TARGETS, "lure_final": LURE_TARGETS,
                        "gate_degraded": DEGRADED_TARGETS},
            "measured": measured, "matches": matches, "b1_evidence": b1,
            "reproduced": bool(all(all(v for k, v in row.items() if k != "ran")
                                   for row in matches.values()))}


def build_report(ctx, budget, started, args):
    rows, phase_ok = budget.report_phases()
    records, references = ctx["records"], ctx["records"].get("references") or {}
    encoder, equivalence = references.get("encoder") or {}, references.get("equivalence") or {}
    arms = {name: {init: arm_row(name, record) for init, record in
                   (((records.get(name) or {}).get("per_init")) or {}).items()}
            for name in ARM_NAMES}
    hard = {"encoder_max_abs_diff": encoder.get("max_abs_diff"),
            "encoder_elementwise_equal": bool(encoder.get("array_equal")
                                              and encoder.get("states_checked", 0) > 0),
            "encoder_states_checked": int(encoder.get("states_checked", 0)),
            "zero_intervention_equivalence": {t: bool((equivalence.get(t) or {}).get("passed"))
                                              for t in TASKS},
            "phases_decisions_sum_equals_used": bool(
                sum(int(row["decisions"]) for row in rows) == budget.used),
            "budget_reports_phase_sum_ok": bool(phase_ok),
            "class_views": "18 and 17 reported; conclusions read on the 17-class view",
            "real_engine_episodes": 0}
    hard["all_passed"] = bool(hard["encoder_max_abs_diff"] == 0.0
                              and hard["encoder_elementwise_equal"]
                              and all(hard["zero_intervention_equivalence"].values())
                              and hard["phases_decisions_sum_equals_used"]
                              and hard["budget_reports_phase_sum_ok"])
    verdicts = {name: {init: {task: {
        "geometry_no_goal_pass": row[task]["vs_geometry_no_goal"]["passes_both_families"],
        "bc_only_pass": row[task]["vs_bc_only"]["passes_both_families"],
        "degraded_vs_bc_only": row[task]["vs_bc_only"]["degraded_roots_total"],
        "degraded_vs_sequential": row[task]["vs_sequential"]["degraded_roots_total"],
        "improved_vs_sequential": row[task]["vs_sequential"]["improved_roots_total"]}
        for task in TASKS if task in row}
        for init, row in arms[name].items() if name != "sequential"}
        for name in ARM_NAMES if name != "sequential"}
    return {
        "schema": SCHEMA, "batch": BATCH, "host": host_identity(), "argv": list(args.argv),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design": {
            "arms": {"sequential": "gate 3-round DAgger then lure 3-round DAgger, no replay",
                     "rehearsal": "every round trains on the mixed gate+lure state set",
                     "lure_no_goal_teacher": "lure only, goal-free teacher, 3 DAgger rounds",
                     "task_switch_label": "rehearsal plus one task bit (gate=0, lure=1), 75 dims",
                     "rehearsal_updates_diagnostic": f"rehearsal with {DIAGNOSTIC_FACTOR}x per-fit "
                                                     "updates (compute control, not a main arm)"},
            "one_change_at_a_time": ["rehearsal vs sequential: the replay mix",
                                     "lure_no_goal_teacher vs the sequential lure stage: teacher",
                                     "task_switch_label vs rehearsal: one extra input dim",
                                     "rehearsal_updates_diagnostic vs rehearsal: fit updates"],
            "teachers": {"gate": "touhou_rl.training_arena.geometry_action",
                         "lure": "tools/rl/v900_dagger_arena.py::geometry_no_goal"},
            "panel": {"roots": [int(r) for r in ctx["plan"]["eval_roots"]],
                      "train_roots": [int(r) for r in ctx["plan"]["train_roots"]],
                      "families": list(FAMILIES)},
            "recipe": {"features": FEATURES, "task_switch_features": TASK_FEATURES,
                       "hidden": [64, 64], "lr": 0.003, "batch": 128,
                       "updates_per_fit": int(ctx["plan"]["updates"]),
                       "rounds": int(ctx["plan"]["rounds"]),
                       "sequential_rollout_roots": list(ctx["plan"]["sequential_rollouts"]),
                       "mixed_rollout_roots_per_task": int(ctx["plan"]["mixed_roots"]),
                       "inits": [int(i) for i in ctx["plan"]["inits"]]},
            "reused_instruments": ["v900_curriculum.py::bootstrap_interval",
                                   "v900_curriculum.py::exact_sign_test",
                                   "v900_curriculum.py::rollout_roots",
                                   "v900_curriculum.py::equivalence_probe",
                                   "v900_dagger_arena.py::fit / paired_difference"],
            "regression_reference": {"path": B1_DIR.name,
                                     "note": "read-only; b1 measured 32 degraded gate roots"}},
        "units": ctx["units"],
        "references": {"encoder": encoder, "base": references.get("base") or {},
                       "controls": {task: {name: {"successes": value.get("successes"),
                                                  "status": value.get("status")}
                                           for name, value in values.items()}
                                    for task, values in
                                    (references.get("controls") or {}).items()},
                       "equivalence": equivalence},
        "bc_only": {init: {task: (stage.get("successes") or {})
                           for task, stage in (record.get("stages") or {}).items()}
                    for init, record in (records.get("bc_only") or {}).items()},
        "bc_no_goal": {init: ((record.get("stages") or {}).get("lure") or {}).get("successes")
                       for init, record in (records.get("bc_no_goal") or {}).items()},
        "arms": arms, "verdicts": verdicts,
        "conclusions": {
            "sequential_reproduction": reproduction_check(records),
            "criterion_note": (
                "strict gate: root-level paired difference vs that task's geometry_no_goal, 95% "
                "percentile bootstrap (20,000 resamples), lower bound > 0 in both families. "
                "geometry_no_goal is 12/12 on lure, so that gate cannot be passed there by "
                "construction (a ceiling, not a failure); the practical lure criterion is the "
                "paired difference vs the same-init BC-only baseline.")},
        "hard_conditions": hard,
        "budget": {"limit_decisions": int(budget.limit), "decisions_used": int(budget.used),
                   "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())},
                   "wall_clock_seconds": time.perf_counter() - started, "torch_threads": 1,
                   "real_engine_episodes": 0,
                   "fit_updates": int((ctx.get("compute") or {}).get("updates", 0))}}


def host_identity():
    return {"platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "torch_threads": 1}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def build_plan(args):
    plan = {"inits": tuple(args.init_list), "rounds": int(args.rounds),
            "updates": int(args.updates), "train_roots": TRAIN_ROOTS, "eval_roots": EVAL_ROOTS,
            "sequential_rollouts": SEQUENTIAL_ROLLOUTS, "mixed_roots": MIXED_ROLLOUT_ROOTS,
            "equivalence_roots": TRAIN_ROOTS[:1], "quick": bool(args.quick)}
    if args.quick:
        plan.update(inits=(0,), rounds=1, updates=20, train_roots=TRAIN_ROOTS[:2],
                    eval_roots=EVAL_ROOTS[:4], sequential_rollouts=(2,), mixed_roots=1)
    return plan


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="path of the final report JSON")
    parser.add_argument("--max-decisions", type=int, default=TOTAL_DECISIONS)
    parser.add_argument("--inits", default="0,1,2")
    parser.add_argument("--rounds", type=int, default=DAGGER_ROUNDS)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--quick", action="store_true", help="tiny plumbing run for tests")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    args.init_list = tuple(int(part) for part in str(args.inits).split(",") if part.strip())
    return args


def store_unit(ctx, stage_dir, name, init, record):
    if name == "references":
        ctx["records"][name] = record
        write_json(stage_dir / "stage_references.json", record)
    elif name in ("bc_only", "bc_no_goal"):
        ctx["records"].setdefault(name, {})[str(init)] = record
        write_json(stage_dir / f"stage_{name}.json", ctx["records"][name])
    else:
        store = ctx["records"].setdefault(name, {"arm": name, "per_init": {}})
        store["per_init"][str(init)] = record
        write_json(stage_dir / f"stage_{name}.json", store)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    args.argv = argv + [f"cwd={Path.cwd()}"]
    torch.set_num_threads(1)
    started = time.perf_counter()
    curriculum = load_curriculum()
    dagger, smoke = curriculum.load_dagger(), curriculum.load_smoke()[0]
    dagger.COMPUTE.update({key: 0 for key in dagger.COMPUTE})
    plan = build_plan(args)
    ctx = {"plan": plan, "curriculum": curriculum, "smoke": smoke, "records": {},
           "data": {"base": {}}, "units": [], "compute": dagger.COMPUTE}
    budget = dagger.Budget(int(args.max_decisions))
    out_path, stage_dir = Path(args.out), Path(args.out).parent
    stage_dir.mkdir(parents=True, exist_ok=True)
    previous = dagger.TASK_NAME
    try:
        for name, init in units_for(plan):
            estimate = UNIT_ESTIMATE[name]
            if budget.remaining < estimate:
                ctx["units"].append({"unit": name, "init": init, "estimate": estimate,
                                     "status": "skipped_for_budget",
                                     "remaining_before": int(budget.remaining)})
                continue
            before = budget.used
            try:
                record, status = RUNNERS[name](dagger, budget, ctx, init), "complete"
            except dagger.BudgetExceeded:
                record, status = {"status": "incomplete: decision budget exhausted"}, "incomplete"
            except Exception as error:  # pragma: no cover - defensive, evidence stays landed
                record, status = {"status": f"error: {type(error).__name__}: {error}"}, "error"
            ctx["units"].append({"unit": name, "init": init, "estimate": estimate,
                                 "status": status, "decisions": int(budget.used - before),
                                 "remaining_after": int(budget.remaining)})
            store_unit(ctx, stage_dir, name, init, record)
            if not args.quiet:
                print(f"[unit] {name}@{init}: {status} used={budget.used} "
                      f"remaining={budget.remaining}")
    finally:
        dagger.TASK_NAME = previous
    report = build_report(ctx, budget, started, args)
    write_json(out_path, report)
    if not args.quiet:
        print(json.dumps({"out": str(out_path),
                          "decisions_used": report["budget"]["decisions_used"],
                          "wall_seconds": round(report["budget"]["wall_clock_seconds"], 2),
                          "hard_conditions_passed": report["hard_conditions"]["all_passed"],
                          "reproduced": report["conclusions"]["sequential_reproduction"]
                          ["reproduced"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
