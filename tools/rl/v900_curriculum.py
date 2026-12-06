"""V900-04 b1 -- cross-task curriculum: gate regression, lure transfer, gate back-test.

Offline in the in-repo original arena only (zero real TH08 episodes).  Everything is driven
through ``tools/rl/v900_dagger_arena.py`` by import, so stage A runs the exact code path that
produced the frozen V900-02/b2 gate/1 numbers: 74 dims, hidden [64, 64], Adam lr 3e-3, batch
128, 600 updates, 3 DAgger rounds, ``geometry_action`` labels on the offline teacher only.
Stage A reproduces gate/1 (3 inits), stage B runs the identical recipe on
``Task("lure", 1, family)`` and stage C re-evaluates the stage-B students on gate/1.  Each
stage lands its JSON before the next stage starts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))

from touhou_rl.training_arena import Arena, Event, Task  # noqa: E402

SCHEMA, BATCH = "v900.curriculum/1", "V900-04/b1"
ARENA_PATH = REPO / "tools" / "rl" / "v900_dagger_arena.py"
SMOKE_PATH = REPO / "tools" / "rl" / "v900_state_smoke.py"
FREEZE_PATH = REPO / "configs" / "v900" / "v900_04_curriculum.json"
FROZEN_REFERENCE = REPO / ".tmp_v900_V900-02_b2" / "dagger_arena.json"
TRAIN_ROOTS, EVAL_ROOTS = tuple(range(9000, 9016)), tuple(range(9100, 9112))
FAMILIES, DIFFICULTY, TASKS = ("train", "holdout"), 1, ("gate", "lure")
DAGGER_ROUNDS, PANEL_SCOPES, ROLLOUT_COUNTS, FIT_UPDATES = 3, ("train", "train", "full"), (16, 16, 8), 600
BEST_CONSTANT_ACTION, MERGED_ACTION = 5, 9
MAJORITY_FLOOR_REFERENCE = 0.6765
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, TOTAL_DECISIONS = 20000, 9004, 120000
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def load_dagger():
    return load_module("v900_curriculum_dagger", ARENA_PATH)
def load_smoke():
    try:
        return load_module("v900_curriculum_smoke", SMOKE_PATH), None
    except Exception as error:  # pragma: no cover - defensive
        return None, f"{type(error).__name__}: {error}"
def panel(dagger, budget, phase, policy_for, roots, families):
    with budget.phases(phase):
        return dagger.safe_panel(policy_for, budget=budget, roots=roots, families=families)
def rollout_roots(index, counts=ROLLOUT_COUNTS, roots=TRAIN_ROOTS):
    """Root schedule identical to ``v900_dagger_arena.round_plan`` (rollout rotation)."""
    count = max(1, min(int(counts[min(index, len(counts)) - 1]), len(roots)))
    offset = ((index - 1) * count) % len(roots)
    return [roots[(offset + step) % len(roots)] for step in range(count)]
def round_plan(index, plan):
    scope = plan["scopes"][min(index, len(plan["scopes"])) - 1]
    return {"scope": scope, "roots": list(plan["eval_roots"]),
            "families": list(FAMILIES) if scope == "full" else ["train"],
            "rollout_roots": rollout_roots(index, plan["rollout_counts"], plan["train_roots"])}
def bootstrap_interval(diffs, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """95 percent percentile bootstrap of the mean root-level paired difference."""
    values = np.asarray(diffs, dtype=np.float64)
    if values.size == 0:
        return {"resamples": 0, "lower": None, "upper": None, "lower_gt_zero": False}
    generator = np.random.default_rng(int(seed))
    means = values[generator.integers(0, values.size, size=(int(resamples), values.size))].mean(1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return {"resamples": int(resamples), "seed": int(seed), "mean": float(values.mean()),
            "lower": float(lower), "upper": float(upper), "observed_sum": int(values.sum()),
            "lower_gt_zero": bool(lower > 0.0)}
def exact_sign_test(diffs):
    """Exact two-sided binomial sign test plus the one-sided wins>losses p-value."""
    wins = int(sum(1 for v in diffs if v > 0))
    losses = int(sum(1 for v in diffs if v < 0))
    ties = int(sum(1 for v in diffs if v == 0))
    n = wins + losses
    if n == 0:
        return {"wins": 0, "losses": 0, "ties": ties, "n": 0, "defined": False,
                "p_two_sided": 1.0, "p_one_sided": 1.0}
    cdf = lambda k: sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return {"wins": wins, "losses": losses, "ties": ties, "n": n, "defined": True,
            "p_two_sided": min(1.0, 2.0 * cdf(min(wins, losses))),
            "p_one_sided": min(1.0, 1.0 - cdf(wins - 1))}
def strict_gate(dagger, cells, reference, *, task, init, label):
    """Root-level paired difference vs that task's geometry_no_goal, bootstrap + sign test."""
    output = {}
    for family in FAMILIES:
        if family not in cells or family not in reference:
            output[family] = {"status": "missing_cell"}
            continue
        paired = dagger.paired_difference({family: cells[family]},
                                          {family: reference[family]})[family]
        diffs = [row["success_diff"] for row in paired["per_root"]]
        boot = bootstrap_interval(diffs, seed=BOOTSTRAP_SEED + 17 * int(init)
                                  + (0 if family == "train" else 1))
        output[family] = {"task": task, "label": label, "init": int(init),
                          "successes": int(cells[family]["successes"]),
                          "reference_successes": int(reference[family]["successes"]),
                          "denominator": int(cells[family]["denominator"]),
                          "roots": int(paired["roots"]), "wins": int(paired["wins"]),
                          "losses": int(paired["losses"]), "ties": int(paired["ties"]),
                          "direction": paired["direction"], "bootstrap": boot,
                          "sign_test": exact_sign_test(diffs),
                          "lower_gt_zero": boot["lower_gt_zero"]}
    output["passes_both_families"] = bool(
        all(isinstance(output.get(f), dict) and output[f].get("lower_gt_zero")
            for f in FAMILIES))
    return output
def _digest(arena):
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(arena.position, dtype=np.int32).tobytes())
    digest.update(np.ascontiguousarray(arena.projectiles, dtype=np.int32).tobytes())
    digest.update(f"{arena.frame}:{arena.progress}:{arena.outcome}".encode())
    return digest.hexdigest()
def equivalence_probe(dagger, name, budget, roots, policies):
    """Zero-intervention controls: same policy, root and state -> identical trajectory."""
    checks = []
    for policy_name, policy in policies:
        for root in roots:
            records = []
            for _ in range(2):
                with budget.phases(f"equivalence:{name}:{policy_name}"):
                    records.append(dagger.run_episode(root, "train", policy, budget=budget))
            fields = ("outcome", "frames", "decisions", "action_histogram")
            checks.append({"kind": "duplicate_rollout", "policy": policy_name, "seed": int(root),
                           "identical": bool(all(records[0][k] == records[1][k]
                                                 for k in fields)),
                           "frames": [int(r["frames"]) for r in records]})
    for root in roots[:2]:
        with budget.phases(f"equivalence:{name}:snapshot_restore"):
            budget.start_episode()
            try:
                arena = Arena(pixels=False)
                arena.reset(root, Task(name, DIFFICULTY, "train"))
                for _ in range(10):
                    budget.spend()
                    arena.step(dagger.geometry_no_goal(dagger.NoGoalView(arena)))
                snapshot = arena.snapshot()
                action = int(dagger.geometry_no_goal(dagger.NoGoalView(arena)))
                digests = []
                for step in range(2):
                    if step:
                        arena.restore(snapshot)
                    budget.spend()
                    arena.step(action)
                    digests.append(_digest(arena))
            finally:
                budget.end_episode()
        checks.append({"kind": "snapshot_restore", "policy": "geometry_no_goal",
                       "seed": int(root), "identical": bool(digests[0] == digests[1]),
                       "digest": digests[0]})
    return {"checks": checks, "count": len(checks),
            "passed": bool(checks and all(check["identical"] for check in checks))}
def control_policies(dagger, inits):
    def random_for(root, family):
        generator = np.random.default_rng([int(inits[0]), int(root)])
        return lambda _arena: int(generator.integers(dagger.ACTIONS))
    no_goal = lambda arena: dagger.geometry_no_goal(dagger.NoGoalView(arena))
    return (("geometry_full", lambda root, family: dagger.geometry_full),
            ("geometry_no_goal", lambda root, family: no_goal),
            ("best_constant", lambda root, family: (lambda _arena: BEST_CONSTANT_ACTION)),
            ("constant_0", lambda root, family: (lambda _arena: 0)),
            ("random", random_for))
def collect_base(dagger, smoke, name, budget, plan):
    """geometry_action demonstrations on the training roots plus the encoder parity check."""
    observations, labels, rollouts = [], [], []
    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "available": smoke is not None,
              "states_checked": 0, "array_equal": True, "max_abs_diff": None}
    for root in plan["train_roots"]:
        def on_decision(arena, action):
            state = dagger.encode_current(arena)
            observations.append(state)
            labels.append(int(action))
            if smoke is not None:
                reference = smoke.encode(arena)
                parity["states_checked"] += 1
                equal = reference.shape == state.shape and np.array_equal(reference, state)
                parity["array_equal"] = bool(parity["array_equal"] and equal)
                if not equal:
                    difference = float(np.max(np.abs(reference.astype(np.float64)
                                                     - state.astype(np.float64))))
                    parity["max_abs_diff"] = max(parity["max_abs_diff"] or 0.0, difference)
        with budget.phases(f"train_collection:{name}"):
            result = dagger.run_episode(root, "train", dagger.geometry_full, budget=budget,
                                        on_decision=on_decision)
        rollouts.append({k: result[k] for k in ("seed", "outcome", "frames", "decisions")})
    if parity["max_abs_diff"] is None:
        parity["max_abs_diff"] = 0.0 if parity["array_equal"] else None
    return np.stack(observations), np.asarray(labels, dtype=np.int64), rollouts, parity
def run_task(dagger, smoke, name, budget, plan):
    """Controls, BC-only, the DAgger students (round 0 shared) and the strict gate."""
    started, previous = time.perf_counter(), dagger.TASK_NAME
    dagger.TASK_NAME = name
    try:
        base_states, base_labels, base_rollouts, parity = collect_base(
            dagger, smoke, name, budget, plan)
        controls = {}
        for control_name, policy_for in control_policies(dagger, plan["inits"]):
            cells, status = panel(dagger, budget, f"control:{name}:{control_name}", policy_for,
                                  plan["eval_roots"], FAMILIES)
            controls[control_name] = {"cells": cells, "status": status,
                                      "successes": {f: c["successes"] for f, c in cells.items()}}
        bc_arm, students, models = {}, {}, {}
        for init in plan["inits"]:
            bc_state = dagger.dagger_begin("bc_only", "geometry_full", init, base_states,
                                           base_labels, budget=budget,
                                           eval_roots=plan["eval_roots"],
                                           updates=plan["updates"])
            bc_record = dagger.dagger_finish(bc_state)
            bc_record["successes"] = {f: c["successes"]
                                      for f, c in (bc_record.get("cells") or {}).items()}
            bc_arm[str(init)] = bc_record
            state = dagger.dagger_begin(
                "dagger_full_teacher", "geometry_full", init, base_states, base_labels,
                budget=budget, eval_roots=plan["eval_roots"],
                started=(bc_state["model"], bc_state["rounds"][0]["fit"],
                         bc_state["rounds"][0]["closed_loop"]["cells"]),
                updates=plan["updates"])
            for index in range(1, plan["rounds"] + 1):
                dagger.dagger_step(state, index, budget=budget,
                                   plan=round_plan(index, plan), updates=plan["updates"])
            record = dagger.dagger_finish(state)
            record["successes"] = {f: c["successes"]
                                   for f, c in (record.get("cells") or {}).items()}
            record["equivalence"] = equivalence_probe(
                dagger, name, budget, plan["equivalence_roots"],
                (("geometry_no_goal",
                  lambda arena: dagger.geometry_no_goal(dagger.NoGoalView(arena))),
                 ("student", dagger.mlp_policy(state["model"], "base"))))
            students[str(init)], models[int(init)] = record, state["model"]
        reference = controls["geometry_no_goal"]["cells"]
        for label, arm in (("bc_only", bc_arm), ("dagger", students)):
            for init_str, record in arm.items():
                record["strict_gate"] = strict_gate(dagger, record["cells"], reference,
                                                    task=name, init=int(init_str), label=label)
        passing = [i for i in students
                   if students[i]["strict_gate"]["passes_both_families"]]
        gate = {"per_init": {i: students[i]["strict_gate"]["passes_both_families"]
                             for i in students},
                "inits_passing_both_families": sorted(int(i) for i in passing),
                "two_of_three_inits_pass_both_families": bool(len(passing) >= 2),
                "geometry_no_goal": {f: reference[f]["successes"] for f in reference},
                "criterion": ("root-level paired difference vs that task's geometry_no_goal; "
                              "95% percentile bootstrap lower bound > 0 (20,000 resamples); "
                              "exact sign test reported; >= 2 of 3 inits must pass both families")}
        record = {
            "schema": SCHEMA, "batch": BATCH, "task": {"name": name, "difficulty": DIFFICULTY},
            "panel": {"roots": [int(r) for r in plan["eval_roots"]],
                      "train_roots": [int(r) for r in plan["train_roots"]],
                      "families": list(FAMILIES)},
            "recipe": {"features": dagger.FEATURES, "hidden": list(dagger.HIDDEN),
                       "lr": dagger.FIT_LR, "batch": dagger.FIT_BATCH,
                       "updates": int(plan["updates"]), "rounds": int(plan["rounds"]),
                       "panel_scopes": list(plan["scopes"]),
                       "rollout_counts": list(plan["rollout_counts"]),
                       "labels": "touhou_rl.training_arena.geometry_action (offline teacher only)"},
            "encoder": parity,
            "data": {"base_states": int(len(base_labels)), "base_rollouts": base_rollouts,
                     "labels_from_geometry_full": dagger.label_view(base_labels),
                     "majority_floor_reference_18": MAJORITY_FLOOR_REFERENCE},
            "controls": controls, "bc_only": bc_arm, "students": students, "gate": gate,
            "class_views": {"views": [18, 17], "conclusion_uses": 17,
                            "merged_action": MERGED_ACTION},
            "status": "complete" if all(r.get("rounds_completed", 0) >= plan["rounds"]
                                        for r in students.values()) else "incomplete",
            "wall_clock_seconds": time.perf_counter() - started}
        return {"record": record, "models": models}
    finally:
        dagger.TASK_NAME = previous
def reproduction_check(gate_record):
    """Compare stage A against the frozen V900-02/b2 gate/1 numbers."""
    expected = {"0": {"train": 12, "holdout": 8}, "1": {"train": 7, "holdout": 6},
                "2": {"train": 11, "holdout": 11}}
    measured = {init: {f: int(c["successes"]) for f, c in (rec.get("cells") or {}).items()}
                for init, rec in gate_record["students"].items()}
    per_init = {i: {"expected": expected[i], "measured": measured.get(i),
                    "matches": bool(measured.get(i) == expected[i])} for i in expected}
    rounds, frozen_batch = {}, None
    if FROZEN_REFERENCE.exists():
        try:
            frozen = json.loads(FROZEN_REFERENCE.read_text(encoding="utf-8"))
            frozen_batch = frozen.get("batch")
            for init in expected:
                arm = frozen.get("arms", {}).get(f"dagger_full_teacher@{init}") or {}
                frozen_rounds = {}
                for item in arm.get("rounds", []):
                    cells = (item.get("closed_loop") or {}).get("cells") or {}
                    frozen_rounds[str(item["round"])] = {f: c["successes"]
                                                         for f, c in cells.items()}
                live = {str(i["round"]): dict((i.get("closed_loop") or {}).get("successes")
                                              or {}) for i in
                        gate_record["students"][init]["rounds"]}
                rounds[init] = {"frozen": frozen_rounds, "live": live,
                                "matches": bool(frozen_rounds == live)}
        except Exception as error:  # pragma: no cover - defensive
            frozen_batch = f"unreadable: {type(error).__name__}"
    return {"reference_path": str(FROZEN_REFERENCE.relative_to(REPO))
            if FROZEN_REFERENCE.exists() else str(FROZEN_REFERENCE),
            "reference_batch": frozen_batch, "per_init": per_init, "per_round": rounds,
            "stage_a_reproduced": bool(all(v["matches"] for v in per_init.values())
                                       and all(v["matches"] for v in rounds.values()))}
def backtest(dagger, gate_reference, gate_students, models, budget, eval_roots, inits):
    """Stage C: the lure students, evaluated back on gate/1 and paired against stage A."""
    output = {}
    for init in inits:
        cells, status = panel(dagger, budget, f"backtest:gate:{init}",
                              lambda r, f, m=models[init]: dagger.mlp_policy(m, "base"),
                              eval_roots, FAMILIES)
        gate_cells = (gate_students.get(str(init)) or {}).get("cells") or {}
        comparison, degraded_total = {}, 0
        for family in FAMILIES:
            if family not in cells or family not in gate_cells:
                continue
            lure_rows = {row["seed"]: row for row in cells[family]["rows"]}
            gate_rows = {row["seed"]: row for row in gate_cells[family]["rows"]}
            seeds = sorted(set(lure_rows) & set(gate_rows))
            degraded = [s for s in seeds if gate_rows[s]["success"] and not lure_rows[s]["success"]]
            improved = [s for s in seeds if lure_rows[s]["success"] and not gate_rows[s]["success"]]
            comparison[family] = {
                "roots": len(seeds), "gate_successes": int(gate_cells[family]["successes"]),
                "lure_student_successes": int(cells[family]["successes"]),
                "degraded_roots": len(degraded), "degraded_seeds": [int(s) for s in degraded],
                "improved_roots": len(improved), "improved_seeds": [int(s) for s in improved],
                "unchanged_roots": len(seeds) - len(degraded) - len(improved),
                "gate_mean_frames": float(gate_cells[family]["mean_frames"]),
                "lure_student_mean_frames": float(cells[family]["mean_frames"]),
                "mean_frames_delta": float(cells[family]["mean_frames"]
                                           - gate_cells[family]["mean_frames"])}
            degraded_total += len(degraded)
        output[str(init)] = {"status": status, "cells": cells, "compare": comparison,
                             "degraded_roots_total": int(degraded_total),
                             "strict_gate_vs_gate_reference": strict_gate(
                                 dagger, cells, gate_reference, task="gate", init=int(init),
                                 label="lure_student_backtest")}
    return output
def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
def host_identity():
    return {"platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "torch_threads": 1}
def build_plan(args):
    plan = {"inits": tuple(args.init_list), "rounds": int(args.rounds),
            "updates": int(args.updates), "train_roots": TRAIN_ROOTS, "eval_roots": EVAL_ROOTS,
            "scopes": PANEL_SCOPES, "rollout_counts": ROLLOUT_COUNTS,
            "equivalence_roots": (TRAIN_ROOTS[0], TRAIN_ROOTS[1])}
    if args.quick:
        plan.update(inits=(0,), rounds=1, updates=20, train_roots=TRAIN_ROOTS[:2],
                    eval_roots=EVAL_ROOTS[:4], scopes=("train",), rollout_counts=(2,),
                    equivalence_roots=(TRAIN_ROOTS[0],))
    return plan
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="path of the final curriculum JSON")
    parser.add_argument("--max-decisions", type=int, default=TOTAL_DECISIONS)
    parser.add_argument("--inits", default="0,1,2")
    parser.add_argument("--rounds", type=int, default=DAGGER_ROUNDS)
    parser.add_argument("--updates", type=int, default=FIT_UPDATES)
    parser.add_argument("--quick", action="store_true", help="tiny plumbing run for tests")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    args.init_list = tuple(int(part) for part in args.inits.split(",") if part.strip())
    return args
def stage_summary(record):
    return {"task": record.get("task"), "status": record.get("status"),
            "controls": {k: v.get("successes") for k, v in (record.get("controls") or {}).items()},
            "bc_only": {i: v.get("successes") for i, v in (record.get("bc_only") or {}).items()},
            "students": {i: v.get("successes") for i, v in (record.get("students") or {}).items()},
            "gate": {k: (record.get("gate") or {}).get(k) for k in
                     ("inits_passing_both_families", "two_of_three_inits_pass_both_families")},
            "majority_floor": (record.get("data") or {}).get("labels_from_geometry_full")}
def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()
    dagger, plan = load_dagger(), build_plan(args)
    smoke, smoke_error = (None, "skipped") if args.quick else load_smoke()
    out_path, stage_dir = Path(args.out), Path(args.out).parent
    budget = dagger.Budget(int(args.max_decisions))
    stages, models, records = {}, {}, {}
    for stage, task in (("A", "gate"), ("B", "lure")):
        try:
            outcome = run_task(dagger, smoke, task, budget, plan)
            records[stage], models[stage] = outcome["record"], outcome["models"]
            status = outcome["record"]["status"]
        except dagger.BudgetExceeded:
            records[stage] = {"schema": SCHEMA, "batch": BATCH, "stage": stage,
                              "task": {"name": task, "difficulty": DIFFICULTY},
                              "status": "incomplete: decision budget exhausted"}
            models[stage], status = {}, "incomplete: budget"
        write_json(stage_dir / f"stage_{task}.json", records[stage])
        stages[stage] = {"task": task, "path": f"stage_{task}.json", "status": status}
        if not args.quiet:
            print(f"[{stage}] {task}: {status}")

    backtest_record = {"schema": SCHEMA, "batch": BATCH, "stage": "C", "task": "gate",
                       "status": "skipped", "reference": "stage A gate students"}
    if models.get("B"):
        inits = sorted(models["B"])
        count = max(1, min(len(inits), budget.remaining // 2600))
        chosen = inits[:count]
        previous = dagger.TASK_NAME
        try:
            dagger.TASK_NAME = "gate"
            result = backtest(dagger, records["A"]["controls"]["geometry_no_goal"]["cells"],
                              records["A"]["students"], models["B"], budget,
                              plan["eval_roots"], chosen)
            backtest_record.update({
                "reference": "stage A gate students (same recipe, same inits)",
                "inits": [int(i) for i in chosen], "inits_requested": [int(i) for i in inits],
                "inits_skipped_for_budget": [int(i) for i in inits[count:]],
                "students": result,
                "degraded_roots_total": int(sum(v["degraded_roots_total"]
                                                for v in result.values())),
                "status": "complete" if count == len(inits)
                          else f"partial: {count} of {len(inits)} inits"})
        except dagger.BudgetExceeded:
            backtest_record["status"] = "incomplete: decision budget exhausted"
        finally:
            dagger.TASK_NAME = previous
    write_json(stage_dir / "stage_backtest.json", backtest_record)

    rows, phase_sum_ok = budget.report_phases()
    gate, lure = records.get("A", {}), records.get("B", {})
    reproduction = {} if not gate.get("students") else reproduction_check(gate)
    gate_gate = {i: v.get("successes") for i, v in (gate.get("students") or {}).items()}
    gate_lure = {i: v.get("successes") for i, v in (lure.get("students") or {}).items()}
    backtest_inits = backtest_record.get("students") or {}
    degraded = int(sum(int(v["degraded_roots_total"]) for v in backtest_inits.values()))
    lure_on_gate = {i: {f: c["successes"] for f, c in v["cells"].items()}
                    for i, v in backtest_inits.items() if v.get("cells")}
    passing = (lure.get("gate") or {}).get("inits_passing_both_families") or []
    same = bool(reproduction.get("stage_a_reproduced"))
    sentence = ("阶段 A 未产出闭环结果，无法判定迁移与遗忘。" if not gate_gate else
                f"阶段 A {'复现' if same else '未完全复现'} gate 起点（实测 {gate_gate}）；同一 74 维 "
                f"DAgger 配方在 lure 上得到 {gate_lure}，严格门通过的初始化 {passing}；把 lure "
                f"学生放回 gate/1（{lure_on_gate}）共退化 {degraded} 根。")
    curriculum = {
        "schema": SCHEMA, "batch": BATCH,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": host_identity(), "stages": stages,
        "hard_conditions": {
            "encoder_max_abs_diff": {"gate": gate.get("encoder", {}).get("max_abs_diff"),
                                     "lure": lure.get("encoder", {}).get("max_abs_diff")},
            "encoder_elementwise_equal": bool(gate.get("encoder", {}).get("array_equal")
                                              and lure.get("encoder", {}).get("array_equal")),
            "zero_intervention_equivalence": {
                task: bool(all((r.get("equivalence") or {}).get("passed")
                               for r in (records.get(state, {}).get("students") or {}).values()))
                for state, task in (("A", "gate"), ("B", "lure"))},
            "phases_decisions_sum_equals_used": bool(
                sum(int(row["decisions"]) for row in rows) == budget.used),
            "budget_reports_phase_sum_ok": bool(phase_sum_ok),
            "class_views": "18 and 17 reported; conclusions read on 17"},
        "budget": {"limit_decisions": int(budget.limit), "decisions_used": int(budget.used),
                   "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())},
                   "wall_clock_seconds": time.perf_counter() - started,
                   "real_engine_episodes": 0, "torch_threads": 1},
        "reproduction": reproduction,
        "stage_summaries": {"A": stage_summary(gate), "B": stage_summary(lure),
                            "C": {"status": backtest_record.get("status"),
                                  "degraded_roots_total": degraded,
                                  "inits": backtest_record.get("inits")}},
        "conclusion": {
            "stage_a_reproduced": same,
            "gate_reproduction": {i: v.get("measured") for i, v in
                                  (reproduction.get("per_init") or {}).items()},
            "lure_transfer": {
                "successes": gate_lure,
                "strict_gate": {i: bool(((lure.get("students", {}).get(i, {})
                                          .get("strict_gate")) or {})
                                        .get("passes_both_families")) for i in gate_lure},
                "inits_passing_both_families": passing,
                "two_of_three": (lure.get("gate") or {}).get(
                    "two_of_three_inits_pass_both_families")},
            "gate_regression": {"gate_students_successes": gate_gate,
                                "lure_students_on_gate": lure_on_gate,
                                "degraded_roots_total": degraded},
            "one_sentence": sentence}}
    write_json(out_path, curriculum)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "decisions_used": budget.used,
                          "wall_seconds": round(curriculum["budget"]["wall_clock_seconds"], 2),
                          "stage_a_reproduced": same, "lure_students": gate_lure,
                          "degraded_roots_total": degraded}, ensure_ascii=False, indent=1))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
