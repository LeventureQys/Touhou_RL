"""V900-02 batch b3 -- learner capacity: does a bigger or a longer-trained student lift the
"teacher is perfect, the student still only scores 3 or 4 of 12" ceiling?

The ceiling is on the learner: V900-01 BC closes gate/1 at 0/12, and V900-04 b1/b2 start from a
goal-free teacher that is already 12/12 on lure/1 yet three DAgger rounds still only reach 3-4/12.
V900-02 lifts gate to 12/8, 7/6, 11/11 but never passes @1, so README section 3 allows the larger
network; this batch promotes the learner and reads the closed loop, never the fit loss.

The frozen contract (arms, preregistered D1/D2 rule, expected references, V900-02/b2 baseline) is
``configs/v900/v900_02_b3_capacity.json`` and is reported as ``config_freeze``. D1
`optimisation_only`: base_long gate mean >= 11/12 in both families, no larger arm above it by >= 1.
D2 `capacity_also_binds`: wide256 gate mean above base_long by >= 2 in either family. The lure axis
is reported but excluded from the verdict -- the gap teacher argmaxes near-equal clearances (ties
35-45%) and jitters, so a 3-4/12 lure student beside a 12/12 teacher is a teacher-imitation fact,
not a capacity fact. Gate and lure are read separately.

Per (task, init) the DAgger pool is collected once with the ``base`` arm's student as behaviour
policy and all five arms refit on that identical pool, which keeps five arms inside the budget and
makes ``base`` reproduce the V900-02/b2 ``dagger_full_teacher@init`` pool exactly: 12/8, 7/6, 11/11
and the frozen weight digests are checked against the b2 artifact. Only ``base`` is fully on-policy.
``--carried-decisions`` books pilot runs into the same 120,000-decision ledger. Offline in the
in-repo arena: zero TH08 episodes, no engine, no asset, no network, one torch thread.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))

SCHEMA, ARM_SCHEMA, BATCH = "v900.capacity/1", "v900.capacity.arm/1", "V900-02/b3"
TOOL, OUT_DIR = "tools/rl/v900_capacity.py", REPO / ".tmp_v900_V900-02_b3"
ARENA_TOOL = REPO / "tools/rl/v900_dagger_arena.py"
CURRICULUM_TOOL = REPO / "tools/rl/v900_curriculum.py"
SMOKE_TOOL = REPO / "tools/rl/v900_state_smoke.py"
CONFIG_PATH = REPO / "configs/v900/v900_02_b3_capacity.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
FROZEN_B2 = REPO / CONFIG["frozen_baseline"]["path"]
TASKS, INITS, FAMILIES, DIFFICULTY = ("gate", "lure"), (0, 1, 2), ("train", "holdout"), 1
TRAIN_ROOTS, EVAL_ROOTS = tuple(range(9000, 9016)), tuple(range(9100, 9112))
ARMS = {arm: (tuple(spec["hidden"]), int(spec["updates_per_fit"]))
        for arm, spec in CONFIG["arms"].items()}
ARM_ORDER, CAPACITY_AXIS = tuple(CONFIG["arm_order"]), tuple(CONFIG["capacity_axis"])
LARGER_ARMS, PRIORITY_ARMS = tuple(CONFIG["larger_arms"]), tuple(CONFIG["priority_arms"])
TEACHERS, ZERO = CONFIG["teachers"], {"train": 0, "holdout": 0}
FIT_LR, FIT_BATCH = float(CONFIG["learner"]["lr"]), int(CONFIG["learner"]["batch"])
DAGGER_ROUNDS = int(CONFIG["learner"]["dagger_rounds"])
ROLLOUT_COUNTS = tuple(CONFIG["learner"]["rollout_root_counts"])
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 20000, 9004
TOTAL_DECISIONS = int(CONFIG["budget"]["limit_decisions"])
MERGED_ACTION, MAJORITY_FLOOR_REFERENCE, QUICK_RUN = 9, 0.6765, (20, 1)
NEAR_PERFECT = float(CONFIG["preregistration"]["D1_optimisation_only"]["near_perfect_mean"])
LARGER_GAIN = float(CONFIG["preregistration"]["D1_optimisation_only"]["larger_gain_tolerance"])
CAPACITY_EDGE = float(CONFIG["preregistration"]["D2_capacity_also_binds"]["capacity_edge"])
EXPECTED_REFERENCES = CONFIG["expected_references"]
FROZEN_EXPECTED = CONFIG["frozen_baseline"]["expected_successes"]
FROZEN_ROWS = CONFIG["frozen_baseline"]["dataset_rows"]
PREREGISTRATION = CONFIG["preregistration"]
# the config is the frozen contract: a mismatch is a contract break, not a tuning knob
CONFIG_FREEZE = {"matches": bool(tuple(CONFIG["arms"]) == ARM_ORDER
                                 and set(CAPACITY_AXIS) <= set(ARM_ORDER)
                                 and set(LARGER_ARMS) <= set(ARM_ORDER)
                                 and ARMS["base"] == ((64, 64), 600)
                                 and ARMS["base_long"] == ((64, 64), 2400)
                                 and int(CONFIG["learner"]["features"]) == 74
                                 and TOTAL_DECISIONS == 120000),
                 "arms": list(ARM_ORDER), "config": CONFIG_PATH.relative_to(REPO).as_posix()}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DAGGER = _load("v900_capacity_dagger", ARENA_TOOL)
CURRICULUM = _load("v900_capacity_curriculum", CURRICULUM_TOOL)
EPISODE_CAP = int(DAGGER.EPISODE_DECISION_CAP)
def load_smoke():
    try:
        return _load("v900_capacity_smoke", SMOKE_TOOL), None
    except Exception as error:  # pragma: no cover - defensive
        return None, f"{type(error).__name__}: {error}"
def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                    encoding="utf-8")
def build_model(features: int, hidden) -> nn.Sequential:
    """Linear/ReLU stack whose width and depth are the promotion axis."""
    layers, width = [], int(features)
    for size in hidden:
        layers.extend((nn.Linear(width, int(size)), nn.ReLU()))
        width = int(size)
    return nn.Sequential(*layers, nn.Linear(width, DAGGER.ACTIONS))
def fit(inputs: torch.Tensor, labels: torch.Tensor, *, hidden, seed: int, updates: int):
    """The frozen A-arm optimiser with the hidden sizes promoted to a parameter."""
    torch.manual_seed(int(seed))
    model = build_model(int(inputs.shape[1]), hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    generator = torch.Generator().manual_seed(int(seed))
    def metrics() -> dict:
        with torch.no_grad():
            logits = model(inputs)
            record = DAGGER.top1_view(logits, labels)
            record["loss"] = float(nn.functional.cross_entropy(logits, labels).item())
            return record
    before, started = metrics(), time.perf_counter()
    for _ in range(int(updates)):
        indices = torch.randint(len(labels), (min(FIT_BATCH, len(labels)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[indices]), labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    seconds, model, after = time.perf_counter() - started, model.eval(), metrics()
    recipe = {"features": int(inputs.shape[1]), "hidden": [int(h) for h in hidden], "lr": FIT_LR,
              "batch": int(min(FIT_BATCH, len(labels))), "optimizer": "Adam",
              "loss": "cross_entropy", "seed": int(seed), "updates": int(updates)}
    return model, {"recipe": recipe, "rows": int(len(labels)), "updates": int(updates),
                   "parameters": int(sum(p.numel() for p in model.parameters())),
                   "wall_clock_seconds": seconds, "before": before, "after": after,
                   "weights_sha256": DAGGER.model_digest(model)}
def teacher_label(task: str, view) -> int:
    if task == "gate":
        return int(DAGGER.geometry_full(view))
    return int(DAGGER.geometry_no_goal(DAGGER.NoGoalView(view)))
def student_rollout(task: str, model, roots, budget) -> dict:
    """One on-policy round for the shared pool; labels come from that task's teacher."""
    states, labels, tally = [], [], {"new_decisions": 0, "agree": 0}
    def on_decision(view, action, _tally=tally) -> None:
        states.append(DAGGER.encode_current(view))
        labels.append(label := teacher_label(task, view))
        _tally["agree"] += int(int(action) == label)
    episodes, policy = [], DAGGER.mlp_policy(model, "base")
    for root in roots:
        result = DAGGER.run_episode(root, "train", policy, budget=budget, on_decision=on_decision)
        tally["new_decisions"] += int(result["decisions"])
        episodes.append({k: result[k] for k in ("seed", "outcome", "frames", "decisions")})
    return {"states": (np.stack(states) if states else
                       np.zeros((0, DAGGER.FEATURES), dtype=np.float32)),
            "labels": np.asarray(labels, dtype=np.int64), "tally": tally, "episodes": episodes,
            "rollout_roots": [int(root) for root in roots]}
def panel(budget, phase: str, policy_for, roots) -> tuple[dict, str]:
    with budget.phases(phase):
        return DAGGER.safe_panel(policy_for, budget=budget, roots=roots, families=FAMILIES)
def reference_block(task: str, budget, roots) -> dict:
    """The five fixed policies, measured in this batch, on this task."""
    records, no_goal = {}, {}
    for name, policy_for in CURRICULUM.control_policies(DAGGER, INITS):
        cells, status = panel(budget, f"control:{task}:{name}", policy_for, roots)
        expected = EXPECTED_REFERENCES[task].get(name, ZERO)
        record = {"task": task, "policy": name, "status": status, "expected": expected,
                  "successes": {f: int(c["successes"]) for f, c in cells.items()},
                  "summary": DAGGER.summarise(cells) if cells else {},
                  "decisions": int(sum(c["decisions"] for c in cells.values())),
                  "matches_expected": {f: int(c["successes"]) for f, c in cells.items()} == expected}
        records[name], no_goal = record, (cells if name == "geometry_no_goal" else no_goal)
    return {"records": records, "no_goal_cells": no_goal}
def land_arm(out_dir: Path, arm: str, cell: dict) -> None:
    """Write ``<arm>.json`` the moment that arm's panel lands, and keep it monotone."""
    path = out_dir / f"{arm}.json"
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else
               {"schema": ARM_SCHEMA, "batch": BATCH, "arm": arm, "cells": {}, "status": "partial",
                "hidden": [int(h) for h in ARMS[arm][0]], "updates_per_fit": int(ARMS[arm][1]),
                "capacity_axis": list(CAPACITY_AXIS)})
    payload["cells"].setdefault(cell["task"], {})[str(cell["init"])] = cell
    payload["parameters"] = int(cell["fit"]["parameters"])
    payload["updates_total"] = int(cell["fit"]["updates_total"])
    cells = sum(len(task_cells) for task_cells in payload["cells"].values())
    payload["status"] = "complete" if cells == len(TASKS) * len(INITS) else "partial"
    write_json(path, payload)
def run_block(task: str, init: int, base: dict, budget, active, eval_roots, out_dir,
              quick: bool) -> dict:
    """Shared-pool DAgger for one (task, init): fit every arm, then panel and land each arm."""
    pool_states, pool_labels = base["states"], base["labels"]
    models, fits, digests = {}, {}, {}
    rounds = [[0, int(len(pool_labels)), 0, None]]
    def refit(phase: str) -> None:
        inputs, labels = torch.from_numpy(pool_states), torch.tensor(pool_labels)
        with budget.phases(phase):
            for arm in ARM_ORDER:
                models[arm], record = fit(
                    inputs, labels, hidden=ARMS[arm][0], seed=init,
                    updates=min(QUICK_RUN[0], ARMS[arm][1]) if quick else int(ARMS[arm][1]))
                fits.setdefault(arm, []).append(record)
                digests.setdefault(arm, []).append(record["weights_sha256"])
    refit(f"fit:{task}@{init}:r0")
    completed, requested = 0, QUICK_RUN[1] if quick else DAGGER_ROUNDS
    for index in range(1, int(requested) + 1):
        roots = CURRICULUM.rollout_roots(index, ROLLOUT_COUNTS, TRAIN_ROOTS)
        reserve = len(active) * len(FAMILIES) * len(eval_roots) * EPISODE_CAP
        if budget.remaining < reserve + len(roots) * EPISODE_CAP:
            break
        with budget.phases(f"rollout:{task}@{init}:r{index}"):
            try:
                collected = student_rollout(task, models["base"], roots, budget)
            except DAGGER.BudgetExceeded:
                break
        new = int(collected["tally"]["new_decisions"])
        if new == 0:
            break
        pool_states = np.concatenate((pool_states, collected["states"]), axis=0)
        pool_labels = np.concatenate((pool_labels, collected["labels"]), axis=0)
        rounds.append([index, int(len(pool_labels)), new, collected["tally"]["agree"] / new])
        refit(f"fit:{task}@{init}:r{index}")
        completed = index
    labels_view, outputs = DAGGER.label_view(pool_labels), {}
    for arm in active:
        cells, status = panel(budget, f"panel:{arm}:{task}@{init}",
                              lambda root, family, _m=models[arm]: DAGGER.mlp_policy(_m, "base"),
                              eval_roots)
        books, after = fits[arm], fits[arm][-1]["after"]
        cell = {"task": task, "init": int(init), "arm": arm, "scope": "full", "panel_status": status,
                "rounds_completed": completed + 1, "rounds_requested": requested + 1,
                "teacher": TEACHERS[task], "pool": {"rounds": rounds, "labels": labels_view,
                                                    "rows": int(len(pool_labels))},
                "fit": {"parameters": int(books[-1]["parameters"]), "loss": float(after["loss"]),
                        "rows": int(books[-1]["rows"]), "top1_18": float(after["top1_18"]),
                        "updates_per_fit": int(books[-1]["recipe"]["updates"]),
                        "updates_total": int(sum(b["updates"] for b in books)),
                        "fit_wall_clock_seconds": round(sum(b["wall_clock_seconds"]
                                                            for b in books), 4),
                        "top1_17": float(after["top1_17"]),
                        "majority_share_18": float(after["majority_share_18"]),
                        "majority_share_17": float(after["majority_share_17"]),
                        "net_gain_pp_17": float(after["net_gain_pp_17"]),
                        "before_top1_17": float(books[-1]["before"]["top1_17"]),
                        "weights_sha256_chain": digests[arm],
                        "weights_sha256": books[-1]["weights_sha256"]}}
        if cells and status == "ok":
            cell.update({"summary": DAGGER.summarise(cells), "decisions":
                         int(sum(c["decisions"] for c in cells.values())),
                         "successes": {f: int(c["successes"]) for f, c in cells.items()},
                         "strict_gate": CURRICULUM.strict_gate(
                             DAGGER, cells, base["reference_cells"], task=task, init=init,
                             label=arm)})
        land_arm(out_dir, arm, cell)
        outputs[arm] = cell
    return {"cells": outputs, "models": models, "completed": completed,
            "pool_rows": int(len(pool_labels))}


def capacity_verdict(table: dict, inits) -> dict:
    """Frozen D1/D2 dichotomy off the measured table, gate first; lure is reported, not judged."""
    def get(arm, task, init, family):
        value = (table.get(arm, {}).get(task, {}).get(str(init)) or {}).get(family)
        return None if value is None else int(value)
    series = {(task, family): {arm: [get(arm, task, init, family) for init in inits]
                               for arm in ARM_ORDER} for task in TASKS for family in FAMILIES}
    means = {key: {arm: (None if any(v is None for v in values)
                         else float(np.mean(values))) for arm, values in arms.items()}
             for key, arms in series.items()}
    def minus(key, left, right):
        values = means[key]
        return (None if values[left] is None or values[right] is None
                else values[left] - values[right])
    def axis(key):
        values = [means[key][arm] for arm in CAPACITY_AXIS]
        steps = [None if a is None or b is None else b - a for a, b in zip(values, values[1:])]
        known = None not in values
        return {"values": values, "steps": steps, "known": known,
                "non_decreasing": bool(known and all(s >= 0 for s in steps)),
                "strictly_increasing": bool(known and any(s > 0 for s in steps))}
    pairs = (("wide256", "base"), ("base_long", "base"), ("base_long", "wide256"),
             ("deep256", "base_long"))
    core = {f"{task}:{family}": {
        "mean_over_inits": means[(task, family)], "per_init": series[(task, family)],
        "axis": axis((task, family)),
        **{f"{left}_minus_{right}": minus((task, family), left, right) for left, right in pairs}}
        for task in TASKS for family in FAMILIES}
    gate = {f: core[f"gate:{f}"]["mean_over_inits"] for f in FAMILIES}
    long_perfect = {f: bool(gate[f]["base_long"] is not None
                            and gate[f]["base_long"] >= NEAR_PERFECT) for f in FAMILIES}
    no_gain = {f: bool(gate[f]["base_long"] is not None and all(
        gate[f][arm] is not None and gate[f][arm] <= gate[f]["base_long"] + LARGER_GAIN
        for arm in LARGER_ARMS)) for f in FAMILIES}
    edge = {f: bool(-(core[f"gate:{f}"]["base_long_minus_wide256"] or 0) >= CAPACITY_EDGE)
            for f in FAMILIES}
    reading = ("optimisation_only" if all(long_perfect.values()) and all(no_gain.values()) else
               "capacity_also_binds" if any(edge.values()) else "inconclusive")
    long_delta = {f: core[f"lure:{f}"]["base_long_minus_base"] for f in FAMILIES}
    flat = bool(reading == "inconclusive" and not any(
        core[k]["axis"]["strictly_increasing"] for k in core) and not any(
            (v or 0) > 0 for v in long_delta.values()))
    train, hold = core["gate:train"]["mean_over_inits"], core["gate:holdout"]["mean_over_inits"]
    delta = (core["gate:train"]["base_long_minus_wide256"],
             core["gate:holdout"]["base_long_minus_wide256"])
    lure_long = (core["lure:train"]["mean_over_inits"]["base_long"],
                 core["lure:holdout"]["mean_over_inits"]["base_long"])
    sentence = (f"判定 {reading}：gate 均值 base {train['base']}/{hold['base']}、base_long "
                f"{train['base_long']}/{hold['base_long']}、wide256 {train['wide256']}/"
                f"{hold['wide256']}（train/holdout），base_long−wide256 = {delta[0]}/{delta[1]}；"
                f"lure 均值 base_long {lure_long[0]}/{lure_long[1]}（只看相对变化，不进判定）。")
    return {"prediction": {k: CONFIG["preregistration"][k] for k in
                           ("D1_optimisation_only", "D2_capacity_also_binds",
                            "lure_read_separately")},
            "core_quantity": core, "reading": reading, "one_sentence": sentence,
            "criteria": {"base_long_gate_near_perfect": long_perfect,
                         "no_larger_arm_gains_on_gate": no_gain, "capacity_edge_on_gate": edge,
                         "lure_monotone_inits": [init for init in inits if all(
                             core[f"lure:{f}"]["axis"]["non_decreasing"] for f in FAMILIES)],
                         "lure_axis_is_not_a_verdict_input": True,
                         "flat_axis_no_arm_moves": flat},
            "rule": (f"D1 needs base_long gate mean >= {NEAR_PERFECT}/12 in both families and no "
                     f"larger arm above it by >= {LARGER_GAIN}; D2 needs wide256 above base_long by "
                     f">= {CAPACITY_EDGE} in either family; otherwise inconclusive")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="path of the machine-readable JSON")
    parser.add_argument("--max-decisions", type=int, default=TOTAL_DECISIONS,
                        help="batch total, including everything booked by --carried-decisions")
    parser.add_argument("--carried-decisions", type=int, default=0,
                        help="decisions already spent by pilots of this batch; booked, not re-spent")
    parser.add_argument("--quick", action="store_true", help="tiny plumbing run for tests")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()
    inits = (0,) if args.quick else INITS
    out_path, out_dir = Path(args.out), Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    train_roots = TRAIN_ROOTS[:2] if args.quick else TRAIN_ROOTS
    eval_roots = EVAL_ROOTS[:2] if args.quick else EVAL_ROOTS
    carried, ceiling = max(0, int(args.carried_decisions)), int(args.max_decisions)
    smoke, smoke_error = load_smoke()
    budget = DAGGER.Budget(max(0, ceiling - carried))
    skipped, done = [], []
    def note(phase: str) -> None:
        if not args.quiet:
            print(f"[{BATCH}] {phase} decisions={budget.used} carried={carried} "
                  f"remaining={budget.remaining}", flush=True)
    def scoped(task: str, function, *params):
        previous = DAGGER.TASK_NAME
        DAGGER.TASK_NAME = task
        try:
            return function(*params)
        finally:
            DAGGER.TASK_NAME = previous
    base = {}
    for task in TASKS:
        # the frozen V900-04 b1 collection: geometry_action on the training roots + encoder parity
        states, labels, rollouts, parity = scoped(
            task, CURRICULUM.collect_base, DAGGER, smoke, task, budget,
            {"train_roots": train_roots})
        base[task] = {"states": states, "labels": labels, "parity": parity,
                      "rollouts": rollouts, "labels_view": DAGGER.label_view(labels)}
    note("base_datasets")
    references = {task: scoped(task, reference_block, task, budget, eval_roots) for task in TASKS}
    note("references")
    records = {arm: {task: {} for task in TASKS} for arm in ARM_ORDER}
    probe_models = {}
    rollout_cost = len(train_roots) * EPISODE_CAP
    floors = {count: len(FAMILIES) * len(eval_roots) * EPISODE_CAP * count + rollout_cost
              for count in (len(PRIORITY_ARMS), len(ARM_ORDER))}
    for init in inits:
        for task in TASKS:
            if budget.remaining < floors[len(PRIORITY_ARMS)]:
                skipped.append(f"{task}@{init}")
                continue
            active = ARM_ORDER if budget.remaining >= floors[len(ARM_ORDER)] else PRIORITY_ARMS
            try:
                outcome = scoped(task, run_block, task, init,
                                 {**base[task], "reference_cells":
                                  references[task]["no_goal_cells"]},
                                 budget, active, eval_roots, out_dir, args.quick)
            except DAGGER.BudgetExceeded:
                skipped.append(f"{task}@{init}:budget")
                continue
            for arm in active:
                records[arm][task][str(init)] = outcome["cells"][arm]
            probe_models.setdefault(task, outcome["models"])
            done.append(f"{task}@{init}")
            note(f"block:{task}@{init}")
    equivalence = {}
    for task in TASKS:
        equivalence[task] = ({"status": "skipped: no student"} if task not in probe_models else
                             scoped(task, CURRICULUM.equivalence_probe, DAGGER, task, budget,
                                    (train_roots[0],),
                                    (("geometry_no_goal", lambda view: DAGGER.geometry_no_goal(
                                        DAGGER.NoGoalView(view))),
                                     ("student", DAGGER.mlp_policy(probe_models[task]["base"],
                                                                   "base")))))
    note("equivalence")
    cell_of = lambda arm, task, init: (((records.get(arm) or {}).get(task) or {})
                                       .get(str(init)) or {})  # noqa: E731
    table = {arm: {task: {str(init): dict(cell_of(arm, task, init).get("successes") or {})
                          for init in inits} for task in TASKS} for arm in ARM_ORDER}
    rollup = {arm: {task: {"per_init": {
        str(init): bool((cell_of(arm, task, init).get("strict_gate") or {})
                        .get("passes_both_families")) for init in inits}} for task in TASKS}
              for arm in ARM_ORDER}
    for arm in ARM_ORDER:
        for task in TASKS:
            passing = sorted(int(k) for k, ok in rollup[arm][task]["per_init"].items() if ok)
            rollup[arm][task].update(inits_passing_both_families=passing,
                                     denominator_inits=len(inits),
                                     two_of_three=bool(len(passing) >= 2))
    landed = any(table.get(arm, {}).get(task, {}).get(str(init)) for arm in ARM_ORDER
                 for task in TASKS for init in inits)
    verdict = capacity_verdict(table, inits) if landed else {"reading": "no_data"}
    try:
        frozen = json.loads(FROZEN_B2.read_text(encoding="utf-8"))
    except Exception:  # pragma: no cover - evidence missing
        frozen = {}
    reproduction = {"reference": FROZEN_B2.relative_to(REPO).as_posix(),
                    "reference_batch": frozen.get("batch"), "per_init": {}}
    for init in inits:
        cell = cell_of("base", "gate", init)
        measured, expected = dict(cell.get("successes") or {}), FROZEN_EXPECTED.get(str(init))
        digests = (cell.get("fit") or {}).get("weights_sha256_chain") or []
        frozen_arm = (frozen.get("arms") or {}).get(f"dagger_full_teacher@{init}") or {}
        frozen_digests = [str((i.get("fit") or {}).get("weights_sha256"))
                          for i in frozen_arm.get("rounds") or []]
        reproduction["per_init"][str(init)] = {
            "expected_successes": expected, "measured_successes": measured,
            "matches_expected": bool(expected is not None and measured == expected),
            "frozen_rows": FROZEN_ROWS.get(str(init)), "measured_digests": digests,
            "measured_rows": [r[1] for r in (cell.get("pool") or {}).get("rounds") or []],
            "frozen_digests": frozen_digests,
            "digests_match": bool(digests and frozen_digests == digests)}
    reproduction["base_reproduced"] = bool(reproduction["per_init"] and all(
        i["matches_expected"] and i["digests_match"] for i in reproduction["per_init"].values()))
    rows, phase_sum_ok = budget.report_phases()
    encoder = {task: base[task]["parity"] for task in base}
    arms = {arm: {"hidden": [int(h) for h in ARMS[arm][0]], "updates_per_fit": int(ARMS[arm][1]),
                  "updates_total": int(ARMS[arm][1]) * (DAGGER_ROUNDS + 1),
                  "parameters": next((c["fit"]["parameters"] for task in TASKS
                                      for c in records[arm][task].values()), None),
                  "cells": records[arm]} for arm in ARM_ORDER}
    hard = {"config_freeze_matches": bool(CONFIG_FREEZE["matches"]),
            "encoder_elementwise_equal": bool(encoder and all(
                row["array_equal"] and row["max_abs_diff"] == 0.0 for row in encoder.values())),
            "base_reproduced": bool(reproduction["base_reproduced"]),
            "zero_intervention_equivalence": {t: bool((equivalence.get(t) or {}).get("passed"))
                                              for t in TASKS},
            "phases_decisions_sum_equals_used": bool(
                sum(int(row["decisions"]) for row in rows) == budget.used),
            "budget_reports_phase_sum_ok": bool(phase_sum_ok),
            "cumulative_decisions_within_limit": bool(carried + budget.used <= ceiling),
            "reference_values_match_prior_batches": {
                t: {n: r["matches_expected"] for n, r in references[t]["records"].items()}
                for t in references},
            "optimiser_equivalence": "asserted by tests/test_v900_capacity.py at 2x64",
            "real_engine_episodes": 0}
    capacity = {
        "schema": SCHEMA, "batch": BATCH, "tool": TOOL, "preregistration": PREREGISTRATION,
        "config_freeze": CONFIG_FREEZE, "arms": arms, "table": table,
        "design": {k: CONFIG[k] for k in ("arms", "arm_order", "tasks", "teachers", "learner",
                                          "panel", "capacity_axis", "budget", "class_views")},
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "phases": rows,
        "verdict": verdict, "reproduction": reproduction, "hard_conditions": hard,
        "host": {"platform": platform.platform(), "python": platform.python_version(),
                 "torch": torch.__version__, "numpy": np.__version__, "torch_threads": 1},
        "references": {t: references[t]["records"] for t in references},
        "run": {"inits": [int(i) for i in inits], "eval_roots": [int(r) for r in eval_roots],
                "train_roots": [int(r) for r in train_roots], "difficulty": DIFFICULTY},
        "encoder": encoder, "encoder_error": smoke_error, "equivalence": equivalence,
        "base_datasets": {t: base[t]["labels_view"] for t in base}, "strict_gate_rollup": rollup,
        "blocks_done": done, "blocks_skipped_for_budget": skipped,
        "class_views": {"views": [18, 17], "conclusion_uses": 17, "merged_action": MERGED_ACTION},
        "budget": {"limit_decisions": ceiling, "carried_decisions": carried,
                   "decisions_used": int(budget.used), "episodes": int(budget.episodes),
                   "cumulative_decisions": int(carried + budget.used),
                   "decisions_remaining": int(budget.remaining),
                   "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())},
                   "wall_clock_seconds": round(time.perf_counter() - started, 3),
                   "cpu_limit_minutes": 90, "real_engine_episodes": 0, "torch_threads": 1},
        "conclusion": {"reading": verdict.get("reading"), "base_reproduced":
                       reproduction["base_reproduced"], "one_sentence": verdict.get(
                           "one_sentence", "no closed-loop cell landed")},
        "status": "complete" if all(len(records[arm][task]) == len(inits)
                                    for arm in ARM_ORDER for task in TASKS) else "partial"}
    write_json(out_path, capacity)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "status": capacity["status"], "table": table,
                          "decisions_used": budget.used, "carried": carried,
                          "wall_seconds": capacity["budget"]["wall_clock_seconds"],
                          "reading": verdict.get("reading"),
                          "base_reproduced": reproduction["base_reproduced"]},
                         ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
