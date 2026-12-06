"""V900-02 b4 -- can the mixed gate+lure pool and width 256 be stacked on gate/1?

b2 (V900-04) reached gate 12/12 with the mixed pool at [64,64]/2400; b3 (V900-02) reached 10.33 holdout with width
256 on the single-task pool.  Frozen arms: ``mixed_base_2400`` (anchor), ``single_wide256_2400`` (width ingredient),
``mixed_wide256_600`` (compute control) and ``mixed_wide256_2400`` (combination under test); 3 initialisations each,
closed loop on gate/1 and lure/1 over the frozen panel 9100-9111 x {train, holdout}.  Rollouts are shared: the mixed
chain is driven by ``mixed_base_2400`` and fans out to the other two mixed arms; the gate-only chain is driven by
``single_wide256_2400``.  Offline in the in-repo arena only: zero real TH08 episodes, no asset, no network, one torch
thread.  Pilot and final runs book into one ledger, so the 120,000-decision ceiling covers the batch, not a run.
"""
from __future__ import annotations
import argparse, contextlib, importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))
SCHEMA, BATCH, TOOL = "v900.mixed_width/1", "V900-02/b4", "tools/rl/v900_mixed_width.py"
CONFIG_PATH = REPO / "configs/v900/v900_02b4_mixed_width.json"
FROZEN_B2 = REPO / ".tmp_v900_V900-04_b2/stage_rehearsal_updates_diagnostic.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
ARM_SPEC = {a: (str(s["pool"]), tuple(int(h) for h in s["hidden"]), int(s["updates_per_fit"])) for a, s in CONFIG["arms"].items()}
EXPECTED_ARM_SPEC = {"mixed_base_2400": ("mixed", (64, 64), 2400), "single_wide256_2400": ("single_gate", (256, 256), 2400), "mixed_wide256_600": ("mixed", (256, 256), 600), "mixed_wide256_2400": ("mixed", (256, 256), 2400)}
ARM_ORDER, PRIORITY_ARMS = tuple(CONFIG["arm_order"]), tuple(CONFIG["priority_arms"])
POOL_DRIVER = {str(k): str(v) for k, v in CONFIG["pool_driver"].items()}
MIXED_GATE_ROOTS = int(CONFIG["mixed_pool"]["gate_roots_per_round"])
MIXED_LURE_ROOTS = int(CONFIG["mixed_pool"]["lure_roots_per_round"])
TASKS, FAMILIES, INITS, DIFFICULTY = ("gate", "lure"), ("train", "holdout"), (0, 1, 2), 1
TRAIN_ROOTS, EVAL_ROOTS = tuple(range(9000, 9016)), tuple(range(9100, 9112))
FEATURES, FIT_LR, FIT_BATCH = int(CONFIG["learner"]["features"]), float(CONFIG["learner"]["lr"]), int(CONFIG["learner"]["batch"])
DAGGER_ROUNDS = int(CONFIG["learner"]["dagger_rounds"])
ROLLOUT_COUNTS = tuple(int(v) for v in CONFIG["learner"]["rollout_root_counts"])
MERGE, TOTAL_DECISIONS, CPU_MINUTES = int(CONFIG["class_views"]["merged_action"]), int(CONFIG["budget"]["limit_decisions"]), int(CONFIG["budget"]["limit_cpu_minutes"])
EXPECTED_REFERENCES, PREREGISTRATION = CONFIG["expected_references"], CONFIG["preregistration"]
FROZEN_B2_SPEC = CONFIG["frozen_b2_diagnostic"]
CONFIG_FREEZE = {"matches": bool(
    ARM_SPEC == EXPECTED_ARM_SPEC and ARM_ORDER == tuple(EXPECTED_ARM_SPEC)
    and PRIORITY_ARMS == ("mixed_base_2400", "mixed_wide256_2400")
    and POOL_DRIVER == {"mixed": "mixed_base_2400", "single_gate": "single_wide256_2400"}
    and (MIXED_GATE_ROOTS, MIXED_LURE_ROOTS) == (6, 6)
    and (TRAIN_ROOTS, EVAL_ROOTS) == (tuple(range(9000, 9016)), tuple(range(9100, 9112)))
    and (FEATURES, FIT_LR, FIT_BATCH, DAGGER_ROUNDS, ROLLOUT_COUNTS) == (74, .003, 128, 3, (16, 16, 8))
    and INITS == (0, 1, 2) and TOTAL_DECISIONS == 120000),
    "arms": {a: {"pool": p, "hidden": list(h), "updates_per_fit": u} for a, (p, h, u) in ARM_SPEC.items()},
    "teachers": CONFIG["teachers"], "pool_sharing": CONFIG["pool_sharing"], "panel": CONFIG["panel"],
    "config_path": CONFIG_PATH.relative_to(REPO).as_posix()}


def _load(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DAGGER = _load("v900_mixed_width_dagger", REPO / "tools/rl/v900_dagger_arena.py")
CURRICULUM = _load("v900_mixed_width_curriculum", REPO / "tools/rl/v900_curriculum.py")
try:
    SMOKE, SMOKE_ERROR = _load("v900_mixed_width_smoke", REPO / "tools/rl/v900_state_smoke.py"), None
except Exception as error:  # pragma: no cover - the parity reference is optional by design
    SMOKE, SMOKE_ERROR = None, f"{type(error).__name__}: {error}"
ACTIONS, EPISODE_CAP = int(DAGGER.ACTIONS), int(DAGGER.EPISODE_DECISION_CAP)
ARM_PANEL_WORST = 2 * len(FAMILIES) * len(EVAL_ROOTS) * EPISODE_CAP


def fit(inputs: torch.Tensor, labels: torch.Tensor, *, hidden, seed: int, updates: int):
    """Adam lr 3e-3, batch 128, cross entropy; only width and update count vary."""
    torch.manual_seed(int(seed))
    layers, width = [], int(inputs.shape[1])
    for size in hidden:
        layers.extend((nn.Linear(width, int(size)), nn.ReLU()))
        width = int(size)
    model = nn.Sequential(*layers, nn.Linear(width, ACTIONS))
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    generator = torch.Generator().manual_seed(int(seed))

    def metrics() -> dict:
        with torch.no_grad():
            record = DAGGER.top1_view(model(inputs), labels)
            record["loss"] = float(nn.functional.cross_entropy(model(inputs), labels).item())
            return record

    before, started = metrics(), time.perf_counter()
    for _ in range(int(updates)):
        indices = torch.randint(len(labels), (min(FIT_BATCH, len(labels)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[indices]), labels[indices])
        optimizer.zero_grad(set_to_none=True), loss.backward(), optimizer.step()
    seconds, model, after = time.perf_counter() - started, model.eval(), metrics()
    return model, {"hidden": [int(h) for h in hidden], "rows": int(len(labels)), "updates": int(updates),
                   "parameters": int(sum(p.numel() for p in model.parameters())),
                   "wall_clock_seconds": seconds, "before": before, "after": after,
                   "weights_sha256": DAGGER.model_digest(model)}


def teacher_action(task: str, arena) -> int:
    if task == "lure":
        return int(DAGGER.geometry_no_goal(DAGGER.NoGoalView(arena)))
    return int(DAGGER.geometry_full(arena))


@contextlib.contextmanager
def task_scope(name: str):
    previous, DAGGER.TASK_NAME = DAGGER.TASK_NAME, name
    try:
        yield
    finally:
        DAGGER.TASK_NAME = previous


def check_parity(arena, state, parity: dict) -> None:
    """Element-wise comparison against the frozen smoke encoder, on every visited state."""
    if SMOKE is None:
        return
    reference = SMOKE.encode(arena)
    parity["states_checked"] += 1
    equal = reference.shape == state.shape and np.array_equal(reference, state)
    parity["array_equal"] = bool(parity["array_equal"] and equal)
    if not equal:
        gap = float(np.max(np.abs(reference.astype(np.float64) - state.astype(np.float64))))
        parity["max_abs_diff"] = max(parity["max_abs_diff"] or 0.0, gap)


def run_roots(task: str, policy, roots, budget, phase: str, parity: dict, label_fn) -> dict:
    """States before each step, that task's teacher label, and the student agreement rate."""
    states, labels, agreement = [], [], 0
    with task_scope(task), budget.phases(phase):
        for root in roots:
            def on_decision(arena, action):
                nonlocal agreement
                state = DAGGER.encode_current(arena)
                label = int(label_fn(arena))
                states.append(state), labels.append(label)
                agreement += int(int(action) == label)
                check_parity(arena, state, parity)
            DAGGER.run_episode(root, "train", policy, budget=budget, on_decision=on_decision)
    decisions = len(labels)
    return {"task": task, "roots": [int(r) for r in roots], "decisions": decisions,
            "agreement": (agreement / decisions) if decisions else None,
            "states": (np.stack(states) if states else np.zeros((0, FEATURES), np.float32)),
            "labels": np.asarray(labels, dtype=np.int64)}


def collect_demos(task: str, roots, budget, parity: dict) -> dict:
    label_fn = lambda arena, t=task: teacher_action(t, arena)  # noqa: E731
    return run_roots(task, label_fn, roots, budget, f"collect:{task}", parity, label_fn)


def student_rollout(model, task: str, roots, budget, phase: str, parity: dict) -> dict:
    return run_roots(task, DAGGER.mlp_policy(model, "base"), roots, budget, phase, parity,
                     lambda arena, t=task: teacher_action(t, arena))


def tensors(states: np.ndarray, labels: np.ndarray):
    return (torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32)),
            torch.tensor(np.ascontiguousarray(labels, dtype=np.int64)))


def dagger_chain(pool: str, tasks, init: int, base: dict, budget, parity: dict, train_roots,
                 rounds: int, quick: bool) -> dict:
    """One on-policy chain; ``pools[k]`` is the shared state/label snapshot after fit ``k``."""
    _pool, hidden, updates = ARM_SPEC[POOL_DRIVER[pool]]
    datasets = {t: {"states": base[t]["states"].copy(), "labels": base[t]["labels"].copy()} for t in tasks}
    build = lambda: (np.concatenate([datasets[t]["states"] for t in tasks], axis=0),
                     np.concatenate([datasets[t]["labels"] for t in tasks]))  # noqa: E731
    counts = lambda: {t: int(len(datasets[t]["labels"])) for t in tasks}  # noqa: E731
    effective = min(20, updates) if quick else updates
    states, labels = build()
    model, record = fit(*tensors(states, labels), hidden=hidden, seed=init, updates=effective)
    pools = [{"round": 0, "rows": int(len(labels)), "counts": counts(), "states": states, "labels": labels}]
    fits, rollouts = [record], [None]
    for index in range(1, rounds + 1):
        collected = {}
        for task in tasks:
            wanted = MIXED_LURE_ROOTS if task == "lure" else MIXED_GATE_ROOTS
            counts_for = tuple(wanted for _ in ROLLOUT_COUNTS) if pool == "mixed" else ROLLOUT_COUNTS
            batch = student_rollout(model, task, CURRICULUM.rollout_roots(index, counts_for, train_roots),
                                    budget, f"rollout:{pool}@{init}:r{index}:{task}", parity)
            datasets[task]["states"] = np.concatenate((datasets[task]["states"], batch["states"]))
            datasets[task]["labels"] = np.concatenate((datasets[task]["labels"], batch["labels"]))
            collected[task] = {k: batch[k] for k in ("decisions", "agreement")}
        states, labels = build()
        model, record = fit(*tensors(states, labels), hidden=hidden, seed=init, updates=effective)
        pools.append({"round": index, "rows": int(len(labels)), "counts": counts(), "states": states, "labels": labels})
        fits.append(record)
        rollouts.append(collected)
    mixture = [{"round": int(p["round"]), "rows": int(p["rows"]), "gate_rows": int(p["counts"].get("gate", 0)),
                "lure_rows": int(p["counts"].get("lure", 0)),
                "gate_share": (p["counts"].get("gate", 0) / p["rows"]) if p["rows"] else None,
                "lure_share": (p["counts"].get("lure", 0) / p["rows"]) if p["rows"] else None,
                "new_decisions": {t: int(v["decisions"]) for t, v in (rollout or {}).items()}}
               for p, rollout in zip(pools, rollouts)]
    return {"pool": pool, "driver": POOL_DRIVER[pool], "pools": pools, "fits": fits, "rollouts": rollouts,
            "model": model, "rounds": rounds + 1, "mixture": mixture, "updates_per_fit": effective}


def view17(cell: dict) -> dict:
    """18-class histogram collapsed onto the 17-class view (action 9 merges into 0)."""
    histogram = np.asarray(cell["action_histogram"], dtype=np.int64)
    merged = histogram.copy()
    merged[0] += merged[MERGE]
    merged[MERGE] = 0
    decisions = int(histogram.sum())
    return {"dominant_action_17": int(merged.argmax()), "dominant_share_17": float(merged.max() / decisions) if decisions else 0.0,
            "zero_nine_share_18": float((histogram[0] + histogram[MERGE]) / decisions) if decisions else 0.0}


def panel(task: str, model, arm: str, init: int, budget, roots) -> tuple[dict, str]:
    policy = DAGGER.mlp_policy(model, "base")
    with task_scope(task), budget.phases(f"panel:{task}:{arm}@{init}"):
        return DAGGER.safe_panel(lambda root, family: policy, budget=budget, roots=roots, families=FAMILIES)


def arm_cell(arm: str, init: int, task: str, cells: dict, status: str, fits: list, model,
             reference: dict, chain: dict) -> dict:
    """One arm x init x task: closed loop, strict gate, 18/17 views, fit accounting."""
    last, views = fits[-1], {f: view17(c) for f, c in cells.items()}
    cell = {"arm": arm, "init": int(init), "task": task, "status": status, "pool": ARM_SPEC[arm][0],
            "hidden": list(ARM_SPEC[arm][1]), "updates_per_fit": int(ARM_SPEC[arm][2]),
            "driver": bool(POOL_DRIVER[ARM_SPEC[arm][0]] == arm),
            "updates_total": int(sum(row["updates"] for row in fits)), "parameters": int(last["parameters"]),
            "pool_rows": [int(r["rows"]) for r in chain["pools"]], "pool_mixture": chain["mixture"],
            "fit_wall_clock_seconds": round(float(sum(r["wall_clock_seconds"] for r in fits)), 4),
            "fit": {"top1_18": float(last["after"]["top1_18"]), "top1_17": float(last["after"]["top1_17"]),
                    "loss": float(last["after"]["loss"]), "rows": int(last["rows"]),
                    "net_gain_pp_17": float(last["after"]["net_gain_pp_17"]),
                    "before_top1_17": float(last["before"]["top1_17"]),
                    "weights_sha256_chain": [str(r["weights_sha256"]) for r in fits]},
            "model_digest": DAGGER.model_digest(model)}
    if not cells or status != "ok":
        cell.update({"successes": None, "strict_gate": {"status": "no_panel"}, "strict_gate_practical": {"status": "no_panel"}})
        return cell
    cell.update({
        "successes": {f: int(c["successes"]) for f, c in cells.items()},
        "mean_frames": {f: round(float(c["mean_frames"]), 3) for f, c in cells.items()},
        "median_frames": {f: round(float(c["median_frames"]), 3) for f, c in cells.items()},
        "dominant": {f: {"action_18": int(c["dominant_action"]), "share_18": round(float(c["dominant_share"]), 4),
                         "action_17": views[f]["dominant_action_17"], "share_17": round(views[f]["dominant_share_17"], 4),
                         "zero_nine_share_18": round(views[f]["zero_nine_share_18"], 4)} for f, c in cells.items()},
        "decisions": int(sum(c["decisions"] for c in cells.values())),
        "strict_gate": CURRICULUM.strict_gate(DAGGER, cells, reference["no_goal_cells"], task=task, init=init, label=arm),
        "strict_gate_practical": CURRICULUM.strict_gate(DAGGER, cells, reference["geometry_full_cells"],
                                                        task=task, init=init, label=f"{arm}:vs_full")})
    return cell


def reference_block(task: str, budget, roots) -> dict:
    """The five fixed policies for this task, plus the two reference cell sets."""
    records, no_goal, full, comparable = {}, {}, {}, [int(r) for r in roots] == list(EVAL_ROOTS)
    for name, policy_for in CURRICULUM.control_policies(DAGGER, INITS):
        with task_scope(task), budget.phases(f"control:{task}:{name}"):
            cells, status = DAGGER.safe_panel(policy_for, budget=budget, roots=roots, families=FAMILIES)
        expected, measured = EXPECTED_REFERENCES[task].get(name), {f: int(c["successes"]) for f, c in cells.items()}
        records[name] = {"task": task, "policy": name, "status": status, "expected": expected, "successes": measured,
                         "comparable": comparable, "matches_expected": (bool(measured == expected) if comparable else None)}
        no_goal, full = (cells if name == "geometry_no_goal" else no_goal), (cells if name == "geometry_full" else full)
    return {"records": records, "no_goal_cells": no_goal, "geometry_full_cells": full}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
def land_arm(out_dir: Path, arm: str, cell: dict) -> None:
    """Write ``<arm>.json`` the moment that arm lands, keeping earlier cells (incremental)."""
    path = out_dir / f"{arm}.json"
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else
               {"schema": "v900.mixed_width.arm/1", "batch": BATCH, "arm": arm, "pool": ARM_SPEC[arm][0],
                "hidden": list(ARM_SPEC[arm][1]), "updates_per_fit": int(ARM_SPEC[arm][2]),
                "cells": {}, "status": "partial"})
    payload["cells"].setdefault(cell["task"], {})[str(cell["init"])] = cell
    landed = sum(len(cells) for cells in payload["cells"].values())
    payload["status"] = "complete" if landed == len(TASKS) * len(INITS) else "partial"
    payload["parameters"], payload["updates_total"] = cell["parameters"], cell["updates_total"]
    write_json(path, payload)


def pearson(xs, ys) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    x, y = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    return None if x.std() == 0.0 or y.std() == 0.0 else float(np.corrcoef(x, y)[0, 1])


def decoupling(records: dict, arms, inits) -> dict:
    """Fit top1 side by side with closed-loop successes, plus Pearson: the decoupling re-test."""
    rows = []
    for arm in arms:
        for init in inits:
            gate = records[arm]["gate"].get(str(init)) or {}
            if not gate.get("successes"):
                continue
            lure = (records[arm]["lure"].get(str(init)) or {}).get("successes") or {}
            rows.append({"arm": arm, "init": int(init), "pool": ARM_SPEC[arm][0], "hidden": list(ARM_SPEC[arm][1]),
                         "updates_per_fit": ARM_SPEC[arm][2], "top1_18": float(gate["fit"]["top1_18"]),
                         "top1_17": float(gate["fit"]["top1_17"]), "gate_train": int(gate["successes"].get("train") or 0),
                         "gate_holdout": int(gate["successes"].get("holdout") or 0),
                         "lure_train": int(lure.get("train") or 0), "lure_holdout": int(lure.get("holdout") or 0)})
    output = {"rows": rows}
    for family in FAMILIES:
        for key in ("top1_17", "top1_18"):
            output[f"pearson_{key}_vs_gate_{family}"] = pearson([r[key] for r in rows], [r[f"gate_{family}"] for r in rows])
    return output


def stacking_verdict(table: dict, inits) -> dict:
    """Frozen P1/P2 rule, gate holdout first; lure is reported, not judged."""
    def mean(arm, task, family):
        values = [table.get(arm, {}).get(task, {}).get(str(i), {}).get(family) for i in inits]
        available = [v for v in values if v is not None]
        return float(np.mean(available)) if len(available) == len(inits) else None

    series = lambda arm, task: {f: mean(arm, task, f) for f in FAMILIES}  # noqa: E731
    sums = {arm: series(arm, "gate") for arm in ARM_ORDER}
    combined, base = sums["mixed_wide256_2400"]["holdout"], sums["mixed_base_2400"]["holdout"]
    single, margin = sums["single_wide256_2400"]["holdout"], float(PREREGISTRATION["margin_beyond_stronger"])
    known = all(v is not None for v in (combined, base, single))
    best = max(base, single) if known else None
    reading = ("incomplete" if not known else "stacking_beyond_stronger" if combined >= best + margin
               else "stacking_at_least_equal" if combined >= best else "no_stacking_collinear")
    perfect = sorted(i for i in inits if table.get("mixed_wide256_2400", {}).get("gate", {}).get(str(i), {}).get("holdout") == 12)
    sentence = (f"核定量：混合池 × 宽度 256 的 gate holdout 均值 {combined}，两个成分臂 mixed_base_2400 {base}、"
                f"single_wide256_2400 {single} → {reading}；holdout 12/12 的初始化 {perfect}/{len(inits)}。") if known else \
               "核定量缺失：至少一个成分臂没有落地面板，无法判定叠加。"
    return {"gate_means": sums, "lure_means": {arm: series(arm, "lure") for arm in ARM_ORDER}, "reading": reading,
            "best_ingredient_holdout": best, "margin_beyond_stronger": margin, "holdout_perfect_inits": perfect,
            "holdout_perfect_count": len(perfect), "target_hit": bool(len(perfect) == len(inits)),
            "train_saturated": bool(all((sums[a]["train"] or 0) >= 10.0 for a in ARM_ORDER)), "one_sentence": sentence}


def b2_reproduction(records: dict, comparable: bool) -> dict:
    """Is mixed_base_2400 a bitwise reproduction of the frozen b2 diagnostic arm?"""
    output = {"reference": FROZEN_B2.relative_to(REPO).as_posix(), "comparable": comparable, "per_init": {}}
    try:
        frozen = json.loads(FROZEN_B2.read_text(encoding="utf-8"))
    except Exception as error:  # pragma: no cover - evidence missing
        return {"status": f"unreadable: {type(error).__name__}", "per_init": {}, "reproduced": False}
    for init, expected in FROZEN_B2_SPEC["expected_rows"].items():
        cell = (records.get("mixed_base_2400", {}).get("gate") or {}).get(init) or {}
        frozen_init = (frozen.get("per_init") or {}).get(init) or {}
        history = (frozen_init.get("stage") or {}).get("history") or []
        digests, frozen_rows = (cell.get("fit") or {}).get("weights_sha256_chain") or [], [int(r["rows"]) for r in history]
        frozen_digests = [str((r.get("fit") or {}).get("weights_sha256")) for r in history]
        output["per_init"][init] = {
            "expected_rows": expected, "measured_rows": cell.get("pool_rows"), "frozen_rows": frozen_rows,
            "rows_match": bool(cell.get("pool_rows") == frozen_rows), "digests_match": bool(digests and digests == frozen_digests),
            "frozen_closed_loop": {"gate": (frozen_init.get("gate") or {}).get("successes"),
                                   "lure": (frozen_init.get("lure") or {}).get("successes")},
            "measured_closed_loop": {"gate": cell.get("successes"),
                                     "lure": (records.get("mixed_base_2400", {}).get("lure") or {}).get(init, {}).get("successes")}}
    output["reproduced"] = bool(comparable and output["per_init"] and all(
        row["digests_match"] and row["rows_match"] for row in output["per_init"].values()))
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, spec in {"--out": {"required": True}, "--max-decisions": {"type": int, "default": TOTAL_DECISIONS},
                       "--carried-decisions": {"type": int, "default": 0}, "--ledger": {"default": None},
                       "--stage": {"default": "main"}, "--inits": {"default": None}}.items():
        parser.add_argument(flag, **spec)
    parser.add_argument("--quick", action="store_true"), parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()
    out_path, out_dir = Path(args.out), Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger) if args.ledger else out_dir / "ledger.json"
    inits = (0,) if args.quick else tuple(int(p) for p in (args.inits or "0,1,2").split(",") if p.strip())
    rounds, arms = (1 if args.quick else DAGGER_ROUNDS), (PRIORITY_ARMS if args.quick else ARM_ORDER)
    train_roots, eval_roots = (TRAIN_ROOTS[:2] if args.quick else TRAIN_ROOTS), (EVAL_ROOTS[:2] if args.quick else EVAL_ROOTS)
    prior = (json.loads(ledger_path.read_text(encoding="utf-8")).get("entries") or [] if ledger_path.exists() else [])
    carried = int(sum(int(e.get("decisions") or 0) for e in prior)) + max(0, int(args.carried_decisions))
    ceiling = max(0, int(args.max_decisions))
    budget = DAGGER.Budget(max(0, ceiling - carried))
    skipped, notes = [], []

    def note(text: str) -> None:
        notes.append(text)
        if not args.quiet:
            print(f"[{BATCH}] {text} decisions={budget.used} carried={carried} remaining={budget.remaining}", flush=True)

    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "available": SMOKE is not None,
              "states_checked": 0, "array_equal": True, "max_abs_diff": None}
    base = {task: collect_demos(task, train_roots, budget, parity) for task in TASKS}
    note("base_datasets")
    references = {task: reference_block(task, budget, eval_roots) for task in TASKS}
    note("references")
    records = {arm: {task: {} for task in TASKS} for arm in arms}
    models, mixtures = {}, {}
    for init in inits:
        chain_floor = rounds * (MIXED_GATE_ROOTS + MIXED_LURE_ROOTS + max(ROLLOUT_COUNTS)) * EPISODE_CAP
        if budget.remaining < chain_floor + len(arms) * ARM_PANEL_WORST:
            skipped.append(f"init {init}: budget")
            continue
        needs = sorted({ARM_SPEC[arm][0] for arm in arms}, key=lambda p: p != "mixed")
        chains = {pool: dagger_chain(pool, TASKS if pool == "mixed" else ("gate",), init, base, budget,
                                     parity, train_roots, rounds, args.quick) for pool in needs}
        mixtures[str(init)] = {pool: chain["mixture"] for pool, chain in chains.items()}
        note(f"chains@{init}")
        for arm in arms:
            pool, chain = ARM_SPEC[arm][0], chains[ARM_SPEC[arm][0]]
            if budget.remaining < ARM_PANEL_WORST:
                skipped.append(f"{arm}@{init}: budget")
                continue
            if POOL_DRIVER[pool] == arm:  # the driver's fits are this arm's own DAgger chain
                model, fits = chain["model"], list(chain["fits"])
            else:
                fits, model = [], None
                with budget.phases(f"fit:{arm}@{init}"):
                    for row in chain["pools"]:
                        model, record = fit(*tensors(row["states"], row["labels"]), hidden=ARM_SPEC[arm][1], seed=init,
                                            updates=min(20, ARM_SPEC[arm][2]) if args.quick else ARM_SPEC[arm][2])
                        fits.append(record)
            models[(arm, init)] = model
            for task in TASKS:
                cells, status = panel(task, model, arm, init, budget, eval_roots)
                records[arm][task][str(init)] = arm_cell(arm, init, task, cells, status, fits, model, references[task], chain)
                land_arm(out_dir, arm, records[arm][task][str(init)])
            note(f"arm:{arm}@{init}")
    table = {arm: {task: {str(init): dict((records[arm][task].get(str(init)) or {}).get("successes") or {})
                          for init in inits} for task in TASKS} for arm in arms}
    rollup = {}
    for arm in arms:
        rollup[arm] = {}
        for task in TASKS:
            flags = {str(init): bool(((records[arm][task].get(str(init)) or {}).get("strict_gate") or {})
                                     .get("passes_both_families")) for init in inits}
            passing = [int(i) for i, ok in flags.items() if ok]
            rollup[arm][task] = {"per_init": flags, "inits_passing_both_families": passing, "denominator_inits": len(inits),
                                 "passed_x_of_3": f"{len(passing)}/{len(inits)}", "two_of_three": bool(len(passing) >= 2)}
    student = models.get(("mixed_base_2400", inits[0])) or next(iter(models.values()), None)
    equivalence = {task: ({"status": "skipped: no student"} if student is None else CURRICULUM.equivalence_probe(
        DAGGER, task, budget, (train_roots[0],),
        (("geometry_no_goal", lambda arena: DAGGER.geometry_no_goal(DAGGER.NoGoalView(arena))),
         ("student", DAGGER.mlp_policy(student, "base"))))) for task in TASKS}
    note("equivalence")
    if parity["max_abs_diff"] is None:
        parity["max_abs_diff"] = 0.0 if parity["array_equal"] and SMOKE is not None else None
    landed = any(table[arm][task].get(str(init)) for arm in arms for task in TASKS for init in inits)
    verdict = stacking_verdict(table, inits) if landed else {"reading": "no_data"}
    rows, phase_sum_ok = budget.report_phases()
    complete = bool(rounds == DAGGER_ROUNDS and list(train_roots) == list(TRAIN_ROOTS) and list(eval_roots) == list(EVAL_ROOTS))
    hard = {"config_freeze_matches": bool(CONFIG_FREEZE["matches"]),
            "encoder_elementwise_equal": bool(parity["array_equal"] and parity["max_abs_diff"] == 0.0),
            "encoder_max_abs_diff": parity["max_abs_diff"], "encoder_states_checked": int(parity["states_checked"]),
            "zero_intervention_equivalence": {t: bool((equivalence.get(t) or {}).get("passed")) for t in TASKS},
            "phases_decisions_sum_equals_used": bool(sum(int(r["decisions"]) for r in rows) == budget.used),
            "budget_reports_phase_sum_ok": bool(phase_sum_ok),
            "cumulative_decisions_within_limit": bool(carried + budget.used <= ceiling),
            "reference_values_match_prior_batches": {t: {n: r["matches_expected"] for n, r in references[t]["records"].items()}
                                                     for t in references},
            "real_engine_episodes": 0, "torch_threads": 1,
            "optimiser_equivalence": "asserted by tests/test_v900_mixed_width.py against tools/rl/v900_state_smoke.py::fit"}
    elapsed = time.perf_counter() - started
    entry = {"stage": str(args.stage), "out": out_path.name, "decisions": int(budget.used), "episodes": int(budget.episodes),
             "wall_clock_seconds": round(elapsed, 3), "inits": [int(i) for i in inits], "arms": list(arms),
             "quick": bool(args.quick), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ledger_entries = prior + [entry]
    write_json(ledger_path, {"schema": "v900.mixed_width.ledger/1", "entries": ledger_entries,
                             "note": "one ledger per batch: pilot and final runs are booked here",
                             "decisions_total": int(sum(int(e.get("decisions") or 0) for e in ledger_entries))})
    result = {
        "schema": SCHEMA, "batch": BATCH, "tool": TOOL, "preregistration": PREREGISTRATION, "config_freeze": CONFIG_FREEZE,
        "design": CONFIG, "generated_utc": entry["generated_utc"],
        "host": {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
                 "numpy": np.__version__, "torch_threads": 1},
        "run": {"inits": [int(i) for i in inits], "arms": list(arms), "rounds": rounds, "difficulty": DIFFICULTY,
                "train_roots": [int(r) for r in train_roots], "eval_roots": [int(r) for r in eval_roots],
                "quick": bool(args.quick), "notes": notes},
        "arms": {arm: {"pool": ARM_SPEC[arm][0], "hidden": list(ARM_SPEC[arm][1]), "updates_per_fit": int(ARM_SPEC[arm][2]),
                       "updates_total": next((int(c["updates_total"]) for task in TASKS for c in records[arm][task].values()), None),
                       "parameters": next((int(c["parameters"]) for task in TASKS for c in records[arm][task].values()), None),
                       "cells": records[arm]} for arm in arms},
        "table": table, "pool_mixture": mixtures, "references": {task: references[task]["records"] for task in references},
        "strict_gate_rollup": rollup, "verdict": verdict, "top1_vs_closed_loop": decoupling(records, arms, inits),
        "b2_reproduction": b2_reproduction(records, complete), "equivalence": equivalence, "encoder": parity,
        "encoder_error": SMOKE_ERROR,
        "base_datasets": {task: {"rows": int(len(base[task]["labels"])), "labels": DAGGER.label_view(base[task]["labels"]),
                                 "decisions": int(base[task]["decisions"])} for task in TASKS},
        "class_views": CONFIG["class_views"], "hard_conditions": hard, "phases": rows, "blocks_skipped_for_budget": skipped,
        "budget": {"limit_decisions": ceiling, "carried_decisions": carried, "decisions_used": int(budget.used),
                   "episodes": int(budget.episodes), "cumulative_decisions": int(carried + budget.used),
                   "decisions_remaining": int(budget.remaining), "carried_entries": prior, "entry": entry,
                   "ledger_path": str(ledger_path), "ledger_decisions_total": int(sum(int(e.get("decisions") or 0)
                                                                                      for e in ledger_entries)),
                   "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())},
                   "wall_clock_seconds": round(elapsed, 3), "cpu_minutes_limit": CPU_MINUTES}}
    write_json(out_path, result)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "reading": verdict.get("reading"), "gate_means": verdict.get("gate_means"),
                          "table": table, "decisions_used": budget.used, "carried": carried, "skipped": skipped,
                          "cumulative": carried + budget.used, "wall_seconds": round(elapsed, 2)},
                         ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
