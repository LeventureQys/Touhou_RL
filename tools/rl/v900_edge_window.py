"""V900-04 b8 -- finish the edge/1 and window/1 students on the frozen best recipe.

b5 gated both tasks on zero rollouts: edge/1 averages 12.24 live bullets with 61.1% of states above the encoder's
K=12 neighbour budget and a 24.42x holdout coverage multiple; window/1 averages 6.8-8.5 with 0-2.8% and 15.39x.
Both multiples are far above the 3x usability line (`gate` is 2.27x and usable), so a holdout result is an
*out-of-domain test*: reported, never read as generalisation evidence, never part of a pass/fail rule.  The train
family is the judged object.  This batch invokes only the recipe V900-02/b3+b4 and V900-04/b6+b7 converged on four
times -- one task at a time, hidden [256,256], 2,400 updates per fit, 3 DAgger rounds, 3 initialisations -- and asks:
inside the training family, does the DAgger student clearly beat BC-only and the fixed-action baselines?
Per task, before any student is trained, both teachers are measured closed-loop: the goal-free gap teacher and
``geometry_action`` (same clearance score plus a goal term).  The winner -- train successes, then holdout, then the
goal-free one on a tie -- labels every student arm.  Arms: ``dagger`` (3 inits), ``bc_only`` (same width and
updates, zero aggregation, 3 inits), ``dagger_alt`` (one init, the losing teacher, diagnostic); references
``geometry_no_goal``, ``geometry_full``, ``best_constant``(5), ``constant_0``, ``random``.  One 120,000-decision
ledger books everything, including a run that aborts.  Arena only: zero TH08 episodes, one torch thread.
"""
from __future__ import annotations
import argparse, importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))
SCHEMA, BATCH, TOOL = "v900.edge_window/1", "V900-04/b8", "tools/rl/v900_edge_window.py"
CONFIG_PATH = REPO / "configs/v900/v900_04b8_edge_window.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
TASKS, DIFFICULTY, FAMILIES = tuple(CONFIG["tasks"]), 1, ("train", "holdout")
LEARNER, CLASS_VIEWS, ROOTS = CONFIG["learner"], CONFIG["class_views"], CONFIG["roots"]
INITS = tuple(int(i) for i in LEARNER["inits"])
FEATURES, FIT_LR, FIT_BATCH = int(LEARNER["features"]), float(LEARNER["lr"]), int(LEARNER["batch"])
HIDDEN, UPDATES = tuple(int(h) for h in LEARNER["hidden"]), int(LEARNER["updates_per_fit"])
ROUNDS, ROLLOUT_ROOTS = int(LEARNER["dagger_rounds"]), int(LEARNER["rollout_roots_per_round"])
TRAIN_ROOTS = tuple(range(int(ROOTS["train"][0]), int(ROOTS["train"][1]) + 1))
EVAL_ROOTS = tuple(range(int(ROOTS["eval"][0]), int(ROOTS["eval"][1]) + 1))
CONTROLS, ARM_ORDER = tuple(CONFIG["reference_arms"]), tuple(CONFIG["arm_order"])
TEACHER_NAMES = ("geometry_no_goal", "geometry_full")
MERGE, PREREG, FACTS = int(CLASS_VIEWS["merged_action"]), CONFIG["preregistration"], CONFIG["measured_facts_from_prior_batches"]
TOTAL_DECISIONS, CPU_MINUTES = int(CONFIG["budget"]["limit_decisions"]), int(CONFIG["budget"]["limit_cpu_minutes"])
OPTIONAL_INITS = {k: tuple(int(i) for i in v) for k, v in CONFIG["optional_arm_inits"].items() if isinstance(v, list)}
MIN_TASK_BUDGET, MIN_OPTIONAL_BUDGET = 16000, 9000
EVAL_LABEL = "out of domain: the b5 coverage multiple is far above 3x, so this is not generalisation evidence"
FREEZE_CHECKS = [TASKS == ("edge", "window"), DIFFICULTY == 1 and FAMILIES == ("train", "holdout"),
                 (FEATURES, FIT_LR, FIT_BATCH) == (74, .003, 128), (HIDDEN, UPDATES) == ((256, 256), 2400),
                 (ROUNDS, ROLLOUT_ROOTS, INITS) == (3, 6, (0, 1, 2)),
                 (TRAIN_ROOTS, EVAL_ROOTS) == (tuple(range(9000, 9016)), tuple(range(9100, 9112))),
                 CONTROLS == ("geometry_no_goal", "geometry_full", "best_constant", "constant_0", "random"),
                 ARM_ORDER == ("dagger", "bc_only", "dagger_alt"), (TOTAL_DECISIONS, CPU_MINUTES) == (120000, 90),
                 (MERGE, int(CLASS_VIEWS["conclusion_uses"])) == (9, 17), TEACHER_NAMES == ("geometry_no_goal", "geometry_full")]
CONFIG_FREEZE = {"matches": bool(all(FREEZE_CHECKS)), "checks": [bool(c) for c in FREEZE_CHECKS], "arms": CONFIG["arms"],
                 "teacher_selection": CONFIG["teacher_selection"], "reference_arms": list(CONTROLS), "panel": CONFIG["panel"],
                 "optional_arm_inits": {k: list(v) for k, v in OPTIONAL_INITS.items()},
                 "config_path": CONFIG_PATH.relative_to(REPO).as_posix()}

def _load(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# the frozen b6 module (and through it b1 + the curriculum) is imported, never modified: its fit is the frozen
# optimiser and its panel/reference code is the exact path that produced the b3-b7 numbers.
B6 = _load("v900_edge_window_b6", REPO / "tools/rl/v900_family_matched.py")
DAGGER, CURRICULUM, SMOKE, SMOKE_ERROR = B6.DAGGER, B6.CURRICULUM, B6.SMOKE, B6.SMOKE_ERROR
ACTIONS, CAP, K_MAX, TTL = int(DAGGER.ACTIONS), int(DAGGER.EPISODE_DECISION_CAP), int(DAGGER.NEIGHBORS), int(DAGGER.TTL)

def floors(roots=EVAL_ROOTS, panels: float = 1) -> int: return int(panels) * len(FAMILIES) * len(roots) * CAP

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")

def land(land_dir: Path, name: str, cell: dict, meta: dict) -> None:
    """Write ``<name>.json`` the moment that (task, arm, init) lands, keeping the earlier cells."""
    path = Path(land_dir) / f"{name}.json"
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"schema": "v900.edge_window.arm/1", "batch": BATCH, "arm": name, **meta, "cells": {}, "status": "partial"})
    payload["cells"][str(cell["init"])] = cell
    landed = sorted(int(key) for key in payload["cells"])
    payload.update({"landed_inits": landed, "parameters": cell.get("parameters"), "updates_total": cell.get("updates_total"),
                    "status": "complete" if len(landed) >= int(meta.get("planned_inits") or 0) else "partial"})
    write_json(path, payload)

def teacher_policy(name: str):
    if name == "geometry_no_goal":
        return lambda arena: int(DAGGER.geometry_no_goal(DAGGER.NoGoalView(arena)))
    if name == "geometry_full":
        return DAGGER.geometry_full
    raise ValueError(f"unknown teacher {name}")

def run_states(family, roots, policy, teacher, budget, phase: str, parity: dict, probe=None) -> dict:
    """States before each step, the teacher label, and the teacher/student agreement rate."""
    states, labels, agreement = [], [], 0
    with budget.phases(phase):
        for root in roots:
            def on_decision(arena, action):
                nonlocal agreement
                state, label = DAGGER.encode_current(arena), int(teacher(arena))
                states.append(state), labels.append(label)
                agreement += int(int(action) == label)
                B6.check_parity(arena, state, parity)
                probe(arena) if probe is not None else None
            DAGGER.run_episode(root, family, policy, budget=budget, on_decision=on_decision)
    count = len(labels)
    return {"family": family, "roots": [int(r) for r in roots], "decisions": count,
            "agreement": (agreement / count) if count else None,
            "states": np.stack(states) if states else np.zeros((0, FEATURES), np.float32),
            "labels": np.asarray(labels, dtype=np.int64)}

def danger_rank(projectiles, position) -> int:
    """How many live bullets are nearer than the most dangerous one (the b5 K=12 truncation probe)."""
    if not len(projectiles):
        return 0
    horizon = np.arange(1, 16, dtype=np.float64)[:, None, None]
    player = np.asarray(position, dtype=np.float64)
    pos, vel = projectiles[:, :2].astype(np.float64), projectiles[:, DAGGER.VX:DAGGER.VY + 1].astype(np.float64)
    radius, life = projectiles[:, DAGGER.RADIUS].astype(np.float64), projectiles[:, TTL].astype(np.float64)[None, :]
    distance = np.linalg.norm(player[None, None, :] - (pos[None, :, :] + horizon * vel[None, :, :]), axis=-1)
    clearance = np.where(horizon[:, :, 0] <= life, distance - radius[None, :] - DAGGER.PLAYER_RADIUS, np.inf)
    worst = int(np.argmin(clearance.min(axis=0)))
    return int((np.linalg.norm(pos - player[None, :], axis=1) < np.linalg.norm(pos[worst] - player)).sum())

def rank_summary(values) -> dict:
    array = np.asarray(values, dtype=np.int64)
    return ({"states": 0} if not array.size else {"states": int(array.size), "max_dangerous_rank": int(array.max()),
                                                  "share_dangerous_outside_k": round(float((array >= K_MAX).mean()), 4)})

def views_of(cell: dict) -> dict:
    """18-class dominant action plus the 17-class collapse used by every conclusion."""
    return {"action_18": int(cell["dominant_action"]), "share_18": round(float(cell["dominant_share"]), 4),
            "action_17": int(B6.view17(cell)["dominant_action_17"]), "share_17": round(float(B6.view17(cell)["dominant_share_17"]), 4),
            "zero_nine_share_18": round(float(B6.view17(cell)["zero_nine_share_18"]), 4)}

def records_of(cells: dict) -> dict:
    return {"successes": {f: int(c["successes"]) for f, c in cells.items()},
            "dominant": {f: views_of(c) for f, c in cells.items()}, "decisions": int(sum(c["decisions"] for c in cells.values())),
            **{key: {f: round(float(c[key]), 3) for f, c in cells.items()} for key in ("mean_frames", "median_frames")}}

def reference_block(task: str, budget, roots) -> dict:
    """The five fixed policies, with per-state probes for density, coverage and truncation."""
    records, cells_by_name = {}, {}
    queries = {n: {f: [] for f in FAMILIES} for n in TEACHER_NAMES}
    bullets = {n: {f: [] for f in FAMILIES} for n in CONTROLS}
    ranks = {n: {f: [] for f in FAMILIES} for n in TEACHER_NAMES}
    def probe_for(name):
        def probe(family, arena, action):
            live = arena.projectiles[:, TTL] > 0
            bullets[name][family].append(int(live.sum()))
            if name in TEACHER_NAMES:
                queries[name][family].append(DAGGER.encode_current(arena))
                ranks[name][family].append(danger_rank(arena.projectiles[live], arena.position))
        return probe
    for name, policy_for in CURRICULUM.control_policies(DAGGER, (INITS[0],)):
        if name not in CONTROLS:
            continue
        with budget.phases(f"control:{task}:{name}"):
            cells, status = DAGGER.safe_panel(policy_for, budget=budget, roots=roots, families=FAMILIES,
                                              on_decision=probe_for(name))
        cells_by_name[name] = cells
        records[name] = {"policy": name, "status": status, "comparable": [int(r) for r in roots] == list(EVAL_ROOTS),
                         "expected": (CONFIG["expected_references"].get(task) or {}).get(name), **records_of(cells)}
    return {"records": records, "cells": cells_by_name,
            "queries": {n: {f: (np.stack(v) if v else np.zeros((0, FEATURES), np.float32)) for f, v in q.items()} for n, q in queries.items()},
            "bullets": {n: {f: B6.density_summary(v) for f, v in b.items()} for n, b in bullets.items()},
            "ranks": {n: {f: rank_summary(v) for f, v in r.items()} for n, r in ranks.items()}}

def choose_teacher(task: str, records: dict) -> dict:
    """Pre-flight decision: train successes first, then holdout, then the goal-free teacher on a tie."""
    measured, rows = {}, {}
    for name in TEACHER_NAMES:
        scores = (records.get(name) or {}).get("successes") or {}
        measured[name] = {"train": scores.get("train"), "holdout": scores.get("holdout")}
        rows[name] = (int(scores.get("train") or 0), int(scores.get("holdout") or 0))
    order = sorted(TEACHER_NAMES, key=lambda n: (rows[n][0], rows[n][1], n == "geometry_no_goal"), reverse=True)
    chosen, losing = order[0], order[1]
    tie = ("tie broken on holdout " + f"{measured[chosen]['holdout']}/12 versus {measured[losing]['holdout']}/12"
           if rows[chosen][0] == rows[losing][0] else "no tie on the judged family")
    return {"task": task, "measured": measured, "chosen": chosen, "losing": losing, "rule": CONFIG["teacher_selection"]["rule"],
            "comparable": measured[chosen]["train"] is not None,
            "ceiling_note": "geometry_no_goal is a ceiling only if it is 12/12 on this task",
            "reason": (f"{task}: {chosen} wins the pre-flight (train {measured[chosen]['train']}/12 versus "
                       f"{measured[losing]['train']}/12; {tie}); every student arm uses it")}

def coverage_block(task: str, queries: dict, pool: np.ndarray) -> dict:
    """Holdout transfer gap in the b4/b5 metric: median nearest neighbour to the train-root pool."""
    inside, outside = queries["geometry_full"]["train"], queries["geometry_full"]["holdout"]
    if not len(inside) or not len(outside) or not len(pool):
        return {"status": "no_query_states"}
    d_in, d_out = float(np.median(B6.nn_median(inside, pool))), float(np.median(B6.nn_median(outside, pool)))
    multiple = (d_out / d_in) if d_in else None
    return {"reference": "74-dim state, median nearest neighbour to the geometry_action training-root pool",
            "pool_rows": int(len(pool)), "in_distribution_train_to_pool": round(d_in, 4), "holdout_to_pool": round(d_out, 4),
            "coverage_multiple": round(multiple, 3) if multiple else None,
            "independent_test_ok": bool(multiple is not None and multiple <= 3.0),
            "prior_measurement_b5": FACTS["gates_from_b5"][task]["coverage_multiple"],
            "reading": "out of domain" if (multiple or 0) > 3 else "inside the 3x usability line"}

def truncated_policy(arena) -> int:
    """The best policy the 74-dim information set supports: 12 nearest bullets, no TTL, no goal."""
    return int(np.argmax(DAGGER.action_scores_from_state(DAGGER.encode_current(arena))))

def truncation_block(task: str, base: dict, extra: dict, ranks: dict, budget, roots) -> dict:
    """Does the K=12 neighbour budget change the verdict?  Zero-episode agreement plus an information-limited teacher."""
    labels, counts, no_goal = base["labels"], extra["counts"], extra["no_goal"]
    decodable = (np.asarray([int(np.argmax(DAGGER.action_scores_from_state(s))) for s in base["states"]], dtype=np.int64)
                 if len(base["states"]) else np.zeros(0, np.int64))
    dense = counts > K_MAX
    agree = lambda left, right: (float(np.mean(left == right)) if len(left) else None)  # noqa: E731
    split = {key: (agree(decodable[mask], no_goal[mask]) if mask.any() else None) for key, mask in (("over_k", dense), ("within_k", ~dense))}
    with budget.phases(f"truncated_teacher:{task}"):
        cells, status = DAGGER.safe_panel(lambda root, family: truncated_policy, budget=budget, roots=roots, families=("train",))
    decided, tight = status == "ok", (split["over_k"] is not None and split["over_k"] >= 0.9)
    return {"task": task, "states": int(len(labels)), "share_states_over_k": round(float(dense.mean()), 4) if len(dense) else None,
            "dangerous_bullet": ranks, "decodable_vs_full_table_no_goal": agree(decodable, no_goal),
            "decodable_vs_teacher_label": agree(decodable, labels), "agreement_split": split,
            "information_limited_teacher": {"policy": "argmax(DAGGER.action_scores_from_state(encode(arena)))", "status": status,
                                            "successes": ({"train": int(cells["train"]["successes"])} if decided else None),
                                            "denominator": (int(cells["train"]["denominator"]) if decided else None),
                                            "mean_frames": (round(float(cells["train"]["mean_frames"]), 3) if decided else None),
                                            "decisions": int(cells["train"]["decisions"]) if decided else 0},
            "reading": ("no state exceeds K on this task, so the K=12 budget truncates nothing" if split["over_k"] is None else
                        (f"the encoder-only action (12 nearest bullets, no TTL) matches the full-table goal-free teacher on "
                         f"{split['over_k']:.4f} of the over-K states, so K=12 truncation does not change the goal-free decision; the "
                         f"information-limited teacher is itself goal-free, so its {cells['train']['successes']}/{cells['train']['denominator']} is a lower bound" if tight
                         else "K=12 truncation removes decisions on this task; the size is reported above and the "
                              "information-limited teacher row is the honest reference"))}

def dagger_chain(task, teacher_name, tag, init, base, budget, parity, rounds, quick) -> dict:
    """One on-policy chain on the frozen best recipe: fit, 3 x 6 rollout roots, refit."""
    teacher, updates = teacher_policy(teacher_name), (min(20, UPDATES) if quick else UPDATES)
    states, labels = base["states"].copy(), base["labels"].copy()
    model, record = B6.fit(*B6.tensors(states, labels), hidden=HIDDEN, seed=init, updates=updates)
    fits, pools = [record], [{"round": 0, "rows": int(len(labels)), "new_decisions": 0, "agreement": None}]
    for index in range(1, rounds + 1):
        batch = run_states("train", CURRICULUM.rollout_roots(index, (ROLLOUT_ROOTS,) * 3, TRAIN_ROOTS),
                           DAGGER.mlp_policy(model, "base"), teacher, budget,
                           f"rollout:{task}:{tag}@{init}:r{index}", parity)
        states, labels = np.concatenate((states, batch["states"])), np.concatenate((labels, batch["labels"]))
        model, record = B6.fit(*B6.tensors(states, labels), hidden=HIDDEN, seed=init, updates=updates)
        fits.append(record)
        pools.append({"round": index, "rows": int(len(labels)), "new_decisions": int(batch["decisions"]), "agreement": batch["agreement"]})
    return {"model": model, "fits": fits, "pools": pools, "updates_per_fit": int(updates), "teacher": teacher_name}

def bc_chain(teacher_name, init, base, budget, quick) -> dict:
    """Same width and updates, zero aggregation: one fit on the teacher's own demonstrations."""
    updates = min(20, UPDATES) if quick else UPDATES
    with budget.phases(f"bc_fit@{init}"):
        model, record = B6.fit(*B6.tensors(base["states"], base["labels"]), hidden=HIDDEN, seed=init, updates=updates)
    return {"model": model, "fits": [record], "updates_per_fit": int(updates), "teacher": teacher_name,
            "pools": [{"round": 0, "rows": int(len(base["labels"])), "new_decisions": 0, "agreement": None}]}

def panel(task: str, tag: str, init: int, model, budget, roots) -> tuple:
    policy = DAGGER.mlp_policy(model, "base")
    with budget.phases(f"panel:{task}:{tag}@{init}"):
        return DAGGER.safe_panel(lambda root, family: policy, budget=budget, roots=roots, families=FAMILIES)

def gate(task: str, cells, reference, init: int, label: str) -> dict:
    if not cells or not reference:
        return {"status": "no_reference"}
    try:
        return CURRICULUM.strict_gate(DAGGER, cells, reference, task=task, init=init, label=label)
    except Exception as error:  # pragma: no cover - defensive
        return {"status": f"error: {type(error).__name__}: {error}"}

def references_for(arm: str, init: int, raw: dict, controls: dict) -> dict:
    refs = {name: raw.get((name, init)) for name in ARM_ORDER}
    refs.update({name: controls.get(name) for name in ("best_constant", "constant_0", "geometry_no_goal", "geometry_full")})
    refs.pop(arm, None)
    return {name: value for name, value in refs.items() if value}

def arm_cell(task: str, arm: str, init: int, cells, status: str, chain: dict, model, refs: dict) -> dict:
    """One arm x init x task: closed loop, every strict gate, 18/17 views, fit and pool accounting."""
    last = chain["fits"][-1]
    cell = {"arm": arm, "task": task, "init": int(init), "status": status, "teacher": chain.get("teacher"),
            "features": FEATURES, "hidden": list(HIDDEN), "fit_rounds": len(chain["fits"]),
            "updates_per_fit": int(chain["updates_per_fit"]), "updates_total": int(sum(r["updates"] for r in chain["fits"])),
            "parameters": int(last["parameters"]), "pool_rows": [int(p["rows"]) for p in chain["pools"]],
            "pool_mixture": chain["pools"], "model_digest": DAGGER.model_digest(model),
            "fit_wall_clock_seconds": round(float(sum(r["wall_clock_seconds"] for r in chain["fits"])), 4),
            "fit": {"top1_18": float(last["after"]["top1_18"]), "top1_17": float(last["after"]["top1_17"]), "rows": int(last["rows"]),
                    "loss": float(last["after"]["loss"]), "majority_share_17": float(last["after"]["majority_share_17"]),
                    "net_gain_pp_17": float(last["after"]["net_gain_pp_17"]), "weights_sha256_chain": [str(r["weights_sha256"]) for r in chain["fits"]]}}
    if not cells or status != "ok":
        return {**cell, "successes": None, "gates": {"status": "no_panel"}}
    cell.update({"denominator": {f: int(c["denominator"]) for f, c in cells.items()}, **records_of(cells), "gates": {name: gate(task, cells, ref, init, f"{arm}:vs_{name}") for name, ref in refs.items()}})
    return cell

def mean_of(store: dict, arm: str, family: str, inits) -> float | None:
    values = [float(v) for v in [(((store.get(arm) or {}).get(i) or {}).get("successes") or {}).get(family) for i in inits] if v is not None]
    return float(np.mean(values)) if values else None

def train_flag(cell: dict, reference: str) -> bool | None:
    row = ((cell.get("gates") or {}).get(reference) or {}); return bool(row["train"].get("lower_gt_zero")) if "train" in row else None

def verdict(task: str, store: dict, controls: dict, inits) -> dict:
    """Read the pre-registered rule on the train family; holdout is reported, never judged."""
    m = lambda arm, family: mean_of(store, arm, family, inits)  # noqa: E731
    dagger, bc = m("dagger", "train"), m("bc_only", "train")
    lift = round(dagger - bc, 3) if (dagger is not None and bc is not None) else None
    baseline = {name: ((controls.get(name) or {}).get("train") or {}).get("successes") for name in ("best_constant", "constant_0", "random", "geometry_full", "geometry_no_goal")}
    values = [v for v in (baseline["best_constant"], baseline["constant_0"], baseline["random"]) if v is not None]
    best_baseline = max(values) if values else None
    gates = {name: [train_flag((store.get("dagger") or {}).get(i) or {}, name) for i in inits]
             for name in ("bc_only", "best_constant", "constant_0", "geometry_no_goal")}
    passes = {name: int(sum(1 for flag in flags if flag)) for name, flags in gates.items()}
    ceiling, thr = baseline["geometry_no_goal"], float(PREREG["P1_dagger_beats_bc_only"]["threshold"])
    p1 = bool(lift is not None and lift >= thr and passes["bc_only"] >= 2)
    p3 = bool(dagger is not None and best_baseline is not None and dagger >= best_baseline + thr)
    reading = ("incomplete" if lift is None else "P1_dagger_beats_bc_only" if p1 else
               "P2_no_dagger_advantage" if abs(lift) < thr else "dagger_worse_than_bc_only")
    per = lambda key: {arm: {str(i): (((store.get(arm) or {}).get(i) or {}).get("successes") or {}).get(key)  # noqa: E731
                             for i in inits} for arm in ARM_ORDER if store.get(arm)}
    sentence = ("核定量缺失：dagger 或 bc_only 没有落地。" if lift is None else
                f"{task}/1 train 族：DAgger 均值 {dagger}/12，BC-only 均值 {bc}/12，差 {lift}；严格门 vs BC-only 通过 "
                f"{passes['bc_only']}/3 个初始化；固定基线最好 {best_baseline}/12（判据需 +{thr}）→ {reading}。")
    return {"task": task, "reading": reading, "primary_family": "train", "holdout_status": EVAL_LABEL,
            "dagger_train_mean": dagger, "bc_only_train_mean": bc, "lift_over_bc_only": lift,
            "dagger_holdout_mean": m("dagger", "holdout"), "bc_only_holdout_mean": m("bc_only", "holdout"),
            "per_init_train": per("train"), "per_init_holdout": per("holdout"), "baselines_train": baseline,
            "best_baseline_train": best_baseline, "strict_gate_passes": passes, "strict_gate_flags": gates,
            "P1_dagger_beats_bc_only": p1, "P2_no_dagger_advantage": bool(lift is not None and abs(lift) < thr),
            "P3_dagger_beats_fixed_baselines": p3, "ceiling_unpassable_by_construction": bool(ceiling == len(EVAL_ROOTS)),
            "gate_reference_used": ("learner side: same-init bc_only on the train family; baseline side: best_constant(5), "
                                    "constant_0 and random on the train family; context: geometry_no_goal and geometry_full"),
            "one_sentence": sentence}

def execute(args, tasks, inits, budget, land_dir: Path, rounds: int) -> dict:
    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "available": SMOKE is not None,
              "states_checked": 0, "array_equal": True, "max_abs_diff": None}
    out = {"parity": parity, "preflight": {}, "references": {}, "density": {}, "ranks": {}, "coverage": {}, "truncation": {},
           "learners": {}, "equivalence": {}, "verdict": {}, "base": {}, "skipped": [], "notes": []}
    for task in tasks:
        if budget.remaining < MIN_TASK_BUDGET:
            raise DAGGER.BudgetExceeded(f"task:{task}")
        DAGGER.TASK_NAME = task
        refs = reference_block(task, budget, args.eval_roots)
        choice = choose_teacher(task, refs["records"])
        out["preflight"][task], out["references"][task], out["density"][task] = choice, refs["records"], refs["bullets"]
        out["ranks"][task] = refs["ranks"]["geometry_no_goal"]
        write_json(land_dir / "preflight.json", {"schema": "v900.edge_window.preflight/1", "batch": BATCH,
                                                 "measured": out["preflight"],
                                                 "note": "both teachers, closed loop on the frozen panel, before any student"})
        if not choice["comparable"]:
            out["skipped"].append(f"{task}: pre-flight panel missing, the teacher choice cannot be derived")
            continue
        teacher_name = choice["chosen"]
        probes = {"no_goal": [], "counts": []}
        def probe(arena, _p=probes):
            _p["no_goal"].append(int(DAGGER.geometry_no_goal(DAGGER.NoGoalView(arena))))
            _p["counts"].append(int((arena.projectiles[:, TTL] > 0).sum()))
        teacher = teacher_policy(teacher_name)
        base = run_states("train", args.train_roots, teacher, teacher, budget, f"collect:{task}", parity, probe=probe)
        base["extra"] = {"no_goal": np.asarray(probes["no_goal"], dtype=np.int64), "counts": np.asarray(probes["counts"], dtype=np.int64)}
        out["base"][task] = {"teacher": teacher_name, "rows": int(len(base["labels"])), "decisions": int(base["decisions"]),
                             "agreement": base["agreement"], "labels": DAGGER.label_view(base["labels"]),
                             "roots": [int(r) for r in base["roots"]]}
        pool = base["states"]
        if teacher_name != "geometry_full" and budget.remaining > floors(args.train_roots) + floors():
            full = teacher_policy("geometry_full")
            pool = run_states("train", args.train_roots, full, full, budget, f"coverage_pool:{task}", parity)["states"]
        out["coverage"][task] = coverage_block(task, refs["queries"], pool)
        store, raw, meta = {name: {} for name in ARM_ORDER}, {}, {}
        def record(arm: str, init: int, chain: dict, cells, status: str) -> None:
            meta[arm] = {"planned_inits": len(inits), "teacher": chain.get("teacher"), "hidden": list(HIDDEN),
                         "updates_per_fit": int(chain["updates_per_fit"])}
            raw[(arm, init)] = cells
            store[arm][init] = arm_cell(task, arm, init, cells, status, chain, chain["model"], references_for(arm, init, raw, refs["cells"]))
            land(land_dir, f"{task}_{arm}", store[arm][init], meta[arm])
        for init in inits:
            chain = bc_chain(teacher_name, init, base, budget, args.quick)
            record("bc_only", init, chain, *panel(task, "bc_only", init, chain["model"], budget, args.eval_roots))
        for init in inits:
            chain = dagger_chain(task, teacher_name, "dagger", init, base, budget, parity, rounds, args.quick)
            record("dagger", init, chain, *panel(task, "dagger", init, chain["model"], budget, args.eval_roots))
            if init == inits[0]:
                out["equivalence"][task] = CURRICULUM.equivalence_probe(
                    DAGGER, task, budget, (args.train_roots[0],),
                    (("geometry_no_goal", teacher_policy("geometry_no_goal")), ("student", DAGGER.mlp_policy(chain["model"], "base"))))
        out["truncation"][task] = truncation_block(task, base, base["extra"], out["ranks"][task], budget, args.train_roots)
        alt = [i for i in OPTIONAL_INITS.get("dagger_alt", ()) if i in inits]
        alt_name = "geometry_no_goal" if teacher_name == "geometry_full" else "geometry_full"
        if alt and budget.remaining > MIN_OPTIONAL_BUDGET:
            alt_teacher = teacher_policy(alt_name)
            base_alt = run_states("train", args.train_roots, alt_teacher, alt_teacher, budget, f"collect:{task}:alt", parity)
            for init in alt:
                chain = dagger_chain(task, alt_name, "dagger_alt", init, base_alt, budget, parity, rounds, args.quick)
                record("dagger_alt", init, chain, *panel(task, "dagger_alt", init, chain["model"], budget, args.eval_roots))
                meta["dagger_alt"]["planned_inits"] = len(alt)
        elif alt:
            out["skipped"].append(f"{task}: dagger_alt ({alt_name}): budget")
        for arm in ARM_ORDER:  # settle: re-gate every landed cell against the complete set of measured arms
            for init, cell in (store.get(arm) or {}).items():
                if cell.get("successes") is None:
                    continue
                cell["gates"] = {name: gate(task, raw[(arm, init)], ref, init, f"{arm}:vs_{name}")
                                 for name, ref in references_for(arm, init, raw, refs["cells"]).items()}
                land(land_dir, f"{task}_{arm}", cell, meta[arm])
        out["learners"][task], out["verdict"][task] = store, verdict(task, store, refs["cells"], inits)
    if parity["max_abs_diff"] is None:
        parity["max_abs_diff"] = 0.0 if parity["array_equal"] and SMOKE is not None else None
    return out

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, spec in {"--out": {"required": True}, "--max-decisions": {"type": int, "default": TOTAL_DECISIONS},
                       "--carried-decisions": {"type": int, "default": 0}, "--ledger": {"default": None}, "--stage": {"default": "main"},
                       "--inits": {"default": None}, "--tasks": {"default": None}, "--land-dir": {"default": None}}.items():
        parser.add_argument(flag, **spec)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    started, out_path = time.perf_counter(), Path(args.out)
    land_dir = Path(args.land_dir) if args.land_dir else out_path.parent
    land_dir.mkdir(parents=True, exist_ok=True), out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger) if args.ledger else out_path.parent / "ledger.json"
    inits = (0,) if args.quick else tuple(int(p) for p in (args.inits or "0,1,2").split(",") if p.strip())
    tasks = tuple(t for t in (args.tasks.split(",") if args.tasks else TASKS) if t.strip())
    args.train_roots = TRAIN_ROOTS[:2] if args.quick else TRAIN_ROOTS
    args.eval_roots = EVAL_ROOTS[:2] if args.quick else EVAL_ROOTS
    rounds = 1 if args.quick else ROUNDS
    prior = (json.loads(ledger_path.read_text(encoding="utf-8")).get("entries") or []) if ledger_path.exists() else []
    carried = int(sum(int(e.get("decisions") or 0) for e in prior)) + max(0, int(args.carried_decisions))
    ceiling = max(0, int(args.max_decisions))
    budget = DAGGER.Budget(max(0, ceiling - carried))
    previous, payload, aborted = DAGGER.TASK_NAME, None, None
    try:
        payload = execute(args, tasks, inits, budget, land_dir, rounds)
    except Exception as error:  # a broken or aborted run is still booked below
        aborted = f"{type(error).__name__}: {error}"
    finally:
        DAGGER.TASK_NAME = previous
    elapsed = time.perf_counter() - started
    entry = {"stage": str(args.stage), "out": out_path.name, "decisions": int(budget.used), "episodes": int(budget.episodes),
             "wall_clock_seconds": round(elapsed, 3), "tasks": list(tasks), "inits": [int(i) for i in inits],
             "quick": bool(args.quick), "aborted": aborted, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    entries = prior + [entry]
    write_json(ledger_path, {"schema": "v900.edge_window.ledger/1", "entries": entries,
                             "decisions_total": int(sum(int(e.get("decisions") or 0) for e in entries)),
                             "note": "one ledger per batch: pre-flight, delivery and any aborted run are booked here"})
    budget_block = {"limit_decisions": ceiling, "carried_decisions": carried, "decisions_used": int(budget.used),
                    "episodes": int(budget.episodes), "cumulative_decisions": int(carried + budget.used),
                    "decisions_remaining": int(budget.remaining), "carried_entries": prior, "entry": entry,
                    "ledger_path": str(ledger_path), "ledger_decisions_total": int(sum(int(e.get("decisions") or 0) for e in entries)),
                    "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())},
                    "wall_clock_seconds": round(elapsed, 3), "cpu_minutes_limit": CPU_MINUTES}
    if payload is None:
        write_json(out_path, {"schema": SCHEMA, "batch": BATCH, "tool": TOOL, "aborted": aborted, "budget": budget_block,
                              "landed": sorted(p.stem for p in land_dir.glob("*.json"))})
        if not args.quiet:
            print(json.dumps({"out": str(out_path), "aborted": aborted, "decisions_used": budget.used, "carried": carried},
                             ensure_ascii=False, indent=1))
        return 1
    rows, phase_sum_ok = budget.report_phases()
    learners, verdicts = payload["learners"], payload["verdict"]
    table = {task: {arm: {str(i): dict((c.get("successes") or {})) for i, c in (learners.get(task, {}).get(arm) or {}).items()}
                    for arm in ARM_ORDER if learners.get(task, {}).get(arm)} for task in tasks}
    refs_out = {task: {name: (rec.get("successes") or {}) for name, rec in payload["references"].get(task, {}).items()} for task in tasks}
    labels = {t: (payload["base"].get(t) or {}).get("labels") or {} for t in payload["base"]}
    hard = {"config_freeze_matches": bool(CONFIG_FREEZE["matches"]),
            "encoder_elementwise_equal": bool(payload["parity"]["array_equal"] and payload["parity"]["max_abs_diff"] == 0.0),
            "encoder_max_abs_diff": payload["parity"]["max_abs_diff"], "encoder_states_checked": int(payload["parity"]["states_checked"]),
            "encoder_reference_available": bool(SMOKE is not None),
            "preflight_measured_for_every_task": bool(all(t in payload["preflight"] for t in tasks)),
            "both_teachers_measured_for_every_task": bool(all(set((payload["preflight"].get(t) or {}).get("measured") or {}) == set(TEACHER_NAMES) for t in tasks)),
            "five_reference_arms_measured_for_every_task": bool(all(set(payload["references"].get(t) or {}) == set(CONTROLS) for t in tasks)),
            "zero_intervention_equivalence": bool(all((payload["equivalence"].get(t) or {}).get("passed") for t in tasks)),
            "phases_decisions_sum_equals_used": bool(sum(int(r["decisions"]) for r in rows) == budget.used),
            "budget_reports_phase_sum_ok": bool(phase_sum_ok), "cumulative_decisions_within_limit": bool(carried + budget.used <= ceiling),
            "training_roots_disjoint_from_panel": bool(not (set(TRAIN_ROOTS) & set(EVAL_ROOTS))), "panel_is_the_frozen_full_panel": bool(tuple(args.eval_roots) == EVAL_ROOTS),
            "panel_roots_never_trained": bool(not (set(args.eval_roots) & set(args.train_roots))), "real_engine_episodes": 0, "torch_threads": 1,
            "holdout_labelled_out_of_domain": bool(all((verdicts.get(t) or {}).get("holdout_status") == EVAL_LABEL for t in tasks)),
            "optimiser_equivalence": "asserted in tests/test_v900_edge_window.py against the import-reused b6 fit, itself asserted against tools/rl/v900_state_smoke.py::fit"}
    result = {"schema": SCHEMA, "batch": BATCH, "tool": TOOL, "preregistration": PREREG, "config_freeze": CONFIG_FREEZE,
              "design": CONFIG, "generated_utc": entry["generated_utc"],
              "host": {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
                       "numpy": np.__version__, "torch_threads": 1},
              "run": {"tasks": list(tasks), "inits": [int(i) for i in inits], "rounds": rounds, "difficulty": DIFFICULTY,
                      "train_roots": [int(r) for r in args.train_roots], "eval_roots": [int(r) for r in args.eval_roots],
                      "quick": bool(args.quick), "notes": payload["notes"], "skipped": payload["skipped"]},
              "preflight": payload["preflight"], "preflight_choice": {t: (payload["preflight"].get(t) or {}).get("reason") for t in tasks},
              "references": refs_out, "bullet_density": payload["density"], "coverage": payload["coverage"],
              "truncation": payload["truncation"], "learners": learners, "table": table, "verdict": verdicts,
              "equivalence": payload["equivalence"], "encoder": payload["parity"], "encoder_error": SMOKE_ERROR,
              "base_datasets": payload["base"],
              "majority_floor": {"frozen_18_class_reference": float(DAGGER.MAJORITY_FLOOR_REFERENCE),
                                 "source": "V900-01 18-class label prior (gate/lure); edge/window are measured in this batch",
                                 "measured_train_17_class": {t: {"majority_action_17": labels[t].get("majority_action_17"),
                                                                 "majority_share_17": round(float(labels[t].get("majority_share_17") or 0.0), 4),
                                                                 "majority_action_18": labels[t].get("majority_action_18"),
                                                                 "majority_share_18": round(float(labels[t].get("majority_share_18") or 0.0), 4)} for t in labels},
                                 "note": "the majority-class floor is reported next to every fit; the conclusion reads the 17-class view"},
              "class_views": CLASS_VIEWS, "hard_conditions": hard, "phases": rows,
              "blocks_skipped_for_budget": payload["skipped"], "budget": budget_block}
    write_json(out_path, result)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "table": table, "verdicts": {t: (verdicts.get(t) or {}).get("reading") for t in tasks},
                          "decisions_used": budget.used, "carried": carried, "skipped": payload["skipped"],
                          "cumulative": carried + budget.used, "wall_seconds": round(elapsed, 2)}, ensure_ascii=False, indent=1))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
