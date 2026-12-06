"""V900-03/b5 round 1: consequence preferences sampled on the *student's own* trajectory.

b2/b4 sampled consequence points on the frozen continuation policy; this round negates only
that choice: the 19-branch tables are enumerated at states a **frozen student pi_0** actually
visits on ``9000-9015``.

1. ``pi_0`` = A-arm BC recipe (74-dim, ``[64, 64]``, Adam 3e-3, batch 128, 600 updates, seed 0,
   labels ``geometry_full``); it must reproduce the frozen A arm.
2. Candidates: ``frame in [32, 168]`` step 8, ``active projectiles >= 16``, from pi_0's run.
3. 19 branches per candidate: 17 representative first actions + merged ``9 == 0`` + one
   zero-intervention control, each from ``Arena.snapshot()``, overriding only the first
   decision (2 game frames) and continuing with pi_0. Accept the first candidates with
   ``survivors in [2, 16]`` and >= 2 distinct terminal frames (cap 2 per root).
4. ``pi_1``: from scratch on the continuous consequence order
   ``(consequence_frame, clearance_margin)`` Bradley-Terry pairs, same recipe, inits 0/1/2.
5. Panel ``range(9100, 9112)`` x ``{train, holdout}`` with in-batch references
   ``geometry_no_goal`` (4/12 + 2/12), ``geometry_full`` (12/12 + 12/12), ``best_constant``
   (5), ``constant_0``, ``random``, ``pi_0``.

Reuses read-only ``tools/rl/v900_aux_objective.py`` (encoder, budget, recipe, preference
accounting, evaluation, paired statistics) and ``v900_consequence_arena.py``
(``static_gap8``, ``digest_state``). No engine, ``torch`` single-threaded::

    python -B tools/rl/v900_iter_consequence.py --out .tmp_v900_V900-03_b5/round_1.json \\
        --max-decisions 40000
"""

from __future__ import annotations
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from touhou_rl.training_arena import Arena, Event, Task, geometry_action  # noqa: E402
from touhou_rl.training_arena.scenarios import TTL  # noqa: E402

SCHEMA, BATCH, WORK_ORDER = "v900.iter_consequence/1", "V900-03/b5", "V900-03"
TRAIN_ROOTS, EVAL_ROOTS = tuple(range(9000, 9016)), tuple(range(9100, 9112))
FAMILIES, TASK_NAME, DIFFICULTY = ("train", "holdout"), "gate", 1
FRAME_MIN, FRAME_MAX, FRAME_STEP = 32, 168, 8
MIN_ACTIVE_PROJECTILES, MIN_SURVIVORS, MAX_SURVIVORS, MIN_DISTINCT_TERMINAL = 16, 2, 16, 2
BRANCHES_PER_POINT, ROOT_POINT_CAP = 19, 2            # 17 rolled out + merged 9 + zero control
POINTS_TARGET, POINTS_FULL, INITS = 6, 12, (0, 1, 2)  # 12 points need ~57k decisions
AUX_PATH = REPO / "tools" / "rl" / "v900_aux_objective.py"
CON_PATH = REPO / "tools" / "rl" / "v900_consequence_arena.py"
EXPECTED_A_ARM_TOP1 = 0.8200231194496155
EXPECTED = {"geometry_no_goal": {"train": 4, "holdout": 2},
            "geometry_full": {"train": 12, "holdout": 12},
            "best_constant": {"train": 0, "holdout": 0},
            "constant_0": {"train": 0, "holdout": 0},
            "random": {"train": 0, "holdout": 0},
            "pi_0": {"train": 0, "holdout": 0}}
BEST_CONSTANT_ACTION, MAJORITY_FLOOR_REFERENCE = 5, 0.6765
BOOTSTRAP_RESAMPLES, TOTAL_DECISIONS, EVAL_RESERVE = 20000, 40000, 10000
PRIMARY_VIEW, OUT_DIR = "17", REPO / ".tmp_v900_V900-03_b5"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUX = load_module("v900_aux_objective_reuse", AUX_PATH)
CON = load_module("v900_consequence_arena_reuse", CON_PATH)
FRAME_GRID = tuple(range(FRAME_MIN, FRAME_MAX + 1, FRAME_STEP))


def _default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value.tolist() if isinstance(value, np.ndarray) else str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=_default) + "\n",
                    encoding="utf-8")


def run_branch(budget, snapshot: dict, override, policy) -> dict:
    """One branch: optional one-decision override (2 game frames), then pi_0 to the end.

    Accounting frozen to b2/b3: censored consequence at the natural end (216 on survival) plus
    the continuous clearance margin over the states actually visited (a hit branch drops the
    pre-step value of its fatal step, so it is scored on the room it had while alive).
    """
    arena = Arena(pixels=False)
    arena.restore(snapshot)
    clearances, trace = [], []
    events = decisions = 0
    first_hit = first_action = None
    budget.start_episode()
    try:
        with budget.phases("branches"):
            if override is not None:
                budget.spend()
                clearances.append(CON.static_gap8(arena.position, arena.projectiles))
                arena.step(int(override))
                decisions, first_action = 1, int(override)
                events |= int(arena.get_events())
                trace.append(CON.digest_state(arena))
                first_hit = int(arena.frame) if arena.outcome == Event.HIT else None
            while not arena.done:
                action = int(policy(arena))
                first_action = action if first_action is None else first_action
                budget.spend()
                clearances.append(CON.static_gap8(arena.position, arena.projectiles))
                arena.step(action)
                decisions += 1
                events |= int(arena.get_events())
                trace.append(CON.digest_state(arena))
                if first_hit is None and arena.outcome == Event.HIT:
                    first_hit = int(arena.frame)
    finally:
        budget.end_episode()
    if first_hit is not None and clearances:
        clearances = clearances[:-1]
    finite = [value for value in clearances if np.isfinite(value)]
    margin = min(finite) if finite else CON.MARGIN_SENTINEL
    return {"action": None if override is None else int(override),
            "first_action": first_action, "survived_frames": int(arena.frame),
            "first_hit_frame": first_hit, "censored": bool(first_hit is None),
            "consequence_frame": int(first_hit if first_hit is not None else AUX.DURATION),
            "clearance_margin": float(round(margin, 6)),
            "outcome": arena.outcome.name.lower(),
            "success": bool(arena.outcome == Event.SUCCESS), "events": int(events),
            "event_names": AUX.event_names(events), "decisions": int(decisions),
            "trace_sha256": CON.trace_sha256(trace)}


def probe_actions(state: dict) -> tuple[int, ...]:
    """Standing still and the worst projected move: both are state-only choices."""
    worst = int(np.argmin(AUX.safety_scores(state["position"], state["projectiles"])))
    return tuple(sorted({0, 0 if worst == AUX.MERGED_ACTION else worst}))


def enumerate_point(budget, snapshot: dict, policy) -> dict:
    """17 rolled-out actions plus the merged ``9 == 0`` copy; the zero control is not run here."""
    branches: dict[int, dict] = {}
    for action in probe_actions(snapshot["state"]):
        if budget.used >= budget.limit:
            return {"branches": branches, "probe_passed": False, "stop": "budget"}
        branches[action] = run_branch(budget, snapshot, action, policy)
    # The all-survive shortcut needs two *distinct* probes; a collapsed probe set (the worst
    # projected move is standing still) proves nothing about the other 16 actions.
    if len(branches) > 1 and all(branches[action]["censored"] for action in branches):
        return {"branches": branches, "probe_passed": True, "stop": "probe_actions_survive"}
    for action in AUX.REPRESENTATIVES:
        if action not in branches:
            if budget.used >= budget.limit:
                return {"branches": branches, "probe_passed": False, "stop": "budget"}
            branches[action] = run_branch(budget, snapshot, action, policy)
    branches[AUX.MERGED_ACTION] = branches[0]
    return {"branches": branches, "probe_passed": False, "stop": None}


def classify(branches: dict[int, dict]) -> dict:
    """Accept filter: 2 <= survivors <= 16 and >= 2 distinct terminal frames."""
    terminal = {action: int(branches[action]["consequence_frame"]) for action in range(AUX.ACTIONS)}
    survivors = int(sum(1 for action in range(AUX.ACTIONS) if branches[action]["censored"]))
    distinct = len(set(terminal.values()))
    reason = ("all_die" if survivors < MIN_SURVIVORS else
              "all_survive" if survivors > MAX_SURVIVORS else
              "single_terminal_frame" if distinct < MIN_DISTINCT_TERMINAL else "accept")
    return {"reason": reason, "survivors": survivors, "distinct_terminal_frames": distinct,
            "terminal": terminal}


def pi0_candidates(budget, model, *, smoke, parity) -> dict:
    """Free run of pi_0 on the training roots; snapshots on the frozen frame/active grid."""
    policy = AUX.mlp_policy(model, merge_zero_nine=True)
    candidates, roots = [], []
    with budget.phases("pi0_trace"):
        for root in TRAIN_ROOTS:
            arena = Arena(pixels=False)
            arena.reset(int(root), Task(TASK_NAME, DIFFICULTY, "train"))
            budget.start_episode()
            try:
                while not arena.done:
                    frame = int(arena.frame)
                    active = int((arena.projectiles[:, TTL] > 0).sum())
                    if frame in FRAME_GRID and active >= MIN_ACTIVE_PROJECTILES:
                        candidates.append({"root": int(root), "frame": frame, "active": active,
                                           "position": [int(v) for v in arena.position],
                                           "pi0_action": int(policy(arena)),
                                           "snapshot": arena.snapshot()})
                    budget.spend()
                    AUX.check_parity(parity, smoke, arena, "pi0_trace")
                    arena.step(int(policy(arena)))
            finally:
                budget.end_episode()
            roots.append({"root": int(root), "frames": int(arena.frame),
                          "outcome": arena.outcome.name.lower()})
    return {"candidates": candidates, "roots": roots}


def fit_preference(states: np.ndarray, pairs: list, *, init: int, view: str) -> dict:
    """From-scratch Bradley-Terry on the consequence order; the A-arm recipe otherwise."""
    torch.manual_seed(init)
    model = AUX.new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=AUX.FIT_LR)
    generator = torch.Generator().manual_seed(init)
    tensors = AUX.pair_tensors(pairs)
    state_tensor = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32))
    trace, started = [], time.perf_counter()
    for _ in range(AUX.FIT_UPDATES):
        sample = torch.randint(len(tensors["index"]),
                               (min(AUX.FIT_BATCH, len(tensors["index"])),), generator=generator)
        loss = AUX.bradley_terry(model(state_tensor), tensors, sample)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(float(loss.item()))
    seconds = time.perf_counter() - started
    model.eval()
    with torch.inference_mode():
        metrics = AUX.preference_metrics(model(state_tensor), tensors)
    return {"model": model, "fit": {
        "objective": "pairwise_bradley_terry", "view": view,
        "target": "continuous_consequence_order (consequence_frame, clearance_margin)",
        "init": int(init), "updates": int(AUX.FIT_UPDATES), "batch": int(AUX.FIT_BATCH),
        "lr": float(AUX.FIT_LR), "pairs": int(len(pairs)),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "wall_clock_seconds": seconds, "loss_first": trace[0] if trace else None,
        "loss_last": trace[-1] if trace else None, "train_pair_metrics": metrics,
        "weights_sha256": AUX.model_digest(model)}}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT_DIR / "round_1.json"))
    parser.add_argument("--max-decisions", type=int, default=TOTAL_DECISIONS)
    parser.add_argument("--points", type=int, default=POINTS_TARGET)
    parser.add_argument("--inits", default=",".join(str(init) for init in INITS))
    parser.add_argument("--eval-reserve", type=int, default=EVAL_RESERVE)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    started = time.time()
    inits = tuple(int(part) for part in args.inits.split(",") if part.strip())
    budget = AUX.Budget(limit=int(args.max_decisions))
    result: dict = {
        "schema": SCHEMA, "tool": "tools/rl/v900_iter_consequence.py", "batch": BATCH,
        "work_order": WORK_ORDER, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                 time.gmtime()),
        "host": {"platform": sys.platform, "python": sys.version.split()[0],
                 "numpy": np.__version__, "torch": torch.__version__,
                 "torch_threads": int(torch.get_num_threads()), "git": AUX.git_identity(),
                 "engine_episodes": 0},
        "design": {
            "point_source": "pi_0 own trajectory (student states), the only change versus "
                            "b2/b4 which sampled on the frozen continuation policy",
            "train_roots": list(TRAIN_ROOTS), "eval_roots": list(EVAL_ROOTS),
            "families": list(FAMILIES), "frame_grid": list(FRAME_GRID),
            "min_active_projectiles": MIN_ACTIVE_PROJECTILES,
            "accept_filter": {"min_survivors": MIN_SURVIVORS, "max_survivors": MAX_SURVIVORS,
                              "min_distinct_terminal_frames": MIN_DISTINCT_TERMINAL},
            "branches_per_point": BRANCHES_PER_POINT, "root_point_cap": ROOT_POINT_CAP,
            "point_order": "frame-major round-robin over roots",
            "points_target": int(args.points), "points_full_target": POINTS_FULL,
            "points_target_note": "the work order asks for 12 points, but the measured "
                                  "student-trajectory accept rate is ~8% at ~400 decisions per "
                                  "enumeration, so 12 points need ~57k decisions; the budget "
                                  "fallback is 6 points keeping 3 (cheap) inits",
            "inits": list(inits),
            "decision_unit": "one decision = 2 game frames; the override covers the first "
                             "decision only, the continuation is pi_0",
            "views": {"18": "all 18 actions", "17": "merge action 9 into 0 (same velocity)"},
            "primary_view": PRIMARY_VIEW,
            "references_measured_in_batch": ["geometry_no_goal", "geometry_full",
                                             "best_constant", "constant_0", "random", "pi_0"]},
        "encoder_parity": AUX.new_parity(),
        "stages": [], "hard_conditions": {}, "completed": False, "incomplete_reasons": []}
    smoke = AUX.load_smoke_module()
    parity = result["encoder_parity"]
    # -- stage 1: A-arm dataset, pi_0, its own closed loop ------------------
    with budget.phases("a_arm:collection"):
        dataset = AUX.collect_teacher(budget, TRAIN_ROOTS, smoke=smoke, parity=parity)
    state_tensor = torch.from_numpy(dataset["states"])
    target = torch.from_numpy(dataset["labels"])
    with budget.phases("fit:pi0"):
        pi0, pi0_fit = AUX.fit_bc(state_tensor, target, init=0)
    pi0_fit["bc"] = AUX.bc_metrics(pi0, state_tensor, target)
    pi0_fit["reproduces_a_arm_top1"] = bool(
        abs(pi0_fit["bc"]["top1_18"] - EXPECTED_A_ARM_TOP1) < 1e-12)
    pi0_fit["expected_top1"] = EXPECTED_A_ARM_TOP1
    result["pi0"] = {"recipe": "A-arm bc_only: 74-dim, [64, 64], Adam 3e-3, batch 128, "
                               "600 updates, seed 0, labels geometry_full",
                     "rows": dataset["rows"], "fit": pi0_fit, "source": "this batch"}
    pi0_cells = AUX.evaluate_model(budget, "pi_0", pi0, merge_zero_nine=True, roots=EVAL_ROOTS,
                                   smoke=smoke, parity=parity)
    result["closed_loop"] = {"pi_0": {"kind": "frozen_student", "init": 0,
                                      "summary": AUX.public_cells(pi0_cells)}}
    result["pi0"]["closed_loop"] = AUX.successes(pi0_cells)
    result["stages"].append("pi0")
    write_json(OUT_DIR / "stage_pi0.json", {k: result[k] for k in ("pi0", "encoder_parity")})
    if not args.quiet:
        print(f"[pi0] top1={pi0_fit['bc']['top1_18']:.10f} "
              f"closed={result['pi0']['closed_loop']} used={budget.used}", flush=True)
    # -- stage 2: candidate pool on pi_0's own trajectory ------------------
    pool = pi0_candidates(budget, pi0, smoke=smoke, parity=parity)
    candidates = sorted(pool["candidates"], key=lambda item: (item["frame"], item["root"]))
    screening = {"candidates": len(candidates), "considered": 0, "enumerated": 0,
                 "rejections": {}, "stop_reason": None, "points": [],
                 "order": "frame-major round-robin over roots", "root_point_cap": ROOT_POINT_CAP}
    result["point_pool"] = {"roots": pool["roots"], "candidates": len(candidates),
                            "frame_grid": list(FRAME_GRID),
                            "candidate_frames": [item["frame"] for item in candidates],
                            "candidate_roots": [item["root"] for item in candidates]}
    result["stages"].append("point_pool")
    write_json(OUT_DIR / "stage_pool.json", {"point_pool": result["point_pool"],
                                             "encoder_parity": parity,
                                             "decisions_used": budget.used})
    if not args.quiet:
        print(f"[pool] candidates={len(candidates)} used={budget.used}", flush=True)
    # -- stage 3: 19-branch enumeration, then the zero-intervention control -
    policy = AUX.mlp_policy(pi0, merge_zero_nine=False)      # raw action, 9 is legal
    zero_policy = AUX.mlp_policy(pi0, merge_zero_nine=True)
    tables: list[dict] = []
    accepted_states: list[dict] = []
    per_root: dict[int, int] = {}
    equivalence = {"checks_total": 0, "checks_passed": 0, "per_point": []}

    def reject(reason: str) -> None:
        screening["rejections"][reason] = 1 + screening["rejections"].get(reason, 0)

    with budget.phases("screening"):
        for candidate in candidates:
            if len(tables) >= int(args.points):
                screening["stop_reason"] = "target_reached"
                break
            if per_root.get(candidate["root"], 0) >= ROOT_POINT_CAP:
                reject("root_point_cap")
                continue
            worst = BRANCHES_PER_POINT * ((AUX.DURATION - candidate["frame"]) // 2 + 1)
            if budget.used + worst + int(args.eval_reserve) > budget.limit:
                screening["stop_reason"] = "budget_guard"
                break
            screening["considered"] += 1
            rollout = enumerate_point(budget, candidate["snapshot"], policy)
            if rollout["stop"] == "budget":
                screening["stop_reason"] = "budget_guard"
                break
            screening["enumerated"] += 1
            if rollout["probe_passed"]:
                reject("probe_actions_survive")
                continue
            branches = rollout["branches"]
            verdict = classify(branches)
            if verdict["reason"] != "accept":
                reject(verdict["reason"])
                continue
            zero = run_branch(budget, candidate["snapshot"], None, zero_policy)
            own = branches.get(int(zero["first_action"]))
            similar = bool(own is not None and own["trace_sha256"] == zero["trace_sha256"]
                           and own["decisions"] == zero["decisions"])
            check = {"root": candidate["root"], "frame": candidate["frame"],
                     "pi0_action": candidate["pi0_action"],
                     "zero_first_action": zero["first_action"],
                     "first_action_matches": bool(zero["first_action"] is not None
                                                  and int(zero["first_action"])
                                                  == int(candidate["pi0_action"])),
                     "zero_trace_sha256": zero["trace_sha256"],
                     "own_trace_sha256": own["trace_sha256"] if own else None,
                     "zero_vs_own_equal": similar}
            check["passed"] = bool(check["first_action_matches"] and similar)
            equivalence["checks_total"] += 1
            equivalence["checks_passed"] += int(check["passed"])
            equivalence["per_point"].append(check)
            index = len(tables)
            point_arena = Arena(pixels=False)
            point_arena.restore(candidate["snapshot"])
            point_state = AUX.encode(point_arena)
            AUX.check_parity(parity, smoke, point_arena, "point_state")
            accepted_states.append({"state": point_state,
                                    "state_sha256": AUX.array_sha256(point_state)})
            tables.append({
                "index": index, "root": candidate["root"], "frame": candidate["frame"],
                "active": candidate["active"], "position": candidate["position"],
                "branches": branches, "state_sha256": accepted_states[index]["state_sha256"],
                "survivors": verdict["survivors"],
                "distinct_terminal_frames": verdict["distinct_terminal_frames"],
                "screening_decisions": zero["decisions"] + sum(
                    branches[action]["decisions"] for action in range(AUX.ACTIONS)
                    if action != AUX.MERGED_ACTION),
                "zero_intervention": zero})
            screening["points"].append({"index": index, "root": candidate["root"],
                                        "frame": candidate["frame"],
                                        "survivors": verdict["survivors"],
                                        "distinct_terminal_frames":
                                            verdict["distinct_terminal_frames"]})
            per_root[candidate["root"]] = per_root.get(candidate["root"], 0) + 1
    if screening["stop_reason"] is None:
        screening["stop_reason"] = "candidates_exhausted"
    equivalence["all_passed"] = bool(equivalence["checks_passed"] == equivalence["checks_total"]
                                     and equivalence["checks_total"] > 0)
    result["screening"] = screening
    result["points"] = tables
    result["equivalence"] = equivalence
    result["stages"].append("branches")
    write_json(OUT_DIR / "stage_branches.json",
               {"screening": screening, "points": tables, "equivalence": equivalence,
                "decisions_used": budget.used, "encoder_parity": parity})
    if not args.quiet:
        print(f"[branches] points={len(tables)} enum={screening['enumerated']} "
              f"stop={screening['stop_reason']} used={budget.used} "
              f"equiv={equivalence['checks_passed']}/{equivalence['checks_total']}", flush=True)
    if len(tables) < 2:
        result["incomplete_reasons"].append(
            f"only {len(tables)} point(s) qualified; need >= 2 for a preference dataset")
    # -- stage 4: preference accounting (18 and 17 views) ------------------
    preferences = AUX.build_preferences(tables) if tables else None
    if preferences:
        totals = preferences["totals"]
        result["labels"] = {"totals": totals, "per_point": preferences["per_point"],
                            "tie_gradient": AUX.tie_gradient(preferences["metrics"])}
        result["labels"]["preference_pairs"] = {
            view: {"pairs": len(preferences["pairs"][f"continuous_{view}"]),
                   "fraction_of_all_pairs": totals[view]["continuous_fraction"]}
            for view in ("18", "17")}
        result["stages"].append("labels")
        write_json(OUT_DIR / "stage_labels.json", {k: result[k] for k in ("labels", "screening")})
        if not args.quiet:
            print(f"[labels] pairs17={len(preferences['pairs']['continuous_17'])} "
                  f"frac17={totals['17']['continuous_fraction']:.4f} "
                  f"clear17={totals['17']['clear_fraction']:.4f}", flush=True)
    # -- stage 5: pi_1 from scratch ----------------------------------------
    models: dict[str, torch.nn.Module] = {}
    if preferences and preferences["pairs"][f"continuous_{PRIMARY_VIEW}"]:
        point_states = np.stack([item["state"] for item in accepted_states])
        pairs = preferences["pairs"][f"continuous_{PRIMARY_VIEW}"]
        result["fit"] = {"view": PRIMARY_VIEW, "pairs": int(len(pairs)), "per_init": {}}
        for init in inits:
            fitted = fit_preference(point_states, pairs, init=init, view=PRIMARY_VIEW)
            models[str(init)] = fitted["model"]
            result["fit"]["per_init"][str(init)] = fitted["fit"]
            result["stages"].append(f"fit:init{init}")
            if not args.quiet:
                print(f"[fit] init{init} pairs={len(pairs)} "
                      f"acc={fitted['fit']['train_pair_metrics']['accuracy']:.4f}", flush=True)
        write_json(OUT_DIR / "stage_fit.json",
                   {"fit": result["fit"], "labels": result.get("labels")})
    elif tables:
        result["incomplete_reasons"].append("no continuous preference pair to train on")
    if not models:
        result["incomplete_reasons"].append("pi_1 not trained")
    # -- stage 6: panel evaluation, references measured in the same batch --
    arms = {"geometry_no_goal": lambda root, family: (lambda arena: AUX.continuation_action(arena)),
            "geometry_full": lambda root, family: geometry_action,
            "best_constant": lambda root, family: (lambda arena, k=BEST_CONSTANT_ACTION: k),
            "constant_0": lambda root, family: (lambda arena: 0),
            "random": lambda root, family: (lambda arena, rng=np.random.default_rng(
                [0, int(root)]): int(rng.integers(AUX.ACTIONS)))}
    cells = {"pi_0": pi0_cells}
    priority = (["geometry_no_goal"] + [f"pi_1:{key}" for key in models]
                + ["geometry_full", "best_constant", "constant_0", "random"])
    for name in priority:
        if budget.used + len(EVAL_ROOTS) * 2 * AUX.EPISODE_DECISION_CAP > budget.limit:
            result["incomplete_reasons"].append(f"eval skipped: {name}")
            continue
        if name.startswith("pi_1:"):
            key = name.split(":", 1)[1]
            cells[name] = AUX.evaluate_model(budget, name, models[key], merge_zero_nine=True,
                                             roots=EVAL_ROOTS, smoke=smoke, parity=parity)
            kind = {"kind": "pi_1", "init": int(key)}
        else:
            cells[name] = AUX.evaluate_arm(budget, name, arms[name], EVAL_ROOTS, smoke=smoke,
                                           parity=parity)
            kind = {"kind": "reference"}
        result["closed_loop"][name.replace(":", "_")] = {
            **kind, "summary": AUX.public_cells(cells[name])}
    result["successes"] = {name: AUX.successes(cell) for name, cell in cells.items()}
    reference = cells.get("geometry_no_goal")
    if reference is not None:
        result["references"] = {
            name: {"measured": AUX.successes(cells[name]), "frozen_expected": frozen,
                   "matches_frozen": bool(AUX.successes(cells[name]) == frozen)}
            for name, frozen in EXPECTED.items() if name in cells}
        result["references"]["best_constant"]["action"] = BEST_CONSTANT_ACTION
        result["references"]["majority_floor_reference"] = MAJORITY_FLOOR_REFERENCE
        result["gate"] = AUX.settle_arm({key: cells[f"pi_1:{key}"] for key in models},
                                        reference, inits=tuple(int(k) for k in models),
                                        resamples=BOOTSTRAP_RESAMPLES)
        result["gate"]["pi_0"] = AUX.settle_arm({"0": cells["pi_0"]}, reference, inits=(0,),
                                                resamples=BOOTSTRAP_RESAMPLES)
    result["stages"].append("eval")
    # -- hard conditions ---------------------------------------------------
    rows, sum_matches = budget.report_phases()
    result["budget"] = {"limit_decisions": budget.limit, "decisions_used": budget.used,
                        "remaining_decisions": budget.remaining, "episodes": budget.episodes,
                        "phases": rows, "phase_sum_matches_used": sum_matches,
                        "eval_reserve": int(args.eval_reserve),
                        "cpu_wall_clock_seconds": time.time() - started}
    references = result.get("references", {})
    conditions = [
        ("encoder_parity_max_abs_diff_zero", bool(parity["states_checked"]
                                                  and parity["max_abs_diff"] == 0.0
                                                  and parity["array_equal"])),
        ("zero_intervention_equivalence_all_pass", equivalence["all_passed"]),
        ("phase_sum_equals_decisions_used", sum_matches),
        ("geometry_no_goal_reproduced",
         bool(references.get("geometry_no_goal", {}).get("matches_frozen"))),
        ("geometry_full_reproduced",
         bool(references.get("geometry_full", {}).get("matches_frozen"))),
        ("pi_0_reproduces_a_arm_top1", bool(pi0_fit["reproduces_a_arm_top1"])),
        ("pi_0_reproduces_a_arm_closed_loop",
         bool(references.get("pi_0", {}).get("matches_frozen"))),
        ("budget_respected", bool(budget.used <= budget.limit))]
    result["hard_conditions"] = {name: bool(value) for name, value in conditions}
    result["hard_conditions"].update({
        "encoder_states_checked": int(parity["states_checked"]),
        "zero_intervention_checks": f"{equivalence['checks_passed']}/"
                                    f"{equivalence['checks_total']}",
        "points_found": int(len(tables)), "points_required": 2,
        "pi_1_inits_trained": len(models), "engine_episodes": 0})
    failed = [name for name, value in conditions if not value]
    result["hard_conditions"]["all_required_passed"] = not failed
    result["hard_conditions"]["failed"] = failed
    if failed:
        result["incomplete_reasons"].append(f"hard conditions failed: {failed}")
    result["completed"] = bool(not result["incomplete_reasons"] and tables and models)
    gate = result.get("gate", {})
    result["conclusion"] = {
        "points": len(tables), "points_target": int(args.points),
        "screening_stop_reason": screening["stop_reason"],
        "candidate_pool": screening["candidates"],
        "pi0_closed_loop": result["pi0"]["closed_loop"],
        "pi1_successes": {key: AUX.successes(cells[f"pi_1:{key}"]) for key in models
                          if f"pi_1:{key}" in cells},
        "gate_inits_passing_both_families": gate.get("inits_passing_both_families"),
        "gate_readme": gate.get("readme_gate"),
        "mean_frames": {name: {family: round(cell[family]["mean_frames"], 1)
                               for family in FAMILIES} for name, cell in cells.items()},
        "decisions_used": budget.used, "wall_clock_seconds": round(time.time() - started, 1)}
    write_json(Path(args.out), result)
    if not args.quiet:
        print(f"[round1] completed={result['completed']} decisions={budget.used}/"
              f"{budget.limit} phases_sum_ok={sum_matches} pts={len(tables)} "
              f"seconds={time.time() - started:.1f}", flush=True)
        print(f"[pi1] {result['conclusion']['pi1_successes']}", flush=True)
        print(f"[gate] {result['conclusion']['gate_inits_passing_both_families']} "
              f"{result['conclusion']['gate_readme']}", flush=True)
        print(f"[refs] " + json.dumps({k: v.get("measured") for k, v in references.items()
                                      if isinstance(v, dict)}), flush=True)
        print(f"[hard] {result['hard_conditions']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
