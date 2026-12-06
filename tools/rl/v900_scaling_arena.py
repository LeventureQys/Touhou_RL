"""V900-03 batch b4 -- does the consequence-preference arm improve when the point count N grows?

b2 closed the loop 0/12 on 27 consequence points and passed the strict gate 0/3. Two readings:
``H_coverage`` (27 distinct states under-cover the panel, so more points help) versus
``H_horizon`` (single-step preferences are not composable, so more points cannot help).
PREREGISTRATION freezes the predictions: H_coverage -> successes rise monotonically with N and
the panel-to-point distance falls; H_horizon -> every N stays ~0, only the distance falls.

The b2 protocol is not re-derived: the frozen b2 module is imported by path and reused verbatim
(Budget, encode, continuation_trajectory, enumerate_branches, evaluate_candidate, evaluate_point,
build_preferences, fit_pairs, fit_view_metrics, evaluate_model, settle_arm). This file adds only
the scaling axis. Tier 27 is the b2 pool (same roots/frames, re-enumerated so this batch owns
every branch table); tiers 54/108 keep screening the same roots 9000-9031 under the same
candidate filter, ordering and accept filter, and each tier is trained, evaluated and written to
its own ``scaling_N{N}.json`` before the next tier starts. Only b2's two screening caps are
relaxed (5/8 -> 12/24), because those caps are what capped the pool at 27. Offline in the in-repo
arena: zero real TH08 episodes, no asset, no network, 1 torch thread, <= 220,000 decisions.
"""

from __future__ import annotations

import argparse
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
from touhou_rl.training_arena import Arena, Task, geometry_action  # noqa: E402

SCHEMA, BATCH, TOOL = "v900.scaling_arena/1", "V900-03/b4", "tools/rl/v900_scaling_arena.py"
B2_TOOL, OUT_DIR = REPO / "tools/rl/v900_consequence_arena.py", REPO / ".tmp_v900_V900-03_b4"
B2_RESULT = REPO / ".tmp_v900_V900-03_b2/consequence_arena.json"
TIERS, INITS, VIEWS, PRIMARY_VIEW = (27, 54, 108), (0, 1, 2), ("17", "18"), "17"
POINT_ROOTS, EVAL_ROOTS = tuple(range(9000, 9032)), tuple(range(9100, 9112))
FAMILIES, TASK, DIFFICULTY = ("train", "holdout"), "gate", 1
RESAMPLES, DECISION_LIMIT, SCREEN_CAP = 20000, 220000, 70000    # prereg: >= 20,000 resamples
POINTS_PER_ROOT, ATTEMPTS_PER_ROOT = 12, 24                     # b2 used 5 / 8
PANEL_POLICY = "geometry_full (touhou_rl.training_arena.geometry_action)"
PREREGISTRATION = {
    "frozen_before_evaluation": True,
    "hypotheses": {
        "H_horizon": "single-step preferences are not composable -> adding points cannot help: "
                     "successes stay ~0 at every N, only the distance falls",
        "H_coverage": "27 distinct states under-cover the panel -> adding points helps: successes "
                      "rise monotonically with N and the distance falls with N"},
    "predictions": {"success_monotone_increasing_iff_H_coverage": True,
                    "nearest_neighbour_distance_decreasing_in_both_cases": True,
                    "discriminator": "success curve over N; the distance alone cannot separate"},
    "reported_per_tier": ["closed-loop successes (3 inits x train/holdout, views 17/18)",
                          "median/p90/max nearest-neighbour L2 distance (74 dims)",
                          "strict-preference pair fraction and mean best tie-set size",
                          "strict gate: per-init root-level paired bootstrap (>= 20,000) and the "
                          "exact sign test versus geometry_no_goal"],
    "not_reinterpreted_after_the_fact": True}


def load_b2():
    spec = importlib.util.spec_from_file_location("v900_consequence_arena_b2", B2_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                    encoding="utf-8")


def nn_stats(query: np.ndarray, reference: np.ndarray, *, block: int = 256) -> dict:
    """Nearest-neighbour L2 distance from every query state to the reference point set."""
    best = np.empty(len(query), dtype=np.float64)
    for start in range(0, len(query), block):
        chunk = query[start:start + block].astype(np.float64)
        best[start:start + block] = np.sqrt(
            ((chunk[:, None, :] - reference[None, :, :].astype(np.float64)) ** 2).sum(-1).min(1))
    return {"distance": "L2 (74 dims, no normalisation)", "query_states": int(len(query)),
            "reference_points": int(len(reference)), "median": float(np.median(best)),
            "p90": float(np.percentile(best, 90)), "max": float(best.max()),
            "mean": float(best.mean())}


def spread_stats(states: np.ndarray) -> dict:
    """Internal density of the point set: mean pairwise and nearest-neighbour distance."""
    values = states.astype(np.float64)
    if len(values) < 2:
        return {"points": int(len(values)), "mean_pairwise": 0.0, "median_nn": 0.0}
    distance = np.sqrt(((values[:, None, :] - values[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(distance, np.inf)
    return {"points": int(len(values)),
            "mean_pairwise": float(distance[np.triu_indices(len(values), 1)].mean()),
            "median_nn": float(np.median(distance.min(axis=1)))}


def reference_block(frozen: dict) -> dict:
    """The frozen comparison arms, read from the b2 artifact (same panel, same policies)."""
    block = {name: {family: int(frozen["closed_loop"][name]["cells"][family]["successes"])
                    for family in FAMILIES} for name in (
        "geometry_no_goal", "geometry_full", "best_constant", "constant_0", "random")}
    arm = frozen["references"]["a_arm"]["measured"]
    block["best_constant_action"] = int(frozen["design"]["references"]["best_constant"]["action"])
    block["a_arm"] = {family: {init: int(value) for init, value in values.items()}
                      for family, values in arm["success"].items()}
    block["a_arm_fit_top1"] = {init: float(value) for init, value in arm["fit_top1"].items()}
    block["majority_floor_18"] = float(frozen["design"]["references"]["majority_floor_18"])
    block["source"] = "V900-03/b2 artifact: deterministic reference arms on the same 12+12 panel"
    return block


def panel_states(b2, budget, roots, tag: str, families=FAMILIES):
    """Decision states of the fixed geometry policy on the panel (the distance query set)."""
    states, families_out = [], []
    with budget.phases(tag):
        for family in families:
            for root in roots:
                arena = Arena(pixels=False)
                arena.reset(int(root), Task(TASK, DIFFICULTY, family))
                budget.start_episode()
                try:
                    while not arena.done:
                        budget.spend()
                        states.append(b2.encode(arena))
                        families_out.append(family)
                        arena.step(int(geometry_action(arena)))
                finally:
                    budget.end_episode()
    return np.stack(states), families_out


def point_from_candidate(candidate: dict, branches: dict) -> dict:
    """The dict shape ``b2.evaluate_point`` consumes (raw branches, traces still attached)."""
    return {"root": int(candidate["root"]), "frame": int(candidate["frame"]),
            "active": int(candidate["active"]), "gap8": float(candidate["gap8"]),
            "gap8_finite": bool(candidate["gap8_finite"]),
            "suffix_margin": float(candidate["suffix_margin"]),
            "death_distance": int(candidate["death_distance"]),
            "position": list(candidate["position"]), "action": int(candidate["action"]),
            "snapshot": candidate["snapshot"], "state": candidate["state"], "branches": branches}


def rebuild_b2_points(b2, budget, frozen: dict, traj: dict, limit: int | None) -> list[dict]:
    """Tier-27 point set: the b2 points, re-enumerated so this batch owns every branch table."""
    rows = {root: {row["frame"]: (index, row) for index, row in enumerate(data["rows"])}
            for root, data in traj.items()}
    points = []
    for entry in frozen["points"]:
        if limit is not None and len(points) >= limit:
            break
        root, frame = int(entry["root"]), int(entry["frame"])
        index, row = rows[root][frame]
        candidate = {"root": root, "frame": frame, "active": row["active"],
                     "gap8": b2.finite(row["gap8"]),
                     "gap8_finite": bool(math.isfinite(row["gap8"])),
                     "action": int(row["action"]), "position": row["position"],
                     "suffix_margin": float(traj[root]["suffix_margin"][index]),
                     "death_distance": int(traj[root]["death_frame"] - frame),
                     "snapshot": row["snapshot"], "state": row["state"]}
        points.append(point_from_candidate(
            candidate, b2.enumerate_branches(budget, candidate["snapshot"])["branches"]))
    return points


def screen_growth(b2, budget, traj: dict, points: list[dict], target: int, *, root_order,
                  cap: int, points_per_root: int = POINTS_PER_ROOT,
                  attempts_per_root: int = ATTEMPTS_PER_ROOT) -> dict:
    """Grow the pool under the frozen b2 filter/order/accept rule, relaxing only the two caps."""
    known: dict[int, list[int]] = {}
    for point in points:
        known.setdefault(point["root"], []).append(int(point["frame"]))
    start, added, roots_out = budget.used, 0, []
    rejections = {key: 0 for key in (b2.PREFILTER, b2.IMMEDIATE, b2.PROBE_SURVIVE,
                                     b2.REASON_ALL_DIE, b2.REASON_ALL_SURVIVE,
                                     b2.REASON_SINGLE_FRAME, b2.REASON_SEPARATION,
                                     b2.REASON_POINT_CAP, b2.REASON_ATTEMPTS, b2.REASON_ACCEPT)}
    stop_reason = "pool_exhausted"

    def reject(record, candidate, reason, **extra):
        rejections[reason] += 1
        record["discards"].append({"frame": candidate["frame"], "reason": reason, **extra})

    for root in root_order:
        if len(points) >= target:
            stop_reason = "target_reached"
            break
        if budget.used - start >= cap or budget.remaining <= 0:
            stop_reason = "screening_cap"
            break
        data = traj[int(root)]
        record = {"root": int(root), "accepted": 0, "enumerated": 0, "decisions": 0,
                  "already_points": len(known.get(int(root), [])), "discards": []}
        planned = list(known.get(int(root), []))
        candidates = [{"root": int(root), "frame": int(row["frame"]), "active": int(row["active"]),
                       "gap8": b2.finite(row["gap8"]),
                       "gap8_finite": bool(math.isfinite(row["gap8"])),
                       "action": int(row["action"]), "position": row["position"],
                       "suffix_margin": float(data["suffix_margin"][index]),
                       "death_distance": int(data["death_frame"] - int(row["frame"])),
                       "snapshot": row["snapshot"], "state": row["state"]}
                      for index, row in enumerate(data["rows"])
                      if b2.FRAME_MIN <= int(row["frame"]) <= b2.FRAME_MAX
                      and not (int(row["frame"]) - b2.FRAME_MIN) % b2.CANDIDATE_STRIDE
                      and row["active"] >= b2.MIN_ACTIVE_PROJECTILES]
        ordered = []
        for candidate in candidates:
            if data["survives"] and candidate["suffix_margin"] >= b2.PREFILTER_MARGIN_PX:
                reject(record, candidate, b2.PREFILTER)
                continue
            if not data["survives"] and candidate["death_distance"] < b2.IMMEDIATE_DEATH_FRAMES:
                reject(record, candidate, b2.IMMEDIATE)
                continue
            ordered.append(candidate)
        ordered.sort(key=b2.candidate_priority)
        attempts, before = 0, budget.used
        for candidate in ordered:
            if len(points) >= target:
                stop_reason = "target_reached"
                break
            if candidate["frame"] in planned:          # already a tier point, paid for once
                continue
            if budget.used - start >= cap or budget.remaining <= 0:
                stop_reason = "screening_cap"
                break
            if len(planned) >= points_per_root:
                reject(record, candidate, b2.REASON_POINT_CAP)
                continue
            if attempts >= attempts_per_root:
                reject(record, candidate, b2.REASON_ATTEMPTS)
                continue
            if any(abs(candidate["frame"] - frame) < b2.POINT_SEPARATION for frame in planned):
                reject(record, candidate, b2.REASON_SEPARATION)
                continue
            attempts += 1
            judged = b2.evaluate_candidate(budget, candidate, len(points),
                                           probe=bool(data["survives"]))
            record["enumerated"] += 1
            if judged["reason"] != b2.REASON_ACCEPT:
                reject(record, candidate, judged["reason"], survivors=judged["survivors"],
                       distinct_hit_frames=judged["distinct_hit_frames"])
                continue
            planned.append(int(candidate["frame"]))
            reject(record, candidate, b2.REASON_ACCEPT, survivors=judged["survivors"],
                   distinct_hit_frames=judged["distinct_hit_frames"])
            points.append(point_from_candidate(candidate, judged["branches"]))
            record["accepted"] += 1
            added += 1
        record["decisions"] = int(budget.used - before)
        roots_out.append(record)
        if stop_reason == "target_reached" and len(points) >= target:
            break
    return {"stop_reason": stop_reason, "target": int(target), "points": len(points),
            "added": int(added), "start_index": int(len(points) - added),
            "decisions": int(budget.used - start), "screening_cap": int(cap),
            "caps": {"points_per_root": int(points_per_root),
                     "attempts_per_root": int(attempts_per_root),
                     "separation_frames": int(b2.POINT_SEPARATION)},
            "rejections": rejections, "roots": roots_out}


def finish_records(b2, budget, points, frozen, *, start_index: int = 0) -> list[dict]:
    """``evaluate_point`` per point: zero-intervention/repeat equivalence + aggregates."""
    expected = {(int(entry["root"]), int(entry["frame"])): entry for entry in frozen["points"]}
    bundles = []
    for offset, point in enumerate(points):
        record = b2.evaluate_point(budget, point, start_index + offset)
        record["root"], record["frame"] = int(record["root"]), int(record["frame"])
        reference = expected.get((record["root"], record["frame"]))
        record["from_b2_pool"] = reference is not None
        record["state_sha256_matches_b2"] = (None if reference is None else bool(
            b2.array_sha256(point["state"]) == reference["state_sha256"]))
        record["state"] = point["state"]
        bundles.append(record)
    return bundles


def train_tier(b2, bundles, views, inits, updates: int) -> tuple[dict, dict, dict]:
    states = [bundle["state"] for bundle in bundles]
    records = [dict(bundle) for bundle in bundles]
    counts = b2.build_preferences(records)
    models, fits = {}, {}
    for view in views:
        pairs = counts[f"pairs{view}"]
        for init in inits:
            if not pairs:
                raise b2.BatchStopped(f"view {view}: no continuous pair to train on")
            model, fit = b2.fit_pairs(states, pairs, init=init, updates=updates)
            fit["fit_metrics_18"] = b2.fit_view_metrics(model, states, records, "18")
            fit["fit_metrics_17"] = b2.fit_view_metrics(model, states, records, "17")
            models[(view, init)], fits[(view, init)] = model, fit
    return counts, models, fits


def compact_cell(cell: dict) -> dict:
    return {"episodes": cell["episodes"], "successes": cell["successes"],
            "mean_frames": cell["mean_frames"], "median_frames": cell["median_frames"],
            "decisions": cell["decisions"], "dominant_action": cell["dominant_action"],
            "dominant_share": cell["dominant_share"],
            "action_histogram": cell["action_histogram"],
            "successes_by_seed": {str(row["seed"]): int(row["success"]) for row in cell["rows"]},
            "frames_by_seed": {str(row["seed"]): int(row["frames"]) for row in cell["rows"]}}


def label_summary(counts: dict, fits: dict, view: str) -> dict:
    totals, metrics = counts["totals"][view], fits[(view, 0)]["fit_metrics_" + view]
    return {"view": view, "pairs_total": int(totals["pairs"]),
            "resolved_both_hit": int(totals["resolved"]),
            "strict_preference_pairs": int(totals["strict"]),
            "strict_preference_fraction": float(totals["clear_fraction"]),
            "censored_pairs": int(totals["censored"]),
            "censored_fraction": float(totals["censored_fraction"]),
            "continuous_strict_fraction": float(totals["continuous_fraction"]),
            "mean_best_set_size": float(metrics["mean_best_set_size"]),
            "mean_distinguishable_in_best_set": float(metrics["mean_distinguishable_in_best_set"]),
            "mean_distinct_continuous_values": float(metrics["mean_distinct_continuous_all"]),
            "top1_set": float(metrics["top1_set"]),
            "majority_floor_set": float(metrics["majority_floor_set"]),
            "pairwise_accuracy_after": float(fits[(view, 0)]["after"]["pairwise_accuracy"])}


def gate_block(b2, cells: dict, reference: dict, inits, resamples: int) -> dict:
    views = {}
    for view in VIEWS:
        views[view] = b2.settle_arm({str(init): cells[(view, init)] for init in inits},
                                    reference, inits, resamples=resamples)
        for init in inits:
            for family in FAMILIES:
                views[view]["per_init"][str(init)][family].pop("per_root", None)
    primary = views[PRIMARY_VIEW]
    return {"views": views, "primary_view": PRIMARY_VIEW, "bootstrap_resamples": int(resamples),
            "criterion": "per init, root-level paired success difference versus geometry_no_goal: "
                         "95% bootstrap lower bound > 0 in both families, >= 2/3 inits",
            "lower_bound_gt_zero_matrix": {init: {family: bool(
                primary["per_init"][init][family]["bootstrap"]["lower_bound_gt_zero"])
                for family in FAMILIES} for init in ("0", "1", "2")},
            "inits_passing_both_families": primary["inits_passing_both_families"],
            "passed_inits": len(primary["inits_passing_both_families"]),
            "needed_inits": int(primary["readme_gate"]["needed_inits"]),
            "passed": bool(primary["readme_gate"]["passed"]),
            "max_lower_bound": {family: max(primary["per_init"][str(init)][family]["bootstrap"][
                "ci95_low"] for init in inits) for family in FAMILIES},
            "sign_tests": {str(init): {family: primary["per_init"][str(init)][family]["sign_test"]
                                       for family in FAMILIES} for init in inits}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="V900-03/b4 point-count scaling arena")
    parser.add_argument("--out", default=str(OUT_DIR / "scaling_arena.json"))
    parser.add_argument("--tiers", default="27,54,108")
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--screen-cap", type=int, default=SCREEN_CAP)
    parser.add_argument("--max-decisions", type=int, default=DECISION_LIMIT)
    parser.add_argument("--seed-points", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    started, cpu_started = time.perf_counter(), time.process_time()
    if args.quick:
        args.tiers, args.seed_points = "4", 4
        args.updates, args.resamples, args.screen_cap = min(args.updates, 40), 500, 0
        eval_roots, roots_order = EVAL_ROOTS[:2], POINT_ROOTS[:3]
    else:
        eval_roots, roots_order = EVAL_ROOTS, POINT_ROOTS
    tiers = tuple(int(value) for value in str(args.tiers).split(",") if value.strip())
    out = Path(args.out)
    b2, frozen = load_b2(), read_json(B2_RESULT)
    budget = b2.Budget(max(1, int(args.max_decisions)))
    smoke, smoke_error = b2.load_smoke_module()
    parity = {"source": "tools/rl/v900_state_smoke.py::encode", "available": smoke is not None,
              "states_checked": 0, "max_abs_diff": 0.0, "array_equal": True}
    if smoke_error:
        parity["error"] = str(smoke_error)
    result = {
        "schema": SCHEMA, "tool": TOOL, "batch": BATCH, "work_order": "V900-03",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "quick" if args.quick else "production",
        "production_protocol": bool(not args.quick),
        "host": {"platform": platform.platform(), "python": platform.python_version(),
                 "numpy": np.__version__, "torch": torch.__version__,
                 "torch_threads": int(torch.get_num_threads()), "git": b2.git_identity()},
        "question": "does the V900-03 consequence-preference arm improve with the point count N?",
        "preregistration": PREREGISTRATION,
        "reuse": {"module": str(B2_TOOL.relative_to(REPO)),
                  "artifact": str(B2_RESULT.relative_to(REPO)),
                  "artifact_sha256": b2.sha256_file(B2_RESULT),
                  "tier27_source": "the b2 point pool (roots/frames unchanged) re-enumerated here "
                                   "so this batch owns every branch table",
                  "references_from_b2": ["geometry_no_goal", "geometry_full", "best_constant",
                                         "constant_0", "random", "a_arm"]},
        "design": {"tiers": list(tiers), "eval_roots": list(eval_roots),
                   "point_roots": list(roots_order), "families": list(FAMILIES),
                   "encoder": {"features": b2.FEATURES, "neighbors": b2.NEIGHBORS,
                               "parity_requirement": "max_abs_diff == 0.0"},
                   "learner": {"objective": "pairwise_bradley_terry on the censored continuous "
                                            "consequence order (consequence_frame, "
                                            "clearance_margin)",
                               "hidden": list(b2.HIDDEN), "lr": b2.FIT_LR,
                               "batch": b2.FIT_BATCH, "updates": int(args.updates),
                               "inits": list(INITS), "torch_threads": 1},
                   "panel": {"policy": PANEL_POLICY, "query_states": None},
                   "screening_caps": {"points_per_root": POINTS_PER_ROOT,
                                      "attempts_per_root": ATTEMPTS_PER_ROOT,
                                      "why": "b2 stopped at 5/8, which capped the pool at 27 "
                                             "points; only these two caps are relaxed"}},
        "tiers": {}, "equivalence": {}, "budget": {}, "verdict": {},
        "completed": False, "incomplete_reasons": []}
    traj = {int(root): b2.continuation_trajectory(budget, int(root))
            for root in sorted({int(e["root"]) for e in frozen["points"]}) + list(roots_order)}
    points = rebuild_b2_points(b2, budget, frozen, traj, args.seed_points)
    if not args.quick and smoke is not None:
        probe = Arena(pixels=False)
        probe.reset(9000, Task(TASK, DIFFICULTY, "train"))
        with budget.phases("parity"):
            budget.start_episode()
            try:
                while not probe.done and parity["states_checked"] < 24:
                    budget.spend()
                    mine = b2.encode(probe)
                    theirs = np.asarray(smoke.encode(probe), dtype=np.float32)
                    parity["states_checked"] += 1
                    parity["max_abs_diff"] = max(parity["max_abs_diff"],
                                                 float(np.max(np.abs(mine - theirs))))
                    parity["array_equal"] = bool(parity["array_equal"]
                                                 and np.array_equal(mine, theirs))
                    probe.step(int(geometry_action(probe)))
            finally:
                budget.end_episode()
    result["encoder_parity"] = parity
    panel, panel_families = panel_states(b2, budget, eval_roots, "panel:geometry_full")
    result["design"]["panel"]["query_states"] = int(len(panel))
    result["design"]["panel"]["per_family"] = {
        family: int(sum(1 for value in panel_families if value == family)) for family in FAMILIES}
    if not args.quick:
        bc = panel_states(b2, budget, POINT_ROOTS[:16], "panel:bc", ("train",))[0]
        result["design"]["panel"]["bc_reference"] = nn_stats(panel, bc)
        result["design"]["panel"]["bc_reference"]["note"] = (
            "same query panel, 1,728 BC states as the reference set: cross-checks the distance "
            "convention against the 0.442/1.078/1.478 baseline")
    result["references"] = reference_block(frozen)
    continuation = b2.evaluate_arm(budget, "continuation_reproduction",
                                   lambda root, family: b2.continuation_action, eval_roots)
    measured = {family: int(continuation[family]["successes"]) for family in FAMILIES}
    result["equivalence"]["continuation_reproduces_geometry_no_goal"] = {
        "measured": measured, "expected": frozen["continuation"]["reproduction"]["expected"],
        "matches": (bool(measured == frozen["continuation"]["reproduction"]["expected"])
                    if not args.quick else None),
        "episodes_per_family": len(eval_roots),
        "note": "the frozen continuation policy is geometry_no_goal, so this must be 4/12+2/12"}
    reference_cells = frozen["closed_loop"]["geometry_no_goal"]["cells"]
    previous, bundles = 0, []
    for tier in tiers:
        growth = None
        if len(points) < tier and args.screen_cap > 0:
            growth = screen_growth(b2, budget, traj, points, tier, root_order=roots_order,
                                   cap=min(args.screen_cap, max(0, budget.remaining - 15000)))
            result.setdefault("screening", {})[str(tier)] = growth
        if len(points) <= previous:
            result["tiers"][str(tier)] = {
                "requested": int(tier), "actual": int(len(points)), "status": "pool_exhausted",
                "note": "no new point could be added under the frozen filter; identical to the "
                        "previous tier, so it was not retrained"}
            write_json(out, result)
            continue
        if len(bundles) < len(points):
            bundles.extend(finish_records(b2, budget, points[len(bundles):], frozen,
                                          start_index=len(bundles)))
        result["equivalence"]["zero_intervention"] = {
            "points": len(bundles),
            "zero_intervention_passed": int(sum(1 for b in bundles
                                                if b["equivalence"]["passed"])),
            "alias_0_9_passed": int(sum(1 for b in bundles if b["alias_0_9"]["passed"])),
            "state_sha256_matches_b2": int(sum(1 for b in bundles
                                               if b["state_sha256_matches_b2"])),
            "state_sha256_checked": int(sum(1 for b in bundles
                                            if b["state_sha256_matches_b2"] is not None)),
            "all_passed": bool(all(b["equivalence"]["passed"] and b["alias_0_9"]["passed"]
                                   for b in bundles))}
        counts, models, fits = train_tier(b2, bundles, VIEWS, INITS, args.updates)
        cells = {(view, init): b2.evaluate_model(
            budget, f"tier{tier}:consequence_{view}:init{init}", models[(view, init)],
            merge_zero_nine=bool(view == PRIMARY_VIEW), roots=eval_roots)
            for view in VIEWS for init in INITS}
        point_states = np.stack([bundle["state"] for bundle in bundles])
        tier_block = {
            "requested": int(tier), "actual": int(len(bundles)), "status": "evaluated",
            "shortfall": int(tier) - int(len(bundles)),
            "screening": None if growth is None else {
                key: growth[key] for key in ("stop_reason", "target", "added", "decisions",
                                             "screening_cap", "caps")},
            "successes": {view: {family: {str(init): int(
                cells[(view, init)][family]["successes"]) for init in INITS}
                for family in FAMILIES} for view in VIEWS},
            "closed_loop": {f"consequence_{view}_init{init}": {
                "view": view, "init": int(init),
                "cells": {family: compact_cell(cells[(view, init)][family])
                          for family in FAMILIES}} for view in VIEWS for init in INITS},
            "distance": nn_stats(panel, point_states),
            "point_set": {**spread_stats(point_states),
                          "added_this_tier": int(len(point_states) - previous),
                          "new_to_old": (None if not previous or previous >= len(point_states)
                                         else nn_stats(point_states[previous:],
                                                       point_states[:previous])),
                          "note": "new_to_old is the median nearest-neighbour distance from the "
                                  "points added in this tier to the previous tier's points; a "
                                  "small value means the growth rule adds near-duplicates"},
            "labels": {view: label_summary(counts, fits, view) for view in VIEWS},
            "fit": {view: {"pairs": int(len(counts[f"pairs{view}"])), "per_init": {
                str(init): {"pairs": fits[(view, init)]["pairs"],
                            "pairwise_accuracy_after": fits[(view, init)]["after"][
                                "pairwise_accuracy"],
                            "weights_sha256": fits[(view, init)]["weights_sha256"]}
                for init in INITS}} for view in VIEWS},
            "b2_identity": {
                "same_weights_as_b2": (bool(fits[(PRIMARY_VIEW, 0)]["weights_sha256"] ==
                                            frozen["fit"]["consequence_17"]["per_init"]["0"][
                                                "weights_sha256"]) if len(bundles) == 27
                                       else None),
                "note": "at N=27 the refit must reproduce b2 bit for bit"},
            "gate": gate_block(b2, cells, reference_cells, INITS, args.resamples),
            "points": [{"index": b["index"], "root": b["root"], "frame": b["frame"],
                        "active": b["active"], "gap8": round(float(b["gap8"]), 6),
                        "death_distance": b["death_distance"],
                        "continuation_action": b["continuation_action"],
                        "survivors": b["aggregate"]["survivors"],
                        "distinct_hit_frames": b["aggregate"]["distinct_hit_frames"],
                        "state_sha256": b["state_sha256"], "from_b2_pool": b["from_b2_pool"],
                        "branches": [{key: branch[key] for key in (
                            "action", "outcome", "censored", "survived_frames",
                            "first_hit_frame", "consequence_frame", "clearance_margin")}
                            for branch in b["branches"]]} for b in bundles]}
        result["tiers"][str(tier)] = tier_block
        write_json(out.with_name(f"scaling_N{tier}.json"), tier_block)
        write_json(out, result)
        previous = len(points)
    successes = {tier: result["tiers"][tier]["successes"][PRIMARY_VIEW]
                 for tier in result["tiers"] if result["tiers"][tier].get("status") == "evaluated"}
    distances = {tier: result["tiers"][tier]["distance"]["median"] for tier in successes}
    totals = {tier: {family: sum(successes[tier][family].values()) for family in FAMILIES}
              for tier in successes}
    evaluated = [int(tier) for tier in successes]
    pairs = list(zip(evaluated, evaluated[1:]))
    monotone = all(totals[str(b)][f] >= totals[str(a)][f] for a, b in pairs for f in FAMILIES)
    strict_rise = any(totals[str(b)][f] > totals[str(a)][f] for a, b in pairs for f in FAMILIES)
    ordered = [distances[str(tier)] for tier in evaluated]
    distance_falls = all(ordered[i] >= ordered[i + 1] for i in range(len(ordered) - 1))
    flat = all(totals[str(t)]["train"] == 0 and totals[str(t)]["holdout"] == 0 for t in evaluated)
    verdict = ("H_coverage" if monotone and strict_rise and distance_falls else
               "H_horizon" if flat and distance_falls else "neither_prediction_cleanly")
    bc_median = (result["design"]["panel"].get("bc_reference") or {}).get("median")
    blocks = {tier: result["tiers"][str(tier)] for tier in evaluated}
    phases, phases_ok = budget.report_phases()
    result["budget"] = {
        "limit_decisions": int(budget.limit), "decisions_used": int(budget.used),
        "remaining_decisions": int(budget.remaining), "episodes": int(budget.episodes),
        "phases": phases, "phases_sum_matches_decisions": bool(phases_ok),
        "updates_total": int(args.updates * len(VIEWS) * len(INITS) * len(evaluated)),
        "wall_clock_seconds": float(time.perf_counter() - started),
        "cpu_seconds": float(time.process_time() - cpu_started), "real_engine_episodes": 0,
        "torch_threads": int(torch.get_num_threads()),
        "screening_cap_decisions_per_step": int(args.screen_cap)}
    result["verdict"] = {
        "requested_tiers": list(tiers), "n_evaluated": evaluated,
        "actual_points": {str(t): int(blocks[t]["actual"]) for t in evaluated},
        "success_totals_primary_view": {str(t): totals[str(t)] for t in evaluated},
        "success_by_view": {v: {str(t): {f: sum(blocks[t]["successes"][v][f].values())
                                         for f in FAMILIES} for t in evaluated} for v in VIEWS},
        "median_distance": {str(t): float(distances[str(t)]) for t in evaluated},
        "p90_distance": {str(t): float(blocks[t]["distance"]["p90"]) for t in evaluated},
        "max_distance": {str(t): float(blocks[t]["distance"]["max"]) for t in evaluated},
        "coverage_gap_vs_bc": ({str(t): float(distances[str(t)]) / float(bc_median)
                                for t in evaluated} if bc_median else None),
        "preference_quality": {str(t): {k: blocks[t]["labels"][PRIMARY_VIEW][k] for k in (
            "strict_preference_fraction", "mean_best_set_size", "pairwise_accuracy_after")}
            for t in evaluated},
        "success_monotone_nondecreasing": bool(monotone), "strict_rise_somewhere": bool(strict_rise),
        "distance_monotone_falling": bool(distance_falls), "all_zero": bool(flat),
        "prediction_against_preregistration": verdict,
        "gate_per_tier": {str(t): {k: blocks[t]["gate"][k] for k in (
            "passed", "passed_inits", "max_lower_bound")} for t in evaluated},
        "gate_lower_bound_gt_zero_matrix": {str(t): blocks[t]["gate"][
            "lower_bound_gt_zero_matrix"] for t in evaluated},
        "reading": "H_coverage needs successes to RISE with N; a falling distance with a flat "
                   "success curve is the H_horizon signature. coverage_gap_vs_bc > 1 means the "
                   "panel is still outside the BC envelope, where the 1,728-state BC set is 1.0."}
    if not phases_ok:
        result["incomplete_reasons"].append("phases sum != decisions_used")
    if not result["equivalence"]["continuation_reproduces_geometry_no_goal"]["matches"]:
        result["incomplete_reasons"].append("continuation did not reproduce geometry_no_goal")
    for tier in tiers:
        block = result["tiers"].get(str(tier)) or {}
        if block.get("status") == "pool_exhausted":
            result["incomplete_reasons"].append(f"tier {tier} not reached: the frozen filter/root "
                                                f"panel exhausts at {block['actual']} points")
        elif block.get("shortfall"):
            result["incomplete_reasons"].append(
                f"tier {tier} requested {tier}, reached {block['actual']} (screening stop_reason "
                f"{(block.get('screening') or {}).get('stop_reason')})")
    result["completed"] = bool(len(evaluated) >= 2 and not args.quick)
    write_json(out, result)
    print(json.dumps({"scope": result["scope"], "tiers": {
        key: {field: value[field] for field in ("requested", "actual", "status", "shortfall")
              if field in value} for key, value in result["tiers"].items()},
        "verdict": result["verdict"],
        "budget": {k: result["budget"][k] for k in ("decisions_used",
                                                   "phases_sum_matches_decisions",
                                                   "wall_clock_seconds", "cpu_seconds")},
        "completed": result["completed"], "incomplete_reasons": result["incomplete_reasons"]},
        ensure_ascii=False, indent=1, allow_nan=False)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
