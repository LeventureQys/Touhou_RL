"""V900-04 b3 -- stabilise the goal-free lure teacher so that it can be cloned.
Offline in the in-repo original arena only: zero TH08 episodes, no engine, no asset, no network, one
torch thread.  The frozen teacher is ``tools/rl/v900_dagger_arena.py::geometry_no_goal``: 18
per-action clearance scores argmaxed at every decision.  V900-02/b3 and V900-04/b1-b2 all hit the
same wall -- that teacher closes ``lure/1`` at 12/12 + 12/12, yet 74-dim DAgger students stop at
3-7/12 even at [256, 256].  This batch tests the mechanism those batches only asserted: the teacher
is *optimal but unstable* (near-tied clearances, argmax jitter), so its labels are a high-entropy,
self-contradictory target.  Five teacher variants are measured closed-loop on the frozen panel and
each is then cloned by the frozen student recipe ([256, 256], Adam 3e-3, batch 128, 2,400
updates/fit, 3 DAgger rounds, inits 0/1/2, 6 rollout roots per round); variants change one thing at
a time: baseline, hysteresis_eps_{0.5,2.0}, smoothed_n6_a0.5 and tie_break_low_index (control).
The predictions are frozen in ``preregistration.json`` before the first run and their sha256 is
embedded in the report; every arm lands its own JSON, and pilot and delivery share one decision
ledger through ``--carried-decisions``.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, platform, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))
from touhou_rl.training_arena import Arena, Event  # noqa: E402
from touhou_rl.training_arena.scenarios import PLAYER_RADIUS, RADIUS, SCALE, TTL  # noqa: E402
SCHEMA, BATCH = "v900.teacher_stable/1", "V900-04/b3"
ARENA_PATH = REPO / "tools" / "rl" / "v900_dagger_arena.py"
CURRICULUM_PATH = REPO / "tools" / "rl" / "v900_curriculum.py"
SMOKE_PATH = REPO / "tools" / "rl" / "v900_state_smoke.py"
PREREG_PATH = REPO / ".tmp_v900_V900-04_b3" / "preregistration.json"
TASK, DIFFICULTY = "lure", 1
TRAIN_ROOTS, EVAL_ROOTS = tuple(range(9000, 9016)), tuple(range(9100, 9112))
FAMILIES, INITS = ("train", "holdout"), (0, 1, 2)
FEATURES, ACTIONS, HIDDEN = 74, 18, (256, 256)
FIT_LR, FIT_BATCH, UPDATES, ROUNDS, ROLLOUT_ROOTS = 0.003, 128, 2400, 3, 6
BOOTSTRAP_RESAMPLES, TOTAL_DECISIONS = 20000, 120000
BEST_CONSTANT, MERGED = 5, 9
MAJORITY_FLOOR_REFERENCE = 0.15243179122182682   # b2, 18-class majority of geometry_full lure labels
VARIANTS = {
    "baseline_argmax": {"kind": "baseline", "label": "argmax(4*clip(min clearance px/16, -10, 14))"},
    "hysteresis_eps_2.0": {"kind": "hysteresis", "eps_px": 2.0, "label": "keep a_prev while score[a_prev] >= max(score) - 2.0 px"},
    "smoothed_n6_a0.5": {"kind": "smoothed", "horizon": 6, "alpha": 0.5,
                         "label": "min clearance over 6 future decision boundaries, EMA alpha 0.5"},
    "hysteresis_eps_0.5": {"kind": "hysteresis", "eps_px": 0.5, "label": "keep a_prev while score[a_prev] >= max(score) - 0.5 px"},
    "tie_break_low_index": {"kind": "tie_low", "label": "explicit lowest-index argmax, no stickiness"},
}
ORDER = ("baseline_argmax", "hysteresis_eps_2.0", "smoothed_n6_a0.5", "hysteresis_eps_0.5", "tie_break_low_index")
UNIT_ESTIMATE = {"teacher_panel": 2600, "teacher_data": 1750, "control": 2500, "bc_only": 1650, "student": 4600, "equivalence": 240}
FIELDS = ("position", "projectiles", "frame", "progress", "cooldown", "last_action", "shield", "terminated", "truncated", "events", "outcome")
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
DAGGER = load_module("v900_teacher_stable_dagger", ARENA_PATH)
CURRICULUM = load_module("v900_teacher_stable_curriculum", CURRICULUM_PATH)
SMOKE = load_module("v900_teacher_stable_smoke", SMOKE_PATH)
Budget, BudgetExceeded = DAGGER.Budget, DAGGER.BudgetExceeded
def save_state(arena):
    return {name: (getattr(arena, name).copy() if isinstance(getattr(arena, name), np.ndarray)
                   else getattr(arena, name)) for name in FIELDS}
def restore_state(arena, state):
    for name, value in state.items():
        setattr(arena, name, value.copy() if isinstance(value, np.ndarray) else value)
def clearance_px(arena):
    live = arena.projectiles[arena.projectiles[:, TTL] > 0]
    if not len(live):
        return math.inf
    return float((np.linalg.norm(live[:, :2] - arena.position, axis=1)
                  - live[:, RADIUS] - PLAYER_RADIUS).min())
class Teacher:
    """Clearance argmax with optional stickiness or explicit lowest-index tie resolution."""
    def __init__(self, kind="baseline", eps_px=0.0):
        self.kind, self.eps, self.prev, self.ema, self.log = kind, float(eps_px), None, None, []
    def reset(self):
        self.prev, self.ema, self.log = None, None, []
    def raw_scores(self, arena):
        return DAGGER.safety_scores(arena.position, arena.projectiles) * 4
    def select(self, scores, best):
        argmax = int(np.argmax(scores))
        if self.kind == "tie_low":
            return int(np.flatnonzero(scores >= best)[0]), 0
        if (self.kind == "hysteresis" and self.prev is not None
                and float(scores[self.prev]) >= best - self.eps / 4.0):
            return int(self.prev), int(argmax != self.prev)
        return argmax, 0
    def act(self, arena):
        scores = self.raw_scores(arena)
        best = float(scores.max())
        action, override = self.select(scores, best)
        second = float(scores[np.argsort(-scores, kind="stable")[1]]) if ACTIONS > 1 else best
        self.log.append({"tied_best": int((scores >= best).sum()), "gap": (best - second) / 4.0, "override": int(override)})
        self.prev = action
        return action
class SmoothedTeacher(Teacher):
    """Hold each candidate for N decision boundaries, score by the minimum future clearance."""
    def __init__(self, horizon, alpha):
        super().__init__("smoothed")
        self.horizon, self.alpha = int(horizon), float(alpha)
    def raw_scores(self, arena):
        saved, raw = save_state(arena), np.empty(ACTIONS)
        try:
            for action in range(ACTIONS):
                restore_state(arena, saved)
                low, dead = math.inf, False
                for _ in range(self.horizon):
                    arena.step(action)
                    if arena.done:
                        dead = arena.outcome == Event.HIT
                        break
                    low = min(low, clearance_px(arena))
                raw[action] = -1e6 if dead else low
        finally:
            restore_state(arena, saved)
        return (np.clip(raw / SCALE, -10, 14) * 4).astype(np.float32)
    def select(self, scores, best):
        self.ema = (np.asarray(scores, dtype=np.float64) if self.ema is None
                    else self.alpha * scores + (1.0 - self.alpha) * self.ema)
        return int(np.argmax(self.ema)), 0
def make_teacher(name):
    config = VARIANTS[name]
    return (SmoothedTeacher(config["horizon"], config["alpha"]) if config["kind"] == "smoothed"
            else Teacher(config["kind"], config.get("eps_px", 0.0)))
def teacher_policy(teacher):
    """Reset the stateful teacher at the first decision of every episode."""
    def policy(arena):
        if arena.frame == 0:
            teacher.reset()
        return teacher.act(arena)
    return policy
def hist_view(histogram):
    h18 = np.asarray(histogram, dtype=np.int64)
    h17 = h18.copy()
    h17[0] += h17[MERGED]
    h17[MERGED] = 0
    total = int(h18.sum())
    def entropy(values, classes):
        if not total:
            return 0.0
        share = values[values > 0] / total
        return float(-(share * np.log(share)).sum() / math.log(classes))
    return {"histogram_18": h18.tolist(), "histogram_17": h17.tolist(), "normalized_entropy_18": entropy(h18, ACTIONS), "normalized_entropy_17": entropy(np.delete(h17, MERGED), ACTIONS - 1), "top1_action_18": int(h18.argmax()), "top1_share_18": float(h18.max() / total) if total else 0.0, "top1_action_17": int(h17.argmax()), "top1_share_17": float(h17.max() / total) if total else 0.0, "zero_nine_share": float((h18[0] + h18[MERGED]) / total) if total else 0.0}
def tie_view(diag):
    if not diag:
        return {"decisions": 0, "exact_tie_rate": 0.0, "near_tie_rate_0.5px": 0.0, "near_tie_rate_2.0px": 0.0, "mean_tied_best": 0.0, "hysteresis_overrides": 0}
    tied = np.asarray([row["tied_best"] for row in diag])
    gap = np.asarray([row["gap"] for row in diag])
    return {"decisions": len(diag), "exact_ties": int((tied >= 2).sum()), "exact_tie_rate": float((tied >= 2).mean()), "mean_tied_best": float(tied.mean()), "near_tie_rate_0.5px": float((gap <= 0.5).mean()), "near_tie_rate_2.0px": float((gap <= 2.0).mean()), "hysteresis_overrides": int(sum(row.get("override", 0) for row in diag))}
def summarise(rows, sequences, diag):
    histogram = np.zeros(ACTIONS, dtype=np.int64)
    for row in rows:
        histogram += np.asarray(row["action_histogram"], dtype=np.int64)
    switches = sum(sum(1 for a, b in zip(seq, seq[1:]) if a != b) for seq in sequences)
    pairs = sum(max(0, len(seq) - 1) for seq in sequences)
    frames = [row["frames"] for row in rows]
    return {"episodes": len(rows), "successes": int(sum(bool(row["success"]) for row in rows)), "denominator": len(rows), "decisions": int(histogram.sum()), "mean_frames": float(np.mean(frames)) if frames else 0.0, "median_frames": float(np.median(frames)) if frames else 0.0, "switches": int(switches), "adjacent_pairs": int(pairs), "switch_rate": float(switches / pairs) if pairs else 0.0, **hist_view(histogram), "tie": tie_view(diag)}
def teacher_panel(teacher, budget, phase):
    cells, all_sequences, all_diag = {}, [], []
    for family in FAMILIES:
        rows, sequences, diag = [], [], []
        for root in EVAL_ROOTS:
            teacher.reset()
            sequence = []
            def on_decision(_arena, action, _sequence=sequence):
                _sequence.append(int(action))
            with budget.phases(f"{phase}:{family}"):
                row = DAGGER.run_episode(root, family, teacher.act, budget=budget, on_decision=on_decision)
            row["switches"] = sum(1 for a, b in zip(sequence, sequence[1:]) if a != b)
            row["adjacent_pairs"] = max(0, len(sequence) - 1)
            rows.append(row)
            sequences.append(sequence)
            diag.extend(teacher.log)
        summary = summarise(rows, sequences, diag)
        cells[family] = {"rows": rows, "summary": summary, "successes": summary["successes"], "denominator": summary["denominator"], "decisions": summary["decisions"]}
        all_sequences.extend(sequences)
        all_diag.extend(diag)
    overall = summarise([row for family in FAMILIES for row in cells[family]["rows"]], all_sequences, all_diag)
    cells["overall"] = {"summary": overall, "successes": overall["successes"], "denominator": overall["denominator"], "decisions": overall["decisions"]}
    return cells
def collect_teacher_data(teacher, budget, variant):
    states, labels, rollouts = [], [], []
    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "states_checked": 0, "array_equal": True, "max_abs_diff": None}
    for root in TRAIN_ROOTS:
        teacher.reset()
        def on_decision(arena, action):
            state, reference = DAGGER.encode_current(arena), SMOKE.encode(arena)
            states.append(state)
            labels.append(int(action))
            parity["states_checked"] += 1
            equal = reference.shape == state.shape and np.array_equal(reference, state)
            parity["array_equal"] = bool(parity["array_equal"] and equal)
            if not equal:
                difference = float(np.max(np.abs(reference.astype(np.float64)
                                                 - state.astype(np.float64))))
                parity["max_abs_diff"] = max(parity["max_abs_diff"] or 0.0, difference)
        with budget.phases(f"teacher_data:{variant}"):
            result = DAGGER.run_episode(root, "train", teacher.act, budget=budget, on_decision=on_decision)
        rollouts.append({key: result[key] for key in ("seed", "outcome", "frames", "decisions")})
    if parity["max_abs_diff"] is None:
        parity["max_abs_diff"] = 0.0 if parity["array_equal"] else None
    label_array = np.asarray(labels, dtype=np.int64)
    return {"states": np.stack(states) if states else np.zeros((0, FEATURES), np.float32), "labels": label_array, "rollouts": rollouts, "parity": parity, "view": hist_view(np.bincount(label_array, minlength=ACTIONS))}
def control_cells(budget, name, policy_for):
    cells = {}
    for family in FAMILIES:
        rows = []
        for root in EVAL_ROOTS:
            with budget.phases(f"control:{name}:{family}"):
                rows.append(DAGGER.run_episode(root, family, policy_for(root), budget=budget))
        cell = DAGGER._cell(rows)
        cell.update(hist_view(cell["action_histogram"]))
        cells[family] = cell
    return cells
def fit_student(states, labels, init, updates=UPDATES, hidden=HIDDEN):
    torch.manual_seed(int(init))
    layers, width = [], FEATURES
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    model = nn.Sequential(*layers, nn.Linear(width, ACTIONS))
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    generator = torch.Generator().manual_seed(int(init))
    inputs = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32))
    targets = torch.tensor(np.asarray(labels, dtype=np.int64))
    @torch.no_grad()
    def metrics():
        logits = model(inputs)
        return {"loss": float(nn.functional.cross_entropy(logits, targets)), "top1": float((logits.argmax(dim=-1) == targets).float().mean())}
    before, mark = metrics(), time.perf_counter()
    for _ in range(int(updates)):
        index = torch.randint(len(targets), (min(FIT_BATCH, len(targets)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[index]), targets[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    return model, {"recipe": {"features": FEATURES, "hidden": list(hidden), "lr": FIT_LR, "batch": int(min(FIT_BATCH, len(targets))), "updates": int(updates), "optimizer": "Adam", "seed": int(init)}, "rows": int(len(targets)), "updates": int(updates), "before": before, "wall_clock_seconds": time.perf_counter() - mark, "after": metrics(), "weights_sha256": DAGGER.model_digest(model)}
def rollout_roots(index):
    count = max(1, min(ROLLOUT_ROOTS, len(TRAIN_ROOTS)))
    offset = ((index - 1) * count) % len(TRAIN_ROOTS)
    return [TRAIN_ROOTS[(offset + step) % len(TRAIN_ROOTS)] for step in range(count)]
def student_panel(model, budget, phase):
    policy, cells = DAGGER.mlp_policy(model, "base"), {}
    for family in FAMILIES:
        rows = []
        for root in EVAL_ROOTS:
            with budget.phases(f"{phase}:{family}"):
                rows.append(DAGGER.run_episode(root, family, policy, budget=budget))
        cell = DAGGER._cell(rows)
        cell.update(hist_view(cell["action_histogram"]))
        cells[family] = cell
    return cells
def run_student(variant, init, base_states, base_labels, budget):
    model, first_fit = fit_student(base_states, base_labels, init)
    states, labels = np.array(base_states, copy=True), np.array(base_labels, copy=True)
    rounds = [{"round": 0, "new_decisions": 0, "rows": int(len(labels)), "fit": first_fit}]
    for index in range(1, ROUNDS + 1):
        teacher, policy = make_teacher(variant), DAGGER.mlp_policy(model, "base")
        observations, fresh_labels, decisions = [], [], 0
        for root in rollout_roots(index):
            teacher.reset()
            def on_decision(arena, action, _observations=observations, _labels=fresh_labels):
                _observations.append(DAGGER.encode_current(arena))
                _labels.append(int(teacher.act(arena)))
            with budget.phases(f"rollout:{variant}@{init}:r{index}"):
                result = DAGGER.run_episode(root, "train", policy, budget=budget, on_decision=on_decision)
            decisions += int(result["decisions"])
        if not observations:
            rounds.append({"round": index, "status": "empty_rollout", "new_decisions": 0})
            break
        states = np.concatenate((states, np.stack(observations)), axis=0)
        labels = np.concatenate((labels, np.asarray(fresh_labels, dtype=np.int64)), axis=0)
        model, fit = fit_student(states, labels, init)
        rounds.append({"round": index, "new_decisions": int(decisions), "rows": int(len(labels)), "fit": fit, "dataset_view": hist_view(np.bincount(labels, minlength=ACTIONS))})
    cells = student_panel(model, budget, f"panel:{variant}@{init}")
    return {"variant": variant, "init": int(init), "rounds": rounds, "cells": cells, "successes": {family: int(cell["successes"]) for family, cell in cells.items()}, "total_successes": int(sum(cell["successes"] for cell in cells.values())), "model": model}
def run_bc_only(base_states, base_labels, budget, arm_dir, tag, hidden, updates):
    output = {}
    for init in INITS:
        if budget.remaining <= UNIT_ESTIMATE["bc_only"]:
            output[str(init)] = {"status": "skipped_budget", "hidden": list(hidden)}
            continue
        model, fit = fit_student(base_states, base_labels, init, updates=updates, hidden=hidden)
        cells = student_panel(model, budget, f"bc_only:{tag}@{init}")
        record = {"arm": f"bc_only_{tag}", "init": int(init), "hidden": list(hidden), "updates": int(updates), "fit": fit, "cells": cells, "successes": {f: int(c["successes"]) for f, c in cells.items()}}
        write_json(arm_dir / f"bc_only_{tag}@{init}.json", record)
        output[str(init)] = record
    return output
def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
def read_prereg(path):
    if not path.exists():
        return {"present": False, "path": str(path)}
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as error:  # pragma: no cover - defensive
        return {"present": True, "readable": False, "error": f"{type(error).__name__}: {error}"}
    return {"present": True, "readable": True, "path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "payload": payload}
def totals_of(students, name):
    arm, per_init, total, complete = students.get(name) or {}, {}, 0, True
    for init in INITS:
        cells = ((arm.get(str(init)) or {}).get("cells")) or {}
        if len(cells) != len(FAMILIES):
            complete = False
            continue
        per_init[str(init)] = int(sum(cell["successes"] for cell in cells.values()))
        total += per_init[str(init)]
    return {"per_init": per_init, "total": total if complete else None, "complete": complete}
def student_gates(students, variants, bc_only, baseline):
    output = {}
    for name, arm in students.items():
        teacher_cells, per_init = (variants.get(name) or {}).get("cells"), {}
        for init_str, record in arm.items():
            cells = record.get("cells") or {}
            if not cells or not teacher_cells or len(cells) != len(FAMILIES):
                per_init[init_str] = {"status": "missing_cell"}
                continue
            bc_cells = ((bc_only.get("frozen_recipe") or {}).get(init_str) or {}).get("cells")
            base_cells = ((students.get(baseline) or {}).get(init_str) or {}).get("cells")
            per_init[init_str] = { "vs_teacher": CURRICULUM.strict_gate(DAGGER, cells, teacher_cells, task=TASK, init=int(init_str), label=f"{name}@teacher"), "vs_bc_only_frozen": CURRICULUM.strict_gate( DAGGER, cells, bc_cells, task=TASK, init=int(init_str), label=f"{name}@bc_only") if bc_cells else None, "vs_baseline_student": CURRICULUM.strict_gate( DAGGER, cells, base_cells, task=TASK, init=int(init_str), label=f"{name}@baseline_student") if base_cells and name != baseline else None}
        passing = sorted(int(i) for i, item in per_init.items()
                         if isinstance(item.get("vs_teacher"), dict)
                         and item["vs_teacher"].get("passes_both_families"))
        saturated = bool(teacher_cells and all( teacher_cells[f]["successes"] == teacher_cells[f]["denominator"] for f in FAMILIES))
        output[name] = { "per_init": per_init, "inits_passing_both_families": passing, "two_of_three_inits_pass_both_families": len(passing) >= 2, "teacher_reference_saturated": saturated, "lower_gt_zero_any_init": bool(passing), "criterion": ("root-level paired difference vs the arm's own teacher panel; 95% "
                          "percentile bootstrap (20,000 resamples) lower bound > 0 in BOTH "
                          "families; exact sign test reported; >= 2/3 inits required")}
    return output
def evaluate_predictions(variants, students, gates, baseline):
    base = (variants.get(baseline) or {}).get("cells") or {}
    base_switch = (base.get("overall") or {}).get("summary", {}).get("switch_rate")
    base_entropy = (base.get("overall") or {}).get("summary", {}).get("normalized_entropy_18")
    base_total, per_variant = totals_of(students, baseline), {}
    for name in variants:
        summary = ((variants[name].get("cells") or {}).get("overall") or {}).get("summary") or {}
        switch, entropy = summary.get("switch_rate"), summary.get("normalized_entropy_18")
        total, stable = totals_of(students, name), name != baseline
        ready = total["total"] is not None and base_total["total"] is not None
        delta = int(total["total"] - base_total["total"]) if ready else None
        nonneg = (int(sum(1 for i in INITS if total["per_init"].get(str(i), -1)
                          >= base_total["per_init"].get(str(i), 0))) if ready else None)
        per_variant[name] = { "baseline": not stable, "switch_rate": switch, "baseline_switch_rate": base_switch, "switch_ratio": (switch / base_switch) if switch is not None and base_switch else None, "entropy": entropy, "baseline_entropy": base_entropy, "entropy_ratio": (entropy / base_entropy) if entropy is not None and base_entropy
            else None, "P1_switch_rate_down": bool(stable and base_switch and switch is not None
                                        and switch <= 0.70 * base_switch), "P2_entropy_down": bool(stable and base_entropy and entropy is not None
                                    and entropy <= 0.90 * base_entropy), "P3_teacher_kept": bool(variants[name].get("teacher_valid")), "student_totals": total, "baseline_student_totals": base_total, "student_delta_vs_baseline": delta, "inits_not_below_baseline": nonneg, "P4_student_recovers": bool(stable and delta is not None and delta >= 3
                                        and nonneg is not None and nonneg >= 2), "strict_gate_two_of_three": bool((gates.get(name) or {}).get( "two_of_three_inits_pass_both_families"))}
    supported = [n for n, r in per_variant.items() if r["P1_switch_rate_down"]
                 and r["P2_entropy_down"] and r["P3_teacher_kept"] and r["P4_student_recovers"]]
    jitter_valid = [n for n, r in per_variant.items() if r["P1_switch_rate_down"]
                    and r["P2_entropy_down"] and r["P3_teacher_kept"]]
    deltas = [r["student_delta_vs_baseline"] for r in per_variant.values()
              if r["student_delta_vs_baseline"] is not None]
    best_delta = max(deltas) if deltas else None
    verdict = ("mechanism_supported" if supported else "mechanism_falsified"
               if jitter_valid and best_delta is not None and best_delta <= 1 else "inconclusive")
    return {"per_variant": per_variant, "variants_with_reduced_jitter": jitter_valid, "variants_supporting_the_mechanism": supported, "best_student_delta_vs_baseline": best_delta, "verdict": verdict}
def build_plan(args):
    plan = {"inits": tuple(args.init_list), "rounds": int(args.rounds), "updates": int(args.updates), "variants": tuple(args.variant_list), "train_roots": TRAIN_ROOTS, "eval_roots": EVAL_ROOTS, "rollout_roots": ROLLOUT_ROOTS}
    if args.quick:
        plan.update(inits=(0,), rounds=1, updates=10, rollout_roots=1, variants=("baseline_argmax", "smoothed_n6_a0.5"), train_roots=TRAIN_ROOTS[:1], eval_roots=EVAL_ROOTS[:1])
    return plan
def configure(plan):
    """Install the plan's panel, inits, rounds and rollout rotation into the module schedule."""
    global TRAIN_ROOTS, EVAL_ROOTS, INITS, ROUNDS, ROLLOUT_ROOTS
    TRAIN_ROOTS, EVAL_ROOTS = tuple(plan["train_roots"]), tuple(plan["eval_roots"])
    INITS, ROUNDS, ROLLOUT_ROOTS = tuple(plan["inits"]), int(plan["rounds"]), int(plan["rollout_roots"])
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant-list", default=",".join(ORDER))
    parser.add_argument("--prereg", default=str(PREREG_PATH))
    parser.add_argument("--inits", default="0,1,2")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    for flag, default in (("--max-decisions", TOTAL_DECISIONS), ("--carried-decisions", 0),
                          ("--rounds", ROUNDS), ("--updates", UPDATES)):
        parser.add_argument(flag, type=int, default=default)
    args = parser.parse_args(argv)
    args.init_list = tuple(int(p) for p in args.inits.split(",") if p.strip())
    args.variant_list = tuple(p.strip() for p in args.variant_list.split(",") if p.strip())
    return args
def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    started, plan = time.perf_counter(), build_plan(args)
    configure(plan)
    DAGGER.TASK_NAME = TASK
    out_path, arm_dir = Path(args.out), Path(args.out).parent
    budget = Budget(int(args.max_decisions) - int(args.carried_decisions))
    prereg, variants, datasets, students, checks = read_prereg(Path(args.prereg)), {}, {}, {}, []
    for name in plan["variants"]:
        if budget.remaining <= UNIT_ESTIMATE["teacher_panel"] + UNIT_ESTIMATE["teacher_data"]:
            variants[name] = {"variant": name, "status": "skipped_budget"}
            continue
        try:
            cells = teacher_panel(make_teacher(name), budget, f"teacher_panel:{name}")
            dataset = collect_teacher_data(make_teacher(name), budget, name)
        except BudgetExceeded:
            variants[name] = {"variant": name, "status": "incomplete_budget"}
            continue
        record = {"schema": SCHEMA, "variant": name, "config": VARIANTS[name], "task": {"name": TASK, "difficulty": DIFFICULTY}, "status": "complete", "teacher_valid": bool(all(cells[f]["successes"] >= math.ceil(11 * cells[f]["denominator"] / 12) for f in FAMILIES)), "validity_rule": "successes >= ceil(11/12 * denominator) in both families (full panel: >= 11/12)", "cells": {**{f: cells[f] for f in FAMILIES}, "overall": cells["overall"]}, "overall": cells["overall"]["summary"], "dataset": {"rows": int(len(dataset["labels"])), "parity": dataset["parity"], "labels": dataset["view"], "rollouts": dataset["rollouts"]}}
        write_json(arm_dir / f"teacher_{name}.json", record)
        variants[name], datasets[name] = record, dataset
    base_data = datasets.get("baseline_argmax")
    def random_policy(root):
        generator = np.random.default_rng([INITS[0], int(root)])
        return lambda _arena: int(generator.integers(ACTIONS))
    controls = {}
    for name, factory in (("geometry_full", lambda root: DAGGER.geometry_full), ("best_constant", lambda root: (lambda _arena: BEST_CONSTANT)), ("constant_0", lambda root: (lambda _arena: 0)), ("random", random_policy)):
        if budget.remaining <= UNIT_ESTIMATE["control"]:
            controls[name] = {"status": "skipped_budget"}
            continue
        try:
            controls[name] = {"cells": control_cells(budget, name, factory), "status": "complete"}
        except BudgetExceeded:
            controls[name] = {"status": "incomplete_budget"}
        controls[name]["successes"] = {f: c["successes"] for f, c in
                                       (controls[name].get("cells") or {}).items()}
    write_json(arm_dir / "controls.json", controls)
    bc_only = {"historical": {}, "frozen_recipe": {}}
    if base_data is not None and budget.remaining > 6 * UNIT_ESTIMATE["bc_only"]:
        bc_only["historical"] = run_bc_only(base_data["states"], base_data["labels"], budget, arm_dir, "historical_64x64_600", (64, 64), 600)
        bc_only["frozen_recipe"] = run_bc_only(base_data["states"], base_data["labels"], budget, arm_dir, "frozen_256x256_2400", HIDDEN, plan["updates"])
    write_json(arm_dir / "bc_only.json", bc_only)
    for name in plan["variants"]:
        if (variants.get(name) or {}).get("status") != "complete" or name not in datasets:
            continue
        if (name == "tie_break_low_index" and students.get("baseline_argmax") and np.array_equal(datasets[name]["labels"], datasets["baseline_argmax"]["labels"])):
            students[name] = {k: {**v, "shared_with": "baseline_argmax", "shared_reason": "teacher labels element-wise equal to the baseline; the frozen recipe is deterministic"} for k, v in students["baseline_argmax"].items()}
            continue
        arm = {}
        for init in plan["inits"]:
            if budget.remaining <= UNIT_ESTIMATE["student"] + UNIT_ESTIMATE["equivalence"]:
                arm[str(init)] = {"variant": name, "init": int(init), "status": "skipped_budget"}
                continue
            try:
                record = run_student(name, init, datasets[name]["states"], datasets[name]["labels"], budget)
            except BudgetExceeded:
                arm[str(init)] = {"variant": name, "init": int(init), "status": "incomplete_budget"}
                continue
            model = record.pop("model")
            checks.extend(CURRICULUM.equivalence_probe( DAGGER, TASK, budget, (TRAIN_ROOTS[0],), (("student", DAGGER.mlp_policy(model, "base")),))["checks"])
            arm[str(init)] = record
            write_json(arm_dir / f"student_{name}@{init}.json", record)
        students[name] = arm
    for name in plan["variants"]:  # teacher determinism control, per variant
        if (variants.get(name) or {}).get("status") != "complete":
            continue
        if budget.remaining <= UNIT_ESTIMATE["equivalence"]:
            break
        checks.extend(CURRICULUM.equivalence_probe( DAGGER, TASK, budget, (TRAIN_ROOTS[0],), (("teacher", teacher_policy(make_teacher(name))),))["checks"])
    equivalence = {"checks": checks, "count": len(checks), "passed": bool(checks and all(c["identical"] for c in checks))}
    gates = student_gates(students, variants, bc_only, "baseline_argmax")
    predictions = evaluate_predictions(variants, students, gates, "baseline_argmax")
    rows, phase_sum_ok = budget.report_phases()
    used, total_spent = int(budget.used), int(budget.used) + int(args.carried_decisions)
    complete = [n for n in variants if variants[n].get("status") == "complete"]
    checks_ok = (bool(complete and all((variants[n].get("dataset") or {}).get("parity", {}).get("array_equal") for n in complete)), bool(equivalence["passed"]), bool(complete and all((variants[n].get("overall") or {}).get("decisions", 0) > 0
                                       for n in complete)), bool(sum(int(row["decisions"]) for row in rows) == used), bool(phase_sum_ok), bool(total_spent <= int(args.max_decisions)), True)
    hard = {"encoder_max_abs_diff": {n: (variants[n].get("dataset") or {}).get("parity", {})
                                     .get("max_abs_diff") for n in complete}, "encoder_elementwise_equal": checks_ok[0], "zero_intervention_equivalence": checks_ok[1], "every_teacher_panel_measured_here": checks_ok[2], "phases_decisions_sum_equals_used": checks_ok[3], "budget_reports_phase_sum_ok": checks_ok[4], "budget_total_within_limit": checks_ok[5], "real_engine_episodes": 0, "class_views": "18 and 17 reported; conclusion read on 17", "all_passed": all(checks_ok)}
    recipe = {"features": FEATURES, "hidden": list(HIDDEN), "lr": FIT_LR, "batch": FIT_BATCH, "updates_per_fit": int(plan["updates"]), "rounds": int(plan["rounds"]), "rollout_roots_per_round": ROLLOUT_ROOTS, "refit_each_round": True, "inits": [int(init) for init in plan["inits"]]}
    report = {"schema": SCHEMA, "batch": BATCH, "argv": sys.argv[1:], "preregistration": prereg,
              "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "host": {"platform": platform.platform(), "python": platform.python_version(),
                       "torch": torch.__version__, "numpy": np.__version__, "torch_threads": 1},
              "design": {"task": TASK, "difficulty": DIFFICULTY, "student_recipe": recipe,
                         "panel": {"eval_roots": [int(r) for r in plan["eval_roots"]],
                                   "train_roots": [int(r) for r in plan["train_roots"]],
                                   "families": list(FAMILIES), "decision_frames": 2},
                         "teacher_variants": {n: VARIANTS[n] for n in plan["variants"]},
                         "arm_order": list(plan["variants"]), "merged_action": MERGED,
                         "majority_floor_reference_18": MAJORITY_FLOOR_REFERENCE,
                         "conclusion_class_view": 17},
              "teacher_variants": {n: variants[n] for n in plan["variants"] if n in variants},
              "controls": {"geometry_no_goal": {
                  "cells": ((variants.get("baseline_argmax") or {}).get("cells")),
                  "status": "identical_to_baseline_panel",
                  "note": "the baseline teacher IS geometry_no_goal"}, **controls},
              "bc_only": bc_only, "students": students, "gates": gates,
              "predictions": predictions, "equivalence": equivalence, "hard_conditions": hard,
              "budget": {"limit_decisions": int(args.max_decisions),
                         "carried_decisions": int(args.carried_decisions),
                         "decisions_used": used, "total_spent": total_spent,
                         "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())},
                         "phase_seconds": {k: round(float(v), 3) for k, v in sorted(budget.times.items())},
                         "wall_clock_seconds": time.perf_counter() - started,
                         "real_engine_episodes": 0, "torch_threads": 1},
              "status": "complete" if all(variants[n].get("status") == "complete"
                                          for n in plan["variants"]) else "partial"}
    write_json(out_path, report)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "decisions_used": used, "carried_decisions": int(args.carried_decisions), "total_spent": total_spent, "teacher_valid": {n: variants[n].get("teacher_valid") for n in complete}, "teacher_switch_rate": {n: (variants[n].get("overall") or {})
                                                  .get("switch_rate") for n in complete}, "student_totals": {n: totals_of(students, n) for n in students}, "verdict": predictions["verdict"], "wall_seconds": round(report["budget"]["wall_clock_seconds"], 2)}, ensure_ascii=False, indent=1))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
