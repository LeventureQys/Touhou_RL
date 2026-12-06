"""V900-04 b6 -- family-matched training: is lure's holdout failure a coverage problem?

The frozen b3 lure student ([256,256], 2,400 updates/fit, 3 DAgger rounds, no-goal teacher) closes its own
training family at 10/8/10 yet the holdout family at 0/1/0; b4 showed why without a rollout -- holdout-panel
states sit a median 1.634 nearest-neighbour from the training set against 0.121 in-distribution (13.47x).  A
holdout is a *generation rule*, not a batch of episodes, so this batch regenerates training episodes under
that rule on roots 9032-9099 (never the panel 9100-9111) and asks whether the rule becomes learnable once it
is in the training set.  Arms: ``train_only`` (control, bitwise b3 replay), ``family_matched`` (train +
holdout roots), ``holdout_only`` (the family's own difficulty), ``family_matched_wide`` ([512,512], same data
and rollouts).  Each arm lands ``<arm>.json`` when it finishes; pilot and delivery book into one 120,000-
decision ledger.  Arena only: zero TH08 episodes, no engine, no asset, no network, one torch thread.
"""
from __future__ import annotations
import argparse, importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))
SCHEMA, BATCH, TOOL = "v900.family_matched/1", "V900-04/b6", "tools/rl/v900_family_matched.py"
CONFIG_PATH = REPO / "configs/v900/v900_04b6_family_matched.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
ARM_SPEC = {a: (str(s["pool"]), tuple(int(h) for h in s["hidden"]), int(s["updates_per_fit"])) for a, s in CONFIG["arms"].items()}
EXPECTED_ARM_SPEC = {"train_only": ("train", (256, 256), 2400), "family_matched": ("matched", (256, 256), 2400),
                     "holdout_only": ("holdout", (256, 256), 2400), "family_matched_wide": ("matched", (512, 512), 2400)}
ARM_ORDER, PRIORITY_ARMS = tuple(CONFIG["arm_order"]), tuple(CONFIG["priority_arms"])
POOL_DRIVER = {str(k): str(v) for k, v in CONFIG["pool_driver"].items()}
POOL_FAMILIES = {str(k): tuple(v) for k, v in CONFIG["pool_families"].items()}
BC_FOR_POOL, TASK, DIFFICULTY, FAMILIES = {"train": "train", "matched": "matched", "holdout": "matched"}, "lure", 1, ("train", "holdout")
INITS = tuple(int(i) for i in CONFIG["learner"]["inits"])
ROOTS = {k: tuple(range(CONFIG["roots"][k][0], CONFIG["roots"][k][1] + 1)) for k in ("train", "holdout", "eval")}
TRAIN_ROOTS, HOLDOUT_ROOTS, EVAL_ROOTS = ROOTS["train"], ROOTS["holdout"], ROOTS["eval"]
FEATURES, FIT_LR, FIT_BATCH = int(CONFIG["learner"]["features"]), float(CONFIG["learner"]["lr"]), int(CONFIG["learner"]["batch"])
DAGGER_ROUNDS, ROLLOUT_ROOTS = int(CONFIG["learner"]["dagger_rounds"]), int(CONFIG["learner"]["rollout_roots_per_round"])
TOTAL_DECISIONS, CPU_MINUTES = int(CONFIG["budget"]["limit_decisions"]), int(CONFIG["budget"]["limit_cpu_minutes"])
OPTIONAL_INITS = {k: tuple(int(i) for i in v) for k, v in CONFIG["optional_arm_inits"].items() if isinstance(v, list)}
REFERENCES, PREREG, FROZEN = CONFIG["expected_references"], CONFIG["preregistration"], CONFIG["frozen_b3_reproduction"]
BC_SPEC, CLASS_VIEWS = CONFIG["bc_only"], CONFIG["class_views"]
MERGE, BC_HIDDEN, BC_UPDATES = int(CLASS_VIEWS["merged_action"]), tuple(BC_SPEC["hidden"]), int(BC_SPEC["updates_per_fit"])
CONFIG_FREEZE = {"matches": bool(
    ARM_SPEC == EXPECTED_ARM_SPEC and ARM_ORDER == tuple(EXPECTED_ARM_SPEC) and PRIORITY_ARMS == ("train_only", "family_matched")
    and POOL_DRIVER == {"train": "train_only", "matched": "family_matched", "holdout": "holdout_only"}
    and POOL_FAMILIES == {"train": ("train",), "matched": ("train", "holdout"), "holdout": ("holdout",)}
    and (TRAIN_ROOTS, HOLDOUT_ROOTS, EVAL_ROOTS) == (tuple(range(9000, 9016)), tuple(range(9032, 9100)), tuple(range(9100, 9112)))
    and (FEATURES, FIT_LR, FIT_BATCH, DAGGER_ROUNDS, ROLLOUT_ROOTS) == (74, .003, 128, 3, 6)
    and INITS == (0, 1, 2) and TOTAL_DECISIONS == 120000 and CPU_MINUTES == 90),
    "arms": {a: {"pool": p, "hidden": list(h), "updates_per_fit": u} for a, (p, h, u) in ARM_SPEC.items()},
    "teacher": CONFIG["teacher"], "pool_sharing": CONFIG["pool_sharing"], "panel": CONFIG["panel"],
    "optional_arm_inits": {k: list(v) for k, v in OPTIONAL_INITS.items()}, "config_path": CONFIG_PATH.relative_to(REPO).as_posix()}

def _load(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DAGGER = _load("v900_family_matched_dagger", REPO / "tools/rl/v900_dagger_arena.py")
CURRICULUM = _load("v900_family_matched_curriculum", REPO / "tools/rl/v900_curriculum.py")
try:
    SMOKE, SMOKE_ERROR = _load("v900_family_matched_smoke", REPO / "tools/rl/v900_state_smoke.py"), None
except Exception as error:  # pragma: no cover - the parity reference is optional by design
    SMOKE, SMOKE_ERROR = None, f"{type(error).__name__}: {error}"
DAGGER.TASK_NAME, ACTIONS, CAP = TASK, int(DAGGER.ACTIONS), int(DAGGER.EPISODE_DECISION_CAP)

def floors(roots, pool: str = None, rounds: int = None) -> int:
    """Decision floor of a panel, or of a chain when ``pool`` is given."""
    if pool is None:
        return len(FAMILIES) * len(roots) * CAP
    return int(rounds) * ROLLOUT_ROOTS * len(POOL_FAMILIES[pool]) * CAP

def fit(inputs: torch.Tensor, labels: torch.Tensor, *, hidden, seed: int, updates: int):
    """Adam lr 3e-3, batch 128, cross entropy; only width and update count vary (b3's optimiser)."""
    torch.manual_seed(int(seed))
    layers, width = [], int(inputs.shape[1])
    for size in hidden:
        layers.extend((nn.Linear(width, int(size)), nn.ReLU()))
        width = int(size)
    model = nn.Sequential(*layers, nn.Linear(width, ACTIONS))
    optimizer, generator = torch.optim.Adam(model.parameters(), lr=FIT_LR), torch.Generator().manual_seed(int(seed))

    def metrics() -> dict:
        with torch.no_grad():
            logits = model(inputs)
            return {**DAGGER.top1_view(logits, labels), "loss": float(nn.functional.cross_entropy(logits, labels).item())}

    before, started = metrics(), time.perf_counter()
    for _ in range(int(updates)):
        indices = torch.randint(len(labels), (min(FIT_BATCH, len(labels)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[indices]), labels[indices])
        optimizer.zero_grad(set_to_none=True), loss.backward(), optimizer.step()
    seconds, model, after = time.perf_counter() - started, model.eval(), metrics()
    return model, {"hidden": [int(h) for h in hidden], "rows": int(len(labels)), "updates": int(updates),
                   "parameters": int(sum(p.numel() for p in model.parameters())), "wall_clock_seconds": seconds,
                   "before": before, "after": after, "weights_sha256": DAGGER.model_digest(model)}

def teacher_action(arena) -> int: return int(DAGGER.geometry_no_goal(DAGGER.NoGoalView(arena)))

def check_parity(arena, state, parity: dict) -> None:
    """Element-wise comparison against the frozen smoke encoder, on every visited state."""
    if SMOKE is None:
        return
    reference, parity["states_checked"] = SMOKE.encode(arena), parity["states_checked"] + 1
    equal = reference.shape == state.shape and np.array_equal(reference, state)
    parity["array_equal"] = bool(parity["array_equal"] and equal)
    if not equal:
        gap = float(np.max(np.abs(reference.astype(np.float64) - state.astype(np.float64))))
        parity["max_abs_diff"] = max(parity["max_abs_diff"] or 0.0, gap)

def run_states(family: str, roots, policy, budget, phase: str, parity: dict, probe=None) -> dict:
    """States before each step, the teacher label, the agreement rate, an optional per-state probe."""
    states, labels, agreement = [], [], 0
    with budget.phases(phase):
        for root in roots:
            def on_decision(arena, action):
                nonlocal agreement
                state, label = DAGGER.encode_current(arena), int(teacher_action(arena))
                states.append(state), labels.append(label)
                agreement = agreement + int(int(action) == label)
                probe(arena) if probe is not None else None
                check_parity(arena, state, parity)
            DAGGER.run_episode(root, family, policy, budget=budget, on_decision=on_decision)
    decisions = len(labels)
    return {"family": family, "roots": [int(r) for r in roots], "decisions": decisions,
            "agreement": (agreement / decisions) if decisions else None,
            "states": (np.stack(states) if states else np.zeros((0, FEATURES), np.float32)),
            "labels": np.asarray(labels, dtype=np.int64)}

def tensors(states, labels):
    return (torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32)),
            torch.tensor(np.ascontiguousarray(labels, dtype=np.int64)))

def dagger_chain(pool: str, init: int, base: dict, budget, parity: dict, rounds: int, quick: bool) -> dict:
    """One on-policy chain; ``pools[k]`` is the shared state/label snapshot after fit ``k``."""
    _pool, hidden, updates = ARM_SPEC[POOL_DRIVER[pool]]
    families, effective = POOL_FAMILIES[pool], (min(20, updates) if quick else updates)
    data = {f: {"states": base[f]["states"].copy(), "labels": base[f]["labels"].copy()} for f in families}
    build = lambda: (np.concatenate([data[f]["states"] for f in families], axis=0),
                     np.concatenate([data[f]["labels"] for f in families]))  # noqa: E731
    counts = lambda: {f: int(len(data[f]["labels"])) for f in families}  # noqa: E731
    states, labels = build()
    model, record = fit(*tensors(states, labels), hidden=hidden, seed=init, updates=effective)
    pools = [{"round": 0, "rows": int(len(labels)), "counts": counts(), "states": states, "labels": labels}]
    fits, rollouts = [record], [None]
    for index in range(1, rounds + 1):
        collected = {}
        for family in families:
            batch = run_states(family, CURRICULUM.rollout_roots(index, (ROLLOUT_ROOTS,) * 3, ROOTS[family]),
                               DAGGER.mlp_policy(model, "base"), budget, f"rollout:{pool}@{init}:r{index}:{family}", parity)
            data[family]["states"] = np.concatenate((data[family]["states"], batch["states"]))
            data[family]["labels"] = np.concatenate((data[family]["labels"], batch["labels"]))
            collected[family] = {key: batch[key] for key in ("decisions", "agreement")}
        states, labels = build()
        model, record = fit(*tensors(states, labels), hidden=hidden, seed=init, updates=effective)
        pools.append({"round": index, "rows": int(len(labels)), "counts": counts(), "states": states, "labels": labels})
        fits.append(record), rollouts.append(collected)
    mixture = [{"round": int(p["round"]), "rows": int(p["rows"]), "new_decisions": {f: int(v["decisions"]) for f, v in (rollout or {}).items()},
                **{f"{f}_rows": int(p["counts"].get(f, 0)) for f in FAMILIES}}
               for p, rollout in zip(pools, rollouts)]
    return {"pool": pool, "driver": POOL_DRIVER[pool], "pools": pools, "fits": fits, "rollouts": rollouts,
            "model": model, "mixture": mixture, "updates_per_fit": int(effective), "families": list(families)}

def refit(chain: dict, arm: str, init: int, budget) -> tuple:
    with budget.phases(f"fit:{arm}@{init}"):
        rows = [fit(*tensors(r["states"], r["labels"]), hidden=ARM_SPEC[arm][1], seed=init, updates=ARM_SPEC[arm][2])
                for r in chain["pools"]]
    return rows[-1][0], [record for _, record in rows]

def view17(cell: dict) -> dict:
    """18-class histogram collapsed onto the 17-class view (action 9 merges into 0)."""
    histogram = np.asarray(cell["action_histogram"], dtype=np.int64)
    merged = histogram.copy()
    merged[0] += merged[MERGE]
    merged[MERGE] = 0
    decisions = int(histogram.sum())
    return {"dominant_action_17": int(merged.argmax()), "zero_nine_share_18": float((histogram[0] + histogram[MERGE]) / decisions) if decisions else 0.0,
            "dominant_share_17": float(merged.max() / decisions) if decisions else 0.0}

def panel(init: int, model, budget, roots, tag: str):
    policy = DAGGER.mlp_policy(model, "base")
    with budget.phases(f"panel:{tag}@{init}"):
        return DAGGER.safe_panel(lambda root, family: policy, budget=budget, roots=roots, families=FAMILIES)

def gate(cells, reference, *, init: int, label: str) -> dict:
    if not cells or not reference:
        return {"status": "no_reference"}
    try:
        return CURRICULUM.strict_gate(DAGGER, cells, reference, task=TASK, init=init, label=label)
    except Exception as error:  # pragma: no cover - defensive
        return {"status": f"error: {type(error).__name__}: {error}"}

def arm_cell(arm: str, init: int, cells: dict, status: str, fits: list, model, chain: dict, refs: dict) -> dict:
    """One arm x init: closed loop, the dual strict gates, 18/17 views, fit and pool accounting."""
    last, views, pool = fits[-1], {f: view17(c) for f, c in cells.items()}, ARM_SPEC[arm][0]
    cell = {"arm": arm, "init": int(init), "task": TASK, "status": status, "pool": pool, "fit_rounds": len(fits),
            "pool_families": list(POOL_FAMILIES[pool]), "hidden": list(ARM_SPEC[arm][1]), "updates_per_fit": int(ARM_SPEC[arm][2]),
            "driver": bool(POOL_DRIVER[pool] == arm), "updates_total": int(sum(r["updates"] for r in fits)),
            "parameters": int(last["parameters"]), "pool_rows": [int(r["rows"]) for r in chain["pools"]],
            "pool_mixture": chain["mixture"], "fit_wall_clock_seconds": round(float(sum(r["wall_clock_seconds"] for r in fits)), 4),
            "fit": {"top1_17": float(last["after"]["top1_17"]), "top1_18": float(last["after"]["top1_18"]), "rows": int(last["rows"]),
                    "loss": float(last["after"]["loss"]), "weights_sha256_chain": [str(r["weights_sha256"]) for r in fits]},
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
        "strict_gate": gate(cells, refs.get("no_goal"), init=init, label=f"{arm}:vs_no_goal_ceiling"),
        "strict_gate_practical": gate(cells, refs.get("full"), init=init, label=f"{arm}:vs_geometry_full"),
        "strict_gate_vs_same_family_bc_only": gate(cells, refs.get("bc"), init=init, label=f"{arm}:vs_bc_only"),
        "strict_gate_vs_train_only": ({"status": "self_reference", "label": "train_only is the reference"} if arm == "train_only"
                                      else gate(cells, refs.get("train_only"), init=init, label=f"{arm}:vs_train_only"))})
    return cell

def density_summary(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return ({"states": 0} if not array.size else
            {"states": int(array.size), "mean_active_bullets": round(float(array.mean()), 3), "max_active_bullets": float(array.max()),
             "median_active_bullets": float(np.median(array)), "share_over_encoder_k12": round(float((array > DAGGER.NEIGHBORS).mean()), 4)})

def reference_block(budget, roots) -> dict:
    """The five fixed policies, plus the teacher's own states for density and coverage."""
    records, cells_by_name, queries, bullets = {}, {}, {f: [] for f in FAMILIES}, {f: [] for f in FAMILIES}

    def probe(family, arena, action):
        queries[family].append(DAGGER.encode_current(arena))
        bullets[family].append(int((arena.projectiles[:, DAGGER.TTL] > 0).sum()))

    for name, policy_for in CURRICULUM.control_policies(DAGGER, (INITS[0],)):
        with budget.phases(f"control:{name}"):
            cells, status = DAGGER.safe_panel(policy_for, budget=budget, roots=roots, families=FAMILIES,
                                              on_decision=probe if name == "geometry_no_goal" else None)
        cells_by_name[name] = cells
        measured = {f: int(c["successes"]) for f, c in cells.items()}
        records[name] = {"policy": name, "status": status, "expected": REFERENCES[TASK].get(name), "successes": measured,
                         "decisions": int(sum(c["decisions"] for c in cells.values())), "comparable": [int(r) for r in roots] == list(EVAL_ROOTS),
                         "matches_expected": (measured == REFERENCES[TASK].get(name)) if status == "ok" else None}
    return {"records": records, "no_goal": cells_by_name.get("geometry_no_goal") or {},
            "full": cells_by_name.get("geometry_full") or {},
            "queries": {f: (np.stack(v) if v else np.zeros((0, FEATURES), np.float32)) for f, v in queries.items()},
            "bullets": {f: density_summary(v) for f, v in bullets.items()}}

def nn_median(query, reference) -> float:
    q, r = np.asarray(query, dtype=np.float32), np.asarray(reference, dtype=np.float32)
    squares, out = (r * r).sum(axis=1), []
    for start in range(0, len(q), 512):
        chunk = q[start:start + 512]
        out.append(np.sqrt(np.maximum((squares[None, :] - 2.0 * (chunk @ r.T) + (chunk * chunk).sum(axis=1)[:, None]).min(axis=1), 0.0)))
    return float(np.median(np.concatenate(out))) if out else 0.0

def coverage(queries: dict, base: dict) -> dict:
    """Teacher-state nearest-neighbour transfer gap, before and after adding the holdout rule."""
    if not len(queries.get("train", [])) or not len(queries.get("holdout", [])):
        return {"status": "no_query_states"}
    ref_train = base["train"]["states"]
    ref_matched = np.concatenate([base["train"]["states"], base["holdout"]["states"]], axis=0)
    d_in, d_before, d_after = (nn_median(queries["train"], ref_train), nn_median(queries["holdout"], ref_train),
                               nn_median(queries["holdout"], ref_matched))
    return {"reference": "74-dim state, median nearest neighbour (same metric as V900-04/b4)",
            "in_distribution_train_to_train_pool": round(d_in, 4), "holdout_to_train_pool": round(d_before, 4),
            "holdout_to_family_matched_pool": round(d_after, 4),
            "transfer_multiplier_before": round(d_before / d_in, 3) if d_in else None,
            "transfer_multiplier_after": round(d_after / d_in, 3) if d_in else None,
            "coverage_gain_factor": round(d_before / d_after, 3) if d_after else None,
            "b4_reference": {"holdout_to_train": 1.634, "in_distribution": 0.121, "multiplier": 13.47},
            "pool_rows": {"train": int(len(ref_train)), "family_matched": int(len(ref_matched))}}

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")

def land(land_dir: Path, name: str, cell: dict, meta: dict) -> None:
    """Write ``<name>.json`` the moment that init lands, keeping earlier cells (incremental)."""
    path = Path(land_dir) / f"{name}.json"
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else
               {"schema": "v900.family_matched.arm/1", "batch": BATCH, "arm": name, **meta, "cells": {}, "status": "partial"})
    payload["cells"][str(cell["init"])] = cell
    landed = sorted(int(key) for key in payload["cells"])
    payload.update({"landed_inits": landed, "parameters": cell.get("parameters"), "updates_total": cell.get("updates_total"),
                    "status": "complete" if len(landed) >= int(meta.get("planned_inits") or 0) else "partial"})
    write_json(path, payload)

def run_bc_only(pools, inits, base: dict, budget, land_dir: Path, roots, quick: bool) -> dict:
    """Same recipe with zero DAgger rounds: the same-family BC-only reference for the dual gate."""
    output, updates = {}, min(20, BC_UPDATES) if quick else BC_UPDATES
    for pool in pools:
        states, labels = (np.concatenate([base[f]["states"] for f in POOL_FAMILIES[pool]], axis=0),
                          np.concatenate([base[f]["labels"] for f in POOL_FAMILIES[pool]]))
        output[pool] = {}
        for init in inits:
            if budget.remaining < floors(roots):
                output[pool][str(init)] = {"status": "skipped_budget", "pool": pool, "hidden": list(BC_HIDDEN)}
                continue
            with budget.phases(f"bc_fit:{pool}@{init}"):
                model, record = fit(*tensors(states, labels), hidden=BC_HIDDEN, seed=init, updates=updates)
            cells, status = panel(init, model, budget, roots, f"bc_only_{pool}")
            output[pool][str(init)] = {"arm": f"bc_only_{pool}", "init": int(init), "pool": pool, "driver": False, "fit_rounds": 1,
                                       "pool_families": list(POOL_FAMILIES[pool]), "hidden": list(BC_HIDDEN),
                                       "updates_per_fit": int(updates), "updates_total": int(record["updates"]),
                                       "parameters": int(record["parameters"]), "status": status, "model_digest": DAGGER.model_digest(model),
                                       "pool_rows": [int(len(labels))], "fit_wall_clock_seconds": round(float(record["wall_clock_seconds"]), 4),
                                       "successes": {f: int(c["successes"]) for f, c in cells.items()},
                                       "mean_frames": {f: round(float(c["mean_frames"]), 3) for f, c in cells.items()},
                                       "fit": {"top1_17": float(record["after"]["top1_17"]), "rows": int(record["rows"]),
                                               "weights_sha256_chain": [str(record["weights_sha256"])]}, "cells": cells}
            land(land_dir, f"bc_only_{pool}", output[pool][str(init)],
                 {"planned_inits": len(inits), "hidden": list(BC_HIDDEN), "pool": pool, "updates_per_fit": int(updates)})
    return output

def success_mean(records: dict, arm: str, family: str, inits):
    values = [float(v) for v in [((records.get(arm, {}).get(str(i)) or {}).get("successes") or {}).get(family) for i in inits]
              if v is not None]
    return float(np.mean(values)) if values else None

def verdict(records: dict, inits) -> dict:
    """The frozen P1/P2 rule, read on family_matched holdout; everything else is reported only."""
    m = lambda arm, family: success_mean(records, arm, family, inits)  # noqa: E731
    matched, base = m("family_matched", "holdout"), m("train_only", "holdout")
    matched_train, base_train = m("family_matched", "train"), m("train_only", "train")
    wide, only = m("family_matched_wide", "holdout"), m("holdout_only", "holdout")
    p1, p2 = float(PREREG["P1_out_of_distribution"]["threshold"]), float(PREREG["P2_other_obstacle"]["threshold"])
    known = matched is not None and base is not None
    reading = ("incomplete" if not known else "P1_out_of_distribution" if matched >= p1
               else "P2_other_obstacle" if matched <= p2 else "partial_lift")
    perfect = sorted(int(i) for i in inits
                     if ((records.get("family_matched", {}).get(str(i)) or {}).get("successes") or {}).get("holdout", 0) >= p1)
    lift = round(matched - base, 3) if known else None
    harm = round(matched_train - base_train, 3) if (matched_train is not None and base_train is not None) else None
    sentence = (f"核定量：族匹配臂 lure holdout 均值 {matched}/12，train_only 基线 {base}/12，提升 {lift}；"
                f"family_matched 自身 train {matched_train}/12、train_only train {base_train}/12；"
                f"holdout_only {only}/12、wide {wide}/12 → {reading}。") if known else "核定量缺失：train_only 或 family_matched 没有落地面板。"
    return {"reading": reading, "family_matched_holdout_mean": matched, "train_only_holdout_mean": base, "lift_over_train_only": lift,
            "family_matched_train_mean": matched_train, "train_only_train_mean": base_train, "train_side_harm": harm,
            "family_matched_wide_holdout_mean": wide, "holdout_only_holdout_mean": only, "matched_inits_at_or_above_p1": perfect,
            "thresholds": {"P1": p1, "P2": p2}, "train_side_not_harmed": (None if harm is None else bool(harm >= -1.0)),
            "one_sentence": sentence}

def reproduction(records: dict, inits) -> dict:
    """Is train_only a bitwise replay of the frozen b3 chain (rows, digests, closed loop)?"""
    output = {"reference": FROZEN["path"], "comparable": list(inits) == list(INITS), "per_init": {}}
    for init in inits:
        cell, expected = (records.get("train_only", {}).get(str(init)) or {}), FROZEN["per_init"].get(str(init))
        if not cell or not expected:
            output["per_init"][str(init)] = {"status": "missing"}
            continue
        digests = (cell.get("fit") or {}).get("weights_sha256_chain") or []
        output["per_init"][str(init)] = {
            "expected_rows": expected["rows"], "measured_rows": cell.get("pool_rows"), "digests_match": digests == expected["digests"],
            "rows_match": cell.get("pool_rows") == expected["rows"], "measured_successes": cell.get("successes"),
            "expected_successes": expected["successes"], "successes_match": cell.get("successes") == expected["successes"]}
    output["reproduced"] = bool(output["comparable"] and output["per_init"] and all(
        row.get("rows_match") and row.get("digests_match") for row in output["per_init"].values()))
    return output

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, spec in {"--out": {"required": True}, "--max-decisions": {"type": int, "default": TOTAL_DECISIONS},
                       "--carried-decisions": {"type": int, "default": 0}, "--ledger": {"default": None},
                       "--stage": {"default": "main"}, "--inits": {"default": None}, "--arms": {"default": None},
                       "--land-dir": {"default": None}}.items():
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
    arms = PRIORITY_ARMS if args.quick else tuple(a for a in (args.arms.split(",") if args.arms else ARM_ORDER) if a)
    train_roots, holdout_roots, eval_roots = ((TRAIN_ROOTS[:2], HOLDOUT_ROOTS[:3], EVAL_ROOTS[:2]) if args.quick
                                              else (TRAIN_ROOTS, HOLDOUT_ROOTS, EVAL_ROOTS))
    rounds, step_floor = (1 if args.quick else DAGGER_ROUNDS), floors(eval_roots)
    optional = {name: ((0,) if args.quick else allowed) for name, allowed in OPTIONAL_INITS.items()}
    prior = (json.loads(ledger_path.read_text(encoding="utf-8")).get("entries") or []) if ledger_path.exists() else []
    carried = int(sum(int(e.get("decisions") or 0) for e in prior)) + max(0, int(args.carried_decisions))
    ceiling = max(0, int(args.max_decisions))
    budget = DAGGER.Budget(max(0, ceiling - carried))
    skipped, notes = [], []

    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "available": SMOKE is not None,
              "states_checked": 0, "array_equal": True, "max_abs_diff": None}
    families = [f for f in FAMILIES if any(f in POOL_FAMILIES[ARM_SPEC[a][0]] for a in arms)]
    base = {f: run_states(f, train_roots if f == "train" else holdout_roots, teacher_action, budget, f"collect:{f}", parity)
            for f in families}
    references = reference_block(budget, eval_roots)
    coverage_report = coverage(references["queries"], base) if set(FAMILIES) <= set(base) else {"status": "holdout pool unused"}
    bc = run_bc_only(sorted({BC_FOR_POOL[ARM_SPEC[a][0]] for a in arms}), optional.get("bc_only", INITS), base,
                     budget, land_dir, eval_roots, args.quick)
    records, chains, raw = {arm: {} for arm in arms}, {}, {}
    planned = {arm: len([i for i in inits if ARM_SPEC[arm][0] != "holdout" or i in optional.get("holdout_only", INITS)])
               for arm in arms}
    for init in inits:
        for pool in ("train", "matched", "holdout"):
            pool_arms = [a for a in arms if ARM_SPEC[a][0] == pool]
            if not pool_arms:
                continue
            if pool == "holdout" and init not in optional.get("holdout_only", INITS):
                skipped.append(f"holdout_only@{init}: outside the declared init plan")
                continue
            if budget.remaining < floors(eval_roots, pool, rounds) + step_floor:
                skipped.append(f"pool {pool}@{init}: budget")
                continue
            try:
                chain = dagger_chain(pool, init, base, budget, parity, rounds, args.quick)
            except DAGGER.BudgetExceeded:
                skipped.append(f"chain {pool}@{init}: budget exhausted mid-chain")
                continue
            chains[(pool, init)] = chain
            for arm in pool_arms:
                if budget.remaining < step_floor:
                    skipped.append(f"{arm}@{init}: budget")
                    continue
                model, fits = ((chain["model"], list(chain["fits"])) if POOL_DRIVER[pool] == arm else refit(chain, arm, init, budget))
                cells, status = panel(init, model, budget, eval_roots, arm)
                raw[(arm, init)] = cells
                refs = {"no_goal": references["no_goal"], "full": references["full"],
                        "bc": (bc.get(BC_FOR_POOL[pool], {}).get(str(init)) or {}).get("cells"),
                        "train_only": raw.get(("train_only", init))}
                records[arm][str(init)] = arm_cell(arm, init, cells, status, fits, model, chain, refs)
                land(land_dir, arm, records[arm][str(init)], {"planned_inits": int(planned[arm]), "pool": pool,
                                                              "hidden": list(ARM_SPEC[arm][1]), "updates_per_fit": int(ARM_SPEC[arm][2])})
    table = {arm: {str(init): dict((records[arm].get(str(init)) or {}).get("successes") or {}) for init in inits} for arm in arms}
    verdict_report = verdict(records, inits)
    probe_chain = chains.get(("matched", inits[0])) or chains.get(("train", inits[0]))
    equivalence = ({"status": "skipped: no student"} if not probe_chain else CURRICULUM.equivalence_probe(
        DAGGER, TASK, budget, (train_roots[0],),
        (("geometry_no_goal", teacher_action), ("student", DAGGER.mlp_policy(probe_chain["model"], "base")))))
    if parity["max_abs_diff"] is None:
        parity["max_abs_diff"] = 0.0 if parity["array_equal"] and SMOKE is not None else None
    rows, phase_sum_ok = budget.report_phases()
    trained = set(train_roots) | set(holdout_roots)
    hard = {"config_freeze_matches": bool(CONFIG_FREEZE["matches"]),
            "encoder_elementwise_equal": bool(parity["array_equal"] and parity["max_abs_diff"] == 0.0),
            "encoder_max_abs_diff": parity["max_abs_diff"], "encoder_states_checked": int(parity["states_checked"]),
            "zero_intervention_equivalence": bool((equivalence or {}).get("passed")),
            "phases_decisions_sum_equals_used": bool(sum(int(r["decisions"]) for r in rows) == budget.used),
            "budget_reports_phase_sum_ok": bool(phase_sum_ok), "cumulative_decisions_within_limit": bool(carried + budget.used <= ceiling),
            "training_roots_disjoint_from_panel": bool(not (trained & set(EVAL_ROOTS))),
            "train_and_holdout_roots_disjoint": bool(not (set(TRAIN_ROOTS) & set(HOLDOUT_ROOTS))),
            "panel_roots_never_trained": bool(not ((set(EVAL_ROOTS) & set(TRAIN_ROOTS)) | (set(EVAL_ROOTS) & set(HOLDOUT_ROOTS)))),
            "goal_free_teacher_sweeps_lure": references["records"].get("geometry_no_goal", {}).get("successes") == {"train": 12, "holdout": 12},
            "reference_values_match_prior_batches": {n: r["matches_expected"] for n, r in references["records"].items()},
            "real_engine_episodes": 0, "torch_threads": 1,
            "optimiser_equivalence": "asserted by tests/test_v900_family_matched.py against tools/rl/v900_state_smoke.py::fit"}
    elapsed = time.perf_counter() - started
    entry = {"stage": str(args.stage), "out": out_path.name, "decisions": int(budget.used), "episodes": int(budget.episodes),
             "wall_clock_seconds": round(elapsed, 3), "inits": [int(i) for i in inits], "arms": list(arms),
             "quick": bool(args.quick), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    entries = prior + [entry]
    write_json(ledger_path, {"schema": "v900.family_matched.ledger/1", "entries": entries,
                             "note": "one ledger per batch: pilot and final runs are booked here",
                             "decisions_total": int(sum(int(e.get("decisions") or 0) for e in entries))})
    result = {"schema": SCHEMA, "batch": BATCH, "tool": TOOL, "preregistration": PREREG, "config_freeze": CONFIG_FREEZE,
              "design": CONFIG, "generated_utc": entry["generated_utc"],
              "host": {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
                       "numpy": np.__version__, "torch_threads": 1},
              "run": {"inits": [int(i) for i in inits], "arms": list(arms), "rounds": rounds, "difficulty": DIFFICULTY,
                      "train_roots": [int(r) for r in train_roots], "holdout_roots": [int(r) for r in holdout_roots],
                      "eval_roots": [int(r) for r in eval_roots], "optional_inits": {k: list(v) for k, v in optional.items()},
                      "quick": bool(args.quick), "notes": notes},
              "arms": {arm: {"pool": ARM_SPEC[arm][0], "hidden": list(ARM_SPEC[arm][1]), "updates_per_fit": int(ARM_SPEC[arm][2]),
                             "updates_total": next((int(c["updates_total"]) for c in records[arm].values()), None),
                             "parameters": next((int(c["parameters"]) for c in records[arm].values()), None),
                             "cells": records[arm]} for arm in arms},
              "table": table, "pool_mixture": {f"{p}@{i}": c["mixture"] for (p, i), c in chains.items()},
              "references": references["records"], "bullet_density": references["bullets"], "coverage": coverage_report,
              "bc_only": bc, "verdict": verdict_report,
              "b3_reproduction": reproduction(records, inits), "equivalence": equivalence, "encoder": parity,
              "encoder_error": SMOKE_ERROR,
              "base_datasets": {f: {"rows": int(len(base[f]["labels"])), "decisions": int(base[f]["decisions"]),
                                    "roots": len(base[f]["roots"]), "labels": DAGGER.label_view(base[f]["labels"])} for f in families},
              "class_views": CLASS_VIEWS, "hard_conditions": hard, "phases": rows, "blocks_skipped_for_budget": skipped,
              "budget": {"limit_decisions": ceiling, "carried_decisions": carried, "decisions_used": int(budget.used),
                         "episodes": int(budget.episodes), "cumulative_decisions": int(carried + budget.used),
                         "decisions_remaining": int(budget.remaining), "carried_entries": prior, "entry": entry,
                         "ledger_path": str(ledger_path), "ledger_decisions_total": int(sum(int(e.get("decisions") or 0) for e in entries)),
                         "by_phase": {k: int(v) for k, v in sorted(budget.by_phase.items())},
                         "wall_clock_seconds": round(elapsed, 3), "cpu_minutes_limit": CPU_MINUTES}}
    write_json(out_path, result)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "reading": verdict_report.get("reading"), "table": table,
                          "decisions_used": budget.used, "carried": carried, "skipped": skipped,
                          "cumulative": carried + budget.used, "wall_seconds": round(elapsed, 2)}, ensure_ascii=False, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
