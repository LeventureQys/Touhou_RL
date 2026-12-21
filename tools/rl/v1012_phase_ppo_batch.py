"""Multi-episode real CPU PPO update entry for the frozen 522-d phase policy.

This entry never starts the game, a collector or an evaluation panel.  It rebuilds
the trainable ``PhasePolicy`` from ``--init`` (the frozen Phi or a previous export),
requires the 394-d foundation to match ``init.base.inner`` bitwise, re-verifies every
audited episode against its own receipt and trajectory bytes, runs one real
``update()`` over all episodes, exports the updated policy, and writes resumable
state plus JSON receipts.

Minimal episode contract (folders written by tools/rl/v985_fast_campaign.py):
    episode.json + trajectory.npz with mode="sample", sample_from_stage=3,
    sampling_temperature=<--temperature>, observation_features=522,
    decision_frames=2, checkpoint_sha256==<--behavior-sha>, and
    reward.sum()==return.

The PPO update itself is the unmodified tools/rl/v942_stable_normal_ppo.py::update
and the model class is the unmodified tools/rl/v1005_phase_policy.py::PhasePolicy.
"""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.l01_seeds import check as check_seeds
from tools.rl.v1005_phase_policy import PhasePolicy, export_phase
from tools.rl.v942_stable_normal_ppo import update
from touhou_rl.training_arena.logic import sha256

INPUT_FEATURES = 522
DECISION_FRAMES = 2
SAMPLE_FROM_STAGE = 3
MAX_ACTION = 72
TOLERANCE = 1e-6
EXPORT_TOLERANCE = 1e-5
REWARD_SUM_TOLERANCE = 1e-6
TRAJECTORY_KEYS = (
    "features", "action", "log_prob", "value", "reward", "stochastic",
    "native_deaths_delta", "native_bombs_spent", "native_stage_change",
)
FINITE_ARRAYS = (
    "features", "action", "log_prob", "value", "reward",
    "native_deaths_delta", "native_bombs_spent", "native_stage_change",
)
NATIVE_KEYS = (
    "stage", "supervisor", "cleared", "retry_menu", "practice", "retries",
    "route", "clock", "transition",
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def fail(message):
    raise SystemExit(f"v1012-batch: {message}")


def require_positive(name, raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        fail(f"{name} must be finite and positive, got {raw}")
    return value


def require_new_directory(path):
    if path.exists():
        fail(f"output directory already exists (refusing to overwrite): {path}")


def write_json(path, value):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        fail(f"cannot read JSON {path}: {error}")


def load_init(path):
    if not path.is_file():
        fail(f"--init policy is missing: {path}")
    module = torch.jit.load(str(path), map_location="cpu")
    module.eval()
    if int(getattr(module, "input_features", -1)) != INPUT_FEATURES:
        fail(f"--init policy input_features is {getattr(module, 'input_features', None)}, expected {INPUT_FEATURES}")
    if getattr(module, "use_phase_features", None) is not False:
        fail("--init policy is not a use_phase_features=False export")
    return module, sha256(path)


def discover_episode_folders(args):
    folders = []
    seen = {}
    for raw in args.episodes or []:
        resolved = raw.resolve()
        if resolved in seen:
            continue
        seen[resolved] = "episodes"
        folders.append(resolved)
    for raw in args.sample_root or []:
        root = raw.resolve()
        if not root.is_dir():
            fail(f"--sample-root is not a directory: {root}")
        matches = sorted(root.glob("campaign-*"))
        if not matches:
            fail(f"--sample-root has no campaign-* episode folder: {root}")
        for match in matches:
            if not (match / "episode.json").is_file() or not (match / "trajectory.npz").is_file():
                fail(f"sample-root campaign folder is not an audited episode (episode.json + trajectory.npz): {match}")
            resolved = match.resolve()
            if resolved in seen:
                continue
            seen[resolved] = f"sample-root:{root}"
            folders.append(resolved)
    if not folders:
        fail("no episode folders given; use --episodes and/or --sample-root")
    discovery = {
        "episodes_argument": [str(path.resolve()) for path in (args.episodes or [])],
        "sample_root_argument": [str(path.resolve()) for path in (args.sample_root or [])],
        "folders": len(folders),
        "sources": [seen[path] for path in folders],
    }
    return folders, discovery


def verify_episode(folder, behavior_sha, temperature):
    episode_json = folder / "episode.json"
    trajectory_path = folder / "trajectory.npz"
    where = f"episode {folder}"
    if not episode_json.is_file() or not trajectory_path.is_file():
        fail(f"{where} is incomplete (needs episode.json + trajectory.npz)")
    row = read_json(episode_json)
    for key in ("seed", "mode", "sample_from_stage", "sampling_temperature", "checkpoint_sha256",
                "trajectory_sha256", "return", "decisions", "stochastic_decisions", "end",
                "visited_stages", "final_native_status", "observation_features", "decision_frames"):
        if key not in row:
            fail(f"{where} episode.json is missing {key}")
    if int(row["observation_features"]) != INPUT_FEATURES:
        fail(f"{where} observation_features is {row['observation_features']}, expected {INPUT_FEATURES}")
    if int(row["decision_frames"]) != DECISION_FRAMES:
        fail(f"{where} decision_frames is {row['decision_frames']}, expected {DECISION_FRAMES}")
    if row["mode"] != "sample":
        fail(f"{where} mode is {row['mode']!r}, expected 'sample'")
    if int(row["sample_from_stage"]) != SAMPLE_FROM_STAGE:
        fail(f"{where} sample_from_stage is {row['sample_from_stage']}, expected {SAMPLE_FROM_STAGE}")
    if float(row["sampling_temperature"]) != float(temperature):
        fail(f"{where} sampling_temperature is {row['sampling_temperature']}, expected {temperature}")
    if str(row["checkpoint_sha256"]).lower() != behavior_sha:
        fail(f"{where} checkpoint_sha256 is {row['checkpoint_sha256']}, expected behavior sha {behavior_sha}")
    if not isinstance(row["final_native_status"], dict):
        fail(f"{where} final_native_status is not an object")
    if not isinstance(row["visited_stages"], list):
        fail(f"{where} visited_stages is not a list")
    decisions = int(row["decisions"])
    if decisions <= 0:
        fail(f"{where} decisions is {decisions}")
    trajectory_digest = sha256(trajectory_path)
    if trajectory_digest != row["trajectory_sha256"]:
        fail(f"{where} trajectory sha256 {trajectory_digest} != episode receipt {row['trajectory_sha256']}")
    with np.load(trajectory_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.keys()}
    for key in TRAJECTORY_KEYS:
        if key not in arrays:
            fail(f"{where} trajectory is missing array {key}")
        if arrays[key].shape[0] != decisions:
            fail(f"{where} trajectory array {key} has {arrays[key].shape[0]} rows, expected {decisions}")
    features = arrays["features"]
    if features.shape != (decisions, INPUT_FEATURES):
        fail(f"{where} features shape {features.shape} != {(decisions, INPUT_FEATURES)}")
    for key in FINITE_ARRAYS:
        if not np.isfinite(arrays[key]).all():
            fail(f"{where} trajectory array {key} contains non-finite values")
    stochastic = arrays["stochastic"]
    if not np.isin(stochastic, (0, 1)).all():
        fail(f"{where} stochastic array is not binary")
    stochastic_total = int(stochastic.sum())
    if stochastic_total != int(row["stochastic_decisions"]):
        fail(f"{where} stochastic sum {stochastic_total} != episode receipt {row['stochastic_decisions']}")
    actions = arrays["action"]
    if actions.min() < 0 or actions.max() >= MAX_ACTION:
        fail(f"{where} action range [{int(actions.min())}, {int(actions.max())}] is outside [0, {MAX_ACTION})")
    reward_total = float(arrays["reward"].sum())
    return_total = float(row["return"])
    if not math.isfinite(return_total):
        fail(f"{where} episode return is not finite")
    reward_delta = reward_total - return_total
    if abs(reward_delta) > REWARD_SUM_TOLERANCE:
        fail(f"{where} reward.sum() {reward_total} != episode return {return_total} (delta {reward_delta})")
    native = row["final_native_status"]
    record = {
        "path": str(folder),
        "episode_json_sha256": sha256(episode_json),
        "trajectory_sha256": trajectory_digest,
        "seed": int(row["seed"]),
        "mode": row["mode"],
        "sample_from_stage": int(row["sample_from_stage"]),
        "sampling_temperature": float(row["sampling_temperature"]),
        "observation_features": int(row["observation_features"]),
        "decision_frames": int(row["decision_frames"]),
        "checkpoint_sha256": str(row["checkpoint_sha256"]),
        "decisions": decisions,
        "stochastic_decisions": stochastic_total,
        "end": row["end"],
        "visited_stages": [int(stage) for stage in row["visited_stages"]],
        "final_native_status": {key: native[key] for key in NATIVE_KEYS if key in native},
        "return": return_total,
        "reward_sum": reward_total,
        "reward_sum_delta": reward_delta,
    }
    return record, arrays


def extract_foundation(init_module, path):
    if path.exists():
        fail(f"foundation output already exists (refusing to overwrite): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        partial.unlink()
    try:
        init_module.base.inner.save(str(partial))
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()
    extracted = torch.jit.load(str(path), map_location="cpu")
    extracted.eval()
    before = init_module.base.inner.state_dict()
    after = extracted.state_dict()
    if set(before) != set(after):
        fail("extracted foundation tensor names do not match init.base.inner")
    for name in before:
        if not torch.equal(before[name], after[name]):
            fail(f"extracted foundation tensor differs from init.base.inner: {name}")
    generator = torch.Generator().manual_seed(0)
    probe = torch.randn(16, 394, generator=generator)
    with torch.inference_mode():
        expected = init_module.base.inner(probe)
        restored = extracted(probe)
    if not all(torch.equal(a, b) for a, b in zip(expected, restored)):
        fail("extracted foundation forward differs from init.base.inner")
    return extracted


def build_model(init_module, foundation_path):
    if not foundation_path.is_file():
        fail(f"foundation policy is missing: {foundation_path}")
    foundation = torch.jit.load(str(foundation_path), map_location="cpu")
    foundation.eval()
    expected = init_module.base.inner.state_dict()
    actual = foundation.state_dict()
    if set(expected) != set(actual):
        fail("foundation tensor names do not match init.base.inner")
    for name in expected:
        if not torch.equal(expected[name], actual[name]):
            fail(f"foundation tensor differs from init.base.inner: {name}")
    model = PhasePolicy(foundation_path, use_phase_features=False)
    model.eval()
    if model.use_phase_features:
        fail("trainable copy unexpectedly enables phase features")
    init_state = init_module.state_dict()
    non_base = {name: value for name, value in init_state.items() if not name.startswith("base.")}
    if not non_base:
        fail("--init policy exposes no non-base tensors to load")
    missing, unexpected = model.load_state_dict(non_base, strict=False)
    if unexpected:
        fail(f"unexpected --init tensors: {unexpected}")
    if any(not name.startswith("base.") for name in missing):
        fail(f"--init tensors missing from the trainable copy: {missing}")
    base_state = model.base.inner.state_dict()
    if set(base_state) != set(expected):
        fail("trainable copy base tensor names do not match init.base.inner")
    for name in expected:
        if not torch.equal(expected[name], base_state[name]):
            fail(f"trainable copy base tensor differs from init.base.inner: {name}")
    base_trainable = [name for name, parameter in model.base.named_parameters() if parameter.requires_grad]
    if base_trainable:
        fail(f"base parameters are not frozen: {base_trainable}")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        fail("trainable copy has no trainable parameters")
    return model, foundation, trainable, len(expected)


def compare_equivalence(model, init_module, batches):
    records = []
    for batch in batches:
        features = batch["features"]
        with torch.inference_mode():
            init_logits, init_value = init_module(features)
            init_estimate = init_module.estimate_value(features)
            model_logits, model_value = model(features)
            model_estimate = model.estimate_value(features)
        errors = {
            "max_logit_error": float((init_logits - model_logits).abs().max()),
            "max_value_error": float((init_value - model_value).abs().max()),
            "max_estimate_error": float((init_estimate - model_estimate).abs().max()),
        }
        exact = {
            "logits_bitwise": bool(torch.equal(init_logits, model_logits)),
            "value_bitwise": bool(torch.equal(init_value, model_value)),
            "estimate_bitwise": bool(torch.equal(init_estimate, model_estimate)),
        }
        if max(errors.values()) > TOLERANCE:
            fail(f"trainable-copy equivalence failed on {batch['name']}: {errors}")
        if not all(exact.values()):
            fail(f"trainable-copy equivalence is not bitwise on {batch['name']}: {exact}")
        records.append({"name": batch["name"], "kind": batch["kind"], "seed": batch["seed"],
                        "rows": batch["rows"], "features": int(features.shape[0]), **errors, **exact})
    summary = {
        "tolerance": TOLERANCE,
        "real_slice_rows": sum(record["features"] for record in records if record["kind"] == "audited-trajectory"),
        "real_slices": sum(1 for record in records if record["kind"] == "audited-trajectory"),
        "random_batches": sum(1 for record in records if record["kind"] == "fixed-random"),
        "max_logit_error": max(record["max_logit_error"] for record in records),
        "max_value_error": max(record["max_value_error"] for record in records),
        "max_estimate_error": max(record["max_estimate_error"] for record in records),
        "all_bitwise_equal": all(all(record[key] for key in
                                     ("logits_bitwise", "value_bitwise", "estimate_bitwise"))
                                 for record in records),
        "records": records,
    }
    return summary


def forward_outputs(model, fixed):
    outputs = {}
    with torch.inference_mode():
        for name, features in fixed.items():
            logits, value = model(features)
            outputs[name] = {"logits": logits.clone(), "value": value.clone(),
                             "estimate": model.estimate_value(features).clone()}
    return outputs


def maximum_difference(left, right):
    return max(float((left[name][field] - right[name][field]).abs().max())
               for name in left for field in left[name])


def environment():
    return {
        "device": "cpu",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "torch_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
    }


def build_optimizer(model, actor_learning_rate=1e-4, critic_learning_rate=6e-4, weight_decay=1e-3):
    return torch.optim.AdamW(
        [{"params": list(model.context.parameters()) + list(model.adjustment.parameters()),
          "lr": actor_learning_rate},
         {"params": model.critic.parameters(), "lr": critic_learning_rate}],
        weight_decay=weight_decay)


def compare_model_state(expected, actual, where):
    if set(expected) != set(actual):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        fail(f"{where} tensor names differ (missing {missing}, extra {extra})")
    for name in expected:
        if not torch.equal(expected[name], actual[name]):
            fail(f"{where} tensor {name} is not bitwise equal")


def load_resume_state(path, model):
    if not path.is_file():
        fail(f"--resume-state file is missing: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - surfaced as a clean refusal
        fail(f"cannot load --resume-state {path} with weights_only=True: {error}")
    if not isinstance(state, dict) or "model" not in state or "optimizer" not in state or "rng" not in state:
        fail("--resume-state must contain model/optimizer/rng")
    for key in ("plan_sha256", "init_sha256", "behavior_sha256"):
        if key not in state:
            fail(f"--resume-state is missing {key}")
    if not isinstance(state["model"], dict) or not isinstance(state["optimizer"], dict):
        fail("--resume-state model/optimizer must be state dictionaries")
    compare_model_state(state["model"], model.state_dict(), "--resume-state model")
    return state


def command_update(args):
    init_path = args.init.resolve()
    out = args.out.resolve()
    require_new_directory(out)
    behavior_sha = args.behavior_sha.strip().lower()
    if not HEX64.match(behavior_sha):
        fail(f"--behavior-sha is not a 64-hex sha256: {args.behavior_sha!r}")
    temperature = float(args.temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        fail(f"--temperature must be finite and positive, got {args.temperature}")
    for name, value in (("--bomb-cost", args.bomb_cost), ("--hit-cost", args.hit_cost)):
        if not math.isfinite(value) or value < 0:
            fail(f"{name} must be finite and non-negative, got {value}")
    gae_lambda = float(args.gae_lambda)
    if not math.isfinite(gae_lambda) or not 0 < gae_lambda <= 1:
        fail(f"--gae-lambda must be in (0, 1], got {args.gae_lambda}")
    actor_learning_rate = require_positive("--actor-lr", args.actor_lr)
    critic_learning_rate = require_positive("--critic-lr", args.critic_lr)
    weight_decay = require_positive("--weight-decay", args.weight_decay)

    init_module, init_sha = load_init(init_path)
    folders, discovery = discover_episode_folders(args)

    episodes = []
    batches = []
    fixed = None
    for folder in folders:
        record, arrays = verify_episode(folder, behavior_sha, temperature)
        episodes.append((record, arrays))
        rows = min(2048, record["decisions"])
        batches.append({
            "name": f"real-seed-{record['seed']}-rows-0-{rows}",
            "kind": "audited-trajectory",
            "seed": record["seed"],
            "rows": [0, rows],
            "features": torch.from_numpy(arrays["features"][0:rows]).float().contiguous().clone(),
        })
        if fixed is None:
            fixed_rows = min(256, record["decisions"])
            generator = torch.Generator().manual_seed(args.torch_seed + 1)
            fixed = {
                f"real-rows-0-{fixed_rows}":
                    torch.from_numpy(arrays["features"][0:fixed_rows]).float().contiguous().clone(),
                f"random-seed-{args.torch_seed + 1}-shape-16x{INPUT_FEATURES}":
                    torch.randn(16, INPUT_FEATURES, generator=generator),
            }
        del arrays
    generator = torch.Generator().manual_seed(args.torch_seed)
    batches.append({"name": f"random-seed-{args.torch_seed}-shape-1x{INPUT_FEATURES}", "kind": "fixed-random",
                    "seed": None, "rows": [0, 1], "features": torch.randn(1, INPUT_FEATURES, generator=generator)})
    batches.append({"name": f"random-seed-{args.torch_seed}-shape-1024x{INPUT_FEATURES}", "kind": "fixed-random",
                    "seed": None, "rows": [0, 1024], "features": torch.randn(1024, INPUT_FEATURES, generator=generator)})

    seeds = [record["seed"] for record, _ in episodes]
    duplicates = sorted({seed for seed in seeds if seeds.count(seed) > 1})
    if duplicates:
        fail(f"episode seeds are not unique: {duplicates}")
    try:
        seed_check = check_seeds(seeds, "training")
    except AssertionError as error:
        fail(f"l01_seeds.check(seeds, 'training') rejected {sorted(seeds)}: {error}")

    foundation_path = args.foundation.resolve() if args.foundation else None
    foundation_source = "--foundation"
    foundation_out = args.foundation_out.resolve() if args.foundation_out else None
    if foundation_path is None or not foundation_path.is_file():
        if foundation_out is None:
            fail(f"foundation is missing ({foundation_path}) and no --foundation-out was given")
        if foundation_out.exists():
            fail(f"foundation output already exists (refusing to overwrite): {foundation_out}")
        extract_foundation(init_module, foundation_out)
        foundation_path = foundation_out
        foundation_source = "extracted from init.base.inner (verified bitwise)"

    model, _, trainable, base_tensors = build_model(init_module, foundation_path)
    equivalence = compare_equivalence(model, init_module, batches)
    pre_update_outputs = forward_outputs(model, fixed)
    del batches

    resume_record = None
    resume_state = None
    if args.resume_state is not None:
        resume_path = args.resume_state.resolve()
        resume_state = load_resume_state(resume_path, model)
        resume_record = {
            "path": str(resume_path),
            "sha256": sha256(resume_path),
            "model_bitwise_equal_to_init": True,
            "init_sha256": resume_state["init_sha256"],
            "behavior_sha256": resume_state["behavior_sha256"],
            "plan_sha256": resume_state["plan_sha256"],
            "rng_restored": True,
            "optimizer_loaded": True,
        }

    out.mkdir(parents=True, exist_ok=False)
    total_decisions = sum(record["decisions"] for record, _ in episodes)
    total_stochastic = sum(record["stochastic_decisions"] for record, _ in episodes)
    plan = {
        "command": "update",
        "scope": "multi-episode real CPU PPO update; no game, collection or evaluation is started",
        "init": {"path": str(init_path), "sha256": init_sha,
                 "input_features": INPUT_FEATURES, "use_phase_features": False},
        "behavior": {"sha256": behavior_sha},
        "foundation": {"path": str(foundation_path), "sha256": sha256(foundation_path),
                       "bytes": foundation_path.stat().st_size, "source": foundation_source,
                       "bitwise_equal_to_init_base_inner": True},
        "episodes": [record for record, _ in episodes],
        "episode_count": len(episodes),
        "totals": {"decisions": total_decisions, "stochastic_decisions": total_stochastic},
        "seed_check": seed_check,
        "discovery": discovery,
        "equivalence": equivalence,
        "reward_shaping": {"objective": "native_shaped", "temperature": temperature,
                           "bomb_cost": args.bomb_cost, "hit_cost": args.hit_cost,
                           "gae_lambda": gae_lambda,
                           "call": "tools/rl/v942_stable_normal_ppo.py::update(model, optimizer, folders, "
                                   f"{temperature}, {args.bomb_cost}, {args.hit_cost}, gae_lambda={gae_lambda})"},
        "optimizer": {"kind": "AdamW", "actor_learning_rate": actor_learning_rate,
                      "critic_learning_rate": critic_learning_rate,
                      "weight_decay": weight_decay, "trainable_tensors": trainable},
        "resume": resume_record,
        "torch_seed": args.torch_seed,
        "environment": environment(),
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    plan_path = out / "plan.json"
    write_json(plan_path, plan)
    plan_sha256 = sha256(plan_path)

    init_base = init_module.base.inner.state_dict()
    base_before = {name: value.detach().clone() for name, value in model.state_dict().items()
                   if name.startswith("base.")}
    if len(base_before) != base_tensors:
        fail("base tensor snapshot is incomplete")
    parameters_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
                         if parameter.requires_grad}
    if set(parameters_before) != set(trainable):
        fail("trainable parameter snapshot is incomplete")

    optimizer = build_optimizer(model, actor_learning_rate, critic_learning_rate, weight_decay)
    if resume_state is not None:
        try:
            optimizer.load_state_dict(resume_state["optimizer"])
        except (KeyError, ValueError) as error:
            fail(f"--resume-state optimizer cannot be loaded: {error}")
        restored_groups = [(group.get("lr"), group.get("weight_decay")) for group in optimizer.param_groups]
        requested = [(actor_learning_rate, weight_decay), (critic_learning_rate, weight_decay)]
        if restored_groups != requested:
            fail(f"--resume-state optimizer hyperparameters {restored_groups} do not match "
                 f"{requested}; pass the matching --actor-lr/--critic-lr/--weight-decay")
    torch.manual_seed(args.torch_seed)
    if resume_state is not None:
        try:
            torch.random.set_rng_state(resume_state["rng"].cpu())
        except (TypeError, RuntimeError) as error:
            fail(f"--resume-state rng cannot be restored: {error}")

    torch.set_num_threads(1)
    if torch.get_num_threads() != 1:
        fail("torch.set_num_threads(1) did not take effect")
    model.train()
    started = time.perf_counter()
    metrics = update(model, optimizer, folders, temperature, bomb_cost=args.bomb_cost,
                     hit_cost=args.hit_cost, gae_lambda=gae_lambda)
    update_seconds = time.perf_counter() - started
    model.eval()
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    if metrics["optimizer_steps"] < 1:
        fail("update() performed no optimizer steps")
    if metrics["native_decisions"] != total_decisions:
        fail(f"update() saw {metrics['native_decisions']} decisions, expected {total_decisions}")
    if metrics["stochastic_on_policy_decisions"] != total_stochastic:
        fail(f"update() saw {metrics['stochastic_on_policy_decisions']} stochastic decisions, "
             f"expected {total_stochastic}")
    if metrics["optimization_device"] != "cpu":
        fail(f"update() ran on {metrics['optimization_device']}, expected cpu")
    for name, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            fail(f"update() metric {name} is not finite: {value}")
    base_equal = all(torch.equal(value, state[name]) for name, value in base_before.items())
    if not base_equal:
        fail("base parameters changed during update()")
    base_equal_init = all(torch.equal(value, state[f"base.inner.{name}"]) for name, value in init_base.items())
    if not base_equal_init:
        fail("base parameters no longer match the --init base.inner")

    changed, unchanged = [], []
    for name in trainable:
        difference = float((state[name] - parameters_before[name]).abs().max())
        if difference > 0:
            changed.append({"name": name, "max_abs_change": difference})
        else:
            unchanged.append(name)
        if not bool(torch.isfinite(state[name]).all()):
            fail(f"updated tensor {name} contains non-finite values")
    actor_changed = [entry for entry in changed if entry["name"].startswith(("context.", "adjustment."))]
    if not actor_changed:
        fail("neither context.* nor adjustment.* changed during update()")
    actor_max_change = max(entry["max_abs_change"] for entry in actor_changed)

    checkpoint = out / "policy.ts"
    export_phase(model, checkpoint)
    checkpoint_sha256 = sha256(checkpoint)
    reloaded = torch.jit.load(str(checkpoint), map_location="cpu")
    reloaded.eval()
    post_update_outputs = forward_outputs(model, fixed)
    reloaded_outputs = forward_outputs(reloaded, fixed)
    reload_vs_post = maximum_difference(reloaded_outputs, post_update_outputs)
    if reload_vs_post > EXPORT_TOLERANCE:
        fail(f"reloaded export differs from in-memory model by {reload_vs_post}")
    reload_vs_pre = maximum_difference(reloaded_outputs, pre_update_outputs)
    if reload_vs_pre <= 0:
        fail("reloaded export is bitwise identical to the pre-update model")

    saved_rng = torch.random.get_rng_state()
    state_path = out / "state.pt"
    torch.save({"model": state, "optimizer": optimizer.state_dict(), "rng": saved_rng,
                "plan_sha256": plan_sha256, "init_sha256": init_sha,
                "behavior_sha256": behavior_sha, "foundation_sha256": sha256(foundation_path),
                "torch_seed": args.torch_seed}, state_path)
    restored = torch.load(state_path, map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "rng", "plan_sha256", "init_sha256", "behavior_sha256"):
        if key not in restored:
            fail(f"state file is missing {key}")
    if restored["plan_sha256"] != plan_sha256:
        fail("state file plan_sha256 does not match plan.json")
    if restored["init_sha256"] != init_sha:
        fail("state file init_sha256 does not match --init")
    if restored["behavior_sha256"] != behavior_sha:
        fail("state file behavior_sha256 does not match --behavior-sha")
    if not torch.equal(restored["rng"], saved_rng):
        fail("state file rng does not round-trip")
    if not torch.equal(restored["model"]["context.layers.0.weight"], state["context.layers.0.weight"]):
        fail("state file model does not round-trip")
    compare_model_state(state, restored["model"], "state file model")
    resumed = PhasePolicy(foundation_path, use_phase_features=False)
    resumed.eval()
    resumed.load_state_dict(restored["model"])
    resumed_outputs = forward_outputs(resumed, fixed)
    resumed_vs_post = maximum_difference(resumed_outputs, post_update_outputs)
    if resumed_vs_post > TOLERANCE:
        fail(f"resumed model differs from training model by {resumed_vs_post}")
    fresh_optimizer = build_optimizer(resumed, actor_learning_rate, critic_learning_rate, weight_decay)
    fresh_optimizer.load_state_dict(restored["optimizer"])
    saved_optimizer = optimizer.state_dict()
    restored_optimizer = fresh_optimizer.state_dict()
    optimizer_equal = len(saved_optimizer["state"]) == len(restored_optimizer["state"]) and all(
        torch.equal(saved_optimizer["state"][index][field], restored_optimizer["state"][index][field])
        for index in saved_optimizer["state"] for field in ("step", "exp_avg", "exp_avg_sq"))
    if not optimizer_equal:
        fail("optimizer state does not round-trip bitwise")

    per_episode = [{
        "seed": record["seed"],
        "path": record["path"],
        "decisions": record["decisions"],
        "stochastic_decisions": record["stochastic_decisions"],
        "decision_share": record["decisions"] / total_decisions,
        "stochastic_share": record["stochastic_decisions"] / max(1, total_stochastic),
        "return": record["return"],
        "reward_sum": record["reward_sum"],
        "reward_sum_delta": record["reward_sum_delta"],
        "end": record["end"],
    } for record, _ in episodes]
    update_record = {
        "command": "update",
        "plan_sha256": plan_sha256,
        "scope": plan["scope"],
        "init": plan["init"],
        "behavior": plan["behavior"],
        "foundation": plan["foundation"],
        "episode_count": len(episodes),
        "per_episode": per_episode,
        "totals": {"decisions": total_decisions, "stochastic_decisions": total_stochastic,
                   "episodes": len(episodes)},
        "update": metrics,
        "update_seconds": update_seconds,
        "device": "cpu",
        "optimizer": plan["optimizer"],
        "base_frozen": {"requires_grad_all_false": True, "tensors": base_tensors,
                        "bitwise_equal_to_before": base_equal,
                        "bitwise_equal_to_init_base_inner": base_equal_init},
        "changed_tensors": {"count": len(changed), "names": [entry["name"] for entry in changed],
                            "max_abs_change": max(entry["max_abs_change"] for entry in changed),
                            "records": changed, "unchanged": unchanged},
        "actor_changed": True,
        "actor_max_abs_change": actor_max_change,
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha256,
                       "bytes": checkpoint.stat().st_size},
        "export_reload": {"tolerance": EXPORT_TOLERANCE, "max_reload_vs_memory_error": reload_vs_post,
                          "max_reload_vs_pre_update_error": reload_vs_pre,
                          "differs_from_pre_update": True},
        "state": {"path": str(state_path), "sha256": sha256(state_path), "keys": sorted(restored.keys()),
                  "model_tensors": len(restored["model"]),
                  "optimizer_state_entries": len(restored_optimizer["state"]),
                  "rng_equal": True, "plan_sha256_equal": True, "init_sha256_equal": True,
                  "behavior_sha256_equal": True, "model_restored_bitwise": True,
                  "optimizer_restored_bitwise": True, "resumed_forward_max_error": resumed_vs_post},
        "resume": resume_record,
        "environment": environment(),
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    write_json(out / "update.json", update_record)
    print(f"update ok episodes={len(episodes)} decisions={metrics['native_decisions']} "
          f"stochastic={metrics['stochastic_on_policy_decisions']} steps={metrics['optimizer_steps']} "
          f"policy_loss={metrics['policy_loss']:.6g} critic_loss={metrics['critic_loss']:.6g} "
          f"anchor_kl={metrics['anchor_kl']:.6g} actor_max_change={actor_max_change:.6g} "
          f"checkpoint={checkpoint_sha256} reload_max={reload_vs_post:.3g} "
          f"reload_vs_pre={reload_vs_pre:.6g}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    update_parser = commands.add_parser("update", help="run one real multi-episode CPU PPO update")
    update_parser.add_argument("--init", type=Path, required=True,
                               help="522-d use_phase_features=False policy.ts that starts this round")
    update_parser.add_argument("--foundation", type=Path,
                               help="394-d scripted foundation; must match init.base.inner bitwise")
    update_parser.add_argument("--foundation-out", type=Path,
                               help="extract init.base.inner here when --foundation is absent")
    update_parser.add_argument("--episodes", type=Path, nargs="+",
                               help="audited episode folders (episode.json + trajectory.npz)")
    update_parser.add_argument("--sample-root", type=Path, nargs="+",
                               help="folder containing campaign-* audited episode folders")
    update_parser.add_argument("--behavior-sha", required=True,
                               help="sha256 of the policy that produced every episode checkpoint_sha256")
    update_parser.add_argument("--temperature", type=float, default=0.1)
    update_parser.add_argument("--bomb-cost", type=float, default=0.002)
    update_parser.add_argument("--hit-cost", type=float, default=0.0)
    update_parser.add_argument("--gae-lambda", type=float, default=0.998)
    update_parser.add_argument("--actor-lr", type=float, default=1e-4,
                               help="AdamW learning rate for context+adjustment (default: 1e-4)")
    update_parser.add_argument("--critic-lr", type=float, default=6e-4,
                               help="AdamW learning rate for critic (default: 6e-4)")
    update_parser.add_argument("--weight-decay", type=float, default=1e-3,
                               help="AdamW weight decay for every param group (default: 1e-3)")
    update_parser.add_argument("--torch-seed", type=int, default=1012)
    update_parser.add_argument("--resume-state", type=Path,
                               help="state.pt whose model must equal --init and whose optimizer/rng are resumed")
    update_parser.add_argument("--out", type=Path, required=True,
                               help="new output directory (must not exist)")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    command_update(args)


if __name__ == "__main__":
    main()
