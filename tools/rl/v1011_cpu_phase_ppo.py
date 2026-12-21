"""CPU-only equivalence and one-step PPO smoke entry for the frozen 522-d phase policy.

This entry intentionally does not start the game, a collector or an evaluation panel.
It reconstructs a trainable ``PhasePolicy`` from the frozen TorchScript policy by
extracting its already-scripted 394-d foundation (``base.inner``), verifies exact
actor/value equivalence on real audited observations, runs one real ``update()`` on
that single audited trajectory, exports the updated policy, and writes resumable
state plus JSON receipts.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v1005_phase_policy import PhasePolicy, export_phase
from tools.rl.v942_stable_normal_ppo import update
from touhou_rl.training_arena.logic import sha256

FROZEN_SHA256 = "e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67"
TRAJECTORY_SHA256 = "d9a0b0821d10a8487218a7ab8b6a37a0e28897f295004bcfa62569191be41daa"
EPISODE_SEED = 40080
INPUT_FEATURES = 522
DECISIONS = 57535
STOCHASTIC_DECISIONS = 26940
EPISODE_RETURN = 21.37070083618164
EPISODE_END = "game_over"
OBSERVATION_ENCODER = "native394-v1 plus phase128-v1"
TEMPERATURE = 0.1
GAE_LAMBDA = 0.998
BOMB_COST = 0.002
HIT_COST = 0.0
TORCH_SEED = 1011
TOLERANCE = 1e-6
EXPORT_TOLERANCE = 1e-5


def fail(message):
    raise SystemExit(f"v1011: {message}")


def require_new_directory(path):
    if path.exists():
        fail(f"output directory already exists (refusing to overwrite): {path}")


def load_frozen(path):
    if not path.is_file():
        fail(f"frozen policy is missing: {path}")
    digest = sha256(path)
    if digest != FROZEN_SHA256:
        fail(f"frozen policy sha256 {digest} != audited {FROZEN_SHA256}")
    module = torch.jit.load(str(path), map_location="cpu")
    module.eval()
    if int(getattr(module, "input_features", -1)) != INPUT_FEATURES:
        fail(f"frozen policy input_features is not {INPUT_FEATURES}")
    if getattr(module, "use_phase_features", None) is not False:
        fail("frozen policy is not the masked (use_phase_features=False) export")
    return module, digest


def verify_episode(folder, frozen_path):
    episode_json = folder / "episode.json"
    trajectory_path = folder / "trajectory.npz"
    if not episode_json.is_file() or not trajectory_path.is_file():
        fail(f"episode fixture is incomplete: {folder}")
    row = json.loads(episode_json.read_text(encoding="utf-8"))
    checks = {
        "seed": (row.get("seed"), EPISODE_SEED),
        "mode": (row.get("mode"), "sample"),
        "sample_from_stage": (row.get("sample_from_stage"), 3),
        "sampling_temperature": (row.get("sampling_temperature"), TEMPERATURE),
        "observation_features": (row.get("observation_features"), INPUT_FEATURES),
        "decisions": (row.get("decisions"), DECISIONS),
        "stochastic_decisions": (row.get("stochastic_decisions"), STOCHASTIC_DECISIONS),
        "end": (row.get("end"), EPISODE_END),
        "checkpoint_sha256": (row.get("checkpoint_sha256"), FROZEN_SHA256),
        "trajectory_sha256": (row.get("trajectory_sha256"), TRAJECTORY_SHA256),
        "observation_encoder": (row.get("observation_encoder"), OBSERVATION_ENCODER),
        "bootstrap": (row.get("bootstrap"), 0.0),
    }
    for name, (observed, expected) in checks.items():
        if observed != expected:
            fail(f"episode {name} is {observed!r}, expected {expected!r}")
    frozen_digest = sha256(frozen_path)
    if frozen_digest != row["checkpoint_sha256"]:
        fail(f"frozen policy sha256 {frozen_digest} != episode checkpoint_sha256 {row['checkpoint_sha256']}")
    trajectory_digest = sha256(trajectory_path)
    if trajectory_digest != row["trajectory_sha256"]:
        fail(f"trajectory sha256 {trajectory_digest} != episode trajectory_sha256 {row['trajectory_sha256']}")
    with np.load(trajectory_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.keys()}
    features = arrays["features"]
    if features.shape != (DECISIONS, INPUT_FEATURES):
        fail(f"features shape {features.shape} != {(DECISIONS, INPUT_FEATURES)}")
    for key in ("action", "log_prob", "value", "reward", "stochastic",
                "native_deaths_delta", "native_bombs_spent", "native_stage_change"):
        if key not in arrays or len(arrays[key]) != DECISIONS:
            fail(f"trajectory array {key} is missing or has the wrong length")
    reward_total = float(arrays["reward"].sum())
    if abs(reward_total - float(row["return"])) > TOLERANCE:
        fail(f"reward.sum() {reward_total} != episode return {row['return']}")
    if int(arrays["stochastic"].sum()) != int(row["stochastic_decisions"]):
        fail("stochastic decision count does not match episode record")
    for key in ("features", "action", "log_prob", "value", "reward"):
        if not np.isfinite(arrays[key]).all():
            fail(f"trajectory array {key} contains non-finite values")
    record = {
        "path": str(folder),
        "episode_json_sha256": sha256(episode_json),
        "trajectory_sha256": trajectory_digest,
        "checkpoint_sha256": frozen_digest,
        "seed": int(row["seed"]),
        "mode": row["mode"],
        "sample_from_stage": int(row["sample_from_stage"]),
        "sampling_temperature": float(row["sampling_temperature"]),
        "observation_features": int(row["observation_features"]),
        "decisions": int(row["decisions"]),
        "stochastic_decisions": int(row["stochastic_decisions"]),
        "end": row["end"],
        "return": float(row["return"]),
        "reward_sum": reward_total,
        "reward_sum_delta": reward_total - float(row["return"]),
    }
    return record, arrays


def extract_foundation(frozen, path):
    if path.exists():
        fail(f"foundation output already exists (refusing to overwrite): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        partial.unlink()
    try:
        frozen.base.inner.save(str(partial))
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()
    foundation = torch.jit.load(str(path), map_location="cpu")
    foundation.eval()
    before = frozen.base.inner.state_dict()
    after = foundation.state_dict()
    if set(before) != set(after):
        fail("extracted foundation tensor names do not match frozen base.inner")
    for name in before:
        if not torch.equal(before[name], after[name]):
            fail(f"extracted foundation tensor differs from frozen base.inner: {name}")
    generator = torch.Generator().manual_seed(TORCH_SEED)
    probe = torch.randn(16, 394, generator=generator)
    with torch.inference_mode():
        expected = frozen.base.inner(probe)
        restored = foundation(probe)
    if not all(torch.equal(a, b) for a, b in zip(expected, restored)):
        fail("extracted foundation forward differs from frozen base.inner")
    return foundation


def build_model(frozen, foundation_path):
    if not foundation_path.is_file():
        fail(f"foundation policy is missing: {foundation_path}")
    foundation = torch.jit.load(str(foundation_path), map_location="cpu")
    foundation.eval()
    expected_base = frozen.base.inner.state_dict()
    actual_base = foundation.state_dict()
    if set(expected_base) != set(actual_base):
        fail("foundation tensor names do not match frozen base.inner")
    for name in expected_base:
        if not torch.equal(expected_base[name], actual_base[name]):
            fail(f"foundation tensor differs from frozen base.inner: {name}")
    model = PhasePolicy(foundation_path, use_phase_features=False)
    model.eval()
    if model.use_phase_features:
        fail("trainable copy unexpectedly enables phase features")
    frozen_state = frozen.state_dict()
    non_base = {name: value for name, value in frozen_state.items() if not name.startswith("base.")}
    missing, unexpected = model.load_state_dict(non_base, strict=False)
    if unexpected:
        fail(f"unexpected frozen tensors: {unexpected}")
    if any(not name.startswith("base.") for name in missing):
        fail(f"frozen tensors missing from trainable copy: {missing}")
    base_state = model.base.inner.state_dict()
    if set(base_state) != set(expected_base):
        fail("trainable copy base tensor names do not match frozen base.inner")
    for name in expected_base:
        if not torch.equal(expected_base[name], base_state[name]):
            fail(f"trainable copy base tensor differs from frozen base.inner: {name}")
    base_trainable = [name for name, parameter in model.base.named_parameters() if parameter.requires_grad]
    if base_trainable:
        fail(f"base parameters are not frozen: {base_trainable}")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        fail("trainable copy has no trainable parameters")
    return model, foundation, trainable, len(base_state)


def equivalence_batches(arrays):
    features = torch.from_numpy(arrays["features"]).float()
    if features.shape[0] < 4096:
        fail("audited trajectory is too short for the required equivalence slices")
    batch_a = features[0:2048].contiguous()
    batch_b = features[30000:32048].contiguous()
    generator = torch.Generator().manual_seed(TORCH_SEED)
    random_small = torch.randn(1, INPUT_FEATURES, generator=generator)
    random_large = torch.randn(1024, INPUT_FEATURES, generator=generator)
    return [
        {"name": "real-rows-0-2048", "kind": "audited-trajectory", "rows": [0, 2048], "features": batch_a},
        {"name": "real-rows-30000-32048", "kind": "audited-trajectory", "rows": [30000, 32048], "features": batch_b},
        {"name": "random-seed-1011-shape-1x522", "kind": "fixed-random", "rows": [0, 1], "features": random_small},
        {"name": "random-seed-1011-shape-1024x522", "kind": "fixed-random", "rows": [0, 1024], "features": random_large},
    ]


def compare_equivalence(model, frozen, batches):
    records = []
    for batch in batches:
        features = batch["features"]
        with torch.inference_mode():
            frozen_logits, frozen_value = frozen(features)
            frozen_estimate = frozen.estimate_value(features)
            model_logits, model_value = model(features)
            model_estimate = model.estimate_value(features)
        errors = {
            "max_logit_error": float((frozen_logits - model_logits).abs().max()),
            "max_value_error": float((frozen_value - model_value).abs().max()),
            "max_estimate_error": float((frozen_estimate - model_estimate).abs().max()),
        }
        exact = {
            "logits_bitwise": bool(torch.equal(frozen_logits, model_logits)),
            "value_bitwise": bool(torch.equal(frozen_value, model_value)),
            "estimate_bitwise": bool(torch.equal(frozen_estimate, model_estimate)),
        }
        if max(errors.values()) > TOLERANCE:
            fail(f"equivalence failed on {batch['name']}: {errors}")
        records.append({"name": batch["name"], "kind": batch["kind"], "rows": batch["rows"],
                        "features": int(features.shape[0]), **errors, **exact})
    summary = {
        "tolerance": TOLERANCE,
        "real_slice_rows": sum(record["features"] for record in records if record["kind"] == "audited-trajectory"),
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


def environment():
    return {
        "device": "cpu",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "torch_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
    }


def write_json(path, value):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_fixed_inputs(arrays):
    generator = torch.Generator().manual_seed(TORCH_SEED + 1)
    real = torch.from_numpy(arrays["features"][0:256]).float().contiguous()
    random = torch.randn(16, INPUT_FEATURES, generator=generator)
    return {"real-rows-0-256": real, "random-seed-1012-shape-16x522": random}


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


def command_copy(args):
    frozen_path = args.frozen.resolve()
    foundation_out = args.foundation_out.resolve()
    episode = args.episode.resolve()
    out = args.out.resolve()
    require_new_directory(out)
    if foundation_out.exists():
        fail(f"foundation output already exists (refusing to overwrite): {foundation_out}")
    frozen, frozen_digest = load_frozen(frozen_path)
    episode_record, arrays = verify_episode(episode, frozen_path)
    extract_foundation(frozen, foundation_out)
    foundation = torch.jit.load(str(foundation_out), map_location="cpu")
    foundation.eval()
    model, _, trainable, base_tensors = build_model(frozen, foundation_out)
    equivalence = compare_equivalence(model, frozen, equivalence_batches(arrays))
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "command": "copy",
        "scope": "trainable CPU copy of the frozen 522-d phase policy; no game, collection or evaluation",
        "frozen": {"path": str(frozen_path), "sha256": frozen_digest,
                   "input_features": INPUT_FEATURES, "use_phase_features": False},
        "foundation": {"path": str(foundation_out), "sha256": sha256(foundation_out),
                       "bytes": foundation_out.stat().st_size, "source": "frozen policy base.inner"},
        "episode": episode_record,
        "trainable_copy": {"base_requires_grad_all_false": True, "base_tensors": base_tensors,
                           "trainable_tensors": trainable, "trainable_count": len(trainable)},
        "equivalence": equivalence,
        "environment": environment(),
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    write_json(out / "equivalence.json", report)
    print(f"copy ok frozen={frozen_digest} foundation={report['foundation']['sha256']} "
          f"max_logit={equivalence['max_logit_error']:.3g} max_value={equivalence['max_value_error']:.3g} "
          f"max_estimate={equivalence['max_estimate_error']:.3g} bitwise={equivalence['all_bitwise_equal']}",
          flush=True)


def command_update(args):
    frozen_path = args.frozen.resolve()
    foundation_path = args.foundation.resolve()
    episode = args.episode.resolve()
    out = args.out.resolve()
    require_new_directory(out)
    frozen, frozen_digest = load_frozen(frozen_path)
    episode_record, arrays = verify_episode(episode, frozen_path)
    model, foundation, trainable, base_tensors = build_model(frozen, foundation_path)
    equivalence = compare_equivalence(model, frozen, equivalence_batches(arrays))
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "command": "update",
        "scope": "one real CPU PPO update on the single audited trajectory; smoke, not a training campaign or acceptance result",
        "frozen": {"path": str(frozen_path), "sha256": frozen_digest,
                   "input_features": INPUT_FEATURES, "use_phase_features": False},
        "foundation": {"path": str(foundation_path), "sha256": sha256(foundation_path),
                       "bytes": foundation_path.stat().st_size, "source": "frozen policy base.inner"},
        "episode": episode_record,
        "equivalence": equivalence,
        "optimizer": {"kind": "AdamW", "actor_learning_rate": 1e-4, "critic_learning_rate": 6e-4,
                      "weight_decay": 1e-3, "trainable_tensors": trainable},
        "ppo": {"temperature": TEMPERATURE, "bomb_cost": BOMB_COST, "hit_cost": HIT_COST,
                "gae_lambda": GAE_LAMBDA, "epochs": 3, "batch": 512,
                "call": "update(model, optimizer, [episode], 0.1, 0.002, 0.0, gae_lambda=0.998)"},
        "environment": environment(),
        "torch_seed": TORCH_SEED,
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    plan_path = out / "plan.json"
    write_json(plan_path, plan)
    plan_sha256 = sha256(plan_path)
    base_before = {name: value.detach().clone() for name, value in model.state_dict().items()
                   if name.startswith("base.")}
    if len(base_before) != base_tensors:
        fail("base tensor snapshot is incomplete")
    parameters_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
                         if parameter.requires_grad}
    if set(parameters_before) != set(trainable):
        fail("trainable parameter snapshot is incomplete")
    fixed = load_fixed_inputs(arrays)
    pre_update_outputs = forward_outputs(model, fixed)
    del arrays
    optimizer = torch.optim.AdamW(
        [{"params": list(model.context.parameters()) + list(model.adjustment.parameters()), "lr": 1e-4},
         {"params": model.critic.parameters(), "lr": 6e-4}], weight_decay=1e-3)
    torch.manual_seed(TORCH_SEED)
    model.train()
    started = time.perf_counter()
    metrics = update(model, optimizer, [episode], TEMPERATURE, BOMB_COST, HIT_COST, gae_lambda=GAE_LAMBDA)
    update_seconds = time.perf_counter() - started
    model.eval()
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    if metrics["optimizer_steps"] < 1:
        fail("update() performed no optimizer steps")
    if metrics["native_decisions"] != DECISIONS:
        fail(f"update() saw {metrics['native_decisions']} decisions, expected {DECISIONS}")
    if metrics["stochastic_on_policy_decisions"] != STOCHASTIC_DECISIONS:
        fail(f"update() saw {metrics['stochastic_on_policy_decisions']} stochastic decisions, expected {STOCHASTIC_DECISIONS}")
    if metrics["optimization_device"] != "cpu":
        fail(f"update() ran on {metrics['optimization_device']}, expected cpu")
    for name, value in metrics.items():
        if isinstance(value, float) and not np.isfinite(value):
            fail(f"update() metric {name} is not finite: {value}")
    base_equal = all(torch.equal(value, state[name]) for name, value in base_before.items())
    if not base_equal:
        fail("base parameters changed during update()")
    frozen_base = frozen.base.inner.state_dict()
    base_equal_frozen = all(torch.equal(value, state[f"base.inner.{name}"])
                            for name, value in frozen_base.items())
    if not base_equal_frozen:
        fail("base parameters no longer match the frozen base.inner")
    changed, unchanged = [], []
    for name in trainable:
        difference = float((state[name] - parameters_before[name]).abs().max())
        if difference > 0:
            changed.append({"name": name, "max_abs_change": difference})
        else:
            unchanged.append(name)
        if not bool(torch.isfinite(state[name]).all()):
            fail(f"updated tensor {name} contains non-finite values")
    if not any(entry["name"].startswith(("context.", "adjustment.")) for entry in changed):
        fail("neither context.* nor adjustment.* changed during update()")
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
                "plan_sha256": plan_sha256, "foundation_sha256": sha256(foundation_path),
                "frozen_sha256": frozen_digest}, state_path)
    restored = torch.load(state_path, map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "rng", "plan_sha256"):
        if key not in restored:
            fail(f"state file is missing {key}")
    if restored["plan_sha256"] != plan_sha256:
        fail("state file plan_sha256 does not match plan.json")
    if not torch.equal(restored["rng"], saved_rng):
        fail("state file rng does not round-trip")
    resumed = PhasePolicy(foundation_path, use_phase_features=False)
    resumed.eval()
    resumed.load_state_dict(restored["model"])
    restored_equal = all(torch.equal(restored["model"][name], state[name]) for name in state)
    if not restored_equal:
        fail("state file model tensors do not round-trip bitwise")
    resumed_outputs = forward_outputs(resumed, fixed)
    resumed_vs_post = maximum_difference(resumed_outputs, post_update_outputs)
    if resumed_vs_post > TOLERANCE:
        fail(f"resumed model differs from training model by {resumed_vs_post}")
    fresh_optimizer = torch.optim.AdamW(
        [{"params": list(resumed.context.parameters()) + list(resumed.adjustment.parameters()), "lr": 1e-4},
         {"params": resumed.critic.parameters(), "lr": 6e-4}], weight_decay=1e-3)
    fresh_optimizer.load_state_dict(restored["optimizer"])
    saved_optimizer = optimizer.state_dict()
    restored_optimizer = fresh_optimizer.state_dict()
    optimizer_equal = len(saved_optimizer["state"]) == len(restored_optimizer["state"]) and all(
        torch.equal(saved_optimizer["state"][index][field], restored_optimizer["state"][index][field])
        for index in saved_optimizer["state"] for field in ("step", "exp_avg", "exp_avg_sq"))
    if not optimizer_equal:
        fail("optimizer state does not round-trip bitwise")
    update_record = {
        "command": "update",
        "plan_sha256": plan_sha256,
        "scope": plan["scope"],
        "frozen": plan["frozen"],
        "foundation": plan["foundation"],
        "episode": episode_record,
        "update": metrics,
        "update_seconds": update_seconds,
        "device": "cpu",
        "base_frozen": {"requires_grad_all_false": True, "tensors": base_tensors,
                        "bitwise_equal_to_before": base_equal,
                        "bitwise_equal_to_frozen": base_equal_frozen},
        "changed_tensors": {"count": len(changed), "names": [entry["name"] for entry in changed],
                            "max_abs_change": max(entry["max_abs_change"] for entry in changed),
                            "records": changed, "unchanged": unchanged},
        "actor_changed": True,
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha256,
                       "bytes": checkpoint.stat().st_size},
        "export_reload": {"tolerance": EXPORT_TOLERANCE, "max_reload_vs_memory_error": reload_vs_post,
                          "max_reload_vs_pre_update_error": reload_vs_pre,
                          "differs_from_pre_update": True},
        "state": {"path": str(state_path), "sha256": sha256(state_path), "keys": sorted(restored.keys()),
                  "model_tensors": len(restored["model"]), "optimizer_state_entries": len(restored_optimizer["state"]),
                  "rng_equal": True, "plan_sha256_equal": True,
                  "model_restored_bitwise": True, "optimizer_restored_bitwise": True,
                  "resumed_forward_max_error": resumed_vs_post},
        "environment": environment(),
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    write_json(out / "update.json", update_record)
    print(f"update ok steps={metrics['optimizer_steps']} decisions={metrics['native_decisions']} "
          f"stochastic={metrics['stochastic_on_policy_decisions']} "
          f"policy_loss={metrics['policy_loss']:.6g} critic_loss={metrics['critic_loss']:.6g} "
          f"anchor_kl={metrics['anchor_kl']:.6g} changed={len(changed)} "
          f"checkpoint={checkpoint_sha256} reload_max={reload_vs_post:.3g} "
          f"reload_vs_pre={reload_vs_pre:.6g}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    copy_parser = commands.add_parser("copy", help="extract foundation and verify trainable-copy equivalence")
    copy_parser.add_argument("--frozen", type=Path, required=True)
    copy_parser.add_argument("--foundation-out", type=Path, required=True)
    copy_parser.add_argument("--episode", type=Path, required=True)
    copy_parser.add_argument("--out", type=Path, required=True)
    update_parser = commands.add_parser("update", help="run one real CPU PPO update and export artifacts")
    update_parser.add_argument("--frozen", type=Path, required=True)
    update_parser.add_argument("--foundation", type=Path, required=True)
    update_parser.add_argument("--episode", type=Path, required=True)
    update_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if torch.get_num_threads() != 1:
        fail("torch.set_num_threads(1) did not take effect")
    if args.command == "copy":
        command_copy(args)
    else:
        command_update(args)


if __name__ == "__main__":
    main()
