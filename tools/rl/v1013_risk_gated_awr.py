"""Risk-gated AWR update for the frozen 522-d phase policy.

This entry never starts the game, a collector or an evaluation panel.  It rebuilds
the trainable ``PhasePolicy`` from ``--init`` (the frozen Phi or a previous export),
requires the 394-d foundation to match ``init.base.inner`` bitwise, re-verifies every
audited episode against its own receipt and trajectory bytes, and then performs one
selective AWR update:

* only stochastic rows selected by a risk gate receive an actor gradient;
* every row (deterministic included) trains the critic;
* the actor loss is ``-mean_gated(clamp(exp(adv/beta), max=max_weight) * logp)``;
* an anchor KL on gated rows keeps the adjusted policy near the frozen base.

The gate is evaluated on ``stochastic=1`` rows only:

``window``
    a ``native_deaths_delta > 0`` decision occurs within the next ``--window``
    decisions of the same episode (decision indices, strictly after the row);
``danger``
    the candidate ``argmax(risk[:,0]*16 - 0.04*risk[:,1]*448 - 0.12*risk[:,2])``
    has ``risk[candidate,0] < --danger-margin`` (the v985 bomb criterion with
    margin=4 and bomb_margin=-2 gives the default -0.375);
``both``
    union of the two gates (the default).

If the selected gate has no rows the command refuses to train (exit 1) and prints
per-episode gate statistics, so an empty gate can never silently become a full
critic-only or no-op run.

The provenance contract and model/export/state plumbing follow
``tools/rl/v1012_phase_ppo_batch.py``; reward shaping is the read-only
``tools/rl/v942_stable_normal_ppo.py::native_rewards``; the policy class and export
are the read-only ``tools/rl/v1005_phase_policy.py``.
"""

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.l01_seeds import check as check_seeds
from tools.rl.v1005_phase_policy import PhasePolicy, export_phase
from tools.rl.v942_stable_normal_ppo import native_rewards
from touhou_rl.training_arena.logic import sha256

INPUT_FEATURES = 522
DECISION_FRAMES = 2
SAMPLE_FROM_STAGE = 3
MAX_ACTION = 72
TOLERANCE = 1e-6
EXPORT_TOLERANCE = 1e-5
REWARD_SUM_TOLERANCE = 1e-6
GAMMA = 0.99995
GAE_LAMBDA = 0.998
BOMB_COST = 0.002
HIT_COST = 0.0
ANCHOR_WEIGHT = 0.03
CRITIC_WEIGHT = 0.5
WEIGHT_DECAY = 1e-3
EPOCHS = 3
BATCH_SIZE = 512
GRAD_CLIP = 0.5
RISK_SLICE = slice(339, 393)
HEX64 = re.compile(r"^[0-9a-f]{64}$")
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


def fail(message):
    raise SystemExit(f"v1013-gated-awr: {message}")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        fail(f"cannot read JSON {path}: {error}")


def write_json(path, value):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def require_positive(name, raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        fail(f"{name} must be finite and positive, got {raw}")
    return value


def require_new_directory(path):
    if path.exists():
        fail(f"output directory already exists (refusing to overwrite): {path}")


def load_init(path):
    if not path.is_file():
        fail(f"--init policy is missing: {path}")
    module = torch.jit.load(str(path), map_location="cpu")
    module.eval()
    if int(getattr(module, "input_features", -1)) != INPUT_FEATURES:
        fail(f"--init policy input_features is {getattr(module, 'input_features', None)}, "
             f"expected {INPUT_FEATURES}")
    if getattr(module, "use_phase_features", None) is not False:
        fail("--init policy is not a use_phase_features=False export")
    return module, sha256(path)


def discover_episode_folders(args):
    folders = []
    seen = set()
    for raw in args.episodes:
        resolved = raw.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        folders.append(resolved)
    if not folders:
        fail("no episode folders given; pass one or more --episodes")
    return folders, {"episodes_argument": [str(path.resolve()) for path in args.episodes],
                     "folders": len(folders)}


def verify_episode(folder, behavior_sha, temperature):
    episode_json = folder / "episode.json"
    trajectory_path = folder / "trajectory.npz"
    where = f"episode {folder}"
    if not episode_json.is_file() or not trajectory_path.is_file():
        fail(f"{where} is incomplete (needs episode.json + trajectory.npz)")
    row = read_json(episode_json)
    for key in ("seed", "mode", "sample_from_stage", "sampling_temperature", "checkpoint_sha256",
                "trajectory_sha256", "return", "decisions", "stochastic_decisions", "end",
                "visited_stages", "final_native_status", "observation_features", "decision_frames",
                "normal_cleared", "bootstrap"):
        if key not in row:
            fail(f"{where} episode.json is missing {key}")
    if int(row["observation_features"]) != INPUT_FEATURES:
        fail(f"{where} observation_features is {row['observation_features']}, "
             f"expected {INPUT_FEATURES}")
    if int(row["decision_frames"]) != DECISION_FRAMES:
        fail(f"{where} decision_frames is {row['decision_frames']}, expected {DECISION_FRAMES}")
    if row["mode"] != "sample":
        fail(f"{where} mode is {row['mode']!r}, expected 'sample'")
    if int(row["sample_from_stage"]) != SAMPLE_FROM_STAGE:
        fail(f"{where} sample_from_stage is {row['sample_from_stage']}, "
             f"expected {SAMPLE_FROM_STAGE}")
    if float(row["sampling_temperature"]) != float(temperature):
        fail(f"{where} sampling_temperature is {row['sampling_temperature']}, "
             f"expected {temperature}")
    if str(row["checkpoint_sha256"]).lower() != behavior_sha:
        fail(f"{where} checkpoint_sha256 is {row['checkpoint_sha256']}, "
             f"expected behavior sha {behavior_sha}")
    if not isinstance(row["final_native_status"], dict):
        fail(f"{where} final_native_status is not an object")
    if not isinstance(row["visited_stages"], list):
        fail(f"{where} visited_stages is not a list")
    if not isinstance(row["normal_cleared"], bool):
        fail(f"{where} normal_cleared is not a boolean")
    if not math.isfinite(float(row["bootstrap"])):
        fail(f"{where} bootstrap is not finite")
    decisions = int(row["decisions"])
    if decisions <= 0:
        fail(f"{where} decisions is {decisions}")
    trajectory_digest = sha256(trajectory_path)
    if trajectory_digest != row["trajectory_sha256"]:
        fail(f"{where} trajectory sha256 {trajectory_digest} != episode receipt "
             f"{row['trajectory_sha256']}")
    with np.load(trajectory_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in TRAJECTORY_KEYS}
    for key in TRAJECTORY_KEYS:
        if key not in arrays:
            fail(f"{where} trajectory is missing array {key}")
        if arrays[key].shape[0] != decisions:
            fail(f"{where} trajectory array {key} has {arrays[key].shape[0]} rows, "
                 f"expected {decisions}")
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
        fail(f"{where} stochastic sum {stochastic_total} != episode receipt "
             f"{row['stochastic_decisions']}")
    actions = arrays["action"]
    if actions.min() < 0 or actions.max() >= MAX_ACTION:
        fail(f"{where} action range [{int(actions.min())}, {int(actions.max())}] "
             f"is outside [0, {MAX_ACTION})")
    reward_total = float(arrays["reward"].sum())
    return_total = float(row["return"])
    if not math.isfinite(return_total):
        fail(f"{where} episode return is not finite")
    reward_delta = reward_total - return_total
    if abs(reward_delta) > REWARD_SUM_TOLERANCE:
        fail(f"{where} reward.sum() {reward_total} != episode return {return_total} "
             f"(delta {reward_delta})")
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
        "normal_cleared": bool(row["normal_cleared"]),
        "bootstrap": float(row["bootstrap"]),
        "visited_stages": [int(stage) for stage in row["visited_stages"]],
        "final_native_status": {key: native[key] for key in NATIVE_KEYS if key in native},
        "return": return_total,
        "reward_sum": reward_total,
        "reward_sum_delta": reward_delta,
    }
    del arrays["log_prob"]
    del arrays["reward"]
    return record, row, arrays


def gate_masks(features, stochastic, deaths, window, danger_margin):
    """Return strict-future death-window and v985 bomb-danger masks on stochastic rows."""
    if features.shape[0] != len(stochastic):
        fail("features and stochastic arrays disagree on row count")
    decisions = features.shape[0]
    risk = features[:, RISK_SLICE].reshape(decisions, 18, 3)
    utility = risk[:, :, 0] * 16.0 - 0.04 * risk[:, :, 1] * 448.0 - 0.12 * risk[:, :, 2]
    candidate = utility.argmax(axis=1)
    danger_all = risk[np.arange(decisions), candidate, 0] < danger_margin
    window_all = np.zeros(decisions, dtype=bool)
    death_positions = np.flatnonzero(deaths)
    for position in death_positions:
        begin = max(0, int(position) - int(window))
        if begin < int(position):
            window_all[begin:int(position)] = True
    window_mask = window_all & stochastic
    danger_mask = danger_all & stochastic
    both_mask = window_mask | danger_mask
    return {
        "window": window_mask,
        "danger": danger_mask,
        "both": both_mask,
        "death_positions": [int(position) for position in death_positions],
    }


def gate_statistics(masks, stochastic, selected_name):
    window = masks["window"]
    danger = masks["danger"]
    both = masks["both"]
    selected = masks[selected_name]
    stochastic_total = int(stochastic.sum())
    decisions = int(len(stochastic))
    stats = {
        "decisions": decisions,
        "stochastic_decisions": stochastic_total,
        "deterministic_decisions": decisions - stochastic_total,
        "death_decisions": int(len(masks["death_positions"])),
        "window_rows": int(window.sum()),
        "danger_rows": int(danger.sum()),
        "both_rows": int(both.sum()),
        "window_only_rows": int((window & ~danger).sum()),
        "danger_only_rows": int((danger & ~window).sum()),
        "window_danger_overlap_rows": int((window & danger).sum()),
        "selected_rows": int(selected.sum()),
        "selected_share_of_stochastic": int(selected.sum()) / max(1, stochastic_total),
        "selected_share_of_decisions": int(selected.sum()) / max(1, decisions),
    }
    if not np.array_equal(both, window | danger):
        fail("internal gate error: both is not the union of window and danger")
    if (window & ~stochastic).any() or (danger & ~stochastic).any():
        fail("internal gate error: a gate selected a deterministic row")
    if not np.array_equal(selected, masks[selected_name]):
        fail("internal gate error: selected mask is not the requested gate")
    return stats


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
    non_base = {name: value for name, value in init_state.items()
                if not name.startswith("base.")}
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
    base_trainable = [name for name, parameter in model.base.named_parameters()
                      if parameter.requires_grad]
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
                        "rows": batch["rows"], "features": int(features.shape[0]),
                        **errors, **exact})
    summary = {
        "tolerance": TOLERANCE,
        "real_slice_rows": sum(record["features"] for record in records
                               if record["kind"] == "audited-trajectory"),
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


def build_optimizer(model, actor_learning_rate, critic_learning_rate):
    return torch.optim.AdamW(
        [{"params": list(model.context.parameters()) + list(model.adjustment.parameters()),
          "lr": actor_learning_rate},
         {"params": model.critic.parameters(), "lr": critic_learning_rate}],
        weight_decay=WEIGHT_DECAY)


def compare_model_state(expected, actual, where):
    if set(expected) != set(actual):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        fail(f"{where} tensor names differ (missing {missing}, extra {extra})")
    for name in expected:
        if not torch.equal(expected[name], actual[name]):
            fail(f"{where} tensor {name} is not bitwise equal")


def episode_advantage(row, arrays, gamma=GAMMA, gae_lambda=GAE_LAMBDA,
                      bomb_cost=BOMB_COST, hit_cost=HIT_COST):
    reward = native_rewards(row, arrays, bomb_cost=bomb_cost, hit_cost=hit_cost)
    reward = np.asarray(reward, dtype=np.float32)
    values = np.asarray(arrays["value"], dtype=np.float32)
    if reward.shape != (len(values),):
        fail(f"native_rewards returned {reward.shape} for {len(values)} decisions")
    if not np.isfinite(reward).all() or not np.isfinite(values).all():
        fail("native reward or stored value is not finite")
    future = float(row["bootstrap"]) if row["end"] == "frame_cap" else 0.0
    running = 0.0
    advantages = np.empty(len(reward), dtype=np.float32)
    for index in range(len(reward) - 1, -1, -1):
        delta = float(reward[index]) + gamma * future - float(values[index])
        running = delta + gamma * gae_lambda * running
        advantages[index] = running
        future = float(values[index])
    returns = advantages + values
    return reward, advantages, returns


def tensor_stats(tensor):
    return {"min": float(tensor.min()), "max": float(tensor.max()),
            "mean": float(tensor.mean()), "std": float(tensor.std())}


def train_awr(model, optimizer, features, actions, returns, advantages, gate,
              prior, temperature, beta, max_weight):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    weights = torch.clamp(torch.exp(advantages / float(beta)), max=float(max_weight))
    if not torch.isfinite(weights).all():
        fail("AWR weights contain non-finite values")
    total_rows = int(features.shape[0])
    steps_per_epoch = math.ceil(total_rows / BATCH_SIZE)
    expected_steps = steps_per_epoch * EPOCHS
    batch_records = []
    epoch_records = []
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        order = torch.randperm(total_rows)
        epoch_actor_loss = 0.0
        epoch_critic_loss = 0.0
        epoch_anchor = 0.0
        epoch_loss = 0.0
        epoch_grad_norm = 0.0
        epoch_grad_norm_max = 0.0
        epoch_batches = 0
        epoch_actor_steps = 0
        epoch_gated_rows = 0
        for offset in range(0, total_rows, BATCH_SIZE):
            index = order[offset:offset + BATCH_SIZE]
            logits, values = model(features[index])
            active = gate[index]
            active_count = int(active.sum())
            critic_loss = F.smooth_l1_loss(values, returns[index])
            if active_count:
                log_prob = F.log_softmax(logits / float(temperature), dim=-1)
                chosen = log_prob.gather(1, actions[index].unsqueeze(1)).squeeze(1)
                actor_loss = -(weights[index][active] * chosen[active]).mean()
                anchor_kl = F.kl_div((logits[active] / float(temperature)).log_softmax(-1),
                                     prior[index][active], reduction="batchmean")
                loss = actor_loss + CRITIC_WEIGHT * critic_loss + ANCHOR_WEIGHT * anchor_kl
            else:
                actor_loss = logits.sum() * 0.0
                anchor_kl = actor_loss
                loss = CRITIC_WEIGHT * critic_loss
            if not bool(torch.isfinite(loss)):
                fail(f"non-finite loss at epoch {epoch} batch {epoch_batches + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
            if not bool(torch.isfinite(grad_norm)):
                fail(f"non-finite gradient norm at epoch {epoch} batch {epoch_batches + 1}")
            optimizer.step()
            batch_records.append({
                "epoch": epoch,
                "batch": epoch_batches + 1,
                "rows": int(len(index)),
                "gated_rows": active_count,
                "actor_updated": bool(active_count),
                "loss": float(loss.detach()),
                "actor_loss": float(actor_loss.detach()),
                "critic_loss": float(critic_loss.detach()),
                "anchor_kl": float(anchor_kl.detach()),
                "grad_norm": float(grad_norm),
            })
            epoch_batches += 1
            epoch_loss += float(loss.detach())
            epoch_critic_loss += float(critic_loss.detach())
            epoch_grad_norm += float(grad_norm)
            if float(grad_norm) > epoch_grad_norm_max:
                epoch_grad_norm_max = float(grad_norm)
            if active_count:
                epoch_actor_steps += 1
                epoch_gated_rows += active_count
                epoch_actor_loss += float(actor_loss.detach())
                epoch_anchor += float(anchor_kl.detach())
        if epoch_batches != steps_per_epoch:
            fail(f"epoch {epoch} ran {epoch_batches} batches, expected {steps_per_epoch}")
        epoch_records.append({
            "epoch": epoch,
            "batches": epoch_batches,
            "rows_seen": total_rows,
            "gated_rows_seen": epoch_gated_rows,
            "actor_steps": epoch_actor_steps,
            "actor_loss_mean": epoch_actor_loss / max(1, epoch_actor_steps),
            "anchor_kl_mean": epoch_anchor / max(1, epoch_actor_steps),
            "critic_loss_mean": epoch_critic_loss / epoch_batches,
            "loss_mean": epoch_loss / epoch_batches,
            "grad_norm_mean": epoch_grad_norm / epoch_batches,
            "grad_norm_max": epoch_grad_norm_max,
        })
    seconds = time.perf_counter() - started
    gated_total = int(gate.sum())
    gated_seen = sum(record["gated_rows"] for record in batch_records)
    if gated_seen != EPOCHS * gated_total:
        fail(f"gated rows seen {gated_seen} != epochs*gated {EPOCHS * gated_total}")
    if len(batch_records) != expected_steps:
        fail(f"optimizer steps {len(batch_records)} != expected {expected_steps}")
    actor_steps = sum(1 for record in batch_records if record["actor_updated"])
    metrics = {
        "optimizer_steps": len(batch_records),
        "expected_optimizer_steps": expected_steps,
        "steps_per_epoch": steps_per_epoch,
        "actor_steps_with_gated_rows": actor_steps,
        "batches_without_gated_rows": len(batch_records) - actor_steps,
        "gated_row_passes": gated_seen,
        "rows_seen": sum(record["rows"] for record in batch_records),
        "critic_rows_seen": sum(record["rows"] for record in batch_records),
        "epochs": epoch_records,
        "actor_loss_mean": sum(record["actor_loss"] for record in batch_records
                               if record["actor_updated"]) / max(1, actor_steps),
        "critic_loss_mean": sum(record["critic_loss"] for record in batch_records) / len(batch_records),
        "anchor_kl_mean": sum(record["anchor_kl"] for record in batch_records
                              if record["actor_updated"]) / max(1, actor_steps),
        "loss_mean": sum(record["loss"] for record in batch_records) / len(batch_records),
        "grad_norm_mean": sum(record["grad_norm"] for record in batch_records) / len(batch_records),
        "grad_norm_max": max(record["grad_norm"] for record in batch_records),
        "update_seconds": seconds,
        "temperature": float(temperature),
        "beta": float(beta),
        "max_weight": float(max_weight),
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "batch_size": BATCH_SIZE,
        "epochs_requested": EPOCHS,
        "grad_clip": GRAD_CLIP,
        "anchor_weight": ANCHOR_WEIGHT,
        "critic_weight": CRITIC_WEIGHT,
        "weight_decay": WEIGHT_DECAY,
        "optimization_device": "cpu",
    }
    return metrics, weights


def command_update(args):
    init_path = args.init.resolve()
    foundation_path = args.foundation.resolve()
    out = args.out.resolve()
    require_new_directory(out)
    behavior_sha = args.behavior_sha.strip().lower()
    if not HEX64.match(behavior_sha):
        fail(f"--behavior-sha is not a 64-hex sha256: {args.behavior_sha!r}")
    temperature = require_positive("--temperature", args.temperature)
    beta = require_positive("--beta", args.beta)
    max_weight = require_positive("--max-weight", args.max_weight)
    actor_learning_rate = require_positive("--actor-lr", args.actor_lr)
    critic_learning_rate = require_positive("--critic-lr", args.critic_lr)
    danger_margin = float(args.danger_margin)
    if not math.isfinite(danger_margin):
        fail(f"--danger-margin must be finite, got {args.danger_margin}")
    if int(args.window) < 0:
        fail(f"--window must be non-negative, got {args.window}")

    init_module, init_sha = load_init(init_path)
    folders, discovery = discover_episode_folders(args)

    episodes = []
    for folder in folders:
        record, row, arrays = verify_episode(folder, behavior_sha, temperature)
        stochastic = arrays["stochastic"].astype(bool)
        masks = gate_masks(arrays["features"], stochastic,
                           arrays["native_deaths_delta"] > 0,
                           int(args.window), danger_margin)
        stats = gate_statistics(masks, stochastic, args.gate)
        record["gate"] = stats
        record["gate"]["death_positions"] = masks["death_positions"]
        episodes.append({"record": record, "row": row, "arrays": arrays,
                         "masks": masks, "selected": masks[args.gate]})

    seeds = [episode["record"]["seed"] for episode in episodes]
    duplicates = sorted({seed for seed in seeds if seeds.count(seed) > 1})
    if duplicates:
        fail(f"episode seeds are not unique: {duplicates}")
    try:
        seed_check = check_seeds(seeds, "training")
    except AssertionError as error:
        fail(f"l01_seeds.check(seeds, 'training') rejected {sorted(seeds)}: {error}")

    totals = {
        "episodes": len(episodes),
        "decisions": sum(episode["record"]["gate"]["decisions"] for episode in episodes),
        "stochastic_decisions": sum(episode["record"]["gate"]["stochastic_decisions"]
                                    for episode in episodes),
        "deterministic_decisions": sum(episode["record"]["gate"]["deterministic_decisions"]
                                       for episode in episodes),
        "death_decisions": sum(episode["record"]["gate"]["death_decisions"]
                               for episode in episodes),
        "window_rows": sum(episode["record"]["gate"]["window_rows"] for episode in episodes),
        "danger_rows": sum(episode["record"]["gate"]["danger_rows"] for episode in episodes),
        "both_rows": sum(episode["record"]["gate"]["both_rows"] for episode in episodes),
        "window_only_rows": sum(episode["record"]["gate"]["window_only_rows"]
                                for episode in episodes),
        "danger_only_rows": sum(episode["record"]["gate"]["danger_only_rows"]
                                for episode in episodes),
        "window_danger_overlap_rows": sum(episode["record"]["gate"]["window_danger_overlap_rows"]
                                          for episode in episodes),
        "selected_rows": sum(episode["record"]["gate"]["selected_rows"]
                             for episode in episodes),
    }
    totals["selected_share_of_stochastic"] = totals["selected_rows"] / max(
        1, totals["stochastic_decisions"])
    totals["selected_share_of_decisions"] = totals["selected_rows"] / max(1, totals["decisions"])
    totals["window_rows_plus_danger_only"] = totals["window_rows"] + totals["danger_only_rows"]
    if totals["window_rows_plus_danger_only"] != totals["both_rows"]:
        fail("internal gate error: total union count is inconsistent")

    gate_report = {
        "mode": args.gate,
        "window": int(args.window),
        "danger_margin": danger_margin,
        "definitions": {
            "window": "native_deaths_delta > 0 at a decision index in (row, row+window] "
                      "of the same episode; only stochastic rows",
            "danger": "argmax(risk[:,0]*16 - 0.04*risk[:,1]*448 - 0.12*risk[:,2]) candidate "
                      "has risk[candidate,0] < danger_margin; only stochastic rows",
            "both": "window OR danger (union)",
        },
        "per_episode": [episode["record"]["gate"] for episode in episodes],
        "totals": totals,
    }

    if totals["selected_rows"] == 0:
        report = {
            "status": "refused",
            "reason": f"--gate {args.gate} selected zero rows; refusing to train",
            "gate": gate_report,
        }
        print(json.dumps(report, indent=2, allow_nan=False), file=sys.stderr, flush=True)
        fail(f"--gate {args.gate} selected 0 of {totals['stochastic_decisions']} stochastic "
             f"decisions (window={totals['window_rows']}, danger={totals['danger_rows']}, "
             f"both={totals['both_rows']}); refusing to train")

    model, foundation, trainable, base_tensors = build_model(init_module, foundation_path)

    batches = []
    for episode in episodes:
        record = episode["record"]
        rows = min(2048, record["decisions"])
        batches.append({
            "name": f"real-seed-{record['seed']}-rows-0-{rows}",
            "kind": "audited-trajectory",
            "seed": record["seed"],
            "rows": [0, rows],
            "features": torch.from_numpy(episode["arrays"]["features"][0:rows]).float()
            .contiguous().clone(),
        })
    generator = torch.Generator().manual_seed(args.torch_seed)
    batches.append({"name": f"random-seed-{args.torch_seed}-shape-1x{INPUT_FEATURES}",
                    "kind": "fixed-random", "seed": None, "rows": [0, 1],
                    "features": torch.randn(1, INPUT_FEATURES, generator=generator)})
    batches.append({"name": f"random-seed-{args.torch_seed}-shape-1024x{INPUT_FEATURES}",
                    "kind": "fixed-random", "seed": None, "rows": [0, 1024],
                    "features": torch.randn(1024, INPUT_FEATURES, generator=generator)})
    equivalence = compare_equivalence(model, init_module, batches)
    del batches

    first_rows = min(256, episodes[0]["record"]["decisions"])
    generator = torch.Generator().manual_seed(args.torch_seed + 1)
    fixed = {
        f"real-rows-0-{first_rows}":
            torch.from_numpy(episodes[0]["arrays"]["features"][0:first_rows])
            .float().contiguous().clone(),
        f"random-seed-{args.torch_seed + 1}-shape-16x{INPUT_FEATURES}":
            torch.randn(16, INPUT_FEATURES, generator=generator),
    }
    pre_update_outputs = forward_outputs(model, fixed)

    shaped_rewards = []
    advantages = []
    returns = []
    feature_parts = []
    action_parts = []
    stochastic_parts = []
    gate_parts = []
    for episode in episodes:
        record = episode["record"]
        reward, advantage, episode_returns = episode_advantage(episode["row"], episode["arrays"])
        episode["shaped_reward_sum"] = float(reward.sum())
        episode["terminal_reward"] = float(reward[-1])
        shaped_rewards.append(reward)
        advantages.append(advantage)
        returns.append(episode_returns)
        feature_parts.append(episode["arrays"]["features"])
        action_parts.append(episode["arrays"]["action"])
        stochastic_parts.append(episode["arrays"]["stochastic"].astype(bool))
        gate_parts.append(episode["selected"])

    features_np = np.concatenate(feature_parts, axis=0)
    actions_np = np.concatenate(action_parts, axis=0).astype(np.int64)
    stochastic_np = np.concatenate(stochastic_parts, axis=0)
    gate_np = np.concatenate(gate_parts, axis=0)
    advantages_np = np.concatenate(advantages, axis=0).astype(np.float32)
    returns_np = np.concatenate(returns, axis=0).astype(np.float32)
    shaped_reward_np = np.concatenate(shaped_rewards, axis=0).astype(np.float32)
    for episode in episodes:
        del episode["arrays"]
    del feature_parts, action_parts, stochastic_parts, gate_parts
    del shaped_rewards, advantages, returns

    if features_np.shape != (totals["decisions"], INPUT_FEATURES):
        fail(f"concatenated features shape {features_np.shape} != "
             f"{(totals['decisions'], INPUT_FEATURES)}")
    if actions_np.shape != (totals["decisions"],):
        fail("concatenated actions shape mismatch")
    if int(gate_np.sum()) != totals["selected_rows"]:
        fail(f"concatenated gate rows {int(gate_np.sum())} != totals {totals['selected_rows']}")
    if not np.array_equal(gate_np, gate_np & stochastic_np):
        fail("concatenated gate includes deterministic rows")

    features = torch.from_numpy(features_np).float().contiguous()
    actions = torch.from_numpy(actions_np).long().contiguous()
    stochastic = torch.from_numpy(stochastic_np).bool().contiguous()
    gate = torch.from_numpy(gate_np).bool().contiguous()
    raw_advantages = torch.from_numpy(advantages_np).float().contiguous()
    returns = torch.from_numpy(returns_np).float().contiguous()
    shaped_rewards_t = torch.from_numpy(shaped_reward_np).float().contiguous()
    normalized = (raw_advantages - raw_advantages[stochastic].mean()) / \
        raw_advantages[stochastic].std().clamp_min(1e-6)
    if abs(float(normalized[stochastic].mean())) > 1e-5:
        fail("advantage normalization did not center stochastic rows")
    if abs(float(normalized[stochastic].std()) - 1.0) > 1e-4:
        fail("advantage normalization did not scale stochastic rows")
    weights = torch.clamp(torch.exp(normalized / beta), max=max_weight)
    if not torch.isfinite(weights).all():
        fail("AWR weights contain non-finite values")
    weight_gate = weights[gate]
    advantage_stats = {
        "raw_stochastic": tensor_stats(raw_advantages[stochastic]),
        "normalized_stochastic": tensor_stats(normalized[stochastic]),
        "normalized_gated": tensor_stats(normalized[gate]),
        "shaped_reward_sum": float(shaped_rewards_t.sum()),
        "returns": tensor_stats(returns),
    }
    weight_stats = {
        "min": float(weight_gate.min()),
        "max": float(weight_gate.max()),
        "mean": float(weight_gate.mean()),
        "at_max_rows": int((weight_gate >= max_weight - 1e-6).sum()),
        "beta": beta,
        "max_weight": max_weight,
        "formula": "clamp(exp(normalized_advantage / beta), max=max_weight)",
    }

    plan = {
        "command": "update",
        "scope": "risk-gated AWR on audited real trajectories; no game, collection or "
                 "evaluation is started",
        "init": {"path": str(init_path), "sha256": init_sha,
                 "input_features": INPUT_FEATURES, "use_phase_features": False},
        "behavior": {"sha256": behavior_sha},
        "foundation": {"path": str(foundation_path), "sha256": sha256(foundation_path),
                       "bytes": foundation_path.stat().st_size, "source": "--foundation",
                       "bitwise_equal_to_init_base_inner": True,
                       "tensors": base_tensors},
        "episodes": [episode["record"] for episode in episodes],
        "episode_count": len(episodes),
        "totals": totals,
        "decision_denominators": {
            "all_decisions": totals["decisions"],
            "stochastic_decisions": totals["stochastic_decisions"],
            "deterministic_decisions": totals["deterministic_decisions"],
            "gated_decisions": totals["selected_rows"],
            "actor_loss_denominator": totals["selected_rows"],
            "critic_loss_denominator": totals["decisions"],
            "gated_share_of_stochastic": totals["selected_share_of_stochastic"],
            "gated_share_of_all": totals["selected_share_of_decisions"],
        },
        "gate": {"mode": args.gate, "window": int(args.window),
                 "danger_margin": danger_margin, "beta": beta,
                 "max_weight": max_weight,
                 "definitions": gate_report["definitions"]},
        "gate_statistics": gate_report,
        "seed_check": seed_check,
        "discovery": discovery,
        "equivalence": equivalence,
        "advantage": {
            "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
            "bomb_cost": BOMB_COST, "hit_cost": HIT_COST,
            "reward_source": "tools/rl/v942_stable_normal_ppo.py::native_rewards",
            "normalization": "mean/std over stochastic rows only; gate selects a subset",
            "terminal": "+30 normal_clear, 0 frame_cap, -3 otherwise",
        },
        "loss": {
            "actor": "-mean_gated(clamp(exp(adv/beta), max=max_weight) * "
                     "log_softmax(logits/temperature)[action])",
            "critic": "smooth_l1(all rows; value vs GAE returns)",
            "anchor": "KL(gated adjusted policy || frozen base) * 0.03",
            "critic_weight": CRITIC_WEIGHT,
            "optimizer": "AdamW",
            "actor_learning_rate": actor_learning_rate,
            "critic_learning_rate": critic_learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "grad_clip": GRAD_CLIP,
        },
        "torch_seed": args.torch_seed,
        "environment": environment(),
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    out.mkdir(parents=True, exist_ok=False)
    plan_path = out / "plan.json"
    write_json(plan_path, plan)
    plan_sha256 = sha256(plan_path)

    init_base = init_module.base.inner.state_dict()
    base_before = {name: value.detach().clone() for name, value in model.state_dict().items()
                   if name.startswith("base.")}
    if len(base_before) != base_tensors or base_tensors != 35:
        fail(f"base tensor snapshot has {len(base_before)} tensors, expected 35")
    parameters_before = {name: parameter.detach().clone() for name, parameter
                         in model.named_parameters() if parameter.requires_grad}
    if set(parameters_before) != set(trainable):
        fail("trainable parameter snapshot is incomplete")

    optimizer = build_optimizer(model, actor_learning_rate, critic_learning_rate)
    torch.manual_seed(args.torch_seed)
    torch.set_num_threads(1)
    if torch.get_num_threads() != 1:
        fail("torch.set_num_threads(1) did not take effect")

    with torch.no_grad():
        prior_parts = []
        for chunk in features.split(4096):
            base_logits, _ = model.base(chunk)
            prior_parts.append((base_logits / temperature).softmax(-1))
        prior = torch.cat(prior_parts)
    del prior_parts
    if prior.shape != (totals["decisions"], MAX_ACTION):
        fail(f"anchor prior shape {prior.shape} != {(totals['decisions'], MAX_ACTION)}")

    model.train()
    metrics, weights = train_awr(
        model, optimizer, features, actions, returns, normalized, gate, prior,
        temperature, beta, max_weight)
    model.eval()
    if metrics["optimizer_steps"] < 1:
        fail("training performed no optimizer steps")
    if metrics["actor_steps_with_gated_rows"] < 1:
        fail("training never applied an actor update on a gated row")
    if metrics["gated_row_passes"] != EPOCHS * totals["selected_rows"]:
        fail("gated row passes do not match epochs*gated rows")
    weight_gate = weights[gate]
    weight_stats = {
        "min": float(weight_gate.min()),
        "max": float(weight_gate.max()),
        "mean": float(weight_gate.mean()),
        "at_max_rows": int((weight_gate >= max_weight - 1e-6).sum()),
        "beta": beta,
        "max_weight": max_weight,
        "formula": "clamp(exp(normalized_advantage / beta), max=max_weight)",
    }
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    for name, value in state.items():
        if not bool(torch.isfinite(value).all()):
            fail(f"updated tensor {name} contains non-finite values")

    base_equal = all(torch.equal(value, state[name]) for name, value in base_before.items())
    if not base_equal:
        fail("base parameters changed during the gated update")
    base_equal_init = all(torch.equal(value, state[f"base.inner.{name}"])
                          for name, value in init_base.items())
    if not base_equal_init:
        fail("base parameters no longer match the --init base.inner")
    base_requires_grad_false = all(not parameter.requires_grad for parameter in model.base.parameters())
    if not base_requires_grad_false:
        fail("base parameters became trainable")

    changed, unchanged = [], []
    for name in trainable:
        difference = float((state[name] - parameters_before[name]).abs().max())
        if difference > 0:
            changed.append({"name": name, "max_abs_change": difference})
        else:
            unchanged.append(name)
    actor_changed = [entry for entry in changed
                     if entry["name"].startswith(("context.", "adjustment."))]
    if not actor_changed:
        fail("neither context.* nor adjustment.* changed during the gated update")
    actor_max_change = max(entry["max_abs_change"] for entry in actor_changed)
    critic_changed = [entry for entry in changed if entry["name"].startswith("critic.")]
    if not critic_changed:
        fail("critic.* did not change during the update")

    checkpoint = out / "policy.ts"
    export_phase(model, checkpoint)
    checkpoint_sha256 = sha256(checkpoint)
    reloaded = torch.jit.load(str(checkpoint), map_location="cpu")
    reloaded.eval()
    if int(getattr(reloaded, "input_features", -1)) != INPUT_FEATURES:
        fail("reloaded export input_features mismatch")
    if getattr(reloaded, "use_phase_features", None) is not False:
        fail("reloaded export is not use_phase_features=False")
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
                "torch_seed": args.torch_seed, "gate": args.gate,
                "gate_rows": totals["selected_rows"]}, state_path)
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
    compare_model_state(state, restored["model"], "state file model")
    resumed = PhasePolicy(foundation_path, use_phase_features=False)
    resumed.eval()
    resumed.load_state_dict(restored["model"])
    resumed_outputs = forward_outputs(resumed, fixed)
    resumed_vs_post = maximum_difference(resumed_outputs, post_update_outputs)
    if resumed_vs_post > TOLERANCE:
        fail(f"resumed model differs from training model by {resumed_vs_post}")
    fresh_optimizer = build_optimizer(resumed, actor_learning_rate, critic_learning_rate)
    fresh_optimizer.load_state_dict(restored["optimizer"])
    saved_optimizer = optimizer.state_dict()
    restored_optimizer = fresh_optimizer.state_dict()
    optimizer_equal = len(saved_optimizer["state"]) == len(restored_optimizer["state"]) and all(
        torch.equal(saved_optimizer["state"][index][field], restored_optimizer["state"][index][field])
        for index in saved_optimizer["state"] for field in ("step", "exp_avg", "exp_avg_sq"))
    if not optimizer_equal:
        fail("optimizer state does not round-trip bitwise")

    per_episode = []
    for episode in episodes:
        record = episode["record"]
        gate_stats = record["gate"]
        per_episode.append({
            "seed": record["seed"],
            "path": record["path"],
            "decisions": record["decisions"],
            "stochastic_decisions": record["stochastic_decisions"],
            "window_rows": gate_stats["window_rows"],
            "danger_rows": gate_stats["danger_rows"],
            "both_rows": gate_stats["both_rows"],
            "selected_rows": gate_stats["selected_rows"],
            "selected_share_of_stochastic": gate_stats["selected_share_of_stochastic"],
            "death_decisions": gate_stats["death_decisions"],
            "return": record["return"],
            "normal_cleared": record["normal_cleared"],
            "end": record["end"],
            "shaped_reward_sum": episode["shaped_reward_sum"],
            "terminal_reward": episode["terminal_reward"],
        })
    update_record = {
        "command": "update",
        "plan_sha256": plan_sha256,
        "scope": plan["scope"],
        "init": plan["init"],
        "behavior": plan["behavior"],
        "foundation": plan["foundation"],
        "episode_count": len(episodes),
        "per_episode": per_episode,
        "totals": totals,
        "gate": plan["gate"],
        "gate_statistics": {"totals": totals, "per_episode": per_episode},
        "decision_denominators": plan["decision_denominators"],
        "advantage": advantage_stats,
        "weights": weight_stats,
        "update": metrics,
        "optimizer_steps": metrics["optimizer_steps"],
        "device": "cpu",
        "optimizer": plan["loss"],
        "base_frozen": {
            "requires_grad_all_false": True,
            "tensor_count": len(base_before),
            "expected_tensors": 35,
            "bitwise_equal_before_after": base_equal,
            "bitwise_equal_to_init_base_inner": base_equal_init,
            "names": sorted(base_before),
        },
        "changed_tensors": {
            "count": len(changed),
            "names": [entry["name"] for entry in changed],
            "max_abs_change": max(entry["max_abs_change"] for entry in changed),
            "records": changed,
            "unchanged": unchanged,
        },
        "actor_changed": True,
        "actor_max_abs_change": actor_max_change,
        "critic_max_abs_change": max(entry["max_abs_change"] for entry in critic_changed),
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha256,
                       "bytes": checkpoint.stat().st_size},
        "export_reload": {"tolerance": EXPORT_TOLERANCE,
                          "max_reload_vs_memory_error": reload_vs_post,
                          "max_reload_vs_pre_update_error": reload_vs_pre,
                          "differs_from_pre_update": True},
        "state": {
            "path": str(state_path),
            "sha256": sha256(state_path),
            "keys": sorted(restored.keys()),
            "model_tensors": len(restored["model"]),
            "optimizer_state_entries": len(restored_optimizer["state"]),
            "rng_equal": True,
            "plan_sha256_equal": True,
            "init_sha256_equal": True,
            "behavior_sha256_equal": True,
            "model_restored_bitwise": True,
            "optimizer_restored_bitwise": True,
            "resumed_forward_max_error": resumed_vs_post,
            "weights_only": True,
        },
        "environment": environment(),
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    write_json(out / "update.json", update_record)
    print(f"update ok gate={args.gate} episodes={len(episodes)} "
          f"decisions={totals['decisions']} stochastic={totals['stochastic_decisions']} "
          f"window={totals['window_rows']} danger={totals['danger_rows']} "
          f"both={totals['both_rows']} gated={totals['selected_rows']} "
          f"actor_steps={metrics['actor_steps_with_gated_rows']} "
          f"steps={metrics['optimizer_steps']} "
          f"actor_loss={metrics['actor_loss_mean']:.6g} "
          f"critic_loss={metrics['critic_loss_mean']:.6g} "
          f"anchor_kl={metrics['anchor_kl_mean']:.6g} "
          f"actor_max_change={actor_max_change:.6g} "
          f"checkpoint={checkpoint_sha256} reload_max={reload_vs_post:.3g} "
          f"reload_vs_pre={reload_vs_pre:.6g}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    update_parser = commands.add_parser("update", help="run one risk-gated AWR update")
    update_parser.add_argument("--init", type=Path, required=True,
                               help="522-d use_phase_features=False policy.ts that starts this round")
    update_parser.add_argument("--foundation", type=Path, required=True,
                               help="394-d scripted foundation; must match init.base.inner bitwise")
    update_parser.add_argument("--behavior-sha", required=True,
                               help="sha256 of the policy that produced every episode "
                                    "checkpoint_sha256")
    update_parser.add_argument("--episodes", type=Path, nargs="+", required=True,
                               help="audited episode folders (episode.json + trajectory.npz)")
    update_parser.add_argument("--gate", choices=("window", "danger", "both"), default="both",
                               help="risk gate for actor rows (default: both)")
    update_parser.add_argument("--window", type=int, default=64,
                               help="strict-future death lookahead in decisions (default: 64)")
    update_parser.add_argument("--danger-margin", type=float, default=-0.375,
                               help="candidate risk threshold from the v985 bomb criterion "
                                    "(default: -0.375)")
    update_parser.add_argument("--beta", type=float, default=0.5,
                               help="AWR temperature (default: 0.5)")
    update_parser.add_argument("--max-weight", type=float, default=10.0,
                               help="AWR weight clamp (default: 10)")
    update_parser.add_argument("--temperature", type=float, default=0.1,
                               help="sampling/policy temperature (default: 0.1)")
    update_parser.add_argument("--actor-lr", type=float, default=1e-5,
                               help="AdamW learning rate for context+adjustment (default: 1e-5)")
    update_parser.add_argument("--critic-lr", type=float, default=6e-4,
                               help="AdamW learning rate for critic (default: 6e-4)")
    update_parser.add_argument("--torch-seed", type=int, default=1013)
    update_parser.add_argument("--out", type=Path, required=True,
                               help="new output directory (must not exist)")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    command_update(args)


if __name__ == "__main__":
    main()
