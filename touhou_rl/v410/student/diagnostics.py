"""WP04.0 student diagnostics on D410-S1 (v4.1.0).

Four short, *diagnostic-only* probes on the passed 20-train-seed S1 slice
(66,143 decisions, real obs-v3 pixels, calibrated teacher labels):

1. **Small-set fit** — a 0.4-0.8 M-parameter spatial probe is fit to the fixed
   256 clear-preference samples (no augmentation, AdamW lr 3e-4, batch 128,
   20 epochs).  Reported: the loss curve's first/last epoch, the gradient norm
   (non-zero), and the train top-1 action accuracy against the 95 % gate.  If
   the gate is missed, the same run is extended with the identical
   hyper-parameters and the report separates "optimisation budget" from "label
   or code defect" (duplicate-input label conflicts are counted for exactly
   that reason).
2. **Input sensitivity** — 12 real pairs: the same decision with the play plane
   rolled, the self marker occluded, only the bright (bullet) layer translated,
   and the action history shuffled.  Reports the logit change, the change of the
   model's own top-1 action and of the teacher's key action.  It makes **no**
   control-capability claim.
3. **Offline determinism** — the same frame/history forwarded twice, and the
   same row inside different batch sizes/orders: the maximum absolute
   difference is reported as bitwise / tolerance / mismatch, and the first
   mismatch is saved to the work directory.
4. **Label-signal audit** — raw (discounted) vs undiscounted vs teacher-chosen vs
   verified-support targets: top-1, entropy, KL and the KL-gradient mass, plus
   coverage (unknown/verified) and the share of the KL that the unverified
   discount is responsible for.

The command line writes ``evidence/WP04/diag.json``; every number in it comes
from the run that produced it (no hand-written values).  GPU is used when
available and the device is recorded; the script never launches the game,
never collects data and never trains the formal four-arm model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from touhou_rl.v410.student import s1_data
from touhou_rl.v410.student.s1_data import (
    ACT_HIST_SHAPE,
    HUD_SHAPE,
    LABEL_VARIANTS,
    N_ACTIONS,
    PLAY_SHAPE,
    S1DataError,
    S1Dataset,
    LabelSample,
    pack_batch,
    select_small_fit,
    target_distribution,
)

#: Schema of the emitted ``diag.json``.
SCHEMA = "v410-wp04-student-diagnostics/1"
#: Small-fit acceptance gate (WP04.0 task text).
TARGET_TOP1 = 0.95
#: Default configuration; a config file only has to carry the keys it overrides.
DEFAULT_CONFIG: dict[str, Any] = {
    "schema": "v410-bc-s1-smoke/1",
    "purpose": "WP04.0 diagnostic probe only: never the formal four-arm training",
    "seed": 0,
    "device": "auto",
    "deterministic_training": True,
    "model": {
        "play_width": 24,
        "hud_width": 16,
        "hist_hidden": 64,
        "readout": 128,
        "trunk": 128,
        "groups": 8,
        "parameter_budget": [400_000, 800_000],
    },
    "selection": {
        "n_samples": 256,
        "per_action_cap": 32,
        "raw_gap_min": 1.0,
        "geo_gap_min": 0.1,
    },
    "train": {
        "epochs": 20,
        "batch_size": 128,
        "lr": 0.0003,
        "weight_decay": 0.0001,
        "augmentation": False,
        "shuffle": True,
        "extend_steps": 800,
        "extend_until_accuracy": TARGET_TOP1,
    },
    "label_signal": {"taus": [0.5, 1.0, 2.0, 5.0], "primary_tau": 1.0},
    "sensitivity": {
        "pairs": 12,
        "roll": [3, 8],
        "occlusion": [16, 12],
        "bullet_shift": [4, 6],
        "bullet_delta": 10,
    },
    "determinism": {"batch_check_size": 8, "atol": 1e-5},
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    """Convert numpy/torch scalars and containers into JSON-safe values."""

    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, torch.Tensor):
        return jsonable(value.detach().cpu().numpy())
    if isinstance(value, Path):
        return str(value)
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return json.loads(json.dumps(DEFAULT_CONFIG))
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: config is not a JSON object")
    return deep_merge(DEFAULT_CONFIG, payload)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return device


def device_report(device: torch.device) -> dict[str, Any]:
    report: dict[str, Any] = {
        "device": str(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "threads": int(torch.get_num_threads()),
    }
    if device.type == "cuda":
        report["device_name"] = torch.cuda.get_device_name(device)
        report["device_capability"] = ".".join(
            str(part) for part in torch.cuda.get_device_capability(device))
        report["cuda_version"] = torch.version.cuda
    return report


# ---------------------------------------------------------------------------
# probe network
# ---------------------------------------------------------------------------
class ProbeNet(nn.Module):
    """The 0.4-0.8 M-parameter spatial probe used by the small-set fit.

    It is deliberately *not* the P3 target architecture (``model_v3`` is 2.5 M
    parameters and its task is different).  The probe keeps the playfield's
    space — a 1x1 bottleneck and a flatten, no global average pool — because
    WP04.0 asks whether a small spatial model can separate 256 states at all.

    layout::

        play (B,4,112,96) -> conv 5x5/2 -> conv 3x3/2 -> conv 3x3/2 -> (B,64,14,12)
                          -> conv1x1(64->16) -> flatten 2688 -> Linear 128
        hud  (B,1,56,160) -> conv 5x5/2 -> conv 3x3/2 -> conv 3x3/2 -> (B,32,7,20)
                          -> flatten 4480 -> Linear 64
        hist (B,8,18)     -> flatten 144 -> Linear 64
        concat(256) -> Linear 128 -> ReLU -> move_logits[18]
    """

    def __init__(
        self,
        *,
        play_width: int = 24,
        hud_width: int = 16,
        hist_hidden: int = 64,
        readout: int = 128,
        trunk: int = 128,
        groups: int = 8,
        n_actions: int = N_ACTIONS,
    ) -> None:
        super().__init__()
        if n_actions != N_ACTIONS:
            raise ValueError(f"n_actions must be {N_ACTIONS}, got {n_actions}")
        self.config = {
            "play_width": int(play_width), "hud_width": int(hud_width),
            "hist_hidden": int(hist_hidden), "readout": int(readout),
            "trunk": int(trunk), "groups": int(groups),
        }
        play_mid = play_width * 2
        play_out = 64
        self.play = nn.Sequential(
            nn.Conv2d(PLAY_SHAPE[0], play_width, 5, stride=2, padding=2),
            self._norm(play_width, groups), nn.ReLU(inplace=True),
            nn.Conv2d(play_width, play_mid, 3, stride=2, padding=1),
            self._norm(play_mid, groups), nn.ReLU(inplace=True),
            nn.Conv2d(play_mid, play_out, 3, stride=2, padding=1),
            self._norm(play_out, groups), nn.ReLU(inplace=True),
        )
        self.play_readout = nn.Sequential(
            nn.Conv2d(play_out, 16, 1), nn.ReLU(inplace=True), nn.Flatten(),
            nn.Linear(16 * (PLAY_SHAPE[1] // 8) * (PLAY_SHAPE[2] // 8), readout),
            nn.ReLU(inplace=True),
        )
        hud_mid = hud_width * 2
        self.hud = nn.Sequential(
            nn.Conv2d(1, hud_width, 5, stride=2, padding=2),
            self._norm(hud_width, groups), nn.ReLU(inplace=True),
            nn.Conv2d(hud_width, hud_mid, 3, stride=2, padding=1),
            self._norm(hud_mid, groups), nn.ReLU(inplace=True),
            nn.Conv2d(hud_mid, hud_mid, 3, stride=2, padding=1),
            self._norm(hud_mid, groups), nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(hud_mid * (HUD_SHAPE[0] // 8) * (HUD_SHAPE[1] // 8), hist_hidden),
            nn.ReLU(inplace=True),
        )
        self.hist = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ACT_HIST_SHAPE[0] * ACT_HIST_SHAPE[1], hist_hidden),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            nn.Linear(readout + 2 * hist_hidden, trunk), nn.ReLU(inplace=True))
        self.move_head = nn.Linear(trunk, N_ACTIONS)

    @staticmethod
    def _norm(channels: int, groups: int) -> nn.Module:
        count = math.gcd(int(groups), int(channels))
        return nn.GroupNorm(count if count > 0 else 1, channels)

    @property
    def parameters_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, play: torch.Tensor, hud: torch.Tensor,
                act_hist: torch.Tensor) -> torch.Tensor:
        if play.ndim != 4 or tuple(play.shape[1:]) != PLAY_SHAPE:
            raise ValueError(f"play batch must be (B,{PLAY_SHAPE}), got {tuple(play.shape)}")
        if hud.ndim != 4 or tuple(hud.shape[1:]) != (1, *HUD_SHAPE):
            raise ValueError(f"hud batch must be (B,1,{HUD_SHAPE}), got {tuple(hud.shape)}")
        if act_hist.ndim == 3:
            if tuple(act_hist.shape[1:]) != ACT_HIST_SHAPE:
                raise ValueError(
                    f"act_hist batch must be (B,{ACT_HIST_SHAPE}), got "
                    f"{tuple(act_hist.shape)}")
        elif act_hist.ndim != 2 or act_hist.shape[1] != ACT_HIST_SHAPE[0] * ACT_HIST_SHAPE[1]:
            raise ValueError(
                f"act_hist batch must be (B,{ACT_HIST_SHAPE}) or (B,144), got "
                f"{tuple(act_hist.shape)}")
        features = torch.cat([
            self.play_readout(self.play(play)),
            self.hud(hud),
            self.hist(act_hist),
        ], dim=1)
        return self.move_head(self.trunk(features))


def build_model(config: Mapping[str, Any]) -> ProbeNet:
    model = ProbeNet(**{key: config[key] for key in
                        ("play_width", "hud_width", "hist_hidden", "readout", "trunk",
                         "groups")})
    low, high = config.get("parameter_budget", [400_000, 800_000])
    if not low <= model.parameters_count <= high:
        raise RuntimeError(
            f"probe network has {model.parameters_count} parameters, outside the "
            f"WP04.0 budget [{low}, {high}]")
    return model


# ---------------------------------------------------------------------------
# tensors
# ---------------------------------------------------------------------------
def to_tensors(arrays: Mapping[str, np.ndarray],
               device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "play": torch.from_numpy(np.ascontiguousarray(arrays["play"])).to(device),
        "hud": torch.from_numpy(np.ascontiguousarray(arrays["hud"])).to(device),
        "act_hist": torch.from_numpy(np.ascontiguousarray(arrays["act_hist"])).to(device),
    }


def take_tensors(dataset: S1Dataset, keys: Sequence[tuple[str, int]],
                 device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    batch = dataset.take(keys)
    arrays = pack_batch(batch["play"], batch["hud"], batch["act_hist"])
    return to_tensors(arrays, device), batch


def grad_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.detach().pow(2).sum())
    return math.sqrt(total)


def model_logits(model: nn.Module, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return model(tensors["play"], tensors["hud"], tensors["act_hist"])


# ---------------------------------------------------------------------------
# diagnostic 1 — small-set fit
# ---------------------------------------------------------------------------
def _accuracy(model: nn.Module, tensors: Mapping[str, torch.Tensor],
              targets: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model_logits(model, tensors)
        loss = F.cross_entropy(logits, targets).item()
        accuracy = float((logits.argmax(dim=1) == targets).float().mean())
    return accuracy, loss


def small_fit(
    model: ProbeNet,
    tensors: Mapping[str, torch.Tensor],
    targets: torch.Tensor,
    *,
    config: Mapping[str, Any],
    device: torch.device,
    seed: int,
    target_name: str = "verified",
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Fit the probe to the fixed sample set; report the whole optimisation trace."""

    train = config["train"]
    if bool(train.get("augmentation", False)):
        raise RuntimeError("WP04.0 small fit must run with augmentation disabled")
    epochs = int(train["epochs"])
    batch_size = int(train["batch_size"])
    lr = float(train["lr"])
    weight_decay = float(train.get("weight_decay", 0.0))
    extend_steps = int(train.get("extend_steps", 0))
    extend_until = float(train.get("extend_until_accuracy", TARGET_TOP1))
    n = int(targets.numel())

    torch.manual_seed(seed)
    model.to(device)
    model.train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    epochs_losses: list[float] = []
    epochs_acc: list[float] = []
    grad_norms: list[float] = []
    step_losses: list[float] = []
    steps = 0
    started = time.perf_counter()

    def run_epoch() -> float:
        nonlocal steps
        model.train()
        order = (torch.randperm(n, generator=generator)
                 if bool(train.get("shuffle", True)) else torch.arange(n))
        total, count = 0.0, 0
        for start in range(0, n, batch_size):
            index = order[start:start + batch_size]
            logits = model(tensors["play"][index], tensors["hud"][index],
                           tensors["act_hist"][index])
            loss = F.cross_entropy(logits, targets[index])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            grad_norms.append(grad_norm(model))
            optimiser.step()
            steps += 1
            value = float(loss.detach())
            step_losses.append(value)
            total += value * int(index.numel())
            count += int(index.numel())
        return total / max(1, count)

    for _ in range(epochs):
        epoch_loss = run_epoch()
        epochs_losses.append(epoch_loss)
        accuracy, _ = _accuracy(model, tensors, targets)
        epochs_acc.append(accuracy)
    primary_seconds = time.perf_counter() - started
    steps_primary = steps
    primary_accuracy, primary_loss = _accuracy(model, tensors, targets)
    grad_norms_primary = list(grad_norms)

    extension: dict[str, Any] = {
        "performed": False, "steps": 0, "accuracy": primary_accuracy,
        "loss": primary_loss, "steps_to_target": None,
    }
    if primary_accuracy < extend_until and extend_steps > 0:
        extension["performed"] = True
        extra_started = time.perf_counter()
        extra_steps = 0
        reached_at: int | None = None
        accuracy = primary_accuracy
        while extra_steps < extend_steps:
            run_epoch()
            extra_steps += max(1, math.ceil(n / batch_size))
            accuracy, eval_loss = _accuracy(model, tensors, targets)
            if accuracy >= extend_until:
                reached_at = extra_steps
                break
        extension.update({
            "steps": int(extra_steps),
            "accuracy": float(accuracy),
            "loss": float(eval_loss),
            "steps_to_target": reached_at,
            "epochs_equivalent": extra_steps / max(1, math.ceil(n / batch_size)),
            "seconds": time.perf_counter() - extra_started,
        })
        train_seconds = primary_seconds + extension["seconds"]
    else:
        train_seconds = primary_seconds

    final_accuracy, final_loss = _accuracy(model, tensors, targets)
    nonzero = [value for value in grad_norms if value > 0.0]
    report = {
        "target": target_name,
        "samples": n,
        "steps": steps,
        "steps_primary": steps_primary,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "augmentation": False,
        "optimiser": "AdamW",
        "loss": "cross-entropy on the single verified action (KL with a one-hot target)",
        "seed": int(seed),
        "device": str(device),
        "parameters": model.parameters_count,
        "loss_first_epoch": float(epochs_losses[0]) if epochs_losses else None,
        "loss_last_epoch": float(epochs_losses[-1]) if epochs_losses else None,
        "loss_curve": [round(value, 6) for value in epochs_losses],
        "accuracy_curve": [round(value, 6) for value in epochs_acc],
        "primary_train_top1": float(primary_accuracy),
        "primary_train_loss": float(primary_loss),
        "final_train_top1": float(final_accuracy),
        "final_train_loss": float(final_loss),
        "grad_norm_first": float(grad_norms[0]) if grad_norms else None,
        "grad_norm_last": float(grad_norms[-1]) if grad_norms else None,
        "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else None,
        "grad_norm_min": float(np.min(grad_norms)) if grad_norms else None,
        "grad_norm_max": float(np.max(grad_norms)) if grad_norms else None,
        "grad_norm_primary_last": float(grad_norms_primary[-1]) if grad_norms_primary else None,
        "grad_norm_scope": "all optimisation steps (primary protocol + extension)",
        "grad_steps_nonzero": len(nonzero),
        "grad_steps_total": len(grad_norms),
        "target_top1": TARGET_TOP1,
        "passed_primary": bool(primary_accuracy >= TARGET_TOP1),
        "passed_after_extension": bool(final_accuracy >= TARGET_TOP1),
        "extension": extension,
        "seconds": train_seconds,
        "primary_seconds": primary_seconds,
    }
    if workdir is not None:
        path = workdir / "small_fit_model.pt"
        torch.save({
            "schema": "v410-wp04-probe-checkpoint/1",
            "model_config": dict(model.config),
            "parameters": model.parameters_count,
            "state_dict": {key: value.detach().cpu()
                           for key, value in model.state_dict().items()},
            "train": {key: report[key] for key in
                      ("steps", "epochs", "batch_size", "lr", "seed", "samples")},
        }, path)
        report["checkpoint"] = str(path)
    return report


# ---------------------------------------------------------------------------
# diagnostic 2 — input sensitivity
# ---------------------------------------------------------------------------
def probe_keys(dataset: S1Dataset, *, count: int, seed: int = 0) -> list[tuple[str, int]]:
    """Pick ``count`` decisions spread over seeds, for the paired probes."""

    rng = np.random.default_rng(seed)
    keys: list[tuple[str, int]] = []
    for index in range(count):
        ref = dataset.refs[index % len(dataset.refs)]
        cursor = int(rng.integers(0, ref.decisions))
        for offset in range(ref.decisions):
            row = (cursor + offset) % ref.decisions
            labels = dataset.labels(ref.shard)
            if labels[row].n_verified == 1:
                keys.append((ref.shard, row))
                break
        else:  # pragma: no cover - every row of S1 has one verified candidate
            keys.append((ref.shard, cursor))
    return keys


def _kl_rows(reference: np.ndarray, other: np.ndarray, *, floor: float = 1e-12) -> np.ndarray:
    """Row-wise ``KL(reference || other)`` with a floor on ``other``."""

    left = np.asarray(reference, dtype=np.float64)
    right = np.clip(np.asarray(other, dtype=np.float64), floor, None)
    return np.sum(left * (np.log(np.clip(left, floor, None)) - np.log(right)), axis=-1)


def _softmax_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    shifted = array - array.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def input_sensitivity(
    model: nn.Module,
    dataset: S1Dataset,
    keys: Sequence[tuple[str, int]],
    *,
    config: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Perturb the observation only and measure how much the logits move."""

    sens = config["sensitivity"]
    roll_dy, roll_dx = (int(value) for value in sens.get("roll", [3, 8]))
    occ_h, occ_w = (int(value) for value in sens.get("occlusion", [16, 12]))
    bul_dy, bul_dx = (int(value) for value in sens.get("bullet_shift", [4, 6]))
    bul_delta = int(sens.get("bullet_delta", 10))
    batch = dataset.take(keys)
    model.eval()
    variants = ("roll", "occlude_self", "translate_bullets", "shuffle_act_hist",
                "zero_act_hist")
    per_pair: list[dict[str, Any]] = []
    per_variant: dict[str, list[dict[str, float]]] = {name: [] for name in variants}
    for index, (shard, row) in enumerate(keys):
        sample: LabelSample = batch["labels"][index]
        play = batch["play"][index]
        hud = batch["hud"][index]
        history = batch["act_hist"][index]
        perturbed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        rolled = s1_data.roll_plane(play, dy=roll_dy, dx=roll_dx)
        perturbed["roll"] = (rolled, hud, history,
                             s1_data.changed_fraction(play, rolled))
        occluded = s1_data.occlude_patch(play, height=occ_h, width=occ_w)
        perturbed["occlude_self"] = (occluded, hud, history,
                                     s1_data.changed_fraction(play, occluded))
        translated = s1_data.translate_bullets(play, dy=bul_dy, dx=bul_dx,
                                               delta=bul_delta)
        perturbed["translate_bullets"] = (translated, hud, history,
                                          s1_data.changed_fraction(play, translated))
        shuffled = s1_data.shuffle_history(history, seed=int(row))
        perturbed["shuffle_act_hist"] = (play, hud, shuffled,
                                         s1_data.changed_fraction(history, shuffled))
        zeroed = s1_data.zero_history(history)
        perturbed["zero_act_hist"] = (play, hud, zeroed,
                                      s1_data.changed_fraction(history, zeroed))

        def logits_of(play_row: np.ndarray, hud_row: np.ndarray,
                      hist_row: np.ndarray) -> np.ndarray:
            arrays = pack_batch(play_row[None], hud_row[None], hist_row[None])
            tensors = to_tensors(arrays, device)
            with torch.no_grad():
                return model_logits(model, tensors)[0].detach().cpu().numpy()

        clean = logits_of(play, hud, history)
        clean_probs = _softmax_rows(clean[None])[0]
        key_action = int(sample.target) if sample.target >= 0 else int(np.argmax(clean))
        pair = {
            "shard": shard,
            "row": int(row),
            "teacher_action": key_action,
            "clean_top1": int(np.argmax(clean)),
            "clean_logit_teacher": float(clean[key_action]),
            "perturbations": {},
        }
        for name in variants:
            play_row, hud_row, hist_row, fraction = perturbed[name]
            moved = logits_of(play_row, hud_row, hist_row)
            moved_probs = _softmax_rows(moved[None])[0]
            delta = moved - clean
            entry = {
                "logit_l2": float(np.linalg.norm(delta)),
                "logit_max_abs": float(np.max(np.abs(delta))),
                "kl_clean_to_perturbed": float(_kl_rows(clean_probs[None],
                                                         moved_probs[None])[0]),
                "top1_changed": bool(int(np.argmax(moved)) != int(np.argmax(clean))),
                "perturbed_top1": int(np.argmax(moved)),
                "teacher_logit_delta": float(delta[key_action]),
                "teacher_rank_clean": int((clean > clean[key_action]).sum()),
                "teacher_rank_perturbed": int((moved > moved[key_action]).sum()),
                "changed_fraction": float(fraction),
            }
            pair["perturbations"][name] = entry
            per_variant[name].append(entry)
        per_pair.append(pair)

    summary: dict[str, Any] = {}
    for name, entries in per_variant.items():
        if not entries:
            continue
        summary[name] = {
            "pairs": len(entries),
            "logit_l2_mean": float(np.mean([item["logit_l2"] for item in entries])),
            "logit_l2_max": float(np.max([item["logit_l2"] for item in entries])),
            "logit_max_abs_mean": float(np.mean([item["logit_max_abs"] for item in entries])),
            "logit_max_abs_max": float(np.max([item["logit_max_abs"] for item in entries])),
            "kl_mean": float(np.mean([item["kl_clean_to_perturbed"] for item in entries])),
            "kl_max": float(np.max([item["kl_clean_to_perturbed"] for item in entries])),
            "top1_changed": int(sum(item["top1_changed"] for item in entries)),
            "changed_fraction_mean": float(
                np.mean([item["changed_fraction"] for item in entries])),
        }
    all_entries = [entry for entries in per_variant.values() for entry in entries]
    distinct_teachers = len({pair["teacher_action"] for pair in per_pair})
    return {
        "pairs": len(per_pair),
        "variants": list(variants),
        "model": "small-fit probe (same weights as diagnostic 1)",
        "occlusion_patch": [occ_h, occ_w],
        "roll": [roll_dy, roll_dx],
        "bullet_shift": [bul_dy, bul_dx],
        "distinct_teacher_actions": distinct_teachers,
        "summary": summary,
        "overall": {
            "logit_l2_mean": float(np.mean([item["logit_l2"] for item in all_entries])),
            "logit_max_abs_max": float(np.max([item["logit_max_abs"] for item in all_entries])),
            "kl_mean": float(np.mean([item["kl_clean_to_perturbed"] for item in all_entries])),
            "top1_changed": int(sum(item["top1_changed"] for item in all_entries)),
            "measurements": len(all_entries),
        },
        "pairs_detail": per_pair,
        "not_claimed": (
            "input sensitivity is a probe of the fitted probe network on 12 paired "
            "states; it is not an evaluation of control capability, robustness or "
            "closed-loop performance"),
    }


# ---------------------------------------------------------------------------
# diagnostic 3 — offline determinism
# ---------------------------------------------------------------------------
def _determinism_pass(model: nn.Module, tensors: Mapping[str, torch.Tensor],
                      batch_size: int) -> dict[str, Any]:
    """The three comparisons of diagnostic 3 on one device."""

    device = tensors["play"].device
    size = min(batch_size, int(tensors["play"].shape[0]))
    with torch.no_grad():
        first = model_logits(model, tensors)
        second = model_logits(model, tensors)
        single = model_logits(model, {key: value[0:1] for key, value in tensors.items()})
        subset = {key: value[:size] for key, value in tensors.items()}
        batched = model_logits(model, subset)
        reorder = torch.arange(size - 1, -1, -1, device=device)
        reversed_batch = model_logits(
            model, {key: value[reorder] for key, value in subset.items()})
    repeat_delta = (first - second).abs()
    batch_delta = (single[0] - batched[0]).abs()
    reorder_delta = (batched[0] - reversed_batch[size - 1]).abs()
    return {
        "repeat": first - second,
        "repeat_max": float(repeat_delta.max()),
        "batch_delta": batch_delta,
        "batch_max": float(batch_delta.max()),
        "reorder_max": float(reorder_delta.max()),
        "single": single,
        "batched": batched,
        "worst": max(float(repeat_delta.max()), float(batch_delta.max()),
                     float(reorder_delta.max())),
        "size": size,
        "dtype": first.dtype,
    }


def offline_determinism(
    model: nn.Module,
    dataset: S1Dataset,
    keys: Sequence[tuple[str, int]],
    *,
    config: Mapping[str, Any],
    device: torch.device,
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Repeat and re-batch the same rows; measure the largest absolute deviation."""

    atol = float(config["determinism"].get("atol", 1e-5))
    batch_size = int(config["determinism"].get("batch_check_size", 8))
    tensors, _ = take_tensors(dataset, keys, device)
    model.eval()
    main = _determinism_pass(model, tensors, batch_size)
    repeat_max = main["repeat_max"]
    batch_max = main["batch_max"]
    reorder_max = main["reorder_max"]
    worst = main["worst"]

    cross_check: dict[str, Any] = {"performed": False}
    if device.type == "cuda":
        import copy

        cpu_model = copy.deepcopy(model).cpu().eval()
        cpu_tensors = {key: value.cpu() for key, value in tensors.items()}
        cpu_pass = _determinism_pass(cpu_model, cpu_tensors, batch_size)
        cross_check = {
            "performed": True,
            "device": "cpu",
            "dtype": str(cpu_pass["dtype"]).replace("torch.", ""),
            "repeat_max_abs_diff": cpu_pass["repeat_max"],
            "batch_max_abs_diff": cpu_pass["batch_max"],
            "reorder_max_abs_diff": cpu_pass["reorder_max"],
            "max_abs_diff": cpu_pass["worst"],
            "bitwise_identical": bool(cpu_pass["worst"] == 0.0),
            "within_tolerance": bool(cpu_pass["worst"] <= atol),
            "note": ("the same weights forwarded on CPU: distinguishes a device "
                     "kernel-order effect from a model/code effect"),
        }

    mismatch: dict[str, Any] = {"present": False}
    tolerance_table = []
    for tolerance in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        tolerance_table.append({
            "atol": tolerance,
            "repeat": bool(repeat_max <= tolerance),
            "batch": bool(batch_max <= tolerance),
            "reorder": bool(reorder_max <= tolerance),
            "all": bool(worst <= tolerance),
        })
    if worst > 0.0:
        batch_delta = main["batch_delta"]
        flat = int(torch.argmax(batch_delta).item())
        sample_index = 0
        mismatch = {
            "present": True,
            "repeat_bitwise_equal": bool(repeat_max == 0.0),
            "batch_bitwise_equal": bool(batch_max == 0.0),
            "reorder_bitwise_equal": bool(reorder_max == 0.0),
            "first_batch_mismatch_flat_index": flat,
            "first_batch_mismatch_row": int(flat // batch_delta.shape[0]),
            "first_batch_mismatch_action": int(flat % batch_delta.shape[0]),
            "first_batch_mismatch_value": batch_max,
            "sample": {"shard": keys[sample_index][0], "row": int(keys[sample_index][1])},
            "within_atol": bool(worst <= atol),
            "atol": atol,
        }
        if workdir is not None and not mismatch["within_atol"]:
            path = workdir / "determinism_first_mismatch.pt"
            torch.save({
                "keys": [list(key) for key in keys],
                "single_row0": main["single"].detach().cpu(),
                "batched": main["batched"].detach().cpu(),
                "repeat_delta": main["repeat"].detach().cpu(),
                "batch_delta": batch_delta.detach().cpu(),
            }, path)
            mismatch["saved_to"] = str(path)
    return {
        "rows": len(keys),
        "batch_check_size": main["size"],
        "device": str(device),
        "dtype": str(main["dtype"]).replace("torch.", ""),
        "repeat_max_abs_diff": repeat_max,
        "repeat_bitwise_equal": bool(repeat_max == 0.0),
        "batch_max_abs_diff": batch_max,
        "batch_bitwise_equal": bool(batch_max == 0.0),
        "reorder_max_abs_diff": reorder_max,
        "reorder_bitwise_equal": bool(reorder_max == 0.0),
        "max_abs_diff": worst,
        "atol": atol,
        "within_tolerance": bool(worst <= atol),
        "bitwise_identical": bool(worst == 0.0),
        "tolerance_table": tolerance_table,
        "cpu_cross_check": cross_check,
        "mismatch": mismatch,
        "note": ("repeat = the same tensor forwarded twice; batch = row 0 forwarded "
                 "alone vs inside a batch; reorder = the same batch in reverse "
                 "order. cudnn benchmark is off by default, so a non-zero batch "
                 "difference is kernel/algorithm selection and is reported, not "
                 "hidden."),
    }


# ---------------------------------------------------------------------------
# diagnostic 4 — label-signal audit
# ---------------------------------------------------------------------------
def label_matrices(samples: Sequence[LabelSample]) -> dict[str, np.ndarray]:
    return {
        "scores": np.stack([sample.scores for sample in samples]),
        "verified": np.stack([sample.verified_mask for sample in samples]),
        "alive": np.stack([sample.alive_mask for sample in samples]),
        "dead": np.stack([sample.dead_mask for sample in samples]),
        "chosen": np.asarray([sample.target for sample in samples], dtype=np.int64),
        "chosen_verified": np.asarray([sample.chosen_verified for sample in samples],
                                      dtype=bool),
    }


def variant_matrix(matrices: Mapping[str, np.ndarray], variant: str, tau: float,
                   *, discount: float = s1_data.UNVERIFIED_DISCOUNT) -> np.ndarray:
    """Vectorised :func:`s1_data.target_distribution` over a whole row set."""

    scores = matrices["scores"]
    verified = matrices["verified"]
    chosen = matrices["chosen"]
    if variant == "raw":
        return _softmax_rows(scores / tau)
    if variant == "undiscounted":
        return _softmax_rows((scores + discount * (~verified)) / tau)
    if variant == "chosen":
        probs = np.zeros_like(scores)
        probs[np.arange(scores.shape[0]), np.clip(chosen, 0, N_ACTIONS - 1)] = 1.0
        return probs
    if variant == "verified_uniform":
        probs = verified.astype(np.float64)
        sums = probs.sum(axis=1, keepdims=True)
        probs = probs / np.where(sums > 0, sums, 1.0)
        empty = sums[:, 0] == 0
        if empty.any():
            probs[empty, np.clip(chosen[empty], 0, N_ACTIONS - 1)] = 1.0
        return probs
    if variant == "verified":
        masked = np.where(verified, scores, -np.inf)
        rows = _softmax_rows(masked)
        bad = ~np.isfinite(rows).all(axis=1)
        if bad.any():
            rows[bad] = 0.0
            rows[bad, np.clip(chosen[bad], 0, N_ACTIONS - 1)] = 1.0
        return rows
    raise S1DataError(f"unknown label variant {variant!r}")


def label_signal(samples: Sequence[LabelSample], *,
                 config: Mapping[str, Any]) -> dict[str, Any]:
    """Compare the four label readings on every row of S1."""

    taus = [float(value) for value in config["label_signal"].get("taus", [1.0])]
    primary = float(config["label_signal"].get("primary_tau", taus[0]))
    matrices = label_matrices(samples)
    scores = matrices["scores"]
    verified = matrices["verified"]
    chosen = matrices["chosen"]
    rows = scores.shape[0]
    uniform = np.full(N_ACTIONS, 1.0 / N_ACTIONS)
    log_uniform = math.log(N_ACTIONS)
    student = np.broadcast_to(uniform, scores.shape)

    def metrics(probs: np.ndarray) -> dict[str, Any]:
        top1 = np.argmax(probs, axis=1)
        entropy = -np.sum(np.where(probs > 0, probs * np.log(np.clip(probs, 1e-300, None)),
                                   0.0), axis=1)
        grad = student - probs                       # dKL/dlogits at a uniform student
        unknown_mass_rows = np.where(~verified, probs, 0.0).sum(axis=1)
        unknown_grad = float(np.abs(grad)[~verified].sum())
        total_grad = float(np.abs(grad).sum())
        return {
            "top1_histogram": {str(action): int((top1 == action).sum())
                               for action in range(N_ACTIONS)},
            "top1_matches_chosen": float(np.mean(top1 == chosen)),
            "top1_matches_verified": float(np.mean(verified[np.arange(rows), top1])),
            "top1_matches_raw": None,
            "entropy_mean": float(entropy.mean()),
            "entropy_max": float(entropy.max()),
            "kl_to_uniform_mean": float((log_uniform - entropy).mean()),
            "max_prob_mean": float(probs.max(axis=1).mean()),
            "mass_on_unverified_mean": float(unknown_mass_rows.mean()),
            "mass_on_unverified_total_share": float(unknown_mass_rows.sum()
                                                    / max(probs.sum(), 1e-12)),
            "grad_l2_mean": float(np.linalg.norm(grad, axis=1).mean()),
            "grad_l1_share_on_unverified": float(unknown_grad / max(total_grad, 1e-12)),
            "grad_mass_mean": float(np.abs(grad).sum(axis=1).mean()),
        }

    raw_by_tau = {tau: variant_matrix(matrices, "raw", tau) for tau in taus}
    raw_top1 = {tau: np.argmax(raw_by_tau[tau], axis=1) for tau in taus}
    per_tau: dict[str, Any] = {}
    for tau in taus:
        entry: dict[str, Any] = {}
        undiscounted = variant_matrix(matrices, "undiscounted", tau)
        chosen_target = variant_matrix(matrices, "chosen", tau)
        verified_target = variant_matrix(matrices, "verified", tau)
        verified_uniform = variant_matrix(matrices, "verified_uniform", tau)
        for variant in LABEL_VARIANTS:
            probs = variant_matrix(matrices, variant, tau)
            entry[variant] = metrics(probs)
            top1 = np.argmax(probs, axis=1)
            entry[variant]["top1_matches_raw"] = float(np.mean(top1 == raw_top1[tau]))
        raw = raw_by_tau[tau]
        entry["cross_kl"] = {
            "raw_to_undiscounted_mean": float(_kl_rows(raw, undiscounted).mean()),
            "undiscounted_to_raw_mean": float(_kl_rows(undiscounted, raw).mean()),
            "chosen_to_raw_mean": float(_kl_rows(chosen_target, raw).mean()),
            "verified_to_raw_mean": float(_kl_rows(verified_target, raw).mean()),
            "verified_uniform_to_raw_mean": float(_kl_rows(verified_uniform, raw).mean()),
            "note": ("every entry is a finite KL because the second argument is the "
                     "full-support raw softmax; KL(raw || one-hot) is infinite by "
                     "construction and is reported as -log p_target under "
                     "'discount_decomposition'"),
        }
        total_kl = log_uniform - (-np.sum(
            np.where(raw > 0, raw * np.log(np.clip(raw, 1e-300, None)), 0.0), axis=1))
        undiscounted_kl = log_uniform - (-np.sum(
            np.where(undiscounted > 0,
                     undiscounted * np.log(np.clip(undiscounted, 1e-300, None)), 0.0),
            axis=1))
        verified_part = np.sum(np.where(
            verified, raw * np.log(np.clip(N_ACTIONS * raw, 1e-300, None)), 0.0), axis=1)
        unverified_part = np.sum(np.where(
            ~verified, raw * np.log(np.clip(N_ACTIONS * raw, 1e-300, None)), 0.0), axis=1)
        mass_unverified = np.where(~verified, raw, 0.0).sum(axis=1)
        baseline = float((~verified[0]).sum()) / N_ACTIONS
        entry["discount_decomposition"] = {
            "kl_raw_to_uniform_mean": float(total_kl.mean()),
            "kl_undiscounted_to_uniform_mean": float(undiscounted_kl.mean()),
            "kl_created_by_discount_mean": float((total_kl - undiscounted_kl).mean()),
            "kl_created_by_discount_share_mean": float(
                np.mean((total_kl - undiscounted_kl) / np.clip(total_kl, 1e-12, None))),
            "verified_part_mean": float(verified_part.mean()),
            "unverified_part_mean": float(unverified_part.mean()),
            "mass_on_unverified_mean": float(mass_unverified.mean()),
            "mass_on_unverified_uniform_baseline": baseline,
            "discount_mass_removed_mean": float(baseline - mass_unverified.mean()),
            "nll_of_raw_target_at_verified_argmax_mean": float(
                np.mean(-np.log(np.clip(
                    raw[np.arange(rows), np.argmax(verified_target, axis=1)], 1e-300, None)))),
            "note": ("KL(raw||uniform) = log(18) - H(raw). 'kl_created_by_discount' is "
                     "the same quantity minus the undiscounted target's KL, i.e. the "
                     "divergence the -5.0 discount itself creates; the verified/"
                     "unverified parts are the exact signed split of KL(raw||uniform) "
                     "by candidate group (a negative part means that group carries "
                     "less than its uniform share)."),
        }
        per_tau[str(tau)] = entry

    raw_primary = raw_by_tau[primary]
    undiscounted_primary = variant_matrix(matrices, "undiscounted", primary)
    verified_primary = variant_matrix(matrices, "verified", primary)

    n_verified = verified.sum(axis=1)
    coverage = {
        "rows": int(rows),
        "candidates_per_row": N_ACTIONS,
        "verified_rows": int((n_verified > 0).sum()),
        "verified_fraction": float((n_verified > 0).mean()),
        "rows_without_verified": int((n_verified == 0).sum()),
        "verified_candidate_fraction": float(verified.mean()),
        "unknown_candidate_fraction": float((~verified).mean()),
        "verified_per_row_histogram": {str(int(count)): int((n_verified == count).sum())
                                       for count in np.unique(n_verified)},
        "alive_candidate_fraction": float(matrices["alive"].mean()),
        "dead_candidate_fraction": float(matrices["dead"].mean()),
        "dead_or_alive_beyond_verified": int(
            (matrices["alive"] | matrices["dead"]).sum() - verified.sum()),
        "chosen_verified_fraction": float(matrices["chosen_verified"].mean()),
        "discount_applied_to": "every candidate whose query_status is 'unknown'",
        "discount_value": float(s1_data.UNVERIFIED_DISCOUNT),
    }
    undiscounted_scores = scores + s1_data.UNVERIFIED_DISCOUNT * (~verified)
    top1_flip = float(np.mean(np.argmax(scores, axis=1)
                              != np.argmax(undiscounted_scores, axis=1)))
    ordered = np.sort(undiscounted_scores, axis=1)[:, ::-1]
    sorted_gaps = ordered[:, 0] - ordered[:, 1]
    zero_gap = float(np.mean(sorted_gaps <= 1e-9)) if rows else 0.0
    scalar_checks = []
    for sample in samples[:8]:
        for variant in LABEL_VARIANTS:
            scalar = target_distribution(sample, variant=variant, tau=primary)
            vector = variant_matrix(
                {"scores": sample.scores[None], "verified": sample.verified_mask[None],
                 "chosen": np.asarray([sample.target])}, variant, primary)[0]
            scalar_checks.append(float(np.max(np.abs(scalar - vector))))
    primary_decomposition = per_tau[str(primary)]["discount_decomposition"]
    primary_entry = per_tau[str(primary)]
    grad_raw = primary_entry["raw"]["grad_l2_mean"]
    grad_undiscounted = primary_entry["undiscounted"]["grad_l2_mean"]
    return {
        "rows": int(rows),
        "primary_tau": primary,
        "taus": taus,
        "variants": list(LABEL_VARIANTS),
        "coverage": coverage,
        "per_tau": per_tau,
        "primary": {
            "top1_flip_rate_discount_vs_undiscounted": top1_flip,
            "undiscounted_top_gap_zero_fraction": zero_gap,
            "raw_top1_is_verified_rate": float(
                np.mean(verified[np.arange(rows), np.argmax(raw_primary, axis=1)])),
            "undiscounted_top1_is_verified_rate": float(
                np.mean(verified[np.arange(rows),
                                 np.argmax(undiscounted_primary, axis=1)])),
            "kl_raw_to_uniform_mean": primary_decomposition["kl_raw_to_uniform_mean"],
            "kl_undiscounted_to_uniform_mean":
                primary_decomposition["kl_undiscounted_to_uniform_mean"],
            "kl_created_by_discount_mean":
                primary_decomposition["kl_created_by_discount_mean"],
            "kl_created_by_discount_share_mean":
                primary_decomposition["kl_created_by_discount_share_mean"],
            "mass_on_unverified_mean": primary_decomposition["mass_on_unverified_mean"],
            "unverified_part_mean": primary_decomposition["unverified_part_mean"],
            "nll_of_raw_target_at_verified_argmax_mean":
                primary_decomposition["nll_of_raw_target_at_verified_argmax_mean"],
            "grad_l2_raw_mean": grad_raw,
            "grad_l2_undiscounted_mean": grad_undiscounted,
            "grad_l2_undiscounted_over_raw": (grad_undiscounted / grad_raw
                                              if grad_raw > 0 else None),
            "kl_raw_to_verified_mean": float(
                np.mean(-np.log(np.clip(
                    raw_primary[np.arange(rows), np.argmax(verified_primary, axis=1)],
                    1e-300, None)))),
        },
        "vectorisation_max_abs_difference": float(max(scalar_checks)) if scalar_checks else 0.0,
        "note": (
            "raw_geo_score already carries the teacher's -5.0 discount on every "
            "'unknown' candidate; 'undiscounted' adds it back. The discount "
            "decomposition splits KL(raw||uniform) exactly into the verified and "
            "unverified candidate groups, so the report states how much of the "
            "target's divergence the discount owns at each tau instead of assuming "
            "it. 'grad_l1_share_on_unverified' is ~0.5 for any peaked target (the "
            "deficit on the verified candidate equals the total excess on the other "
            "17), so the L2 gradient norm is the discriminating gradient number."),
    }


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.student.diagnostics",
        description="WP04.0 student diagnostics on D410-S1 (diagnostic only)")
    parser.add_argument("--audit", default="Document/Update/Alpha/v4.1.0/evidence/"
                        "WP03/s1c_full_audit.json")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/v410/bc_s1_smoke.json")
    parser.add_argument("--out", default="Document/Update/Alpha/v4.1.0/evidence/"
                        "WP04/diag.json")
    parser.add_argument("--workdir", default=".tmp_v410_wp04")
    parser.add_argument("--device", default=None,
                        help="auto | cpu | cuda (overrides the config)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shard-limit", type=int, default=None,
                        help="smoke only: read at most N shards")
    parser.add_argument("--rows-per-shard", type=int, default=None,
                        help="smoke only: read at most N label rows per shard")
    parser.add_argument("--summary", action="store_true",
                        help="print the headline numbers after writing the JSON")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    repo_root = Path(args.repo_root).resolve()
    config = load_config(Path(args.config) if args.config else None)
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.device is not None:
        config["device"] = args.device
    device = resolve_device(str(config.get("device", "auto")))
    seed = int(config.get("seed", 0))
    if bool(config.get("deterministic_training", True)):
        # cudnn's default convolution *backward* uses non-deterministic atomic
        # accumulation, so two WP04 runs would otherwise land on slightly
        # different weights (and therefore slightly different diagnostics).
        # Pin the kernels; the forward-pass determinism diagnostic stays a
        # measurement of what the model does with a fixed weight set.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    audit_path = Path(args.audit)
    if not audit_path.is_absolute():
        audit_path = repo_root / audit_path

    timings: dict[str, float] = {}
    shards = s1_data.load_shards(audit_path, repo_root=repo_root)
    if args.shard_limit:
        shards = shards[: int(args.shard_limit)]
    dataset = S1Dataset(shards)
    inventory = {
        "audit": str(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "shards": [{"shard": ref.shard, "seed": ref.seed, "stage": ref.stage,
                    "decisions": ref.decisions,
                    "obs_dir": str(ref.obs_dir),
                    "labels": str(ref.labels_path)} for ref in shards],
        "seeds": [ref.seed for ref in shards],
        "shard_count": len(shards),
        "decisions": sum(ref.decisions for ref in shards),
        "seed_policy": {"allowed": list(s1_data.TRAIN_SEEDS),
                        "forbidden": [f"{low}-{high} ({label})" for low, high, label
                                      in s1_data.FORBIDDEN_SEED_RANGES]},
        "planes": {"play96x112": list(PLAY_SHAPE), "hud": list(HUD_SHAPE),
                   "act_hist": list(ACT_HIST_SHAPE)},
    }

    phase = time.perf_counter()
    samples: list[LabelSample] = []
    for ref in shards:
        rows = dataset.labels(ref.shard)
        if args.rows_per_shard:
            rows = rows[: int(args.rows_per_shard)]
        samples.extend(rows)
    timings["label_parse_seconds"] = time.perf_counter() - phase

    integrity = {
        "rows": len(samples),
        "rows_without_chosen": int(sum(sample.chosen < 0 for sample in samples)),
        "rows_without_verified": int(sum(sample.n_verified == 0 for sample in samples)),
        "rows_with_dead_candidate": int(sum(bool(sample.dead_mask.any())
                                            for sample in samples)),
        "query_status_vocabulary": sorted({item for sample in samples
                                           for item in sample.query_status}),
        "survival_status_vocabulary": sorted({item for sample in samples
                                              for item in sample.survival_status}),
    }

    # --- diagnostic 1 -------------------------------------------------------
    phase = time.perf_counter()
    selection_cfg = config["selection"]
    selected, selection_report = select_small_fit(
        samples,
        n=int(selection_cfg["n_samples"]),
        per_action_cap=int(selection_cfg["per_action_cap"]),
        raw_gap_min=float(selection_cfg["raw_gap_min"]),
        geo_gap_min=float(selection_cfg["geo_gap_min"]),
        seed=seed)
    keys = [sample.key() for sample in selected]
    conflicts = s1_data.input_duplicate_conflicts(selected, dataset)
    timings["selection_seconds"] = time.perf_counter() - phase

    phase = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    model = build_model(config["model"])
    tensors, _ = take_tensors(dataset, keys, device)
    targets = torch.tensor([int(sample.target) for sample in selected], dtype=torch.long,
                           device=device)
    fit = small_fit(model, tensors, targets, config=config, device=device, seed=seed,
                    target_name="single verified action (chosen when verified)",
                    workdir=workdir)
    timings["small_fit_seconds"] = time.perf_counter() - phase

    # --- diagnostics 2 and 3 ------------------------------------------------
    pair_keys = probe_keys(dataset, count=int(config["sensitivity"]["pairs"]), seed=seed)
    phase = time.perf_counter()
    sensitivity = input_sensitivity(model, dataset, pair_keys, config=config,
                                    device=device)
    timings["sensitivity_seconds"] = time.perf_counter() - phase
    phase = time.perf_counter()
    determinism = offline_determinism(model, dataset, pair_keys, config=config,
                                      device=device, workdir=workdir)
    timings["determinism_seconds"] = time.perf_counter() - phase

    # --- diagnostic 4 -------------------------------------------------------
    phase = time.perf_counter()
    signals = label_signal(samples, config=config)
    timings["label_signal_seconds"] = time.perf_counter() - phase

    payload = {
        "schema": SCHEMA,
        "kind": "student-diagnostics",
        "version": "4.1.0",
        "wp": "WP04.0",
        "generated_at": utc_now(),
        "tool": "python -m touhou_rl.v410.student.diagnostics",
        "command": " ".join([Path(sys.executable).name, "-m",
                             "touhou_rl.v410.student.diagnostics", *sys.argv[1:]]),
        "argv": list(sys.argv[1:]),
        "device": device_report(device),
        "scope": {
            "diagnostics_only": True,
            "formal_training": False,
            "data_collection": False,
            "game_launched": False,
            "shards_read": len(shards),
            "rows_read": len(samples),
            "shard_limit": args.shard_limit,
            "rows_per_shard": args.rows_per_shard,
        },
        "config": config,
        "inputs": inventory,
        "integrity": integrity,
        "sample_selection": {**selection_report, "duplicate_conflicts": conflicts},
        "small_fit": fit,
        "sensitivity": sensitivity,
        "determinism": determinism,
        "label_signal": signals,
        "timings": timings,
        "not_claimed": [
            "no control-capability claim: nothing here runs the game or measures "
            "survival in a closed loop",
            "no formal four-arm 20-epoch training: the probe network is a 0.4-0.8 M "
            "diagnostic model, not the P3 target architecture",
            "no dev/confirm seed was read (train seeds 1-20 only)",
            "the small-fit accuracy measures memorisation of 256 fixed samples, not "
            "generalisation",
            "sensitivity numbers describe one fitted probe network on 12 paired "
            "states, not the sensitivity of the target architecture",
        ],
    }
    payload["elapsed_seconds"] = time.perf_counter() - started
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(jsonable(payload), indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    dataset.close()
    return payload


def headline(payload: Mapping[str, Any]) -> str:
    fit = payload["small_fit"]
    det = payload["determinism"]
    sig = payload["label_signal"]
    sens = payload["sensitivity"]
    rows = [payload["schema"], f"device={payload['device'].get('device')}",
            f"rows={payload['scope']['rows_read']}",
            f"selection={payload['sample_selection']['selected']} "
            f"(tierA={payload['sample_selection']['tier_a_geometric_agreement']})",
            f"params={fit['parameters']}",
            f"loss {fit['loss_first_epoch']:.4f} -> {fit['loss_last_epoch']:.4f}",
            f"top1 primary={fit['primary_train_top1']:.4f} "
            f"final={fit['final_train_top1']:.4f} "
            f"(gate {fit['target_top1']:.2f}: primary={fit['passed_primary']}, "
            f"after {fit['extension']['steps']} extra steps="
            f"{fit['passed_after_extension']}) "
            f"grad_last={fit['grad_norm_last']:.3e}",
            f"determinism max_diff={det['max_abs_diff']:.3e} "
            f"(bitwise={det['bitwise_identical']})",
            f"sensitivity top1_changed={sens['overall']['top1_changed']}/"
            f"{sens['overall']['measurements']} "
            f"l2_mean={sens['overall']['logit_l2_mean']:.3e}",
            f"label_signal verified_frac={sig['coverage']['verified_fraction']:.4f} "
            f"top1_flip={sig['primary']['top1_flip_rate_discount_vs_undiscounted']:.4f} "
            f"discount_kl_share="
            f"{sig['primary']['kl_created_by_discount_share_mean']:.4f}"]
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    payload = run(args)
    if args.summary:
        print(headline(payload))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
