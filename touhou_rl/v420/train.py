"""T04 / WP420-03: the controlled-learning trainer (A0 and its A0v control).

What this module is
-------------------
The first **real** consumer of the joined two-frame corpus
(:mod:`touhou_rl.v420.dataset_2f`, ``v420-2f-dataset/1``, 19,772 slots).  Until a
corpus enters a training run it is only a dataset; this module is the step that
makes it a *consumed* training source, which is what G420-0's L1 leg asks for.
It trains:

===========  ==================================  ============================
arm          target                              what it is
===========  ==================================  ============================
``A0``       ``executed_cand``                   behaviour cloning on what the
                                                 teacher really executed
``A0v``      ``chosen_verified_cand``            the engine-verified teacher
                                                 choice, a control arm
===========  ==================================  ============================

Both arms use the frozen 731,802-parameter ``ProbeNet`` (B0), the same protocol,
the same split and the same step budget: the *only* difference is the target
column, taken from ``targets.jsonl``'s two separate fields.  They are never
mixed: ``executed ≠ chosen_verified`` on 6,288 of 19,772 slots (31.8 %), which is
exactly why the corpus keeps the two columns apart.

The label semantics of A0 (stated here because the plan's wording and this
corpus' column names differ)
------------------------------------------------------------------------------------------
The version plan calls A0's target "chosen 动作 CE".  On **this** corpus the
column that exists without inventing anything is ``executed_cand`` — the action
the teacher *actually executed* (``source="step_frames"``), i.e. the behaviour
target.  ``chosen_verified_cand`` is the teacher's best **engine-verified**
action at that slot and is a different label.  So A0 = ``executed`` CE, and the
plan's "chosen" is measured as the separate arm ``A0v``.  A report from this
module carries that sentence in ``label_semantics``; a reader must never have to
guess which column an A0 number came from.

The protocol (frozen before the run, written into every report and checkpoint)
-----------------------------------------------------------------------------
``seed=0``, ``steps=5000``, ``batch=128``, ``Adam``, ``lr=1e-4``,
``weight_decay=0``, ``grad_clip=0.5``, ``device=auto``, deterministic torch
settings (:func:`set_determinism`).  ``steps`` of 5,000 is the plan's screening
budget; extending to 20,000 is a separate, conditional decision and is not taken
here.

What it must not be read as
---------------------------
Nothing here measures a game metric.  The 256-slot layer-1 overfit is
memorisation, the holdout is an in-corpus split, and a low training CE is not a
capability.  **G420-2 is not passed by this module**; the report says so in its
own ``g420_2`` block, and A1 (safe-set / cost supervision) cannot exist until
T03's branch verification produces engine-truth safe sets.
"""

from __future__ import annotations

import os

# Must be set before torch initialises CUDA: a deterministic cuBLAS workspace is
# what makes ``torch.use_deterministic_algorithms(True)`` actually hold on the
# asset host's GPU.  Harmless on a CPU-only machine.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterator, Mapping, Sequence  # noqa: E402

import numpy as np  # noqa: E402

from touhou_rl.v420 import batch_2f as B2F  # noqa: E402
from touhou_rl.v420 import contracts as C  # noqa: E402
from touhou_rl.v420 import dataset_2f as DS  # noqa: E402
from touhou_rl.v420 import diagnostics as D  # noqa: E402
from touhou_rl.v420.eval import EXIT_EVIDENCE, EXIT_OK, write_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

SCHEMA_REPORT = "v420-train-a0/1"
SCHEMA_CONFIG = "v420-learn-controlled/1"
#: The checkpoint schema the **frozen** ``tools/rl/v410_student_eval.py`` reads.
CHECKPOINT_SCHEMA = "v410-wp04-bc-arm-checkpoint/1"
#: The three frozen identities a checkpoint must reproduce to be loadable.
CHECKPOINT_ARM = "B0"
CHECKPOINT_FAMILY = "probe"
PROBE_MODEL_CLASS = "touhou_rl.v410.student.diagnostics.ProbeNet"
B0_PARAMETERS = 731_802
#: The frozen evaluator, imported read-only for the load-back proof.
FROZEN_EVALUATOR = "tools/rl/v410_student_eval.py"

ARM_A0 = "A0"
ARM_A0V = "A0v"
#: arm -> which of ``targets.jsonl``'s two columns it trains on.
ARM_TARGETS: dict[str, str] = {
    ARM_A0: DS.TARGET_EXECUTED,
    ARM_A0V: DS.TARGET_CHOSEN_VERIFIED,
}
ARM_DESCRIPTIONS: dict[str, str] = {
    ARM_A0: ("behaviour cloning on the action the teacher actually executed "
             "(executed_cand, source=step_frames)"),
    ARM_A0V: ("control arm: behaviour cloning on the engine-verified teacher "
              "choice (chosen_verified_cand, 1-of-18 per slot)"),
}
#: The plan's own screening protocol, in code.  A config may not drift silently.
DEFAULT_PROTOCOL: dict[str, Any] = {
    "steps": 5000,
    "batch_size": 128,
    "optimiser": "adam",
    "lr": 1e-4,
    "weight_decay": 0.0,
    "grad_clip": 0.5,
    "device": "auto",
    "deterministic": True,
    "curve_every": 100,
    "eval_batch_size": 128,
}

LIMITS = [
    "this is a controlled learning report, not a capability claim: no game metric "
    "is produced by the training run itself",
    "G420-2 is not passed here: A1 needs the engine-truth safe sets of T03 and A2 is "
    "a privileged-state diagnostic that does not exist yet",
    "the holdout is an in-corpus split of three training seeds (10/11/12); it is "
    "not a clean generalisation set and not a development or confirmation split",
    "the executed and verified targets are different labels (6,288/19,772 slots "
    "disagree); every number below names the column it used",
    "a low training CE or a high training top-1 is fitting, not competence",
]


class TrainError(RuntimeError):
    """The configuration, the corpus or the protocol cannot be trusted."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    """numpy / torch / Path containers -> JSON-safe values (no torch import)."""

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach"):  # a torch tensor, without importing torch here
        return _jsonable(value.detach().cpu().numpy())
    return value


def sha256_file(path: str | Path) -> str | None:
    resolved = Path(path)
    if not resolved.is_file():
        return None
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _bc() -> Any:
    """The frozen v4.1.0 BC module (read-only reuse; torch imported lazily)."""

    from touhou_rl.v410.student import bc

    return bc


def _frozen_evaluator() -> Any:
    """Import ``tools/rl/v410_student_eval.py`` by path — read-only, not modified."""

    path = REPO_ROOT / FROZEN_EVALUATOR
    if not path.is_file():
        raise TrainError(f"missing frozen evaluator: {path}")
    name = "v420_t04_frozen_v410_student_eval"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise TrainError(f"cannot import the frozen evaluator {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# protocol and context
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class A0Protocol:
    """One arm's training protocol (identical for A0 and A0v by construction)."""

    arm: str
    target: str
    seed: int
    steps: int
    batch_size: int
    optimiser: str
    lr: float
    weight_decay: float
    grad_clip: float
    device: str
    deterministic: bool
    curve_every: int
    eval_batch_size: int

    def as_json(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["target"] = self.target
        payload["target_column"] = ("targets.jsonl:"
                                    + ("executed_cand"
                                       if self.target == DS.TARGET_EXECUTED
                                       else "chosen_verified_cand"))
        return payload


def _require_int(config: Mapping[str, Any], key: str, *, minimum: int) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TrainError(f"protocol[{key!r}] must be an int >= {minimum}, "
                         f"got {value!r}")
    return int(value)


def _require_float(config: Mapping[str, Any], key: str, *, minimum: float) -> float:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrainError(f"protocol[{key!r}] must be a number, got {value!r}")
    if float(value) < minimum:
        raise TrainError(f"protocol[{key!r}] must be >= {minimum}, got {value!r}")
    return float(value)


def resolve_protocol(arm: str, block: Mapping[str, Any]) -> A0Protocol:
    """Build and validate one arm's protocol from the config's ``protocol`` block."""

    if arm not in ARM_TARGETS:
        raise TrainError(f"unknown arm {arm!r}; this trainer implements "
                         f"{sorted(ARM_TARGETS)}")
    merged = dict(DEFAULT_PROTOCOL)
    merged.update({key: value for key, value in block.items()
                   if key in DEFAULT_PROTOCOL})
    targets = block.get("targets") or {}
    target = str(targets.get(arm, ARM_TARGETS[arm]))
    if target != ARM_TARGETS[arm]:
        raise TrainError(
            f"arm {arm} is defined on the {ARM_TARGETS[arm]!r} target, the config "
            f"asks for {target!r}; the two targets are different labels and may not "
            f"be swapped")
    optimiser = str(merged.get("optimiser") or "adam").strip().lower()
    if optimiser != "adam":
        raise TrainError(
            f"the pre-registered optimiser is Adam, got {optimiser!r}")
    device = str(merged.get("device") or "auto").strip().lower()
    if device not in ("auto", "cpu", "cuda"):
        raise TrainError(f"device must be auto/cpu/cuda, got {device!r}")
    seed = merged.get("seed", block.get("seed", 0))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise TrainError(f"protocol seed must be a non-negative int, got {seed!r}")
    return A0Protocol(
        arm=arm,
        target=target,
        seed=int(seed),
        steps=_require_int(merged, "steps", minimum=1),
        batch_size=_require_int(merged, "batch_size", minimum=1),
        optimiser="adam",
        lr=_require_float(merged, "lr", minimum=0.0),
        weight_decay=_require_float(merged, "weight_decay", minimum=0.0),
        grad_clip=_require_float(merged, "grad_clip", minimum=0.0),
        device=device,
        deterministic=bool(merged.get("deterministic", True)),
        curve_every=_require_int(merged, "curve_every", minimum=1),
        eval_batch_size=_require_int(merged, "eval_batch_size", minimum=1),
    )


@dataclasses.dataclass(frozen=True)
class TrainContext:
    """Everything the run reads, validated once."""

    repo_root: Path
    v420_data: Path
    seeds: tuple[int, ...]
    arms: tuple[str, ...]
    protocols: dict[str, A0Protocol]
    stride: int
    offset: int
    layer1: dict[str, Any]
    checkpoint_dir: Path
    dataset_config: DS.Dataset2FConfig

    def as_json(self) -> dict[str, Any]:
        return {
            "repo_root": str(self.repo_root),
            "v420_data": str(self.v420_data),
            "seeds": list(self.seeds),
            "arms": list(self.arms),
            "checkpoint_dir": str(self.checkpoint_dir),
            "split_rule": {"stride": self.stride, "offset": self.offset,
                           "by": "shard"},
            "layer1": dict(self.layer1),
        }


def _resolve_output_path(value: str, v420_data: Path, what: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    try:
        DS.check_output_path(path, v420_data)
    except DS.Dataset2FError as exc:
        raise TrainError(f"{what}: {exc}") from exc
    return path


def build_context(config: Mapping[str, Any]) -> TrainContext:
    """Validate the configuration and resolve every path (fail closed)."""

    if not isinstance(config, Mapping):
        raise TrainError(f"config must be a mapping, got {type(config).__name__}")
    schema = config.get("schema")
    if schema is not None and schema != SCHEMA_CONFIG:
        raise TrainError(f"config schema {schema!r} != {SCHEMA_CONFIG!r}")
    root = config.get("root420")
    v420_data = config.get("v420_data")
    if not isinstance(root, str) or not root.strip():
        raise TrainError("config.root420 must be a non-empty path")
    if not isinstance(v420_data, str) or not v420_data.strip():
        raise TrainError("config.v420_data must be a non-empty path")
    repo_root = Path(root.strip())
    v420_path = Path(v420_data.strip())

    seeds = config.get("seeds")
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)) or not seeds:
        raise TrainError("config.seeds must be a non-empty list of train seeds")
    seed_list = tuple(int(seed) for seed in seeds)
    try:
        C.assert_seeds_allowed(seed_list, "train")
    except C.ContractError as exc:
        raise TrainError(f"seed partition: {exc}") from exc

    block = config.get("protocol") or {}
    if not isinstance(block, Mapping):
        raise TrainError("config.protocol must be an object")
    arms = block.get("arms") or [ARM_A0, ARM_A0V]
    if not isinstance(arms, Sequence) or isinstance(arms, (str, bytes)) or not arms:
        raise TrainError("protocol.arms must be a non-empty list")
    arm_list = tuple(str(arm) for arm in arms)
    if len(set(arm_list)) != len(arm_list):
        raise TrainError(f"protocol.arms has duplicates: {list(arm_list)}")
    unknown = [arm for arm in arm_list if arm not in ARM_TARGETS]
    if unknown:
        raise TrainError(f"protocol.arms names unknown arms {unknown}; this trainer "
                         f"implements {sorted(ARM_TARGETS)}")
    protocols = {arm: resolve_protocol(arm, block) for arm in arm_list}

    split = config.get("split") or {}
    if not isinstance(split, Mapping):
        raise TrainError("config.split must be an object")
    stride = int(split.get("holdout_stride", D.HOLDOUT_STRIDE))
    offset = int(split.get("holdout_offset", D.HOLDOUT_OFFSET))
    if isinstance(stride, bool) or stride < 2:
        raise TrainError(f"split.holdout_stride must be an int >= 2, got {stride!r}")
    if isinstance(offset, bool) or not 0 <= offset < stride:
        raise TrainError(
            f"split.holdout_offset must be in [0,{stride}), got {offset!r}")
    declared = split.get("holdout_fraction")
    realised = 1.0 / stride
    if declared is not None and abs(float(declared) - realised) > 1e-9:
        raise TrainError(
            f"split.holdout_fraction {declared} is not the realised 1/{stride} = "
            f"{realised}")

    layer1_block = config.get("layer1") or {}
    if not isinstance(layer1_block, Mapping):
        raise TrainError("config.layer1 must be an object")
    layer1 = {
        "slots": int(layer1_block.get("slots", D.LAYER1_SLOTS)),
        "steps": int(layer1_block.get("steps", D.LAYER1_STEPS)),
        "lr": float(layer1_block.get("lr", D.LAYER1_LR)),
        "weight_decay": float(layer1_block.get("weight_decay",
                                               D.LAYER1_WEIGHT_DECAY)),
        "batch_size": int(layer1_block.get("batch_size", D.LAYER1_BATCH)),
        "seed": int(layer1_block.get("seed", D.LAYER1_SEED)),
        "device": str(layer1_block.get("device", D.LAYER1_DEVICE)),
        "curve_every": int(layer1_block.get("curve_every", D.LAYER1_CURVE_EVERY)),
        "arms": [str(arm) for arm in layer1_block.get("arms", list(arm_list))],
    }
    if layer1["slots"] <= 0 or layer1["steps"] <= 0 or layer1["batch_size"] <= 0:
        raise TrainError("layer1 slots/steps/batch_size must be positive")
    if layer1["batch_size"] != layer1["slots"]:
        raise TrainError(
            f"layer1.batch_size {layer1['batch_size']} != layer1.slots "
            f"{layer1['slots']}: the layer-1 probe is a full-batch fit")
    for arm in layer1["arms"]:
        if arm not in ARM_TARGETS:
            raise TrainError(f"layer1.arms names unknown arm {arm!r}")

    dataset_root = config.get("dataset_dir")
    if dataset_root is not None and not isinstance(dataset_root, str):
        raise TrainError("config.dataset_dir must be a string when given")
    checkpoint_dir = config.get("checkpoint_dir") or str(
        v420_path / "T04" / "checkpoints")
    if not isinstance(checkpoint_dir, str) or not checkpoint_dir.strip():
        raise TrainError("config.checkpoint_dir must be a non-empty path")

    dataset_config = DS.Dataset2FConfig(
        repo_root=str(repo_root),
        v420_data=str(v420_path),
        seeds=seed_list,
        run_id=str(config.get("dataset_run_id") or "T04"),
    )
    try:
        dataset_config.validate()
    except DS.Dataset2FError as exc:
        raise TrainError(f"dataset configuration: {exc}") from exc

    return TrainContext(
        repo_root=repo_root,
        v420_data=v420_path,
        seeds=seed_list,
        arms=arm_list,
        protocols=protocols,
        stride=stride,
        offset=offset,
        layer1=layer1,
        checkpoint_dir=_resolve_output_path(checkpoint_dir, v420_path,
                                           "checkpoint_dir"),
        dataset_config=dataset_config,
    )


# ---------------------------------------------------------------------------
# the corpus, streamed
# ---------------------------------------------------------------------------
class SlotStream:
    """Stream packed batches from the joined corpus without materialising it.

    The corpus is memory-mapped by :mod:`touhou_rl.v420.dataset_2f`; a batch is
    gathered, normalised and handed over, then dropped.  The row order is a
    deterministic permutation per epoch, seeded by the protocol seed, so a step's
    batch is reproducible from ``(seed, step, batch_size)`` alone.
    """

    def __init__(self, shards: Sequence[DS.DatasetShard],
                 rows: Sequence[tuple[int, int]], *, batch_size: int, seed: int,
                 target_kind: str) -> None:
        if not rows:
            raise TrainError("the training row set is empty")
        if batch_size < 1:
            raise TrainError(f"batch_size must be positive, got {batch_size}")
        self.shards = list(shards)
        self.rows = tuple((int(index), int(row)) for index, row in rows)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.target_kind = str(target_kind)
        self.steps_per_epoch = int(math.ceil(len(self.rows) / self.batch_size))
        self._permutations: dict[int, np.ndarray] = {}

    @property
    def samples(self) -> int:
        return len(self.rows)

    def _permutation(self, epoch: int) -> np.ndarray:
        cached = self._permutations.get(epoch)
        if cached is None:
            rng = np.random.default_rng(
                (self.seed * 1_000_003 + int(epoch) * 7919) % (2 ** 31 - 1))
            cached = rng.permutation(len(self.rows)).astype(np.int64)
            self._permutations[epoch] = cached
        return cached

    def batch_at(self, step: int) -> B2F.Batch2F:
        """The packed batch of one training step (0-based)."""

        if step < 0:
            raise TrainError(f"step must be >= 0, got {step}")
        epoch, offset = divmod(int(step), self.steps_per_epoch)
        order = self._permutation(epoch)
        index = order[offset * self.batch_size:
                      offset * self.batch_size + self.batch_size]
        rows = self.rows_of(step)
        return B2F.build_batch(batch_rows(self.shards, rows),
                               target_kind=self.target_kind)

    def rows_of(self, step: int) -> list[tuple[int, int]]:
        epoch, offset = divmod(int(step), self.steps_per_epoch)
        order = self._permutation(epoch)
        index = order[offset * self.batch_size:
                      offset * self.batch_size + self.batch_size]
        return [self.rows[int(position)] for position in index]

    def batches(self, *, steps: int) -> Iterator[B2F.Batch2F]:
        for step in range(int(steps)):
            yield self.batch_at(step)


def records_of(shards: Sequence[DS.DatasetShard],
               rows: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
    return [shards[int(shard_index)].records[int(row)]
            for shard_index, row in rows]


def batch_rows(shards: Sequence[DS.DatasetShard],
               rows: Sequence[tuple[int, int]]
               ) -> list[tuple[DS.DatasetShard, int]]:
    """``({shard_index, row})`` -> the ``(DatasetShard, row)`` pairs ``batch_2f`` takes."""

    return [(shards[int(shard_index)], int(row)) for shard_index, row in rows]


# ---------------------------------------------------------------------------
# determinism / device
# ---------------------------------------------------------------------------
def set_determinism(seed: int, *, enabled: bool = True) -> dict[str, Any]:
    """Seed every RNG and turn on the deterministic kernels; report what held."""

    import random

    import torch

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    random.seed(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    strict = False
    warn_only = False
    if enabled:
        try:
            torch.use_deterministic_algorithms(True)
            strict = True
        except Exception:  # pragma: no cover - defensive
            torch.use_deterministic_algorithms(True, warn_only=True)
            warn_only = True
    return {
        "torch_manual_seed": int(seed),
        "numpy_seed": int(seed) % (2 ** 32),
        "python_random_seed": int(seed),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()),
        "deterministic_algorithms_warn_only": warn_only,
        "strict_deterministic_requested": bool(enabled),
        "strict_deterministic_applied": strict,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def resolve_device(requested: str) -> Any:
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise TrainError(f"device {requested!r} requested but CUDA is unavailable")
    return device


def device_report(device: Any) -> dict[str, Any]:
    import platform

    import torch

    payload = {
        "device": str(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device.type == "cuda":
        payload["device_name"] = torch.cuda.get_device_name(device)
        payload["total_memory_mib"] = round(
            torch.cuda.get_device_properties(device).total_memory / (1024 ** 2), 2)
    return payload


# ---------------------------------------------------------------------------
# evaluation of a row set
# ---------------------------------------------------------------------------
def evaluate_rows(model: Any, shards: Sequence[DS.DatasetShard],
                  rows: Sequence[tuple[int, int]], *, target_kind: str,
                  batch_size: int, device: Any) -> dict[str, Any]:
    """CE / top-1 / macro recall / proper-safe-set rate over selected rows."""

    import torch

    bc = _bc()
    model.eval()
    confusion = np.zeros((B2F.N_ACTIONS, B2F.N_ACTIONS), dtype=np.int64)
    loss_sum = 0.0
    samples = 0
    safe_hits = 0
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(rows), int(batch_size)):
            chunk = rows[start:start + int(batch_size)]
            batch = B2F.build_batch(batch_rows(shards, chunk),
                                    target_kind=target_kind)
            tensors = batch.tensors(device)
            logits, _bomb = bc.forward_logits(model, tensors)
            _loss, parts = bc.bc_loss(logits, tensors["onehot"])
            predicted = logits.argmax(dim=1).cpu().numpy()
            confusion += bc.confusion_matrix(predicted, batch.target)
            loss_sum += parts["ce"] * len(chunk)
            samples += len(chunk)
            safe_hits += D.safe_set_hits(predicted, records_of(shards, chunk))
    seconds = time.perf_counter() - started
    metrics = bc.metrics_from_confusion(confusion,
                                        loss=(loss_sum / samples if samples else 0.0))
    metrics.update({
        "target_kind": target_kind,
        "samples": int(samples),
        "proper_safe_set_rate": (safe_hits / samples) if samples else None,
        "proper_safe_set_hits": int(safe_hits),
        "seconds": round(seconds, 3),
        "samples_per_second": (samples / seconds) if seconds > 0 else 0.0,
    })
    return _jsonable(metrics)


# ---------------------------------------------------------------------------
# the checkpoint
# ---------------------------------------------------------------------------
def build_checkpoint_payload(model: Any, protocol: A0Protocol, *,
                             epochs: int, metrics: Mapping[str, Any],
                             config_block: Mapping[str, Any],
                             budget: Mapping[str, Any],
                             split_block: Mapping[str, Any],
                             dataset_block: Mapping[str, Any]) -> dict[str, Any]:
    """The ``v410-wp04-bc-arm-checkpoint/1`` payload the frozen loader reads.

    ``arm``/``family``/``model_class``/``model_config``/``parameters`` are the
    three identities the frozen evaluator re-checks against the WP04.2
    pre-registration; the v4.2.0 arm name travels in ``v420_arm`` so a reader can
    tell A0 from A0v without the evaluator having to know about v4.2.0.
    """

    bc = _bc()
    model_config = bc.model_config_of(model)
    parameters = int(bc.parameters_count(model))
    if parameters != B0_PARAMETERS:
        raise TrainError(
            f"the built model has {parameters} parameters, the WP04.0 probe space "
            f"pins {B0_PARAMETERS}")
    return {
        "schema": CHECKPOINT_SCHEMA,
        "wp": "WP04.2",
        "created_at": utc_now(),
        "arm": CHECKPOINT_ARM,
        "arm_spec": {
            "arm": CHECKPOINT_ARM,
            "base": CHECKPOINT_ARM,
            "model_class": PROBE_MODEL_CLASS,
            "parameters": B0_PARAMETERS,
            "bomb_head": False,
            "bomb_aux_weight": 0.0,
            "description": "v4.2.0 T04 controlled-learning arm on the two-frame corpus",
        },
        "family": CHECKPOINT_FAMILY,
        "seed": int(protocol.seed),
        "epochs": int(epochs),
        "last_epoch": int(epochs),
        "model_class": PROBE_MODEL_CLASS,
        "model_config": model_config,
        "parameters": parameters,
        "state_dict": {key: value.detach().cpu()
                       for key, value in model.state_dict().items()},
        "optimiser": {
            "name": protocol.optimiser,
            "lr": protocol.lr,
            "weight_decay": protocol.weight_decay,
            "grad_clip": protocol.grad_clip,
            "betas": [0.9, 0.999],
        },
        "budget": dict(budget),
        "metrics": dict(metrics),
        "split": dict(split_block),
        "dataset": dict(dataset_block),
        "config": dict(config_block),
        # -- v4.2.0 identity (additive; the frozen loader ignores unknown keys) --
        "v420_arm": protocol.arm,
        "v420_target": protocol.target,
        "v420_contract": C.CONTRACT_VERSION,
        "v420_source": "touhou_rl/v420/train.py",
    }


# ---------------------------------------------------------------------------
# one arm
# ---------------------------------------------------------------------------
def train_arm(protocol: A0Protocol, *, shards: Sequence[DS.DatasetShard],
              train_rows: Sequence[tuple[int, int]],
              holdout_rows: Sequence[tuple[int, int]],
              context: TrainContext,
              log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Train one arm on the train split and measure it; never touches the holdout."""

    import torch

    bc = _bc()
    emit = log or (lambda message: None)
    device = resolve_device(protocol.device)
    determinism = set_determinism(protocol.seed,
                                  enabled=protocol.deterministic)
    model = bc.build_model(CHECKPOINT_ARM)
    model.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=float(protocol.lr),
                                 weight_decay=float(protocol.weight_decay))
    stream = SlotStream(shards, train_rows, batch_size=protocol.batch_size,
                        seed=protocol.seed, target_kind=protocol.target)
    emit(f"[{protocol.arm}] target={protocol.target} rows={stream.samples} "
         f"steps={protocol.steps} batch={protocol.batch_size} "
         f"steps/epoch={stream.steps_per_epoch} device={device}")

    curve: list[dict[str, Any]] = []
    window = {"loss": 0.0, "correct": 0, "samples": 0, "grad_pre": 0.0,
              "grad_post": 0.0, "steps": 0}
    samples_seen = 0
    steps_done = 0
    started = time.perf_counter()
    for step in range(int(protocol.steps)):
        batch = stream.batch_at(step)
        tensors = batch.tensors(device)
        logits, _bomb = bc.forward_logits(model, tensors)
        loss, parts = bc.bc_loss(logits, tensors["onehot"])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm_before = _grad_norm(model)
        norm_after = (bc.clip_gradients(model, protocol.grad_clip)
                      if protocol.grad_clip > 0 else norm_before)
        optimiser.step()
        count = len(batch)
        predicted = logits.argmax(dim=1)
        correct = int((predicted == tensors["target"]).sum().item())
        window["loss"] += parts["ce"] * count
        window["correct"] += correct
        window["samples"] += count
        window["grad_pre"] += norm_before
        window["grad_post"] += norm_after
        window["steps"] += 1
        samples_seen += count
        steps_done += 1
        if steps_done % protocol.curve_every == 0 or steps_done == protocol.steps:
            elapsed = time.perf_counter() - started
            window_samples = max(1, window["samples"])
            curve.append({
                "step": int(steps_done),
                "loss": round(window["loss"] / window_samples, 6),
                "top1": round(window["correct"] / window_samples, 6),
                "samples": int(window["samples"]),
                "grad_norm_preclip_mean": round(window["grad_pre"]
                                                / max(1, window["steps"]), 6),
                "grad_norm_postclip_mean": round(window["grad_post"]
                                                 / max(1, window["steps"]), 6),
                "cumulative_samples_per_second": round(samples_seen / elapsed, 3),
                "elapsed_s": round(elapsed, 3),
            })
            emit(f"[{protocol.arm}] step {steps_done:5d}/{protocol.steps} "
                 f"loss={curve[-1]['loss']:.6f} top1={curve[-1]['top1']:.4f} "
                 f"grad_pre={curve[-1]['grad_norm_preclip_mean']:.3f} "
                 f"({curve[-1]['cumulative_samples_per_second']:.1f} samples/s)")
            window = {"loss": 0.0, "correct": 0, "samples": 0, "grad_pre": 0.0,
                      "grad_post": 0.0, "steps": 0}
    train_seconds = time.perf_counter() - started
    throughput = {
        "train_seconds": round(train_seconds, 3),
        "steps": int(steps_done),
        "samples_seen": int(samples_seen),
        "samples_per_second": (samples_seen / train_seconds
                               if train_seconds > 0 else 0.0),
        "steps_per_second": (steps_done / train_seconds
                             if train_seconds > 0 else 0.0),
        "batch_size": int(protocol.batch_size),
        "steps_per_epoch": int(stream.steps_per_epoch),
    }

    # -- measured on both row sets, for both target columns ------------------
    evaluations: dict[str, Any] = {}
    for split_name, rows in (("train", train_rows), ("holdout", holdout_rows)):
        for kind in (DS.TARGET_EXECUTED, DS.TARGET_CHOSEN_VERIFIED):
            evaluations[f"{split_name}:{kind}"] = evaluate_rows(
                model, shards, rows, target_kind=kind,
                batch_size=protocol.eval_batch_size, device=device)
    own_train = evaluations[f"train:{protocol.target}"]
    own_holdout = evaluations[f"holdout:{protocol.target}"]

    epochs = int(math.ceil(protocol.steps / stream.steps_per_epoch))
    checkpoint_metrics = {
        "train": {key: own_train.get(key) for key in
                  ("loss", "top1", "macro_recall", "samples")},
        "val": {key: own_holdout.get(key) for key in
                ("loss", "top1", "macro_recall", "samples")},
        "target_kind": protocol.target,
        "steps": int(protocol.steps),
        "proper_safe_set_rate": own_train.get("proper_safe_set_rate"),
        "note": ("train = the 80 % train split, val = the 20 % holdout; both are "
                 "in-corpus measurements of three training seeds"),
    }
    payload = build_checkpoint_payload(
        model, protocol, epochs=epochs, metrics=checkpoint_metrics,
        config_block={"schema": SCHEMA_CONFIG, "protocol": protocol.as_json()},
        budget={"epochs": epochs, "batch_size": protocol.batch_size,
                "steps_per_epoch": stream.steps_per_epoch,
                "steps": protocol.steps, "samples_seen": samples_seen,
                "optimiser": protocol.optimiser, "lr": protocol.lr,
                "weight_decay": protocol.weight_decay,
                "grad_clip": protocol.grad_clip, "seed": protocol.seed},
        split_block={"train_slots": len(train_rows),
                     "holdout_slots": len(holdout_rows),
                     "rule": f"row_index % {context.stride} == {context.offset}"},
        dataset_block={"dataset_version": DS.DATASET_VERSION,
                       "seeds": list(context.seeds),
                       "slots": len(train_rows) + len(holdout_rows)})
    context.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = context.checkpoint_dir / (
        f"{protocol.arm.lower()}_seed{protocol.seed}_step{protocol.steps}.pt")
    torch.save(payload, checkpoint_path)
    checkpoint = {
        "path": str(checkpoint_path),
        "bytes": int(checkpoint_path.stat().st_size),
        "sha256": sha256_file(checkpoint_path),
        "schema": CHECKPOINT_SCHEMA,
        "arm": CHECKPOINT_ARM,
        "family": CHECKPOINT_FAMILY,
        "model_class": PROBE_MODEL_CLASS,
        "parameters": B0_PARAMETERS,
        "v420_arm": protocol.arm,
        "v420_target": protocol.target,
        "epochs": epochs,
        "last_epoch": epochs,
    }

    # -- the load-back proof: the frozen loader must read what we wrote ------
    load_back = load_back_check(model, checkpoint_path, shards, holdout_rows,
                                protocol=protocol)
    model.to("cpu")
    del model
    return {
        "arm": protocol.arm,
        "target": protocol.target,
        "target_column": ("targets.jsonl:executed_cand"
                          if protocol.target == DS.TARGET_EXECUTED
                          else "targets.jsonl:chosen_verified_cand"),
        "description": ARM_DESCRIPTIONS[protocol.arm],
        "protocol": protocol.as_json(),
        "determinism": determinism,
        "device": device_report(device),
        "parameters": B0_PARAMETERS,
        "model_class": PROBE_MODEL_CLASS,
        "train_rows": len(train_rows),
        "holdout_rows": len(holdout_rows),
        "epochs": epochs,
        "curve": curve,
        "throughput": throughput,
        "final": {
            "train": own_train,
            "holdout": own_holdout,
            "train_chosen_verified": evaluations[f"train:{DS.TARGET_CHOSEN_VERIFIED}"],
            "holdout_chosen_verified":
                evaluations[f"holdout:{DS.TARGET_CHOSEN_VERIFIED}"],
            "train_executed": evaluations[f"train:{DS.TARGET_EXECUTED}"],
            "holdout_executed": evaluations[f"holdout:{DS.TARGET_EXECUTED}"],
        },
        "checkpoint": checkpoint,
        "load_back": load_back,
    }


def _grad_norm(model: Any) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        total += float(parameter.grad.detach().pow(2).sum().item())
    return float(total ** 0.5)


def load_back_check(model: Any, checkpoint_path: Path,
                    shards: Sequence[DS.DatasetShard],
                    rows: Sequence[tuple[int, int]], *,
                    protocol: A0Protocol) -> dict[str, Any]:
    """Read the checkpoint with the frozen loader and compare its logits.

    The comparison runs the trained model and the reloaded model on the **same
    CPU** and the same rows, so an exact zero difference is the expected result
    and any non-zero difference is a real finding rather than device noise.
    """

    import torch

    bc = _bc()
    probe_rows = list(rows[:8])
    if not probe_rows:
        raise TrainError("no holdout rows to use for the load-back proof")
    batch = B2F.build_batch(batch_rows(shards, probe_rows),
                            target_kind=protocol.target)
    tensors = batch.tensors(None)
    model.to("cpu")
    model.eval()
    with torch.no_grad():
        reference, _ = bc.forward_logits(model, tensors)
    reference = reference.detach().cpu().numpy()

    evaluator = _frozen_evaluator()
    info, loaded = evaluator.load_v410_checkpoint(str(checkpoint_path), device="cpu")
    loaded.eval()
    with torch.no_grad():
        compared, _ = bc.forward_logits(loaded, tensors)
    compared = compared.detach().cpu().numpy()
    if compared.shape != reference.shape:
        raise TrainError(
            f"load-back logits shape {compared.shape} != {reference.shape}")
    difference = float(np.max(np.abs(reference - compared)))
    if difference != 0.0:
        raise TrainError(
            f"the reloaded checkpoint does not reproduce the trained model's "
            f"logits on CPU: max abs difference {difference}")
    return {
        "loader": FROZEN_EVALUATOR,
        "loaded": True,
        "arm": info.arm,
        "family": info.family,
        "model_class": info.model_class,
        "parameters": int(info.parameters),
        "parameters_pinned": int(info.parameters_pinned),
        "seed": int(info.seed),
        "epochs": int(info.epochs),
        "last_epoch": (None if info.last_epoch is None else int(info.last_epoch)),
        "parameters_match_pin": int(info.parameters) == int(info.parameters_pinned),
        "checkpoint_sha256": info.sha256,
        "logit_max_abs_diff": difference,
        "rows_compared": len(probe_rows),
        "device": "cpu (both sides)",
    }


# ---------------------------------------------------------------------------
# layer 1: the 256-slot overfit
# ---------------------------------------------------------------------------
def run_layer1(shards: Sequence[DS.DatasetShard], split: D.SplitRows, *,
               layer1: Mapping[str, Any], log: Callable[[str], None] | None = None
               ) -> dict[str, Any]:
    """The layer-1 fit: 256 **train** slots, full batch, 300 Adam steps, per arm.

    The protocol is the T02α trainability probe's (Adam lr 3e-3, wd 0, full batch
    256, 300 steps, seed 0, CPU) so the two measurements are comparable; the 256
    slots are drawn from the train split only, so they are **not** the same 256
    slots the earlier probe used (20 % of those are holdout here).
    """

    import torch

    bc = _bc()
    emit = log or (lambda message: None)
    slots = int(layer1["slots"])
    selected = D.select_spread_rows(split.train, slots)
    train_records = records_of(shards, selected)
    holdout_records = records_of(shards, split.holdout)
    device = torch.device(str(layer1["device"]))
    report: dict[str, Any] = {
        "schema": D.SCHEMA + "/layer1",
        "protocol": {
            "slots": slots,
            "steps": int(layer1["steps"]),
            "batch_size": int(layer1["batch_size"]),
            "lr": float(layer1["lr"]),
            "weight_decay": float(layer1["weight_decay"]),
            "seed": int(layer1["seed"]),
            "device": str(device),
            "curve_every": int(layer1["curve_every"]),
            "optimiser": "adam",
            "grad_clip": 0.0,
            "shuffle": False,
            "rows_source": "train split only",
        },
        "selection": {
            "slots": len(selected),
            "per_shard": _selection_histogram(selected),
            "same_256_as_t02alpha": False,
            "reason": ("the earlier trainability probe drew its 256 slots from all "
                       "19,772 rows; this one may only draw from the 80 % train "
                       "split, so the two sets differ"),
        },
        "safe_set": D.safe_set_metrics(train_records),
        "holdout_safe_set": D.safe_set_metrics(holdout_records),
        "arms": {},
        "declaration": D.layer1_declaration(),
    }
    for arm in layer1["arms"]:
        target = ARM_TARGETS[arm]
        set_determinism(int(layer1["seed"]), enabled=True)
        model = bc.build_model(CHECKPOINT_ARM)
        model.to(device)
        optimiser = torch.optim.Adam(
            model.parameters(), lr=float(layer1["lr"]),
            weight_decay=float(layer1["weight_decay"]))
        batch = B2F.build_batch(batch_rows(shards, selected), target_kind=target)
        tensors = {key: value.to(device) for key, value in batch.tensors(None).items()}
        curve: list[dict[str, Any]] = []
        started = time.perf_counter()

        def measure(step: int) -> dict[str, Any]:
            model.eval()
            with torch.no_grad():
                logits, _bomb = bc.forward_logits(model, tensors)
                _loss, parts = bc.bc_loss(logits, tensors["onehot"])
                predicted = logits.argmax(dim=1).cpu().numpy()
            correct = int((predicted == batch.target).sum())
            return {
                "step": int(step),
                "loss": round(float(parts["ce"]), 6),
                "top1": round(correct / len(selected), 6),
                "proper_safe_set_rate": round(
                    D.safe_set_hits(predicted, train_records) / len(selected), 6),
                "elapsed_s": round(time.perf_counter() - started, 3),
            }

        curve.append(measure(0))
        for step in range(1, int(layer1["steps"]) + 1):
            model.train()
            logits, _bomb = bc.forward_logits(model, tensors)
            loss, _parts = bc.bc_loss(logits, tensors["onehot"])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            if step % int(layer1["curve_every"]) == 0 or step == int(layer1["steps"]):
                curve.append(measure(step))
        final = curve[-1]
        model.eval()
        holdout_metrics = evaluate_rows(
            model, shards, split.holdout, target_kind=target,
            batch_size=256, device=device)
        emit(f"[layer1 {arm}] loss {curve[0]['loss']:.6f} -> {final['loss']:.6f}, "
             f"top1 {curve[0]['top1']:.4f} -> {final['top1']:.4f}, "
             f"safe-set {curve[0]['proper_safe_set_rate']:.4f} -> "
             f"{final['proper_safe_set_rate']:.4f}")
        report["arms"][arm] = {
            "arm": arm,
            "target": target,
            "curve": curve,
            "initial": curve[0],
            "final": final,
            "train_metrics": {
                "loss": final["loss"],
                "top1": final["top1"],
                "proper_safe_set_rate": final["proper_safe_set_rate"],
                "samples": len(selected),
            },
            "holdout_metrics": {
                "loss": holdout_metrics["loss"],
                "top1": holdout_metrics["top1"],
                "macro_recall": holdout_metrics["macro_recall"],
                "proper_safe_set_rate": holdout_metrics["proper_safe_set_rate"],
                "samples": holdout_metrics["samples"],
            },
            "cost_error": None,
            "cost_error_reason": D.layer1_declaration()["cost_error_reason"],
            "wall_s": round(time.perf_counter() - started, 3),
            "device": str(device),
            "parameters": int(bc.parameters_count(model)),
        }
        del model
    return report


def _selection_histogram(rows: Sequence[tuple[int, int]]) -> dict[str, int]:
    histogram: dict[str, int] = {}
    for shard_index, _row in rows:
        key = str(int(shard_index))
        histogram[key] = histogram.get(key, 0) + 1
    return dict(sorted(histogram.items()))


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------
def _dataset_identity(shards: Sequence[DS.DatasetShard],
                      context: TrainContext) -> dict[str, Any]:
    shards_info = []
    for shard in shards:
        meta_path = Path(shard.dataset_dir) / DS.META_FILE
        slot_path = Path(shard.dataset_dir) / DS.SLOT_FILE
        shards_info.append({
            "shard_key": shard.shard_key,
            "seed": shard.seed,
            "slots": len(shard),
            "seeds_verified_rows": len(shard.indices_with_verified()),
            "meta_sha256": sha256_file(meta_path),
            "slots_sha256": sha256_file(slot_path),
            "index": (shard.meta.get("counts") or {}).get("seed"),
        })
    index_path = context.dataset_config.dataset_root / DS.INDEX_FILE
    return {
        "schema": DS.SCHEMA + "/identity",
        "dataset_version": DS.DATASET_VERSION,
        "dataset_root": str(context.dataset_config.dataset_root),
        "index_sha256": sha256_file(index_path),
        "slots": sum(len(shard) for shard in shards),
        "slots_with_verified": sum(len(shard.indices_with_verified())
                                   for shard in shards),
        "shards": shards_info,
    }


def train_a0(config: Mapping[str, Any], *, out: str | Path | None = None,
             log: Callable[[str], None] | None = None
             ) -> tuple[dict[str, Any], int]:
    """A0 (and A0v) on the two-frame corpus: train, measure, report.

    Returns ``(report, exit_code)``; nothing is written unless ``out`` is given.
    The report says out loud what it does not prove (``limits``, ``g420_2``).
    """

    emit = log or (lambda message: None)
    started = time.perf_counter()
    context = build_context(config)
    emit(f"[train] loading {context.dataset_config.dataset_root}")
    shards = DS.load_dataset(context.dataset_config)
    summary = DS.dataset_summary(shards)
    split = D.split_rows(shards, stride=context.stride, offset=context.offset)
    emit(f"[train] corpus {summary['slots']} slots; train {split.train_slots} / "
         f"holdout {split.holdout_slots}")

    dataset = _dataset_identity(shards, context)
    report: dict[str, Any] = {
        "schema": SCHEMA_REPORT,
        "kind": "controlled-learning-a0",
        "wp": "WP420-03",
        "task": "T04",
        "version": "4.2.0",
        "generated_at": utc_now(),
        "tool": "tools/rl/v420.py train",
        "config_schema": SCHEMA_CONFIG,
        "context": context.as_json(),
        "label_semantics": {
            "A0": ("CE on executed_cand — the action the teacher actually executed "
                   "(source=step_frames). The version plan calls A0's target "
                   "'chosen action CE'; on this corpus the without-invention column "
                   "is the executed one, so A0 trains on it."),
            "A0v": ("CE on chosen_verified_cand — the engine-verified teacher choice "
                    "(1-of-18 per slot). This is the plan's 'chosen' measured as a "
                    "separate, separately named control arm."),
            "are_they_the_same": False,
            "slots_where_they_differ": summary["slots_executed_neq_chosen"],
            "slots_total": summary["slots"],
            "rule": ("the two columns are never merged, averaged or used to fill "
                     "each other; each arm names the column it trained on"),
        },
        "dataset": dataset,
        "dataset_summary": summary,
        "split": split.as_json(),
        "arms": {},
        "artifacts": {},
        "g420_2": {},
        "layer1": {},
        "limits": list(LIMITS),
        "conformance": {
            "protocol_source": ("the version plan's screening protocol, frozen in "
                                "configs/v420/learn-controlled.json before the run"),
            "seed_is_train_seed": True,
            "dev_seeds_used": [],
            "confirm_seeds_used": [],
            "holdout_touched_by_training": False,
        },
    }

    for arm in context.arms:
        protocol = context.protocols[arm]
        report["arms"][arm] = train_arm(
            protocol, shards=shards, train_rows=split.train,
            holdout_rows=split.holdout, context=context, log=log)
        report["artifacts"][arm] = report["arms"][arm]["checkpoint"]

    report["layer1"] = run_layer1(shards, split, layer1=context.layer1, log=log)

    report["g420_2"] = {
        "gate": "G420-2",
        "status": "not_passed",
        "why_not": [
            "only A0/A0v (pixel BC) exist: A1 needs the engine-truth safe sets and "
            "bounded-horizon costs of T03/WP420-02, which have not been produced",
            "A2 (privileged-state diagnostic) was not built in this round",
            "the 10 fixed teacher-solvable / student-failing micro-segments of "
            "layer 2 were not run in this round",
            "the development suite (standard S1N + DIAG-FIRST-DEATH) is reported "
            "separately and cannot open G420-2 on its own",
        ],
        "a1_prerequisite": {
            "needs": "T03's 200-state x 18-candidate branch verification",
            "must_come_from": ("engine truth: scores/verified_mask per branch with "
                               "real continuation, not geometric ties"),
            "forbidden": [
                "treating geometric score ties as a safe set",
                "promoting unverified actions into positive examples",
                "filling an empty safe set with any candidate",
            ],
        },
        "a2_status": "not_built",
        "positive_continuation_rule": (
            "the plan's rule is unchanged: at least 2 of 3 training runs improve a "
            "game metric and safety-relevant errors are not hidden by a majority "
            "metric; an offline-only improvement sends the work back to WP420-02 to "
            "find the first error instead of adding steps"),
        "measured_here": "offline fitting and in-corpus holdout only",
    }
    report["wall_s"] = round(time.perf_counter() - started, 3)
    if out is not None:
        write_json(out, _jsonable(report))
    return report, EXIT_OK


def dry_run_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the planned run without training anything."""

    context = build_context(config)
    shards = DS.load_dataset(context.dataset_config)
    summary = DS.dataset_summary(shards)
    split = D.split_rows(shards, stride=context.stride, offset=context.offset)
    selection = D.select_spread_rows(split.train, int(context.layer1["slots"]))
    planned = []
    for arm in context.arms:
        protocol = context.protocols[arm]
        planned.append({
            "arm": arm,
            "target": protocol.target,
            "steps": protocol.steps,
            "batch_size": protocol.batch_size,
            "lr": protocol.lr,
            "weight_decay": protocol.weight_decay,
            "grad_clip": protocol.grad_clip,
            "seed": protocol.seed,
            "device": protocol.device,
            "would_write": str(context.checkpoint_dir /
                               f"{arm.lower()}_seed{protocol.seed}"
                               f"_step{protocol.steps}.pt"),
        })
    return {
        "schema": SCHEMA_REPORT + "/dry-run",
        "mode": "dry-run",
        "executed": False,
        "tool": "tools/rl/v420.py train",
        "context": context.as_json(),
        "dataset_summary": summary,
        "split": split.as_json(),
        "layer1": {
            "slots": int(context.layer1["slots"]),
            "steps": int(context.layer1["steps"]),
            "lr": float(context.layer1["lr"]),
            "arms": context.layer1["arms"],
            "selection_per_shard": _selection_histogram(selection),
            "rows_source": "train split only",
        },
        "planned_arms": planned,
        "exit_code": EXIT_OK,
        "notes": [
            "dry run: no model is built, no checkpoint is written, no optimiser step "
            "is taken",
            "--execute performs the real A0/A0v training and the layer-1 fit",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI shim
    """``python -m touhou_rl.v420.train`` is not the entry point; say so."""

    print("use tools/rl/v420.py train --config ... --out ... [--execute]",
          file=sys.stderr)
    return EXIT_EVIDENCE


__all__ = [
    "ARM_A0",
    "ARM_A0V",
    "ARM_TARGETS",
    "A0Protocol",
    "B0_PARAMETERS",
    "CHECKPOINT_SCHEMA",
    "DEFAULT_PROTOCOL",
    "LIMITS",
    "PROBE_MODEL_CLASS",
    "REPO_ROOT",
    "SCHEMA_CONFIG",
    "SCHEMA_REPORT",
    "SlotStream",
    "TrainContext",
    "TrainError",
    "batch_rows",
    "build_checkpoint_payload",
    "build_context",
    "device_report",
    "dry_run_payload",
    "evaluate_rows",
    "load_back_check",
    "records_of",
    "resolve_device",
    "resolve_protocol",
    "run_layer1",
    "set_determinism",
    "sha256_file",
    "train_a0",
    "train_arm",
]
