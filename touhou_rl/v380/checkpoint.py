"""Checkpoint identity for v3.8.0.

A checkpoint is only meaningful if you can say *what* it is:

* the architecture config, so loading cannot silently pick up a different model;
* a content hash over the tensors, so a partial or edited file is refused;
* metadata that names the route, the data and the environment.

Loading verifies the hash before touching the model, and refuses a config that
does not describe the payload.  Overwriting an existing path is an error: the
project's evidence rule is "new directory, never in place".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch

from .perception import EncoderConfig
from .policy import ActorConfig, RecurrentActor

SCHEMA = "v380-actor/1"


class CheckpointError(RuntimeError):
    """The file is not a valid, intact v3.8.0 actor checkpoint."""


def config_to_dict(config: ActorConfig) -> dict:
    payload = asdict(config)
    return payload


def config_from_dict(payload: Mapping[str, Any]) -> ActorConfig:
    try:
        encoder = EncoderConfig(**payload["encoder"])
        config = ActorConfig(
            action_dim=int(payload["action_dim"]),
            encoder=encoder,
            context_dim=int(payload["context_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError(f"invalid actor config in checkpoint: {exc}") from exc
    config.validate()
    return config


def state_hash(state: Mapping[str, torch.Tensor]) -> str:
    """Order-independent hash over names and raw tensor bytes."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().to("cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest().upper()


def save_actor(
    path: Path,
    model: RecurrentActor,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict:
    """Write a checkpoint and return the record that was stored."""
    target = Path(path)
    if target.exists():
        raise CheckpointError(f"{target} exists; choose a new path, do not overwrite")
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    payload = {
        "schema": SCHEMA,
        "config": config_to_dict(model.config),
        "state": state,
        "stateSha256": state_hash(state),
        "metadata": dict(metadata or {}),
    }
    with target.open("xb") as handle:
        torch.save(payload, handle)
    return {
        "path": str(target),
        "schema": SCHEMA,
        "stateSha256": payload["stateSha256"],
        "bytes": target.stat().st_size,
    }


def load_actor(path: Path, *, map_location="cpu") -> tuple[RecurrentActor, dict]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise CheckpointError(f"{path}: not a {SCHEMA} checkpoint")
    for key in ("config", "state", "stateSha256"):
        if key not in payload:
            raise CheckpointError(f"{path}: missing {key!r}")
    actual = state_hash(payload["state"])
    if actual != payload["stateSha256"]:
        raise CheckpointError(
            f"{path}: tensor hash mismatch (stored {payload['stateSha256'][:16]}…, "
            f"actual {actual[:16]}…)"
        )
    config = config_from_dict(payload["config"])
    model = RecurrentActor(config)
    try:
        model.load_state_dict(payload["state"], strict=True)
    except RuntimeError as exc:
        raise CheckpointError(f"{path}: state does not fit the config: {exc}") from exc
    model.eval()
    metadata = dict(payload.get("metadata") or {})
    metadata["stateSha256"] = actual
    return model, metadata


def describe(path: Path) -> dict:
    """Header-only inspection: no model is built."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise CheckpointError(f"{path}: not a {SCHEMA} checkpoint")
    return {
        "schema": payload["schema"],
        "config": payload["config"],
        "stateSha256": payload["stateSha256"],
        "tensorCount": len(payload["state"]),
        "metadata": payload.get("metadata", {}),
    }


def metadata_json(metadata: Mapping[str, Any]) -> str:
    """Stable text for sidecars and reports."""
    return json.dumps(dict(metadata), indent=2, ensure_ascii=False, sort_keys=True)
