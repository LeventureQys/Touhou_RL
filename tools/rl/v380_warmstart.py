"""Demonstration warm start: behaviour cloning on replay-derived pixel/action pairs.

The six rounds in ``W6执行记录.md`` end with the same finding: PPO from a uniform
initialisation does not move an 18-way pixel policy within ~10^4 transitions.
The plan (§C3) prescribes the remedy -- supervised warm start, then let the
student take over -- and this is that step.

The dataset is the one the fence already produced: human replays played back in
the research build, every frame pinned by the fence, and the human's own input
decoded to a candidate per logic frame.  Rows where the human's input does not
map to one of the 18 candidates (bomb, no shoot, opposite directions) keep their
pixels but are excluded from the loss; they are not relabelled to "nearest".

Two honest limits are recorded rather than hidden:

* the action history fed to the model during training comes from the *labels*,
  so it is teacher forcing; at rollout the policy sees its own past actions;
* only the frames the human's input could be mapped to contribute a gradient.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CANDIDATES = 18


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_dataset(root: Path):
    """Return ``(pixels, labels, logic, aux)`` sorted by logic frame.

    ``labels[t]`` is ``-1`` where the human input is outside the candidate set.
    ``aux[t]`` is the perception-auxiliary target ``(playerX/384, lives/8)`` taken
    from the probe's per-frame motion record, or zeros with a trailing validity
    flag when the recording has no motion block.
    """
    import numpy as np

    frames_path = root / "dataset" / "frames.jsonl"
    labels_path = root / "labels.jsonl"
    frames = [json.loads(line) for line in frames_path.read_text(encoding="utf-8").splitlines()]
    labels = {
        int(row["logicFrame"]): row.get("candidate")
        for row in (
            json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines()
        )
    }
    motion: dict[int, dict] = {}
    probe_path = root / "probe.json"
    if probe_path.is_file():
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        for row in probe.get("motion") or []:
            motion[int(row["logicFrame"])] = row

    frames.sort(key=lambda row: int(row["logicFrame"]))
    pixels = np.empty((len(frames), 448, 384, 3), dtype=np.uint8)
    label_array: list[int] = []
    logic: list[int] = []
    aux: list[list[float]] = []
    for index, row in enumerate(frames):
        array = np.load(root / "dataset" / row["file"])["pixels"]
        pixels[index] = array
        frame = int(row["logicFrame"])
        code = labels.get(frame)
        label_array.append(-1 if code is None else int(code))
        logic.append(frame)
        record = motion.get(frame)
        if record is None:
            aux.append([0.0, 0.0, 0.0])
        else:
            aux.append(
                [
                    float(record.get("playerX", 0.0)) / 384.0,
                    float(record.get("lives", 0)) / 8.0,
                    1.0,
                ]
            )
    return (
        pixels,
        np.array(label_array, dtype=np.int64),
        np.array(logic, dtype=np.int64),
        np.array(aux, dtype=np.float32),
    )


def build_windows(count: int, seq_len: int, stride: int, offset: int = 0) -> list[tuple[int, int]]:
    """Contiguous windows; a window never crosses the end of its recording."""
    if seq_len <= 0 or stride <= 0:
        raise ValueError("seq_len and stride must be > 0")
    windows: list[tuple[int, int]] = []
    start = 0
    while start + seq_len <= count:
        windows.append((offset + start, offset + start + seq_len))
        start += stride
    return windows


def load_many(roots, *, limit: int = 0, seq_len: int = 8, stride: int = 4):
    """Concatenate several recordings, keeping each one's windows separate.

    A window may never span two recordings: that would splice one player's end
    into another's start and teach the model a transition that never happened.
    """
    import numpy as np

    parts = []
    label_parts = []
    aux_parts = []
    windows: list[tuple[int, int]] = []
    offset = 0
    for root in roots:
        pixels, label_array, _logic, aux = load_dataset(Path(root))
        if limit:
            pixels, label_array, aux = pixels[:limit], label_array[:limit], aux[:limit]
        windows += build_windows(len(pixels), seq_len, stride, offset=offset)
        parts.append(pixels)
        label_parts.append(label_array)
        aux_parts.append(aux)
        offset += len(pixels)
    return (
        np.concatenate(parts),
        np.concatenate(label_parts),
        np.concatenate(aux_parts),
        windows,
    )


def context_rows(label_row, start: int, length: int, dim: int):
    """Teacher-forced action history: one-hot of the *previous* label."""
    import torch

    rows = torch.zeros(length, dim)
    previous: int | None = None
    for offset in range(length):
        if previous is not None and 0 <= previous < dim - 1:
            rows[offset, previous] = 1.0
        code = int(label_row[start + offset])
        previous = None if code < 0 else code
    return rows


def augment_colors(images, generator):
    """Per-sample brightness/contrast jitter, applied on the GPU tensor.

    The stage-2 experiment showed the warm start does not transfer across stages,
    which points at appearance rather than geometry.  This augments the thing
    that varies between stages (palette, brightness) while leaving the geometry
    untouched -- it is a test of that hypothesis, not a generic training trick.
    """
    import torch

    batch = images.shape[0]
    # The generator is a CPU one, so the factors are drawn on the CPU and moved;
    # a CUDA generator would need its own seeding and would diverge from it.
    gain = torch.empty(batch, 1, 3, 1, 1).uniform_(0.75, 1.25, generator=generator)
    bias = torch.empty(batch, 1, 1, 1, 1).uniform_(-0.12, 0.12, generator=generator)
    return (images * gain.to(images.device) + bias.to(images.device)).clamp_(0.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-warmstart", description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="recording root (repeatable); windows never cross two recordings",
    )
    parser.add_argument("--out", required=True, help="checkpoint path (must not exist)")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--pooled", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--context-dim", type=int, default=19)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N frames")
    parser.add_argument(
        "--aux-weight",
        type=float,
        default=0.0,
        help="perception auxiliary: predict (playerX, lives) from the encoder "
        "features; 0 disables it (targets come from the probe's motion record)",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="brightness/colour jitter per sample: tests whether the stage binding "
        "is appearance rather than geometry",
    )
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    import torch.nn.functional as F

    from touhou_rl.v380 import checkpoint as checkpoint_module
    from touhou_rl.v380.perception import EncoderConfig
    from touhou_rl.v380.policy import ActorConfig, RecurrentActor

    out_path = Path(args.out)
    if out_path.exists():
        print(f"refusing to overwrite {out_path}", file=sys.stderr)
        return 2

    pixels, labels, aux, windows = load_many(
        args.dataset, limit=args.limit, seq_len=args.seq_len, stride=args.stride
    )
    labelled = int((labels >= 0).sum())
    if labelled == 0:
        print("no mappable labels in this dataset", file=sys.stderr)
        return 2

    if not windows:
        print("recording shorter than one window", file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    model = RecurrentActor(
        ActorConfig(
            action_dim=CANDIDATES,
            encoder=EncoderConfig(
                in_channels=3, width=args.width, depth=args.depth, pooled_dim=args.pooled
            ),
            context_dim=args.context_dim,
            hidden_dim=args.hidden,
        )
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    # Perception auxiliary: predict where the player is from pixels.  The head is
    # local to this script and is *not* saved: it exists to shape the encoder, not
    # to be part of the policy.  Targets come from the probe's motion record.
    aux_head = None
    if args.aux_weight > 0:
        import torch.nn as nn

        aux_head = nn.Linear(args.pooled, 2).to(args.device)
        optimizer.add_param_group({"params": aux_head.parameters()})

    generator = torch.Generator().manual_seed(args.seed)
    started = time.perf_counter()
    history: list[float] = []
    for epoch in range(args.epochs):
        order = torch.randperm(len(windows), generator=generator).tolist()
        total, count = 0.0, 0
        for batch_start in range(0, len(order), args.batch):
            batch_windows = [windows[index] for index in order[batch_start : batch_start + args.batch]]
            images = []
            targets = []
            contexts = []
            aux_targets = []
            for start, end in batch_windows:
                chunk = pixels[start:end]
                array = torch.from_numpy(chunk.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
                images.append(array)
                targets.append(torch.from_numpy(labels[start:end]))
                contexts.append(context_rows(labels, start, end - start, args.context_dim))
                aux_targets.append(torch.from_numpy(aux[start:end]))
            image_tensor = torch.stack(images).to(args.device)
            if args.augment:
                image_tensor = augment_colors(image_tensor, generator)
            target_tensor = torch.stack(targets).to(args.device)
            context_tensor = torch.stack(contexts).to(args.device)
            logits, _values, _hidden = model.sequence(
                image_tensor, context=context_tensor, checkpoint=False
            )
            mask = target_tensor >= 0
            if not bool(mask.any()):
                continue
            loss = F.cross_entropy(logits[mask], target_tensor[mask])
            if aux_head is not None:
                aux_tensor = torch.stack(aux_targets).to(args.device)
                flat = image_tensor.reshape(-1, *image_tensor.shape[2:])
                _feature_map, pooled = model.encoder(flat)
                predicted = aux_head(pooled).reshape(image_tensor.shape[0], image_tensor.shape[1], 2)
                aux_mask = aux_tensor[..., 2] > 0
                if bool(aux_mask.any()):
                    loss = loss + args.aux_weight * F.mse_loss(
                        predicted[aux_mask], aux_tensor[..., :2][aux_mask]
                    )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * int(mask.sum())
            count += int(mask.sum())
        history.append(total / max(1, count))
        print(json.dumps({"epoch": epoch, "loss": round(history[-1], 4), "rows": count}))

    # Report accuracy on the same data: warm start quality, not generalisation.
    model.eval()
    correct, seen = 0, 0
    with torch.no_grad():
        for start, end in windows:
            chunk = pixels[start:end]
            array = torch.from_numpy(chunk.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
            context = context_rows(labels, start, end - start, args.context_dim)
            logits, _values, _hidden = model.sequence(
                array.unsqueeze(0).to(args.device), context=context.unsqueeze(0).to(args.device)
            )
            prediction = logits[0].argmax(-1).cpu()
            target = torch.from_numpy(labels[start:end])
            mask = target >= 0
            correct += int((prediction[mask] == target[mask]).sum())
            seen += int(mask.sum())

    model.train()
    record = checkpoint_module.save_actor(
        out_path,
        model,
        metadata={
            "mode": "warmstart",
            "dataset": [str(root) for root in args.dataset],
            "frames": int(len(pixels)),
            "labelledRows": labelled,
            "windows": len(windows),
            "epochs": args.epochs,
            "seqLen": args.seq_len,
            "lossHistory": [round(value, 5) for value in history],
            "trainAccuracy": round(correct / max(1, seen), 4),
            "note": "teacher-forced action history; accuracy is on the training data",
        },
    )
    print(
        json.dumps(
            {
                "checkpoint": str(out_path),
                "stateSha256": record["stateSha256"],
                "loss": round(history[-1], 4) if history else None,
                "trainAccuracy": round(correct / max(1, seen), 4),
                "labelledRows": labelled,
                "elapsedSeconds": round(time.perf_counter() - started, 1),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
