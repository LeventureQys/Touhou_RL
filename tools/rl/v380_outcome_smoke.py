"""Danger-label smoke: can pixels predict "death within the next K frames"?

The action-labelling line failed because human key habits are not a function of the
screen.  This tool asks a different question with a label that *is* a property of
the situation: does the player enter the dying state soon?

    python tools/rl/v380_outcome_smoke.py --dataset <danger dir> --out <new-dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from touhou_rl.v380.perception import EncoderConfig  # noqa: E402
from touhou_rl.v380.policy import ActorConfig, RecurrentActor  # noqa: E402

DYING = 2


def load(directory: Path):
    frames = [
        json.loads(line)
        for line in (directory / "dataset" / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    probe = json.loads((directory / "probe.json").read_text(encoding="utf-8"))
    state_of = {int(row["logicFrame"]): int(row["playerState"]) for row in probe["motion"]}
    images, labels, kept = [], [], []
    ordered = sorted(frames, key=lambda row: row["logicFrame"])
    ordered = [row for row in ordered if int(row["logicFrame"]) in state_of]
    states = [state_of[int(row["logicFrame"])] for row in ordered]
    return ordered, states, state_of


def build_labels(states: list[int], horizon: int) -> list[int]:
    n = len(states)
    labels = [0] * n
    for index in range(n):
        end = min(n, index + horizon + 1)
        labels[index] = int(any(state == DYING for state in states[index:end]))
    return labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-outcome-smoke", description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--split-frame", type=int, default=0)
    parser.add_argument(
        "--eval-dataset",
        default="",
        help="evaluate on a different capture (cross-run holdout): with only a few "
        "deaths per run, a frame split is not an independent sample",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=0.0,
        help="class weight for positives; 0 = derive neg/pos from the training split",
    )
    parser.add_argument(
        "--ablate-images",
        action="store_true",
        help="zeros instead of pixels: a control run that can only show a prior, never learning",
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="tiny model + weight decay: 1.9M parameters fitted 1050 frames perfectly "
        "and generalised at chance, so capacity-per-frame is the suspect",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Adam weight decay; only applied when --small is set",
    )
    parser.add_argument(
        "--diff-input",
        action="store_true",
        help="feed [current frame, current - previous] (6 channels): motion the "
        "single frame cannot show",
    )
    args = parser.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"refusing to reuse {out}", file=sys.stderr)
        return 2
    dataset = Path(args.dataset)
    ordered, states, _ = load(dataset)
    labels = build_labels(states, args.horizon)
    if not ordered:
        raise SystemExit("no frames with state information")

    split = args.split_frame or int(ordered[0]["logicFrame"]) + int(len(ordered) * 0.7)
    if args.eval_dataset:
        train_index = list(range(len(ordered)))
        held_dataset = Path(args.eval_dataset)
        held_ordered, held_states, _ = load(held_dataset)
        held_labels_list = build_labels(held_states, args.horizon)
    else:
        train_index = [i for i, row in enumerate(ordered) if int(row["logicFrame"]) < split]
        held_index = [i for i, row in enumerate(ordered) if int(row["logicFrame"]) >= split]
        if not train_index or not held_index:
            raise SystemExit(f"split {split} leaves an empty side")

    cache: dict[int, torch.Tensor] = {}

    def frame_at(index: int) -> torch.Tensor:
        if index not in cache:
            array = np.load(dataset / "dataset" / ordered[index]["file"])["pixels"]
            if args.ablate_images:
                array = np.zeros_like(array)
            cache[index] = torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1)
        return cache[index]

    def to_tensor(indices):
        arrays = []
        for index in indices:
            current = frame_at(index)
            if args.diff_input:
                previous = frame_at(index - 1 if index > 0 else index)
                arrays.append(torch.cat([current, current - previous], dim=0))
            else:
                arrays.append(current)
        return torch.stack(arrays)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_images = to_tensor(train_index).to(device)
    train_labels = torch.tensor([labels[i] for i in train_index], dtype=torch.long, device=device)
    if args.eval_dataset:
        held_arrays = []
        for row in held_ordered:
            array = np.load(held_dataset / "dataset" / row["file"])["pixels"]
            if args.ablate_images:
                array = np.zeros_like(array)
            held_arrays.append(torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1))
        held_images = torch.stack(held_arrays).to(device)
        held_labels = torch.tensor(held_labels_list, dtype=torch.long, device=device)
    else:
        held_images = to_tensor(held_index).to(device)
        held_labels = torch.tensor([labels[i] for i in held_index], dtype=torch.long, device=device)

    positive_rate = float(train_labels.sum()) / len(train_labels)
    held_positive = int(held_labels.sum())
    if held_positive == 0 or held_positive == len(held_labels):
        raise SystemExit(
            f"holdout has a single class ({held_positive}/{len(held_labels)}): the test cannot discriminate"
        )

    torch.manual_seed(0)
    model = RecurrentActor(
        ActorConfig(
            action_dim=2,
            encoder=EncoderConfig(
                in_channels=6 if args.diff_input else 3,
                width=8 if args.small else 32,
                depth=2 if args.small else 3,
                pooled_dim=32 if args.small else 256,
            ),
            context_dim=0,
            hidden_dim=32 if args.small else 128,
        )
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay if args.small else 0.0,
    )
    generator = torch.Generator().manual_seed(0)
    # Positives are ~12% of frames; unweighted cross-entropy is minimised by always
    # answering "safe", which makes balanced accuracy look like chance.  The weight
    # is the inverse frequency ratio, computed from the training split only.
    positives = int(train_labels.sum())
    negatives = len(train_labels) - positives
    pos_weight = torch.tensor(
        [1.0, (negatives / positives) if args.pos_weight == 0 and positives else args.pos_weight],
        device=device,
    )
    losses = []
    for _ in range(args.steps):
        index = torch.randint(0, len(train_labels), (min(args.batch, len(train_labels)),), generator=generator)
        logits, _v, _h = model.sequence(train_images[index].unsqueeze(1))
        loss = F.cross_entropy(logits[:, 0], train_labels[index], weight=pos_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    model.eval()
    with torch.no_grad():
        logits, _v, _h = model.sequence(held_images.unsqueeze(1))
        logits = logits[:, 0]
        predictions = logits.argmax(-1)
        held_loss = float(F.cross_entropy(logits, held_labels))
        recalls = []
        for label in (0, 1):
            mask = held_labels == label
            recalls.append(float((predictions[mask] == label).float().mean()))
    accuracy = float((predictions == held_labels).float().mean())
    majority = max(held_positive, len(held_labels) - held_positive) / len(held_labels)

    payload = {
        "schema": "v380-outcome-smoke/1",
        "role": "danger label is a property of the situation, not of the player's key habits",
        "dataset": str(dataset),
        "horizonFrames": args.horizon,
        "frames": {"train": len(train_index), "holdout": int(len(held_labels))},
        "positive": {
            "trainRate": round(positive_rate, 4),
            "holdoutRate": round(held_positive / len(held_labels), 4),
        },
        "loss": {"start": round(losses[0], 4), "end": round(losses[-1], 4), "holdout": round(held_loss, 4)},
        "holdout": {
            "accuracy": round(accuracy, 4),
            "balancedAccuracy": round(sum(recalls) / 2, 4),
            "majorityBaseline": round(majority, 4),
            "constantBalanced": 0.5,
        },
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "smallModel": bool(args.small),
        "verdict": {
            "balancedBeatsConstant": round(sum(recalls) / 2, 4) > 0.5 + 0.15,
        },
    }
    payload["verdict"]["passed"] = bool(
        payload["verdict"]["balancedBeatsConstant"] and losses[-1] < losses[0]
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "smoke.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out / "smoke.json"), **payload["verdict"],
                      "holdout": payload["holdout"], "positive": payload["positive"]}, indent=2))
    return 0 if payload["verdict"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
