"""Behaviour-cloning smoke on a REAL pixel dataset.

Loads ``dataset/frames.jsonl`` + ``labels.jsonl`` produced by
``v380_fence_probe.py --mode replay --save-dataset`` and trains the recurrent
actor's 18-way head with cross-entropy.

What this tests: real game pixels reach the model, gradients flow, and the loss on
a tiny set falls below chance.  What it does **not** test: generalisation, closed
loop, or anything about gameplay.  60 frames are enough to memorise and not enough
to conclude.

    python tools/rl/v380_bc_smoke.py --dataset <evidence>/replay-labelled-v5 --out <new-dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from touhou_rl.v380.perception import EncoderConfig  # noqa: E402
from touhou_rl.v380.policy import ActorConfig, RecurrentActor  # noqa: E402


def load_dataset(directory: Path) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    frames_path = directory / "dataset" / "frames.jsonl"
    labels_path = directory / "labels.jsonl"
    if not frames_path.is_file() or not labels_path.is_file():
        raise SystemExit(f"{directory} lacks dataset/frames.jsonl or labels.jsonl")
    frames = [json.loads(line) for line in frames_path.read_text(encoding="utf-8").splitlines()]
    labels = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines()]
    by_frame = {row["logicFrame"]: row for row in frames}
    images, targets, kept = [], [], []
    for row in labels:
        if row.get("candidate") is None:
            continue
        entry = by_frame.get(row["logicFrame"])
        if entry is None:
            continue
        array = np.load(directory / "dataset" / entry["file"])["pixels"]
        images.append(torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1))
        targets.append(int(row["candidate"]))
        kept.append(int(row["logicFrame"]))
    if not images:
        raise SystemExit("no labelled frames with pixels")
    return torch.stack(images), torch.tensor(targets, dtype=torch.long), kept


def context_tensor(targets: torch.Tensor) -> torch.Tensor:
    """One-hot of the *previous* action (18 candidates + BOS = 19 dims).

    Holding a direction for many frames is the normal way to play, so a single
    frame cannot tell the model what it is in the middle of.  Deployment knows its
    own previous action, so this input is legal at inference time.
    """
    n = len(targets)
    ctx = torch.zeros(n, 19)
    previous = 18
    for index, label in enumerate(targets.tolist()):
        ctx[index, previous] = 1.0
        previous = int(label)
    return ctx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-bc-smoke", description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--eval-dataset",
        default="",
        help="held-out dataset: trained on --dataset, evaluated on this one (the memorisation test)",
    )
    parser.add_argument(
        "--split-frame",
        type=int,
        default=0,
        help="split one dataset by logic frame: <N trains, >=N is held out",
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--shuffle-images",
        action="store_true",
        help="break the pixel/label pairing: if accuracy survives, the model never "
        "needed the pixels (stronger than the zero-image ablation)",
    )
    parser.add_argument(
        "--ablate-images",
        action="store_true",
        help="replace pixels with zeros: if accuracy survives, the model is using the "
        "previous action only (persistence shortcut) and not the screen",
    )
    parser.add_argument(
        "--context-previous-action",
        action="store_true",
        help="feed the previous action as an input channel (tests 'the target lacks time')",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="sample classes uniformly instead of by frequency",
    )
    parser.add_argument(
        "--stack-frames",
        type=int,
        default=1,
        help="concatenate this many consecutive frames as input channels, so motion "
        "is visible; deployment can do the same from its own history",
    )
    parser.add_argument(
        "--only-transitions",
        action="store_true",
        help="train only on frames where the action changed: the 93%% 'hold' frames "
        "otherwise dominate the loss and teach persistence",
    )
    args = parser.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"refusing to reuse {out}", file=sys.stderr)
        return 2
    dataset = Path(args.dataset)
    images, targets, frames = load_dataset(dataset)
    if args.stack_frames > 1:
        depth = int(args.stack_frames)
        padded = torch.cat([images[:1].repeat(depth - 1, 1, 1, 1), images])
        stacked = torch.stack([padded[index : index + depth] for index in range(len(images))])
        images = stacked.flatten(1, 2)
    if args.only_transitions:
        previous = torch.cat([torch.tensor([18]), targets[:-1]])
        keep_changes = targets != previous
        if int(keep_changes.sum()) < 10:
            raise SystemExit(
                f"only {int(keep_changes.sum())} transition frames: too few to train on"
            )
        images = images[keep_changes]
        targets = targets[keep_changes]
        frames = [frame for frame, keep in zip(frames, keep_changes.tolist()) if keep]
    if args.ablate_images:
        images = torch.zeros_like(images)
    if args.shuffle_images:
        order = torch.randperm(len(images), generator=torch.Generator().manual_seed(7))
        images = images[order]
    held = None
    if args.split_frame:
        keep = torch.tensor([frame < args.split_frame for frame in frames])
        held = (images[~keep], targets[~keep], [f for f, k in zip(frames, keep.tolist()) if not k])
        images, targets, frames = images[keep], targets[keep], [f for f, k in zip(frames, keep.tolist()) if k]
        if len(targets) == 0 or len(held[1]) == 0:
            raise SystemExit(f"split at {args.split_frame} leaves an empty side")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images_dev = images.to(device)
    targets_dev = targets.to(device)

    torch.manual_seed(0)
    use_context = bool(args.context_previous_action)
    context_dim = 19 if use_context else 0
    context_train = context_tensor(targets) if use_context else None
    model = RecurrentActor(
        ActorConfig(
            action_dim=18,
            encoder=EncoderConfig(
                in_channels=3 * max(1, int(args.stack_frames)),
                width=32,
                depth=3,
                pooled_dim=256,
            ),
            context_dim=context_dim,
            hidden_dim=256,
        )
    ).to(device)
    context_dev = None if context_train is None else context_train.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def evaluate() -> tuple[float, int]:
        model.eval()
        with torch.no_grad():
            logits, _values, _hidden = model.sequence(
                images_dev.unsqueeze(1),
                context=None if context_dev is None else context_dev.unsqueeze(1),
            )
            logits = logits[:, 0]
            loss = F.cross_entropy(logits, targets_dev)
            hits = int((logits.argmax(-1) == targets_dev).sum())
        model.train()
        return float(loss), hits

    before_loss, before_hits = evaluate()
    losses = []
    started = time.perf_counter()
    generator = torch.Generator().manual_seed(0)
    classes = torch.unique(targets)
    pools = [(targets == label).nonzero().flatten() for label in classes]
    for step in range(args.steps):
        if args.balanced:
            picks = []
            for slot in range(min(args.batch, len(targets))):
                class_index = int(torch.randint(0, len(classes), (1,), generator=generator))
                pool = pools[class_index]
                offset = int(torch.randint(0, len(pool), (1,), generator=generator))
                picks.append(int(pool[offset]))
            index = torch.tensor(picks, dtype=torch.long)
        else:
            index = torch.randint(0, len(targets), (min(args.batch, len(targets)),), generator=generator)
        batch_images = images_dev[index].unsqueeze(1)
        batch_targets = targets_dev[index]
        batch_context = None if context_dev is None else context_dev[index].unsqueeze(1)
        logits, _values, _hidden = model.sequence(batch_images, context=batch_context)
        loss = F.cross_entropy(logits[:, 0], batch_targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    after_loss, after_hits = evaluate()

    holdout = None
    if args.eval_dataset:
        held_images, held_targets, held_frames = load_dataset(Path(args.eval_dataset))
    elif held is not None:
        held_images, held_targets, held_frames = held
    else:
        held_images = held_targets = held_frames = None
    if held_images is not None and args.ablate_images:
        held_images = torch.zeros_like(held_images)
    if held_images is not None and args.shuffle_images:
        order = torch.randperm(len(held_images), generator=torch.Generator().manual_seed(11))
        held_images = held_images[order]
    if held_images is not None:
        held_images_dev = held_images.to(device)
        held_targets_dev = held_targets.to(device)
        held_context = (
            context_tensor(held_targets).to(device) if use_context else None
        )
        model.eval()
        with torch.no_grad():
            held_logits, _hv, _hh = model.sequence(
                held_images_dev.unsqueeze(1),
                context=None if held_context is None else held_context.unsqueeze(1),
            )
            held_logits = held_logits[:, 0]
            held_loss = float(F.cross_entropy(held_logits, held_targets_dev))
            held_hits = int((held_logits.argmax(-1) == held_targets_dev).sum())
        model.train()
        holdout = {
            "dataset": str(args.eval_dataset),
            "frames": len(held_frames),
            "firstFrame": held_frames[0],
            "lastFrame": held_frames[-1],
            "distinctTargets": len(set(held_targets.tolist())),
            "loss": round(held_loss, 4),
            "accuracy": round(held_hits / len(held_targets), 4),
        }
        # The trivial baseline: always predict the most common label.  A skewed
        # window can make a constant predictor look like a learner, which is how
        # this criterion has already fooled me twice.
        # All holdout metrics are computed on CPU: the label tensor is CPU and the
        # predictions are on whichever device the model ran on.
        predictions = held_logits.argmax(-1).detach().cpu()
        held_targets_cpu = held_targets.detach().cpu()
        counts = torch.bincount(held_targets_cpu, minlength=18)
        majority = int(counts.max())
        holdout["majorityBaseline"] = round(majority / len(held_targets), 4)
        holdout["majorityAction"] = int(counts.argmax())
        # Raw accuracy is dominated by whichever action the window happens to favour,
        # and the two windows have genuinely different behaviour mixes.  Balanced
        # accuracy (macro recall over the classes that actually occur) is the metric
        # that a constant predictor cannot game.
        predictions = held_logits.argmax(-1).detach().cpu()
        recalls = []
        for label in torch.unique(held_targets_cpu):
            mask = held_targets_cpu == label
            recalls.append(float((predictions[mask] == label).float().mean()))
        holdout["balancedAccuracy"] = round(sum(recalls) / len(recalls), 4)
        holdout["classes"] = len(recalls)
        holdout["constantBalancedAccuracy"] = round(1.0 / len(recalls), 4)
        # Frames where the action actually changed: the previous-action channel
        # cannot predict those by copying, so this subset is where a pixel-driven
        # model has to show up.
        previous = torch.cat(
            [torch.tensor([18], dtype=held_targets_cpu.dtype), held_targets_cpu[:-1]]
        )
        changed = held_targets_cpu != previous
        holdout["transitionFrames"] = int(changed.sum())
        if bool(changed.any()):
            holdout["transitionAccuracy"] = round(
                float((predictions[changed] == held_targets_cpu[changed]).float().mean()), 4
            )
            transition_recalls = []
            for label in torch.unique(held_targets_cpu[changed]):
                mask = changed & (held_targets_cpu == label)
                transition_recalls.append(
                    float((predictions[mask] == label).float().mean())
                )
            holdout["transitionBalancedAccuracy"] = round(
                sum(transition_recalls) / len(transition_recalls), 4
            )
            holdout["transitionClasses"] = len(transition_recalls)
        else:
            holdout["transitionAccuracy"] = None
            holdout["transitionBalancedAccuracy"] = None
            holdout["transitionClasses"] = 0
        holdout["meaningful"] = (
            holdout["frames"] >= 30 and holdout["distinctTargets"] >= 2
        )

    payload = {
        "schema": "v380-bc-smoke/1",
        "role": "plumbing check on real pixels: memorisation is expected, generalisation is not tested",
        "dataset": str(dataset),
        "device": device,
        "frames": len(frames),
        "firstFrame": frames[0],
        "lastFrame": frames[-1],
        "distinctTargets": len(set(targets.tolist())),
        "chance": round(1.0 / 18.0, 4),
        "steps": args.steps,
        "batch": args.batch,
        "learningRate": args.lr,
        "seconds": round(elapsed, 2),
        "lossStart": round(losses[0], 4),
        "lossEnd": round(losses[-1], 4),
        "evalLossBefore": round(before_loss, 4),
        "evalLossAfter": round(after_loss, 4),
        "accuracyBefore": round(before_hits / len(targets), 4),
        "accuracyAfter": round(after_hits / len(targets), 4),
        "holdout": holdout,
        "verdict": {
            "lossFell": losses[-1] < losses[0],
            "beatsChance": (after_hits / len(targets)) > (1.0 / 18.0),
            # A held-out window that only edges past chance by one or two frames is
            # memorisation, not transfer.  Twice chance is the smoke threshold; it
            # is a plumbing gate, not a capability claim.
            "holdoutBeatsChance": None
            if holdout is None
            else holdout["accuracy"] > (1.0 / 18.0),
            "holdoutTransfers": None
            if holdout is None
            else (
                holdout["balancedAccuracy"] >= 2.0 * holdout["constantBalancedAccuracy"]
                if holdout["meaningful"]
                else False
            ),
            "holdoutBalancedAccuracy": None
            if holdout is None
            else holdout["balancedAccuracy"],
            # Overall accuracy is dominated by "hold the previous action"; the
            # transition subset is the only place a reacting policy can show up.
            "transitionTransfers": None
            if holdout is None or holdout.get("transitionBalancedAccuracy") is None
            else (
                holdout["transitionBalancedAccuracy"]
                >= 2.0 * (1.0 / max(1, holdout["transitionClasses"]))
            ),
            "holdoutMeaningful": None if holdout is None else holdout["meaningful"],
        },
    }
    payload["verdict"]["ablateImages"] = bool(args.ablate_images)
    payload["verdict"]["passed"] = bool(
        payload["verdict"]["lossFell"]
        and payload["verdict"]["beatsChance"]
        and payload["verdict"]["holdoutTransfers"] is not False
        and payload["verdict"].get("transitionTransfers") is not False
        # A pixel-ablated run is a control: it can prove a shortcut exists, never
        # that the model learned anything from the screen.
        and not args.ablate_images
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "smoke.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out / "smoke.json"), **payload["verdict"],
                      "accuracyAfter": payload["accuracyAfter"],
                      "lossEnd": payload["lossEnd"]}, indent=2))
    return 0 if payload["verdict"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
