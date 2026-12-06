"""v3.8.0 model smoke: parameters, inference step time, BPTT memory.

Answers one engineering question before any training is planned -- does the
spatial-temporal actor fit and run at 384x448 on this GPU?  It makes **no**
capability claim: a fast forward pass says nothing about learning.

    python tools/rl/v380_model_smoke.py --out Document/Update/Alpha/v3.8.0/evidence/model-smoke-v1
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from touhou_rl.v380.perception import EncoderConfig  # noqa: E402
from touhou_rl.v380.policy import ActorConfig, RecurrentActor  # noqa: E402

PLAYFIELD = (448, 384)  # (H, W): native TH08 playfield


def build(device: str) -> RecurrentActor:
    config = ActorConfig(
        action_dim=18,
        encoder=EncoderConfig(width=32, depth=3, pooled_dim=256),
        context_dim=32,
        hidden_dim=512,
    )
    model = RecurrentActor(config).to(device)
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-model-smoke", description=__doc__)
    parser.add_argument(
        "--out",
        default="Document/Update/Alpha/v3.8.0/evidence/model-smoke-v1",
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--time", type=int, default=16)
    parser.add_argument(
        "--no-plain",
        action="store_true",
        help="skip the non-checkpointed pass (it dominates memory at larger batches)",
    )
    args = parser.parse_args(argv)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        print(f"refusing to overwrite {out}; choose a new --out", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(device)
    parameters = sum(item.numel() for item in model.parameters())

    # 1) single-decision inference (what deployment pays per 2 logical frames)
    images = torch.rand(1, 3, *PLAYFIELD, device=device)
    hidden = model.initial_hidden(1, (PLAYFIELD[0] // 4, PLAYFIELD[1] // 4))
    timings: list[float] = []
    with torch.no_grad():
        for _ in range(3):
            model.forward_step(images, hidden)
        if device == "cuda":
            torch.cuda.synchronize()
        for _ in range(args.steps):
            start = time.perf_counter()
            model.forward_step(images, hidden)
            if device == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000.0)

    report: dict = {
        "schema": "v380-model-smoke/1",
        "role": "engineering smoke only; no capability claim",
        "device": device,
        "torch": torch.__version__,
        "playfield": {"height": PLAYFIELD[0], "width": PLAYFIELD[1]},
        "parameters": parameters,
        "inference": {
            "batch": 1,
            "steps": len(timings),
            "msMedian": round(statistics.median(timings), 3),
            "msP95": round(sorted(timings)[int(0.95 * (len(timings) - 1))], 3),
            "budgetMs": 1000.0 / 30.0,  # one decision every 2 logical frames
        },
        "bptt": {},
    }

    # 2) one training step: B sequences of T decisions, forward + backward
    modes = (("checkpointed", True),) if args.no_plain else (("plain", False), ("checkpointed", True))
    for label, use_checkpoint in modes:
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        batch, steps = max(1, args.batch), max(2, args.time)
        sequence = torch.rand(batch, steps, 3, *PLAYFIELD, device=device)
        model.train()
        started = time.perf_counter()
        logits, values, _ = model.sequence(sequence, checkpoint=use_checkpoint)
        loss = logits.mean() + values.mean()
        loss.backward()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        report["bptt"][label] = {
            "batch": batch,
            "time": steps,
            "seconds": round(elapsed, 4),
            "peakMemoryMiB": (
                round(torch.cuda.max_memory_allocated() / 2**20, 1)
                if device == "cuda"
                else None
            ),
            "ok": True,
        }

    out.mkdir(parents=True, exist_ok=False)
    destination = out / "smoke.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
