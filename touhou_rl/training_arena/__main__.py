"""Run, replay, inspect and benchmark the original arena without a game engine."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from .approach import APPROACH_FAMILIES, HORIZONS, ApproachTask
from .reference import Arena, geometry_action
from .scenarios import FAMILIES, TASKS, Event, Task, event_names, normalize_seed

SCHEMA = "touhou-rl-arena-trace/1"


def _fingerprint(arena: Arena) -> str:
    digest = hashlib.sha256()
    snap = arena.snapshot()["state"]
    for value in snap.values():
        dtype = "u1" if isinstance(value, np.ndarray) and value.dtype == np.uint8 else "<i4"
        digest.update(np.asarray(value, dtype=dtype).tobytes())
    return digest.hexdigest()


def _row(arena: Arena, action: int, result) -> dict:
    return {
        "action": action, "frame": arena.frame, "events": event_names(result.events),
        "reward": result.reward, "terminated": result.terminated, "truncated": result.truncated,
        "sha256": _fingerprint(arena),
    }


def _summary(arena: Arena) -> dict:
    return {
        "frame": arena.frame, "outcome": arena.outcome.name.lower(),
        "progress": arena.progress, "quota": arena.episode.quota,
    }


def _action(arena: Arena, policy: str, rng: np.random.Generator) -> int:
    return geometry_action(arena) if policy == "geometry" else int(rng.integers(18))


def rollout(seed: int, task: Task | ApproachTask, policy: str) -> dict:
    rng = np.random.default_rng(seed)
    arena = Arena()
    arena.reset(seed, task)
    trace = {"schema": SCHEMA, "task": {"name": task.name, **asdict(task)}, "seed": seed, "policy": policy,
             "initial_sha256": _fingerprint(arena), "decisions": []}
    while not arena.done:
        action = _action(arena, policy, rng)
        trace["decisions"].append(_row(arena, action, arena.step(action)))
    trace["result"] = _summary(arena)
    return trace


def replay(trace: dict) -> dict:
    if trace["schema"] != SCHEMA:
        raise ValueError("unsupported trace schema")
    arena = Arena()
    task = dict(trace["task"])
    arena.reset(trace["seed"], ApproachTask(**{k: v for k, v in task.items() if k != "name"})
                if task.get("name") == "approach" else Task(**task))
    if _fingerprint(arena) != trace["initial_sha256"]:
        raise ValueError("initial arena state differs")
    for step, expected in enumerate(trace["decisions"], 1):
        if arena.done:
            raise ValueError(f"unexpected decision {step} after episode end")
        action = expected["action"]
        if _row(arena, action, arena.step(action)) != expected:
            raise ValueError(f"trace mismatch at decision {step}")
    summary = _summary(arena)
    if not arena.done or summary != trace["result"]:
        raise ValueError("trace has an incomplete or different outcome")
    return {"verified_decisions": len(trace["decisions"]), **summary}


def evaluate(seeds, names, families, levels, policies) -> list[dict]:
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("supply at least one evaluation seed")
    results = []
    arena = Arena(pixels=False)
    for name, level, family, policy in product(names, levels, families, policies):
        task = Task(name, level, family)
        rows = []
        for seed in seeds:
            arena.reset(seed, task)
            rng = np.random.default_rng(seed)
            while not arena.done:
                arena.step(_action(arena, policy, rng))
            rows.append({"seed": seed, **_summary(arena)})
        successes = sum(row["outcome"] == Event.SUCCESS.name.lower() for row in rows)
        results.append({"task": asdict(task), "policy": policy, "episodes": len(rows),
                        "successes": successes, "success_rate": successes / len(rows),
                        "mean_frames": float(np.mean([row["frame"] for row in rows])), "rows": rows})
    return results


def preview(path: Path, seed: int, family: str, difficulty: int, frame: int):
    from PIL import Image, ImageDraw

    scale = 4
    margin, label = 14, 27
    palette = np.tile(np.arange(256, dtype=np.uint8)[:, None], (1, 3))
    palette[18], palette[35] = (12, 20, 35), (33, 49, 67)
    palette[92], palette[102], palette[228] = (120, 174, 255), (95, 108, 153), (110, 235, 160)
    palette[166], palette[255] = (255, 107, 98), (105, 237, 250)
    palette[135], palette[231], palette[200] = (93, 134, 183), (123, 230, 155), (234, 201, 110)
    panel_size = (64 * scale, (72 + 6) * scale)
    board = Image.new("RGB", (panel_size[0] * 2 + 3 * margin,
                              (panel_size[1] + label) * 2 + 3 * margin), (8, 13, 24))
    draw = ImageDraw.Draw(board)
    for i, name in enumerate(TASKS):
        arena = Arena()
        obs = arena.reset(seed, Task(name, difficulty, family))
        while arena.frame < frame and not arena.done:
            obs = arena.step(geometry_action(arena)).observation
        area = np.vstack((obs.play[-1], obs.hud[0]))
        panel = Image.fromarray(palette[area]).resize(panel_size, Image.Resampling.NEAREST)
        left = margin + i % 2 * (panel_size[0] + margin)
        top = margin + i // 2 * (panel_size[1] + label + margin)
        draw.text((left, top + 4), f"{name.upper()}    FRAME {arena.frame:03}", fill=(214, 226, 245))
        board.paste(panel, (left, top + label))
    with path.open("xb") as output:
        board.save(output, format="PNG")


def _positive(raw):
    number = int(raw)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _seed(raw):
    try:
        return normalize_seed(int(raw))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _write_json(file: Path, result) -> None:
    with file.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("rollout", help="run a seeded CPU episode and optionally record it")
    run.add_argument("--task", choices=TASKS, default="gate")
    run.add_argument("--family", choices=FAMILIES, default="train")
    run.add_argument("--level", choices=(1, 2, 3), type=int, default=1)
    run.add_argument("--seed", type=_seed, default=42)
    run.add_argument("--policy", choices=("random", "geometry"), default="geometry")
    run.add_argument("--frame-limit", type=_positive)
    run.add_argument("--trace", type=Path)
    approach = sub.add_parser("approach", help="run a continuous original stage up to first encounter")
    approach.add_argument("--family", choices=APPROACH_FAMILIES, default="train")
    approach.add_argument("--horizon", choices=HORIZONS, default="full")
    approach.add_argument("--level", choices=(1, 2, 3), type=int, default=1)
    approach.add_argument("--seed", type=_seed, default=42)
    approach.add_argument("--policy", choices=("random", "geometry"), default="geometry")
    approach.add_argument("--frame-limit", type=_positive)
    approach.add_argument("--trace", type=Path)
    check = sub.add_parser("replay", help="verify a saved trace step by step")
    check.add_argument("trace", type=Path)
    sample = sub.add_parser("evaluate", help="compare random and geometry on paired seeds")
    sample.add_argument("--task", choices=TASKS, nargs="+", default=TASKS)
    sample.add_argument("--family", choices=FAMILIES, nargs="+", default=FAMILIES)
    sample.add_argument("--level", choices=(1, 2, 3), type=int, nargs="+", default=(1, 2, 3))
    sample.add_argument("--policy", choices=("random", "geometry"), nargs="+",
                        default=("random", "geometry"))
    sample.add_argument("--seed", type=_seed, default=0)
    sample.add_argument("--episodes", type=_positive, default=4)
    sample.add_argument("--out", type=Path)
    shot = sub.add_parser("preview", help="save a four-scene PNG from live reference states")
    shot.add_argument("--seed", type=_seed, default=42)
    shot.add_argument("--level", choices=(1, 2, 3), type=int, default=1)
    shot.add_argument("--family", choices=FAMILIES, default="train")
    shot.add_argument("--frame", type=_positive, default=92)
    shot.add_argument("--out", type=Path, required=True)
    bench = sub.add_parser("bench", help="measure pure stepping or pixel learning throughput")
    bench.add_argument("--device", default="cpu")
    bench.add_argument("--phase", choices=("step", "train"), default="step")
    bench.add_argument("--batches", type=_positive, nargs="+", default=(128, 512, 2048))
    bench.add_argument("--steps", type=_positive, default=64)
    bench.add_argument("--rounds", type=_positive, default=2)
    bench.add_argument("--threads", type=_positive, default=1)
    bench.add_argument("--seed", type=_seed, default=0)
    bench.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command in ("rollout", "approach"):
            task = (ApproachTask(args.level, args.family, args.horizon, args.frame_limit)
                    if args.command == "approach" else Task(args.task, args.level, args.family, args.frame_limit))
            trace = rollout(args.seed, task, args.policy)
            if args.trace is not None:
                _write_json(args.trace, trace)
            result = trace["result"]
        elif args.command == "replay":
            result = replay(json.loads(args.trace.read_text(encoding="utf-8")))
        elif args.command == "evaluate":
            seeds = range(args.seed, args.seed + args.episodes)
            rows = evaluate(seeds, args.task, args.family, args.level, args.policy)
            if args.out:
                _write_json(args.out, rows)
            result = [{key: val for key, val in row.items() if key != "rows"} for row in rows]
        elif args.command == "preview":
            preview(args.out, args.seed, args.family, args.level, args.frame)
            result = {"path": str(args.out.resolve())}
        else:
            import torch

            from .benchmark import run_benchmark

            torch.set_num_threads(args.threads)
            result = [
                run_benchmark(batch=batch, steps=args.steps, rounds=args.rounds, device=args.device,
                              phase=args.phase, seed=args.seed)
                for batch in args.batches
            ]
            if args.out:
                _write_json(args.out, result)
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        parser.exit(2, f"arena: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
