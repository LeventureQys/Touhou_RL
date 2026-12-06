#!/usr/bin/env python3
"""v4.1.0 WP01.1b: real-engine consistency slice (seeds x resets x frames).

Runs a short, read-only determinism slice against an existing ``th08-modern``
build inside WSL.  It starts one engine process per (seed, reset), enters the
same stage with the same :class:`StageStart`, advances a fixed number of raw
frames through ``Th08Env.advance`` and records the engine's own 25-field hash
for every frame.  Repetitions of one seed must agree frame by frame.

It never trains, never records a dataset, never writes into
``touhou_rl/v400`` and never touches the v4.0.0 evidence.  The comparison
logic lives in :mod:`touhou_rl.v410.runtime`.

Examples
--------
Short smoke (WSL)::

    cd /mnt/d/WorkShop/Touhou_RL
    xvfb-run -a /root/v400-venv/bin/python tools/rl/v410_consistency.py \
        --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern \
        --data-dir /root/v400-data/game \
        --seeds 1 --resets 1 --frames 20 --role shadow --out /tmp/v410_cons_smoke.json

30 minute stability run::

    xvfb-run -a /root/v400-venv/bin/python tools/rl/v410_consistency.py \
        --engine ... --data-dir ... --minutes 30 --role shadow \
        --out /tmp/v410_cons_stability.json

Exit codes: ``0`` pass, ``1`` consistency failure, ``2`` unusable arguments
(missing engine/data dir, pixel check without ``--role env``, ...).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v410.runtime import (  # noqa: E402  (path bootstrap first)
    ConsistencyError,
    PATTERNS,
    ROLES,
    report_exit_code,
    run_consistency,
)


def parse_seeds(text: str) -> list[int]:
    """``"1,2,3"`` -> ``[1, 2, 3]`` (whitespace tolerated, order preserved)."""

    values: list[int] = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            values.append(int(chunk))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"not an integer: {chunk!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError("no seed given")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v410_consistency",
        description="WP01.1b real-engine determinism slice (no training, no data capture)",
    )
    parser.add_argument("--engine", required=True,
                        help="path to the th08-modern harness binary")
    parser.add_argument("--data-dir", required=True,
                        help="game data directory handed to the engine")
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("1,2,3"),
                        help="comma separated stage seeds (default: 1,2,3)")
    parser.add_argument("--resets", type=int, default=3,
                        help="repetitions per seed (default: 3)")
    parser.add_argument("--frames", type=int, default=1000,
                        help="raw engine frames per repetition (default: 1000)")
    parser.add_argument("--role", choices=ROLES, default="shadow",
                        help="engine role: shadow (null device) or env (renders)")
    parser.add_argument("--pattern", choices=PATTERNS, default="idle",
                        help="input pattern: idle (mask 0) or cycle "
                             "(cand_to_mask((frame//2)%%18, 0))")
    parser.add_argument("--out", default=None,
                        help="write the report JSON here (default: stdout)")
    parser.add_argument("--minutes", type=float, default=0.0,
                        help="0 = fixed frame count; >0 = wall-clock stability mode")
    parser.add_argument("--pixel-check", action="store_true",
                        help="every 25 frames read pixels and hash encode_planes_v3 "
                             "(requires --role env)")
    parser.add_argument("--stage", type=int, default=0, help="stage index 0..8 (default 0)")
    parser.add_argument("--difficulty", default="normal",
                        help="easy|normal|hard|lunatic (default normal)")
    parser.add_argument("--team", type=int, default=0, help="team 0..11 (default 0)")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress per-repetition progress lines on stderr")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def log(message: str) -> None:
        print(f"[v410c] {message}", file=sys.stderr, flush=True)

    try:
        report = run_consistency(
            engine=args.engine,
            data_dir=args.data_dir,
            seeds=args.seeds,
            resets=args.resets,
            frames=args.frames,
            role=args.role,
            pattern=args.pattern,
            pixel_check=args.pixel_check,
            minutes=args.minutes,
            out=args.out,
            stage=args.stage,
            difficulty=args.difficulty,
            team=args.team,
            log=None if args.quiet else log,
        )
    except ConsistencyError as exc:
        print(f"v410_consistency: {exc}", file=sys.stderr)
        return 2

    if args.out is None:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        summary = {
            "out": str(Path(args.out)),
            "status": report["status"],
            "mode": report["mode"],
            "engine_sha256": report["engine"]["sha256"],
            "seeds": [
                {
                    "seed": item["seed"],
                    "resets": len(item["resets"]),
                    "frames": item["frames"],
                    "mismatch_count": item["mismatch_count"],
                    "identical": item["identical"],
                    "sequence_sha256": item["sequence_sha256"],
                }
                for item in report["seeds"]
            ],
            "totals": report["totals"],
        }
        print(json.dumps(summary, ensure_ascii=False))
    return report_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
