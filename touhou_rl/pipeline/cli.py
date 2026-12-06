"""Command line for the three pipeline stages.

    python -m touhou_rl.pipeline collect --modality vision --replay ... --out ...
    python -m touhou_rl.pipeline collect --frame-proof exact --exact-config ... --out ...
    python -m touhou_rl.pipeline process --raw ... [--out ...]
    python -m touhou_rl.pipeline train   --manifest ... --model vision --out ...
    python -m touhou_rl.pipeline inspect --manifest ...      # what did I actually build?
    python -m touhou_rl.pipeline inspect --raw ... --deep    # re-hash an unprocessed capture

Each subcommand prints its report as JSON, so a shell pipeline can chain them and
a report can quote real numbers instead of remembered ones.

Exit codes follow the v3.7.5 contract (``01-统一契约与验收协议.md`` §5): ``0``
success, ``2`` invalid input/contract or a failed audit, ``3`` a missing external
dependency (the game build), ``1`` an unclassified runtime failure.  Two existing
behaviours changed for WP1 and are covered by regression tests: ``inspect`` now
returns 2 when verification fails (it used to return 0 with ``verified: false``),
and structured errors that used to escape as a traceback now return 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _collect(args: argparse.Namespace) -> dict:
    from .collect import CollectSpec, run_collect

    spec = CollectSpec(
        modality=args.modality,
        out_dir=Path(args.out),
        source=args.source,
        replay=Path(args.replay) if args.replay else None,
        every=args.every,
        stage=args.stage,
        episodes=args.episodes,
        max_seconds=args.max_seconds,
        difficulty=args.difficulty,
        team=args.team,
        tag=args.tag,
        overwrite=args.overwrite,
        frame_proof=args.frame_proof,
        exact_config=Path(args.exact_config) if args.exact_config else None,
        trial=args.trial,
        extra=(
            {"epsilon": args.epsilon} if args.source == "teacher" and args.modality == "privileged" else
            {
                "checkpoint": args.checkpoint,
                "frameskip": args.frameskip,
                "max_steps": args.max_steps,
                "seed": args.seed,
                "device": args.device,
                "practice_stage": args.practice_stage if args.practice_stage >= 0 else None,
                "run_dir": args.run_dir,
            } if args.source == "teacher" and args.modality == "vision" else {}
        ),
    )
    return run_collect(spec)


def _process(args: argparse.Namespace) -> dict:
    from .process import ProcessSpec, run_process

    spec = ProcessSpec(
        raw_dir=Path(args.raw),
        out_dir=Path(args.out) if args.out else None,
        modality=args.modality or None,
        compute_teacher=not args.no_teacher,
        seed=args.seed,
        val_fraction=args.val_fraction,
        min_frames=args.min_frames,
        require_exact=args.require_exact,
        deep_proof=args.deep_proof,
    )
    return run_process(spec)


def _train(args: argparse.Namespace) -> dict:
    from .train import TrainSpec, run_train

    spec = TrainSpec(
        manifest=Path(args.manifest),
        out_dir=Path(args.out),
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        depth=args.depth,
        width=args.width,
        trunk_hidden=args.trunk_hidden,
        vision_stage=args.vision_stage,
        init_from=Path(args.init_from) if args.init_from else None,
        max_batches_per_epoch=args.max_batches_per_epoch,
    )
    return run_train(spec)


def _inspect(args: argparse.Namespace) -> dict:
    from .manifest import DatasetManifest

    if args.raw:
        from ..exact_audit import audit_exact_dataset, load_proof_manifest

        raw = Path(args.raw)
        proof, proof_path = load_proof_manifest(raw)
        payload = {
            "raw": str(raw),
            "proof_manifest": str(proof_path) if proof is not None else None,
            "declared_frame_proof": (proof or {}).get("frameProof"),
            "deep": bool(args.deep),
        }
        try:
            payload["proof"] = audit_exact_dataset(raw, deep=args.deep)
            payload["verified"] = True
        except Exception as exc:  # report, do not raise: inspect is a diagnostic
            payload["verified"] = False
            payload["verification_error"] = f"{type(exc).__name__}: {exc}"
        return payload

    manifest = DatasetManifest.load(Path(args.manifest))
    payload = manifest.summary()
    try:
        train, val = manifest.verify(Path(manifest.root), deep=args.deep)
        payload["verified"] = True
        payload["verified_split"] = {"train": len(train), "val": len(val)}
    except Exception as exc:  # report, do not raise: inspect is a diagnostic
        payload["verified"] = False
        payload["verification_error"] = f"{type(exc).__name__}: {exc}"
    if args.deep and manifest.proof:
        from ..exact_audit import audit_exact_dataset

        try:
            payload["deep_proof"] = audit_exact_dataset(Path(manifest.root), deep=True)
        except Exception as exc:
            payload["verified"] = False
            payload["deep_proof_error"] = f"{type(exc).__name__}: {exc}"
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="touhou_rl.pipeline", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="stage 1: game -> raw shards")
    collect.add_argument("--modality", default="vision", choices=["privileged", "vision"])
    collect.add_argument("--source", default="replay", choices=["replay", "teacher"])
    collect.add_argument("--replay", default="")
    collect.add_argument("--out", required=True)
    collect.add_argument("--every", type=int, default=2, help="vision: record every N-th frame")
    collect.add_argument("--stage", type=int, default=-1, help="replay stage index (-1 = auto)")
    collect.add_argument("--episodes", type=int, default=4, help="teacher source: episodes")
    collect.add_argument("--max-seconds", type=float, default=600.0)
    collect.add_argument("--difficulty", default="lunatic")
    collect.add_argument("--team", type=int, default=0)
    collect.add_argument("--tag", default="collect")
    collect.add_argument("--epsilon", type=float, default=0.05, help="teacher source: perturbation")
    collect.add_argument("--checkpoint", default="", help="teacher+vision: frozen v3-st student checkpoint")
    collect.add_argument("--frameskip", type=int, default=2)
    collect.add_argument("--max-steps", type=int, default=12000)
    collect.add_argument("--seed", type=int, default=11)
    collect.add_argument("--device", default="cuda")
    collect.add_argument("--practice-stage", type=int, default=-1)
    collect.add_argument("--run-dir", default="")
    collect.add_argument("--overwrite", action="store_true")
    collect.add_argument(
        "--frame-proof",
        default="alignment_unknown",
        choices=["alignment_unknown", "exact"],
        help="exact = frame-fence proven frames (needs --exact-config; replay+privileged only)",
    )
    collect.add_argument(
        "--exact-config",
        default="",
        help="v375-exact-capture/1 config describing the fence build, address table, hold and limits",
    )
    collect.add_argument(
        "--trial",
        dest="trial",
        action="store_true",
        default=None,
        help="trial capture (teacher labels stay disabled in process); default: the exact config decides",
    )
    collect.add_argument(
        "--no-trial",
        dest="trial",
        action="store_false",
        help="force a non-trial capture even when the exact config says trial",
    )
    collect.set_defaults(func=_collect)

    process = sub.add_parser("process", help="stage 2: validate, label, manifest")
    process.add_argument("--raw", required=True)
    process.add_argument("--out", default="")
    process.add_argument("--modality", default="", choices=["", "privileged", "vision"])
    process.add_argument("--no-teacher", action="store_true", help="do not compute teacher values")
    process.add_argument("--seed", type=int, default=7)
    process.add_argument("--val-fraction", type=float, default=0.1)
    process.add_argument("--min-frames", type=int, default=64)
    process.add_argument(
        "--require-exact",
        action="store_true",
        help="refuse a dataset without a verified exact frame-proof manifest",
    )
    process.add_argument(
        "--deep-proof",
        action="store_true",
        help="re-hash every proof artifact (PNG bytes, pixel content, build identity)",
    )
    process.set_defaults(func=_process)

    train = sub.add_parser("train", help="stage 3: manifest -> checkpoint + metrics")
    train.add_argument("--manifest", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--model", default="vision", choices=["privileged_bc", "privileged_value", "vision"])
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--device", default="cuda")
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--depth", type=int, default=3)
    train.add_argument("--width", type=int, default=32)
    train.add_argument("--trunk-hidden", type=int, default=256)
    train.add_argument("--vision-stage", default="both", choices=["state", "policy", "both"])
    train.add_argument("--init-from", default="")
    train.add_argument("--max-batches-per-epoch", type=int, default=0)
    train.set_defaults(func=_train)

    inspect = sub.add_parser("inspect", help="diagnostic: does the manifest still match the data?")
    inspect_target = inspect.add_mutually_exclusive_group(required=True)
    inspect_target.add_argument("--manifest", default="")
    inspect_target.add_argument(
        "--raw",
        default="",
        help="audit an unprocessed capture directory against its frame-proof manifest",
    )
    inspect.add_argument("--deep", action="store_true", help="re-hash every shard and proof artifact")
    inspect.set_defaults(func=_inspect)
    return parser


def _structured_error(exc: BaseException, exit_code: int) -> int:
    payload = {
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "exit_code": int(exit_code),
        }
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stderr)
    return int(exit_code)


def main(argv: list[str] | None = None) -> int:
    from .manifest import ManifestError

    args = build_parser().parse_args(argv)
    try:
        result = args.func(args)
    except ManifestError as exc:  # invalid data / failed audit
        return _structured_error(exc, 2)
    except (ValueError, FileExistsError, KeyError) as exc:  # argument/contract violation
        return _structured_error(exc, 2)
    except RuntimeError as exc:
        # Preflight/capture errors carry their WP0 exit code.  Imported lazily so
        # this module never pulls touhou_rl.spec in before the address table is
        # configured (that would defeat the deferred-import design).
        exit_code = getattr(exc, "exit_code", None)
        if exit_code is None:
            raise
        return _structured_error(exc, int(exit_code))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if isinstance(result, dict) and result.get("verified") is False:
        # WP1.5: a failed verification is a non-zero result.  Compatibility note:
        # ``inspect`` used to return 0 with "verified": false in the payload.
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
