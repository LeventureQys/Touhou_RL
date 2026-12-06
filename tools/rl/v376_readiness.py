"""Read-only v3.7.6 exact raw readiness inventory (never launches a game)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.tactical_readiness import assess_readiness, write_readiness


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="One exact raw capture directory (read only)")
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing paths are refused")
    parser.add_argument("--deep", action="store_true", help="Rehash pixels/build via upstream exact audit")
    parser.add_argument("--require-training", action="store_true", help="Exit 2 unless real training is ready (currently unsupported)")
    args = parser.parse_args(argv)
    try:
        report = assess_readiness(args.raw, deep=args.deep)
        output = write_readiness(report, args.out)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"report": str(output), "capture_ready": report["capture_ready"],
                      "real_training_ready": report["real_training_ready"]}, ensure_ascii=False))
    return 2 if args.require_training and not report["real_training_ready"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
