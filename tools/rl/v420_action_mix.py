"""Read-only comparison of per-checkpoint action distributions from the T04 dev eval."""

# ---------------------------------------------------------------------------
# Provenance (v4.3.0 W00, P1-07)
#   original path   : .tmp_v420_action_mix.py   (repository root, scratch namespace)
#   original sha256 : f3b2f0359cbf51b40fdd14146e9209b5921bb8fe3e0c678e83c468537a6b7382
#   restored on     : 2026-11-15 (Asia/Shanghai)
#   reason          : V420_REVIEW.md P1-07 / v4.3.0 W00.  T04 ACTION_MIX.md §1
#                     cites ".tmp_v420_action_mix.py" as the script that produced
#                     its 18-action distribution table, but a root-level ".tmp_*"
#                     payload is not part of the source tree, so a clone/sync
#                     cannot carry it.
#   original kept   : the original file was NOT deleted, moved or renamed; it is
#                     still at the repository root, byte-identical to the sha256
#                     above (see W00_SCRIPT_RESTORE.md).
# Restoration changed only four things: (1) this block, (2) an argparse entry
# point, (3) the eval directory moved from the module global ``BASE`` to a
# ``base`` parameter of ``collect`` (same default value), (4) a base directory
# that yields no histogram at all now exits 2 instead of 0.  The printed lines
# and the aggregation arithmetic are unchanged (byte-identical stdout verified
# in W00_SCRIPT_RESTORE.md §5).  No filter, order or letter set was changed.
# ---------------------------------------------------------------------------

import argparse
import json
import pathlib

# Unchanged from the original: T04 dev-eval payloads live here (repository
# relative, i.e. resolved against the current working directory).  It stays the
# default so the ACTION_MIX table can be regenerated with no arguments, and it
# can be overridden with --base.  It is not a personal path.
DEFAULT_BASE = ".tmp_v420_data/T04/eval"

LETTERS = [
    "idle", "N", "NE", "E", "SE", "S", "SW", "W", "NW",
    "focus-idle", "focus-N", "focus-NE", "focus-E", "focus-SE",
    "focus-S", "focus-SW", "focus-W", "focus-NW",
]


def collect(base, tag, ruler):
    hists = []
    for f in sorted(pathlib.Path(base).glob(f"{tag}-{ruler}-s*.json")):
        if "driver" in f.name or "partial" in f.name:
            continue
        payload = json.loads(f.read_text(encoding="utf-8"))
        for ep in payload.get("episodes", []):
            hist = (ep.get("actions") or {}).get("histogram")
            if hist:
                hists.append(hist)
    if not hists:
        return None
    total = [sum(col) for col in zip(*hists)]
    n = sum(total)
    return total, n, len(hists)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only per-checkpoint action-mix comparison (T04 dev eval).")
    parser.add_argument("--base", default=DEFAULT_BASE,
                        help="directory holding <tag>-<ruler>-s*.json (default: %(default)s)")
    args = parser.parse_args(argv)
    base = pathlib.Path(args.base)
    if not base.is_dir():
        # No guessing, no silent "no data" for every arm: an unreadable eval
        # directory is an error (argparse exits 2).
        parser.error(f"--base is not a directory: {base}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    base = args.base
    aggregated = 0
    for ruler in ("diag", "s1n"):
        print(f"=== {ruler} ===")
        for tag in ("B0", "20k", "A0", "A0v"):
            got = collect(base, tag, ruler)
            if got is None:
                print(f"  {tag}: no data")
                continue
            aggregated += 1
            total, n, eps = got
            shares = [c / n for c in total]
            top = sorted(range(18), key=lambda i: -shares[i])[:4]
            print(
                f"  {tag}: episodes={eps} decisions={n} "
                f"idle={shares[0]:.4f} focus-idle={shares[9]:.4f} "
                f"unique_used={sum(1 for s in shares if s > 0)} "
                f"top4={[(LETTERS[i], round(shares[i], 4)) for i in top]}"
            )
    if not aggregated:
        # The original exited 0 after printing "no data" eight times, which lets
        # a restore run look successful with zero aggregated episodes.  stdout is
        # unchanged; only the exit code is now fail-closed.
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
