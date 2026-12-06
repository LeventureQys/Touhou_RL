"""Extract the v4.2.0 T02 reproduction expectation table from v4.1.0 dev-eval JSON.

Read-only: every input is opened with ``read_text`` and nothing is written.
The default inputs are the two v4.1.0 dev-eval payloads that
``Document/Update/Alpha/v4.2.0/evidence/PREFLIGHT/PREFLIGHT.md`` §4 read to build
the "history baseline" expectation table (seeds 1000/1001/1002).
"""

# ---------------------------------------------------------------------------
# Provenance (v4.3.0 W00, P1-07)
#   original path   : .tmp_v420_expected.py   (repository root, scratch namespace)
#   original sha256 : 6cea35c04e7ed7717009157d71dffe0af9bc2ec0a327b950888c9d8ab6718e4b
#   restored on     : 2026-11-15 (Asia/Shanghai)
#   reason          : V420_REVIEW.md P1-07 / v4.3.0 W00.  PREFLIGHT.md §4 cites
#                     ".tmp_v420_expected.py" as the script that extracted the
#                     expectation table, but a root-level ".tmp_*" payload is not
#                     part of the source tree, so a clone/sync cannot carry it.
#   original kept   : the original file was NOT deleted, moved or renamed; it is
#                     still at the repository root, byte-identical to the sha256
#                     above (see W00_SCRIPT_RESTORE.md).
# Restoration changed only four things: (1) this docstring, (2) this block,
# (3) an argparse entry point, (4) a missing input now exits 2 instead of 0.
# The printed lines are byte-identical to the original's (verified in
# W00_SCRIPT_RESTORE.md §5).  No logic, no ordering, no field set was changed.
# ---------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import pathlib

# The two v4.1.0 payloads, as the original script hardcoded them (repository
# relative, i.e. resolved against the current working directory).  They stay the
# defaults so the PREFLIGHT table can be regenerated with no arguments; both can
# be overridden on the command line.  Neither is a personal path.
DEFAULT_B0 = ".tmp_v410_wp04_eval_arms/B0_seed0_full.json"
DEFAULT_TWENTY_K = ".tmp_v410_wp05_train_beta05_20k/eval_dev20.json"

# Unchanged from the original: the three seeds PREFLIGHT.md §4 tabulates.
EXPECTED_SEEDS = {1000, 1001, 1002}


def extract(name: str, path: str) -> bool:
    """Print the expectation rows for one payload; ``True`` when it was read."""

    p = pathlib.Path(path)
    if not p.exists():
        print(name, "MISSING", path)
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    eps = d.get("episodes", [])
    print("==", name, p.name, "episodes:", len(eps), "checkpoint:", d.get("checkpoint"))
    want = set(EXPECTED_SEEDS)
    for e in eps:
        if e.get("seed") not in want:
            continue
        print(
            "  seed", e["seed"],
            "frames", e["frames"],
            "steps", e["steps"],
            "deaths", e["deaths"],
            "stop", e["stop_reason"],
            "score", e["score"],
            "act_sha", (e.get("action_sequence_sha256") or "")[:16],
            "in_sha", (e.get("policy_input_sha256") or "")[:16],
        )
    summ = d.get("arm_summary") or {}
    print("  summary: n", summ.get("n_episodes"), "clears", summ.get("clears"),
          "frames_mean", (summ.get("frames") or {}).get("mean"))
    return True


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract the v4.2.0 T02 expectation table (read-only).")
    parser.add_argument("--b0", default=DEFAULT_B0,
                        help="B0 20-dev eval JSON (default: %(default)s)")
    parser.add_argument("--twenty-k", dest="twenty_k", default=DEFAULT_TWENTY_K,
                        help="20k 20-dev eval JSON (default: %(default)s)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sources = (("B0", args.b0), ("20k", args.twenty_k))
    complete = True
    for name, path in sources:
        complete = extract(name, path) and complete
    if not complete:
        # The original exited 0 after printing "MISSING", which lets a restore
        # run look successful with zero expectation rows.  stdout is unchanged;
        # only the exit code is now fail-closed (2 = an input was not readable).
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
