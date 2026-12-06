"""Verify act_hist composition against committed per-row actions (read-only).

``labels.jsonl`` is opened with ``"r"`` and ``act_hist.npy`` is loaded with
``np.load`` (mode "r"); nothing is created, modified or deleted, no child
process is spawned and no network is contacted.
"""

# ---------------------------------------------------------------------------
# Provenance (v4.3.0 W00, P1-07)
#   original path   : .tmp_v420_hist_probe.py   (repository root, scratch namespace)
#   original sha256 : 81820648ee00f1dc51c33f5915457ad40e08bcb38437042a2b9a8ec89796329f
#   restored on     : 2026-11-15 (Asia/Shanghai)
#   reason          : V420_REVIEW.md P1-07 / v4.3.0 W00.  PREFLIGHT.md:101 and
#                     T01-contract-spec.md:25,:29 cite ".tmp_v420_hist_probe.py" as
#                     the script behind the "act_hist = last 8 first_actions" and
#                     "bomb all zero" rows, but a root-level ".tmp_*" payload is not
#                     part of the source tree, so a clone/sync cannot carry it.
#   original kept   : the original file was NOT deleted, moved or renamed; it is
#                     still at the repository root, byte-identical to the sha256
#                     above (see evidence/W00/W00_PROBE_RESTORE.md).
# Restoration changed only: (1) this docstring, (2) this block, (3) an argparse
# entry point, (4) shard path parameterisation + fail-closed input check.
# No analysis line, no ordering and no printed label was changed.
# ---------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

# Unchanged from the original (repository relative).  A relative --shard is
# resolved against the repository root, so the documented invocation from the
# repository root behaves exactly as before.
DEFAULT_SHARD = ".tmp_v410_s1c/d1/shards/d1-s0d1-n3300-seed10-shard"


def _repo_root() -> pathlib.Path:
    """Repository root: ``TOUHOU_RL_ROOT`` if set, else two levels above this file."""

    override = os.environ.get("TOUHOU_RL_ROOT", "").strip()
    root = pathlib.Path(override) if override else pathlib.Path(__file__).resolve().parents[2]
    if not (root / "touhou_rl" / "v400" / "gym" / "actions.py").is_file():
        sys.stderr.write(
            "error: %s is not a Touhou_RL checkout (touhou_rl/v400/gym/actions.py "
            "missing); set TOUHOU_RL_ROOT to the repository root\n" % root)
        raise SystemExit(2)
    return root


def _resolve_shard(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    return path if path.is_absolute() else _repo_root() / path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify act_hist composition against committed per-row actions (read-only).")
    parser.add_argument("--shard", default=DEFAULT_SHARD,
                        help="S1 shard directory; a relative path is resolved against the "
                             "repository root (default: %(default)s)")
    args = parser.parse_args(argv)

    shard = _resolve_shard(args.shard)
    labels = shard / "labels.jsonl"
    hist_path = shard / "obs" / "act_hist.npy"
    for needed in (labels, hist_path):
        if not needed.is_file():
            sys.stderr.write("error: not a readable S1 shard: %s is missing\n" % needed)
            return 2

    rows = []
    with open(labels, "r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))

    hist = np.load(hist_path)
    print("act_hist shape:", hist.shape, hist.dtype)
    first = np.array([r["chosen_plan"]["first_action"] for r in rows], dtype=np.int64)

    # Hypothesis A: history[r][k] one-hot of first[r-8+k]
    def onehot(a):
        out = np.zeros((8, 18), dtype=np.uint8)
        for k, v in enumerate(a):
            out[k, int(v)] = 1
        return out

    mismatchA = 0
    first_bad_A = None
    for r in range(len(rows)):
        past = [first[max(0, r - 8 + k)] if r - 8 + k >= 0 else None for k in range(8)]
        # rows with padding: zeros at the front
        got = hist[r]
        exp = np.zeros((8, 18), dtype=np.uint8)
        filled = [(k, v) for k, v in enumerate(past) if v is not None and r - 8 + k >= 0]
        # oldest-first with zero padding at the front
        for pos, (k, v) in enumerate(filled):
            start = 8 - len(filled)
            exp[start + pos, int(v)] = 1
        if not np.array_equal(got, exp):
            mismatchA += 1
            if first_bad_A is None:
                first_bad_A = r
    print("hypothesis A (last 8 first_actions, front-padded) mismatches:", mismatchA, "first:", first_bad_A)

    if first_bad_A is not None:
        r = first_bad_A
        print("row", r, "got nonzero rows:", [int(x) for x in got.sum(axis=1)])
        print("expected nonzero rows:", [int(x) for x in exp.sum(axis=1)])
        print("got argmax:", [int(np.argmax(row)) if row.sum() else -1 for row in got])
        print("first_action window r-9..r:", [int(first[i]) for i in range(max(0, r - 9), r + 1)])

    # duration information: does the collector's second frame pair ever differ?
    dur = np.array([r["chosen_plan"]["duration"] for r in rows], dtype=np.int64)
    slots = [r["chosen_plan"]["slots"] for r in rows]
    print("rows with duration>=2:", int((dur >= 2).sum()))
    print("all slots[1]==slots[0] when duration>=2:",
          all(s[1] == s[0] for s in slots))
    print("label step_frames values:", {tuple(r["step_frames"]) for r in rows})
    print("shoot_release True count:", sum(1 for r in rows if r["shoot_release"]))
    print("bomb nonzero:", sum(1 for r in rows if r["bomb"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
