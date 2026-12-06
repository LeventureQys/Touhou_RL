"""Decode step_frames against slots; read-only.

``labels.jsonl`` is opened with ``"r"``; nothing is created, modified or deleted,
no child process is spawned and no network is contacted.
"""

# ---------------------------------------------------------------------------
# Provenance (v4.3.0 W00, P1-07)
#   original path   : .tmp_v420_mask_probe.py   (repository root, scratch namespace)
#   original sha256 : 262fe55f7c8bd30816a7eae9b50293351b5d2d64fac0c1bb5510778eb11a738d
#   restored on     : 2026-11-15 (Asia/Shanghai)
#   reason          : V420_REVIEW.md P1-07 / v4.3.0 W00.  PREFLIGHT.md:101 and
#                     T01-contract-spec.md:23 cite ".tmp_v420_mask_probe.py" as the
#                     script behind "3300/3300 slot-0 masks equal, 3163/3300 slot-1",
#                     but a root-level ".tmp_*" payload is not part of the source
#                     tree, so a clone/sync cannot carry it.
#   original kept   : the original file was NOT deleted, moved or renamed; it is
#                     still at the repository root, byte-identical to the sha256
#                     above (see evidence/W00/W00_PROBE_RESTORE.md).
# Restoration changed only: (1) this docstring, (2) this block, (3) an argparse
# entry point, (4) the hardcoded absolute repository root on sys.path replaced by
# the root derived from this file (TOUHOU_RL_ROOT overrides it, fail-closed exit 2),
# (5) shard path parameterisation + fail-closed input check.
# No analysis line, no ordering and no printed label was changed.
# ---------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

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


sys.path.insert(0, str(_repo_root()))
from touhou_rl.v400.gym.actions import cand_to_mask  # noqa: E402


def _resolve_shard(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    return path if path.is_absolute() else _repo_root() / path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Decode step_frames against slots; read-only.")
    parser.add_argument("--shard", default=DEFAULT_SHARD,
                        help="S1 shard directory; a relative path is resolved against the "
                             "repository root (default: %(default)s)")
    args = parser.parse_args(argv)

    shard = _resolve_shard(args.shard)
    labels = shard / "labels.jsonl"
    if not labels.is_file():
        sys.stderr.write("error: not a readable S1 shard: %s is missing\n" % labels)
        return 2

    rows = []
    with open(labels, "r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))

    ok_slot0 = ok_slot1 = bad = 0
    samples = []
    for index, row in enumerate(rows):
        plan = row["chosen_plan"]
        slots = plan["slots"]
        sf = row["step_frames"]
        m0 = cand_to_mask(int(slots[0]), int(row["bomb"]))
        m1 = cand_to_mask(int(slots[1]), 0)
        if [sf[0], sf[1]] == [m0, m0]:
            ok_slot0 += 1
        if [sf[2], sf[3]] == [m1, m1]:
            ok_slot1 += 1
        if len(samples) < 3:
            samples.append((index, sf, m0, m1, slots[0], slots[1], plan["duration"]))
        if [sf[0], sf[1]] != [m0, m0] and [sf[2], sf[3]] != [m1, m1]:
            bad += 1

    print("rows:", len(rows))
    print("slot0 mask matches step_frames[0:2]:", ok_slot0)
    print("slot1 mask matches step_frames[2:4]:", ok_slot1)
    print("neither matched:", bad)
    for s in samples:
        print("sample:", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
