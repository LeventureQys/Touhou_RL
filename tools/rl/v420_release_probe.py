"""Inspect the 137 rows where slot1 mask != step_frames[2:4] (read-only).

``labels.jsonl`` is opened with ``"r"``; nothing is created, modified or deleted,
no child process is spawned and no network is contacted.
"""

# ---------------------------------------------------------------------------
# Provenance (v4.3.0 W00, P1-07)
#   original path   : .tmp_v420_release_probe.py   (repository root, scratch namespace)
#   original sha256 : 8239b6773e5dfec0908bd72aff6c7d0f7ecefa822452b3def09dbe9789de391b
#   restored on     : 2026-11-15 (Asia/Shanghai)
#   reason          : V420_REVIEW.md P1-07 / v4.3.0 W00.  PREFLIGHT.md:101 and
#                     T01-contract-spec.md:24 cite ".tmp_v420_release_probe.py" as the
#                     script behind "all 137 mismatches are shoot_release on the 4th
#                     frame", but a root-level ".tmp_*" payload is not part of the
#                     source tree, so a clone/sync cannot carry it.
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
from touhou_rl.v400.gym.actions import cand_to_mask, mask_to_cand  # noqa: E402


def _resolve_shard(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    return path if path.is_absolute() else _repo_root() / path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the rows where slot1 mask != step_frames[2:4] (read-only).")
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

    bad = []
    for index, row in enumerate(rows):
        plan = row["chosen_plan"]
        slots = plan["slots"]
        sf = row["step_frames"]
        m1 = cand_to_mask(int(slots[1]), 0)
        if [sf[2], sf[3]] != [m1, m1]:
            bad.append(index)

    print("mismatch rows:", len(bad))
    print("shoot_release True rows:", sum(1 for r in rows if r["shoot_release"]))
    print("all mismatch rows have shoot_release:", all(rows[i]["shoot_release"] for i in bad))

    for index in bad[:4]:
        row = rows[index]
        print("--- row", index, "decision_frame", row["decision_frame"],
              "slots0/1", row["chosen_plan"]["slots"][0], row["chosen_plan"]["slots"][1],
              "step_frames", row["step_frames"], "shoot_release", row["shoot_release"],
              "flags", row["frame_event_flags"],
              "prev decision_frame", rows[index - 1]["decision_frame"] if index else None,
              "prev step_frames", rows[index - 1]["step_frames"] if index else None)
        try:
            print("   decode slot1 cand:", mask_to_cand(cand_to_mask(int(row['chosen_plan']['slots'][1]), 0)))
        except ValueError as exc:
            print("   decode failed:", exc)

    # distribution of mismatch position: first or second sub-frame
    pos = {"first_only": 0, "second_only": 0, "both": 0}
    for index in bad:
        row = rows[index]
        sf = row["step_frames"]
        m1 = cand_to_mask(int(row["chosen_plan"]["slots"][1]), 0)
        a = sf[2] != m1
        b = sf[3] != m1
        pos["both" if a and b else ("first_only" if a else "second_only")] += 1
    print("mismatch position:", pos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
