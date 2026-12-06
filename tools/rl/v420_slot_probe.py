"""Read-only probe of one S1 shard: slot/label/hash-chain structure.

Every input is opened with ``"r"``; nothing is created, modified or deleted, no
child process is spawned and no network is contacted.
"""

# ---------------------------------------------------------------------------
# Provenance (v4.3.0 W00, P1-07)
#   original path   : .tmp_v420_slot_probe.py   (repository root, scratch namespace)
#   original sha256 : ceff33d89616482bd91ae5dbc81fd91b47413087198d4339c1b60a68609f8427
#   restored on     : 2026-11-15 (Asia/Shanghai)
#   reason          : V420_REVIEW.md P1-07 / v4.3.0 W00.  PREFLIGHT.md:101 and
#                     T01-contract-spec.md:18,:28 cite ".tmp_v420_slot_probe.py" as
#                     the script behind the 4-frame stride and the zero hash-chain
#                     breaks, but a root-level ".tmp_*" payload is not part of the
#                     source tree, so a clone/sync cannot carry it.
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
from collections import Counter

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
        description="Read-only probe of one S1 shard: slot/label/hash-chain structure.")
    parser.add_argument("--shard", default=DEFAULT_SHARD,
                        help="S1 shard directory; a relative path is resolved against the "
                             "repository root (default: %(default)s)")
    args = parser.parse_args(argv)

    shard = _resolve_shard(args.shard)
    labels = shard / "labels.jsonl"
    shard_json = shard / "shard.json"
    for needed in (labels, shard_json):
        if not needed.is_file():
            sys.stderr.write("error: not a readable S1 shard: %s is missing\n" % needed)
            return 2

    rows = []
    with open(labels, "r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))

    print("rows:", len(rows))
    first = rows[0]
    print("frames_per_decision:", first["frames_per_decision"], "decision_frames:", first["decision_frames"])
    print("step_frames len:", len(first["step_frames"]), first["step_frames"])
    print("decision_frame of first 4:", [r["decision_frame"] for r in rows[:4]])
    print("frame of first 4:", [r["frame"] for r in rows[:4]])

    durations = Counter()
    slots_len = Counter()
    slots0_eq_first = Counter()
    distinct_actions = Counter()
    for r in rows:
        plan = r["chosen_plan"]
        durations[plan["duration"]] += 1
        slots_len[len(plan["slots"])] += 1
        slots0_eq_first[plan["slots"][0] == plan["first_action"]] += 1
        distinct_actions[plan["first_action"]] += 1

    print("duration histogram:", dict(durations))
    print("slots length histogram:", dict(slots_len))
    print("slots[0]==first_action:", dict(slots0_eq_first))
    print("first_action histogram:", dict(sorted(distinct_actions.items())))

    # does the second slot agree with the first?
    agree = Counter()
    for r in rows:
        plan = r["chosen_plan"]
        dur = plan["duration"]
        if dur >= 2:
            agree[plan["slots"][1] == plan["slots"][0]] += 1
    print("slots[1]==slots[0] (when duration>=2):", dict(agree))

    # hash chain: hash_post[i] vs hash_pre[i+1]
    breaks = []
    for i in range(len(rows) - 1):
        if rows[i]["hash_post"] != rows[i + 1]["hash_pre"]:
            breaks.append(i)
    print("hash chain breaks:", len(breaks), breaks[:5])

    # frames advance per row
    adv = Counter()
    for i in range(len(rows) - 1):
        adv[rows[i + 1]["decision_frame"] - rows[i]["decision_frame"]] += 1
    print("decision_frame stride histogram:", dict(adv))

    # act_hist: is it the batch of first_actions?
    print("act_hist obs source:", first["obs"].get("act_hist") if isinstance(first["obs"], dict) else None)
    print("obs keys:", list(first["obs"].keys()))
    print("obs observation_time:", first["obs"].get("observation_time"))
    print("obs row/frame fields:", {k: first["obs"][k] for k in first["obs"] if k in ("row", "frame", "decision_frame", "shard")})

    # stage/clear/death info at shard level
    with open(shard_json, "r", encoding="utf-8") as handle:
        sj = json.load(handle)
    print("--- shard.json")
    print("decision_count", sj["decision_count"], "frames_committed", sj["frames_committed"],
          "first_decision_frame", sj["first_decision_frame"], "last_decision_frame", sj["last_decision_frame"],
          "stage_frames", sj["stage_frames"], "deaths_observed", sj["deaths_observed"], "stage_clear", sj["stage_clear"])
    print("alignment:", json.dumps(sj["alignment"], ensure_ascii=False)[:600])
    print("act_hist block:", json.dumps(sj["act_hist"], ensure_ascii=False)[:600])
    print("d1 report hash_alignment:", json.dumps(sj["report"]["hash_alignment"], ensure_ascii=False)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
