#!/usr/bin/env python3
"""Print this round's survived episodes (return_decisions == 600) with their raw rows.

A surviving episode is the only direct evidence of "the 10 s skill lasted the whole
20 s budget", so the row is shown verbatim (minus the long protocol replies).
"""

from __future__ import annotations

import json
import pathlib

WORK = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v520_x")
FILES = [
    "t_T_seed0.jsonl", "t_T_seed1.jsonl", "t_T_seed2.jsonl",
    "eval_S_stochastic_seed0.jsonl", "eval_S_stochastic_seed1.jsonl",
    "eval_S_stochastic_seed2.jsonl",
    "eval_S_greedy_seed0.jsonl", "eval_S_greedy_seed1.jsonl",
    "eval_S_greedy_seed2.jsonl",
]
DROP = {"terminal_reply", "spawn_reply", "quit_reply"}


def main() -> int:
    total = 0
    for name in FILES:
        path = WORK / name
        if not path.is_file():
            continue
        hits = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if float(row["return_decisions"]) >= 600:
                hits.append({k: v for k, v in row.items() if k not in DROP})
        total += len(hits)
        print(f"{name}: {len(hits)} episode(s) at the 600-decision cap")
        for row in hits:
            print("   ", json.dumps({k: row[k] for k in (
                "episode", "window", "policy_seed", "return_decisions", "frames",
                "decisions_executed", "survived", "first_death_frame",
                "terminal", "invalid")}, ensure_ascii=False))
    print("total:", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
