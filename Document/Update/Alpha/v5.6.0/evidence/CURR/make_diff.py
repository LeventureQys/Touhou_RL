#!/usr/bin/env python3
"""v5.6.0 CURR-001 — runner diff: write ``runner.diff`` and ``diff_stats.json``.

``diff -u <before copy> <current runner>`` is the artefact; the stats below are a
difflib opcode summary of the same two files (``+``/``-`` line counts, touched
frozen blocks).  Read-only apart from those two files.

    /root/v400-venv/bin/python .tmp_v560_curr/make_diff.py
"""
from __future__ import annotations

import difflib
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
BEFORE = WORK / "before_run" / "v432_fork_arm.py"
AFTER = REPO / "tools" / "rl" / "v432_fork_arm.py"

# functions / classes the earlier rounds declared frozen: their text must not move
FROZEN = [
    "def run_episode", "def returns_to_go", "def normalise_returns",
    "def terminal_rewards", "def thresh_rewards", "def ema_baseline",
    "def normalise_returns_ema", "def learn_frozen", "def learn_repair",
    "def learn_terminal", "def summarise", "class ForkParent",
    "def build_private_data_dir", "def run_gate",
]


def block(path: pathlib.Path, needle: str) -> str:
    """The function/class body from ``needle`` to the next top-level def/class."""

    lines = path.read_text(encoding="utf-8").splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith(needle):
            start = index
            break
    if start is None:
        return ""
    end = len(lines)
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if line and not line[0].isspace() and (line.startswith("def ")
                                              or line.startswith("class ")
                                              or line.startswith("# ---")):
            end = index
            break
    return "\n".join(lines[start:end])


def main() -> int:
    before_text = BEFORE.read_text(encoding="utf-8")
    after_text = AFTER.read_text(encoding="utf-8")
    a = before_text.splitlines()
    b = after_text.splitlines()
    diff = subprocess.run(["diff", "-u", str(BEFORE), str(AFTER)],
                          capture_output=True, text=True)
    (WORK / "runner.diff").write_text(diff.stdout, encoding="utf-8")

    minus = sum(1 for line in diff.stdout.splitlines()
                if line.startswith("-") and not line.startswith("---"))
    plus = sum(1 for line in diff.stdout.splitlines()
               if line.startswith("+") and not line.startswith("+++"))
    hunks = sum(1 for line in diff.stdout.splitlines() if line.startswith("@@"))

    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    opcodes = [op for op in sm.get_opcodes() if op[0] != "equal"]
    replaced = [{"before": "\n".join(a[i1:i2]), "after": "\n".join(b[j1:j2])}
                for tag, i1, i2, j1, j2 in opcodes
                if tag == "replace"]
    touched = {}
    for name in FROZEN:
        same = block(BEFORE, name) == block(AFTER, name)
        touched[name] = same
    payload = {
        "schema": "v560-curr-diff/1",
        "before": {"path": str(BEFORE), "lines": len(a)},
        "after": {"path": str(AFTER), "lines": len(b)},
        "diff_artifact": str(WORK / "runner.diff"),
        "diff_rc": diff.returncode,
        "unified_hunks": hunks,
        "lines_added": plus,
        "lines_removed": minus,
        "difflib_opcodes": len(opcodes),
        "replacements": replaced,
        "frozen_blocks": touched,
        "frozen_blocks_untouched": [k for k, v in touched.items() if v],
        "frozen_blocks_touched": [k for k, v in touched.items() if not v],
        "what_changed": [
            "module docstring: new ``--learner curr`` section",
            "LEARNERS: ('frozen','repair','terminal','thresh') -> "
            "('frozen','repair','terminal','thresh','curr') — the default is "
            "still frozen",
            "CURR_* constants (marks {75,150,300,600}, EMA span 200, degenerate "
            "std 1e-8, S-sparse 50%)",
            "new curr_rewards() (thresh_rewards with §1's four marks)",
            "learner_config('curr') branch",
            "decide(): the entropy buffer gate gains 'curr'",
            "new learn_curr() closure (learn_thresh with the mark set replaced) "
            "+ curr_stats",
            "the learn dispatch gains 'curr'; stats['curr'] and arm['curr'] are "
            "gated on the flag",
            "--learner help text gains 'curr'",
        ],
        "unchanged": "run_episode, returns_to_go, normalise_returns, "
                     "thresh_rewards, terminal_rewards, ema_baseline, "
                     "normalise_returns_ema, learn_frozen, learn_repair, "
                     "learn_terminal, normalise_returns_ema, summarise, "
                     "ForkParent, build_private_data_dir, run_gate, and the "
                     "frozen §2.4 table",
    }
    (WORK / "diff_stats.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"diff rc={diff.returncode} hunks={hunks} +{plus}/-{minus} "
          f"opcodes={len(opcodes)}")
    print(f"frozen blocks untouched: {len(payload['frozen_blocks_untouched'])}/"
          f"{len(FROZEN)}  touched: {payload['frozen_blocks_touched']}")
    for item in replaced:
        print(f"  replace: {item['before']!r} -> {item['after']!r}")
    print(f"-> {WORK / 'runner.diff'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
