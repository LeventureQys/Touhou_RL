#!/usr/bin/env python3
"""Reconstruct the exact ``v800_bomb.py`` bytes that v8.1.0's cells loaded.

The runner is shared with a concurrent v8.2.0 round that edited it at 08:37:30,
08:37:47 (arms L1/L2 ``lethal`` rules) and again at 08:57:59.  v8.1.0's own change
is the ``--decisions`` pass-through, made between those edits.  This script takes
the 08:38 snapshot, re-applies v8.1.0's four literal edits, and checks the result
against the sha256 that ``--mode assert-ckpt --phase start`` recorded 66 s before
the cells started (the mtime timeline proves no other write happened in between).
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

EDITS = [
    (b'    if int(args.decisions) != DECISIONS:\n'
     b'        raise BombError(f"prereg \xc2\xa71 fixes a {DECISIONS}-decision cap, got "\n'
     b'                        f"--decisions {args.decisions}")\n',
     b'    if int(args.decisions) < 1:\n'
     b'        raise BombError(f"--decisions must be >= 1, got {args.decisions}")\n'),
    (b'        "episodes_per_window": episodes, "decisions_cap": DECISIONS,\n',
     b'        "episodes_per_window": episodes, "decisions_cap": int(args.decisions),\n'),
    (b'                    policy_seed=seed, decisions=DECISIONS, decide=decide,\n'
     b'                    decision_frames=DECISION_FRAMES)\n',
     b'                    policy_seed=seed, decisions=int(args.decisions), decide=decide,\n'
     b'                    decision_frames=DECISION_FRAMES)\n'),
    (b'    parser.add_argument("--decisions", type=int, default=DECISIONS)\n',
     b'    parser.add_argument("--decisions", type=int, default=DECISIONS,\n'
     b'                        help="decisions per episode (v8.0.0\'s frozen cap is the "\n'
     b'                             "default 300; v8.1.0 BOMBFAR passes 600/900/1200)")\n'),
]


def main(argv: list[str]) -> int:
    source = pathlib.Path(argv[1])
    target_hash = argv[2]
    out = pathlib.Path(argv[3])
    data = source.read_bytes()
    crlf = b"\r\n" in data
    print(f"source={source} bytes={len(data)} crlf={crlf}")
    for index, (old, new) in enumerate(EDITS, start=1):
        if crlf:
            old = old.replace(b"\n", b"\r\n")
            new = new.replace(b"\n", b"\r\n")
        count = data.count(old)
        print(f"edit {index}: occurrences={count}")
        if count != 1:
            print(f"ERROR: edit {index} expected exactly one occurrence", file=sys.stderr)
            return 2
        data = data.replace(old, new)
    digest = hashlib.sha256(data).hexdigest()
    out.write_bytes(data)
    print(f"reconstructed bytes={len(data)} sha256={digest}")
    print(f"target sha256     ={target_hash} match={digest == target_hash}")
    return 0 if digest == target_hash else 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
