"""Per-cell progress of the v8.16.0 REDO collection (labels already on disk).

Reads every ``.tmp_v8g0_deathadj/labels/seed*_w*.jsonl`` (finished cells) and
prints, per cell and per horizon: states, critical, diff.  Also prints the
running (partial) ``*.jsonl.partial`` files' row counts so a cell in flight is
visible.  Read-only.
"""

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
WORK = REPO / ".tmp_v8g0_deathadj"
HORIZONS = (120, 240, 600)
N_ACTIONS = 36


def reduce_rows(rows):
    """(states, critical, diff) per horizon over the rows of one cell."""
    out = {}
    for horizon in HORIZONS:
        states = 0
        critical = 0
        diff = 0
        for row in rows:
            if int(row["H"]) != horizon:
                continue
            alive = [int(v) for v in row["alive_frames"]]
            if len(alive) != N_ACTIONS:
                continue
            states += 1
            if max(alive) < horizon:
                critical += 1
                best1 = max(alive[a] for a in range(N_ACTIONS) if a % 2 == 1)
                best0 = max(alive[a] for a in range(N_ACTIONS) if a % 2 == 0)
                if best1 > best0:
                    diff += 1
        out[horizon] = (states, critical, diff)
    return out


def main() -> int:
    total = {h: [0, 0, 0] for h in HORIZONS}
    bombs = {}
    print(f"{'cell':<16}{'H':>6}{'states':>8}{'critical':>10}{'diff':>6}"
          f"{'crit%':>8}{'diff%':>8}")
    for path in sorted((WORK / "labels").glob("seed*_w*.jsonl")):
        rows = [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]
        block = reduce_rows(rows)
        for horizon in HORIZONS:
            states, critical, diff = block[horizon]
            total[horizon][0] += states
            total[horizon][1] += critical
            total[horizon][2] += diff
            print(f"{path.stem:<16}{horizon:>6}{states:>8}{critical:>10}{diff:>6}"
                  f"{(100.0 * critical / states if states else 0):>8.1f}"
                  f"{(100.0 * diff / critical if critical else 0):>8.1f}")
        for row in rows:
            if int(row["H"]) == 600:
                key = str(int(row["bombs_remaining"]))
                bombs[key] = bombs.get(key, 0) + 1
    print()
    for horizon in HORIZONS:
        states, critical, diff = total[horizon]
        print(f"TOTAL H={horizon}: states={states} critical={critical} "
              f"({(100.0 * critical / states if states else 0):.1f}%) "
              f"diff={diff} ({(100.0 * diff / critical if critical else 0):.1f}% "
              f"of critical)")
    print("bombs_remaining of the labelled states (once per state):",
          dict(sorted(bombs.items(), reverse=True)))
    partial = sorted((WORK / "labels").glob("*.partial"))
    for path in partial:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        print(f"in flight: {path.name} rows={len(lines)} "
              f"states~={len(lines) // len(HORIZONS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
