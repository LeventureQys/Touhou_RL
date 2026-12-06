"""P0 sensitivity: drop the (degenerate) death-decision states, no engine."""

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
WORK = REPO / ".tmp_v8g0_deathadj"
HORIZONS = (120, 240, 600)
N_ACTIONS = 36


def main() -> int:
    rows = [json.loads(line) for line in
            (WORK / "labels_deathadj.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()]
    out = {}
    for label, keep in (
            ("all_states", lambda r: True),
            ("excluding_death_decision",
             lambda r: not bool(r["is_death_decision"])),
            ("death_decision_only", lambda r: bool(r["is_death_decision"]))):
        block = {}
        for horizon in HORIZONS:
            subset = [r for r in rows if int(r["H"]) == horizon and keep(r)]
            critical = 0
            diff = 0
            for row in subset:
                alive = [int(v) for v in row["alive_frames"]]
                if max(alive) < horizon:
                    critical += 1
                    best1 = max(alive[a] for a in range(N_ACTIONS) if a % 2 == 1)
                    best0 = max(alive[a] for a in range(N_ACTIONS) if a % 2 == 0)
                    if best1 > best0:
                        diff += 1
            block[str(horizon)] = {
                "states": len(subset), "critical": critical,
                "critical_fraction": (round(critical / len(subset), 6)
                                      if subset else None),
                "diff_of_critical": diff,
                "diff_fraction_of_critical": (round(diff / critical, 6)
                                              if critical else None),
            }
        out[label] = block
    (WORK / "p0_sensitivity.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
