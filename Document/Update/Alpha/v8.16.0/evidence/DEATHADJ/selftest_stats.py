"""Offline self-test of the redone ``mode_stats`` (no engine, synthetic rows).

Builds three states with known answers and checks the per-horizon P0 block:

    state 0  every action survives 600 frames      -> critical at no H
    state 1  every action dies at frame 30          -> critical at all H, no diff
    state 2  bomb=1 branch dies at 100, bomb=0 at 50-> critical at all H, diff

Expected (critical = max(alive) < H; diff = best bomb1 > best bomb0):

    H=120  states 3  critical 2 (1,2)  diff 1/2 = 0.5  -> gate passed
    H=240  states 3  critical 2 (1,2)  diff 1/2 = 0.5
    H=600  states 3  critical 2 (1,2)  diff 1/2 = 0.5
    verdict = train, train_horizon = 120 (the smallest H reaching the gate)
"""

import json
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
WORK = REPO / ".tmp_v8g0_deathadj" / "selftest"
HORIZONS = (120, 240, 600)
N_ACTIONS = 36


def row_for(state_index: int, alive_max: list[int], bombs: int) -> list[dict]:
    rows = []
    for horizon in HORIZONS:
        alive = [min(value, horizon) for value in alive_max]
        safe = [1 if value == horizon else 0 for value in alive]
        rows.append({
            "schema": "v8160-deathadj-label/1",
            "seed": 0, "window": 11, "episode": 0,
            "decision": 100 + state_index, "frame": 8663,
            "H": horizon, "H_max": 600,
            "bombs_remaining": bombs, "rule_bomb": 0,
            "decisions_before_death": 19 - state_index,
            "frames_before_death": 2 * (19 - state_index),
            "is_death_decision": state_index == 19,
            "nearest_all_px": 40.0 + state_index,
            "safe": safe, "alive_frames": alive,
        })
    return rows


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    (WORK / "labels").mkdir(parents=True)
    lived = [600] * N_ACTIONS
    early = [30] * N_ACTIONS
    mixed = [100 if a % 2 == 1 else 50 for a in range(N_ACTIONS)]
    rows = (row_for(0, lived, 3) + row_for(1, early, 2) + row_for(2, mixed, 1))
    path = WORK / "labels" / "seed0_w11.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools" / "rl" / "v8g0_deathadj.py"),
         "--mode", "stats", "--work-dir", str(WORK)],
        capture_output=True, text=True, cwd=str(REPO))
    print(proc.stdout)
    print(proc.stderr, file=sys.stderr)
    print("rc =", proc.returncode)
    stats = json.loads((WORK / "deathadj_stats.json").read_text(encoding="utf-8"))
    ok = True
    for horizon in HORIZONS:
        block = stats["by_H"][str(horizon)]
        p0 = block["p0"]
        expect = {"states": 3, "critical": 2, "diff": 1}
        got = {"states": block["overall"]["states"],
               "critical": block["overall"]["critical"],
               "diff": block["overall"]["diff_states_of_critical"]}
        match = got == expect
        ok = ok and match and p0["diff_met"] and p0["critical_met"]
        print(f"H={horizon}: {got} expected {expect} "
              f"critical_frac={p0['critical_fraction']} "
              f"diff_frac={p0['diff_fraction_of_critical']} -> "
              f"{'OK' if match else 'MISMATCH'}")
    verdict = stats["verdict"]
    print("verdict:", verdict)
    ok = ok and verdict["name"] == "train" and verdict["train_horizon"] == 120
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
