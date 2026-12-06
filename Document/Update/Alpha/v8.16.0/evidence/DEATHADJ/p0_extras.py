"""Extra descriptive numbers for the REDO's RUN.md (read-only, no engine)."""

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
WORK = REPO / ".tmp_v8g0_deathadj"
HORIZONS = (120, 240, 600)
N_ACTIONS = 36


def main() -> int:
    rows = [json.loads(line) for line in
            (WORK / "labels_deathadj.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_h = {h: [r for r in rows if int(r["H"]) == h] for h in HORIZONS}
    deaths = sorted({(int(r["death_decision"]), int(r["seed"]), int(r["window"]))
                     for r in by_h[600]})
    out = {
        "rows": len(rows), "states_per_H": {str(h): len(by_h[h]) for h in HORIZONS},
        "death_episodes": len(deaths),
        "death_decisions": [d[0] for d in deaths],
        "death_decisions_gt_600": sum(1 for d in deaths if d[0] > 600),
        "death_decisions_gt_300": sum(1 for d in deaths if d[0] > 300),
        "death_decisions_min": min(d[0] for d in deaths),
        "death_decisions_max": max(d[0] for d in deaths),
        "death_decisions_sorted": sorted(d[0] for d in deaths),
        "per_H": {},
        "bombs_remaining": {},
        "rule_bomb": {},
        "states_all_36_safe": {},
        "states_with_maxalive_zero": {},
        "per_cell": {},
    }
    for h in HORIZONS:
        subset = by_h[h]
        out["per_H"][str(h)] = {
            "states": len(subset),
            "alive_frames_min": min(min(r["alive_frames"]) for r in subset),
            "alive_frames_max": max(max(r["alive_frames"]) for r in subset),
            "safe_actions_total": sum(sum(int(v) for v in r["safe"])
                                      for r in subset),
            "critical": sum(1 for r in subset
                            if max(int(v) for v in r["alive_frames"]) < h),
            "states_all_36_safe": sum(1 for r in subset if all(
                int(v) == h for v in r["alive_frames"])),
            "states_all_36_dead": sum(1 for r in subset if all(
                int(v) == 0 for v in r["alive_frames"])),
        }
        counts = {}
        for r in subset:
            key = str(int(r["bombs_remaining"]))
            counts[key] = counts.get(key, 0) + 1
        out["bombs_remaining"][str(h)] = dict(sorted(counts.items(), reverse=True))
        rule = {}
        for r in subset:
            key = str(int(r["rule_bomb"]))
            rule[key] = rule.get(key, 0) + 1
        out["rule_bomb"][str(h)] = rule
        cells = {}
        for r in subset:
            key = f"seed{int(r['seed'])}_w{int(r['window'])}"
            block = cells.setdefault(key, {"states": 0, "critical": 0, "diff": 0})
            block["states"] += 1
            alive = [int(v) for v in r["alive_frames"]]
            if max(alive) < h:
                block["critical"] += 1
                best1 = max(alive[a] for a in range(N_ACTIONS) if a % 2 == 1)
                best0 = max(alive[a] for a in range(N_ACTIONS) if a % 2 == 0)
                block["diff"] += int(best1 > best0)
        out["per_cell"][str(h)] = dict(sorted(cells.items()))
    (WORK / "p0_extras.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: out[key] for key in (
        "rows", "states_per_H", "death_episodes", "death_decisions_gt_600",
        "death_decisions_gt_300", "death_decisions_min", "death_decisions_max",
        "death_decisions_sorted", "per_H", "bombs_remaining", "rule_bomb")},
        indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
