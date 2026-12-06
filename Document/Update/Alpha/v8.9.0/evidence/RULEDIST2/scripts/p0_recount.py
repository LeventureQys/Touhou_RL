"""v8.9.0 — independent recount of P0 on the v8.6.0 batch.

No engine, no training: read all 5,040 rows of
`.tmp_v860_bombdag/labels_bombdag.jsonl`, compute the nearest stored bullet
distance from `obs` itself, apply R5 (3 -> 80 px, 2 -> 60 px, 1 -> 40 px,
strictly `<`, 0 bombs -> never) and count positives/negatives per
`bombs_remaining` segment.

Deliberately independent of the round's executor (`v890_ruledist.py`): its own
distance loop, its own counter, and it also counts the rows with an **empty**
stored bullet list instead of skipping them.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import pathlib
import statistics
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
LABELS = REPO / ".tmp_v860_bombdag" / "labels_bombdag.jsonl"
EXPECT_SHA = "e1f47805efdd37bb92d15c51898aacbef0ca13995a200d7d2e087cd919543c68"
THRESH = {3: 80.0, 2: 60.0, 1: 40.0}


def quantiles(values):
    if not values:
        return {"n": 0}
    ordered = sorted(float(v) for v in values)

    def pick(q):
        if len(ordered) == 1:
            return ordered[0]
        i = q * (len(ordered) - 1)
        lo, hi = int(math.floor(i)), int(math.ceil(i))
        return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)

    return {"n": len(ordered), "mean": round(statistics.fmean(ordered), 4),
            "median": round(statistics.median(ordered), 4),
            "q1": round(pick(0.25), 4), "q3": round(pick(0.75), 4),
            "min": round(ordered[0], 4), "max": round(ordered[-1], 4)}


def main() -> int:
    digest = hashlib.sha256()
    with LABELS.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    print("sha256", sha, "match", sha == EXPECT_SHA)

    seg = collections.defaultdict(lambda: {"n": 0, "pos": 0, "neg": 0,
                                           "empty": 0, "laser": 0,
                                           "nearest": []})
    total = 0
    empty_total = 0
    empty_by_bombs = collections.Counter()
    laser_total = 0
    nearest_behaviour_equal = 0
    nearest_behaviour_total = 0
    sorted_rows = 0
    top_vs_obs_bombs_mismatch = 0
    per_segment_nearest_null = collections.Counter()
    with LABELS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            obs = row["obs"]
            state = obs["state"]
            bombs = int(state["bombs_remaining"])
            if int(row.get("bombs_remaining", bombs)) != bombs:
                top_vs_obs_bombs_mismatch += 1
            px = float(state.get("player_x") or 0.0)
            py = float(state.get("player_y") or 0.0)
            bullets = obs["hazards"].get("bullets") or []
            lasers = obs["hazards"].get("laser") or []
            distances = [math.hypot(float(b[0]) - px, float(b[1]) - py)
                         for b in bullets]
            nearest = min(distances) if distances else None
            if nearest is None:
                empty_total += 1
                empty_by_bombs[bombs] += 1
                per_segment_nearest_null[bombs] += 1
            if lasers:
                laser_total += 1
            if distances and all(distances[i] <= distances[i + 1] + 1e-9
                                 for i in range(len(distances) - 1)):
                sorted_rows += 1
            behaviour_nearest = (row.get("behaviour") or {}).get("nearest_all_px")
            if behaviour_nearest is not None and nearest is not None:
                nearest_behaviour_total += 1
                if abs(float(behaviour_nearest) - nearest) < 1e-3:
                    nearest_behaviour_equal += 1
            slot = seg[bombs]
            slot["n"] += 1
            if lasers:
                slot["laser"] += 1
            threshold = THRESH.get(bombs)
            positive = (nearest is not None and threshold is not None
                        and float(nearest) < float(threshold))
            if positive:
                slot["pos"] += 1
            else:
                slot["neg"] += 1
            if nearest is not None:
                slot["nearest"].append(nearest)

    print("states", total, "sha_match", sha == EXPECT_SHA)
    print("empty_bullets total", empty_total, "by bombs", dict(sorted(empty_by_bombs.items())))
    print("rows with laser", laser_total)
    print("sorted_by_distance", sorted_rows, "/", total)
    print("stored-min == behaviour.nearest_all_px", nearest_behaviour_equal,
          "/", nearest_behaviour_total)
    print("top-level bombs != obs.state bombs", top_vs_obs_bombs_mismatch)
    out = {"states": total, "segments": {}}
    for bombs in (3, 2, 1, 0):
        if bombs not in seg:
            continue
        slot = seg[bombs]
        rec = {"bombs_remaining": bombs, "n": slot["n"],
               "rule_pos": slot["pos"], "rule_neg": slot["neg"],
               "empty_bullets": slot["empty"] if "empty" in slot else 0,
               "rows_with_laser": slot["laser"],
               "nearest_px": quantiles(slot["nearest"]),
               "positive_rate": round(slot["pos"] / slot["n"], 6)}
        out["segments"][str(bombs)] = rec
        print(f"bombs={bombs}: n={slot['n']} pos={slot['pos']} neg={slot['neg']} "
              f"rate={rec['positive_rate']} laser_rows={slot['laser']} "
              f"nearest={rec['nearest_px']}")
    out["nearest_px_all"] = quantiles([v for slot in seg.values() for v in slot["nearest"]])
    out["empty_bullets_total"] = empty_total
    out["empty_bullets_by_bombs"] = dict(sorted(empty_by_bombs.items()))
    out["rows_with_laser"] = laser_total
    out["sorted_by_distance"] = sorted_rows
    out["stored_min_equals_behaviour_nearest"] = {
        "equal": nearest_behaviour_equal, "compared": nearest_behaviour_total}
    out["min_pos_required"] = 50
    out["min_neg_required"] = 50
    out["p0_all_pass"] = all(
        out["segments"].get(str(b), {}).get("rule_pos", 0) >= 50
        and out["segments"].get(str(b), {}).get("rule_neg", 0) >= 50
        for b in (3, 2, 1))
    print("P0 all_pass", out["p0_all_pass"])
    (REPO / ".tmp_v890_ruledist" / "p0_recount_independent.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
