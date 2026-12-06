"""v8.9.0 RULEDIST2-001 — independent verification of the published S-data set.

Deliberately **does not import** `tools/rl/v890_ruledist.py`: it re-reads the
frozen v8.6.0 state file, recomputes P0 with its own loop, re-checks the
published target rows one by one, and re-hashes every file `manifest.json` lists.

usage:  python verify.py --dir <evidence/RULEDIST2> [--out <.../verify.json>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import sys

def find_repo(start: pathlib.Path) -> pathlib.Path:
    for candidate in [start, *start.parents]:
        if (candidate / "AGENTS.md").is_file() and (candidate / "tools").is_dir():
            return candidate
    raise SystemExit(f"cannot locate the repository root above {start}")


REPO = find_repo(pathlib.Path(__file__).resolve().parent)
LABELS = REPO / ".tmp_v860_bombdag" / "labels_bombdag.jsonl"
LABELS_SHA = "e1f47805efdd37bb92d15c51898aacbef0ca13995a200d7d2e087cd919543c68"
THRESH = {3: 80.0, 2: 60.0, 1: 40.0}


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nearest_over_obs(obs):
    state = obs["state"]
    px = float(state.get("player_x") or 0.0)
    py = float(state.get("player_y") or 0.0)
    best = None
    for bullet in obs["hazards"].get("bullets") or []:
        distance = math.hypot(float(bullet[0]) - px, float(bullet[1]) - py)
        if best is None or distance < best:
            best = distance
    return best


def rule(bombs, nearest):
    threshold = THRESH.get(int(bombs))
    if threshold is None or nearest is None:
        return 0
    return int(float(nearest) < float(threshold))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    pub = pathlib.Path(args.dir) if args.dir else (
        REPO / "Document" / "Update" / "Alpha" / "v8.9.0" / "evidence" / "RULEDIST2")
    out_path = pathlib.Path(args.out) if args.out else pub / "verify.json"
    checks: list[dict] = []
    payload: dict = {"schema": "v890-ruledist-verify/1",
                     "producer": "scripts/verify.py (independent recomputation)",
                     "dir": str(pub), "checks": checks, "all_pass": False}

    def check(name, got, expected):
        ok = got == expected
        checks.append({"check": name, "got": got, "expected": expected, "ok": ok})
        return ok

    stats = json.loads((pub / "rule_target_stats.json").read_text(encoding="utf-8"))
    rows = []
    with LABELS.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    ok = check("labels_sha256", sha256_file(LABELS), LABELS_SHA)
    ok &= check("states", len(rows), 5040)

    # -- independent P0 recount (own loop, own counters) --------------------
    seg = {b: {"n": 0, "pos": 0, "neg": 0, "pos_obs": 0, "neg_obs": 0, "empty": 0}
           for b in (3, 2, 1)}
    positives = 0
    positives_obs = 0
    nearest_all = []
    empty = 0
    for row in rows:
        bombs = int(row["obs"]["state"]["bombs_remaining"])
        near_all = (row.get("behaviour") or {}).get("nearest_all_px")
        near_obs = nearest_over_obs(row["obs"])
        hit = rule(bombs, near_all)
        hit_obs = rule(bombs, near_obs)
        positives += hit
        positives_obs += hit_obs
        if near_all is not None:
            nearest_all.append(float(near_all))
        if near_obs is None:
            empty += 1
        if bombs in seg:
            slot = seg[bombs]
            slot["n"] += 1
            slot["pos"] += hit
            slot["neg"] += 1 - hit
            slot["pos_obs"] += hit_obs
            slot["neg_obs"] += 1 - hit_obs
            if near_obs is None:
                slot["empty"] += 1
    ok &= check("rule_bomb_1", positives, stats["rule_bomb_1"])
    ok &= check("rule_bomb_1_obs_based", positives_obs,
                stats["rule_bomb_1_obs_based"])
    ok &= check("states_with_empty_stored_bullets", empty,
                stats["observations"]["states_with_no_stored_bullet"])
    ok &= check("nearest_all_px_median", round(statistics.median(nearest_all), 4),
                stats["nearest_all_px"]["median"])
    for bombs in (3, 2, 1):
        published = stats["p0"]["segments"][str(bombs)]
        ok &= check(f"segment_{bombs}_states", seg[bombs]["n"], published["states"])
        ok &= check(f"segment_{bombs}_rule_pos", seg[bombs]["pos"],
                    published["rule_pos"])
        ok &= check(f"segment_{bombs}_rule_neg", seg[bombs]["neg"],
                    published["rule_neg"])
        ok &= check(f"segment_{bombs}_rule_pos_obs_based", seg[bombs]["pos_obs"],
                    published["rule_pos_obs_based"])
        ok &= check(f"segment_{bombs}_empty_bullets", seg[bombs]["empty"],
                    published["empty_bullets_states"])
    ok &= check("p0_all_pass", stats["p0"]["all_pass"], bool(
        all(seg[b]["pos"] >= 50 and seg[b]["neg"] >= 50 for b in (3, 2, 1))))
    ok &= check("p0_decision", stats["p0"]["decision"],
                "S-data (publish targets only)")

    # -- the published target file, row by row ------------------------------
    targets = []
    with (pub / "rule_targets_v86.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                targets.append(json.loads(line))
    ok &= check("target_rows", len(targets), len(rows))
    bad_rule = bad_locator = bad_nearest = 0
    for raw, target in zip(rows, targets):
        if (int(target["seed"]) != int(raw["seed"])
                or int(target["window"]) != int(raw["window"])
                or int(target["episode"]) != int(raw.get("episode", -1))
                or int(target["decision"]) != int(raw["decision"])
                or int(target["frame"]) != int(raw["frame"])):
            bad_locator += 1
        near_all = (raw.get("behaviour") or {}).get("nearest_all_px")
        if target["nearest_all_px"] != near_all:
            bad_nearest += 1
        if int(target["rule_bomb"]) != rule(
                int(raw["obs"]["state"]["bombs_remaining"]), near_all):
            bad_rule += 1
    ok &= check("target_rows_with_wrong_locator", bad_locator, 0)
    ok &= check("target_rows_with_different_nearest_all_px", bad_nearest, 0)
    ok &= check("target_rows_with_wrong_rule_bomb", bad_rule, 0)
    ok &= check("targets_sha256", sha256_file(pub / "rule_targets_v86.jsonl"),
                stats["targets_sha256"])

    # -- the manifest, file by file -----------------------------------------
    manifest = json.loads((pub / "manifest.json").read_text(encoding="utf-8"))
    bad_files = []
    for rel, entry in manifest["files"].items():
        path = pub / rel
        if not path.is_file() or sha256_file(path) != entry["sha256"]:
            bad_files.append(rel)
    excluded = {(pub / "manifest.json").resolve(), out_path.resolve()}
    present = [p for p in pub.rglob("*")
               if p.is_file() and p.resolve() not in excluded]
    ok &= check("manifest_files", len(manifest["files"]), len(present))
    ok &= check("manifest_files_with_wrong_hash", bad_files, [])

    payload["manifest_sha256"] = sha256_file(pub / "manifest.json")
    payload["all_pass"] = bool(ok)
    payload["counts"] = {"checks": len(checks),
                         "failed": sum(1 for c in checks if not c["ok"]),
                         "independent_rule_bomb_1": positives,
                         "independent_rule_bomb_1_obs_based": positives_obs,
                         "independent_empty_stored_bullets": empty}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    print(f"verify: {len(checks)} checks, {payload['counts']['failed']} failed, "
          f"all_pass={payload['all_pass']} -> {out_path}")
    return 0 if payload["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
