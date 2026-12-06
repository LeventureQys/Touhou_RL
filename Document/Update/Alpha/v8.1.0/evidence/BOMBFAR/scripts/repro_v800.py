#!/usr/bin/env python3
"""v8.1.0 BOMBFAR: is the frozen v8.0.0 A3 (300-decision) result reproducible?

``tools/rl/v800_bomb.py --mode eval --decisions 300`` with this round's harness must
reproduce ``.tmp_v800_bomb/arms/eval_A3_seed{k}.jsonl`` **episode for episode**
(same ckpt, same generator seed, same window order, same cap).  If every field
agrees, the 100% of v8.0.0 is reproduced by this pipeline and any difference at
the longer budgets comes from the longer horizon, not from a changed harness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

FIELDS = ("window", "episode", "decisions_cap", "decision_frames", "frames",
          "first_death_offset", "first_death_frame", "survived",
          "decisions_executed", "alive_frames", "bombs_start", "bombs_end",
          "bombs_used", "bomb_emits", "bomb_decisions")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def compare(mine: list[dict], ref: list[dict]) -> dict:
    rows = []
    for index in range(max(len(mine), len(ref))):
        left = mine[index] if index < len(mine) else {}
        right = ref[index] if index < len(ref) else {}
        diffs = {key: {"v810_d300": left.get(key), "v800": right.get(key)}
                 for key in FIELDS if left.get(key) != right.get(key)}
        rows.append({"index": index, "episode": right.get("episode"),
                     "window": right.get("window"), "equal": not diffs,
                     "diff": diffs})
    first = next((row for row in rows if not row["equal"]), None)
    return {"episodes_v810_d300": len(mine), "episodes_v800": len(ref),
            "fields_compared": list(FIELDS),
            "episodes_with_differences": sum(1 for row in rows if not row["equal"]),
            "first_difference": first,
            "all_equal": bool(len(mine) == len(ref) == 1200
                              and all(row["equal"] for row in rows)),
            "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mine", required=True, help="this round's arms dir")
    parser.add_argument("--ref", required=True, help="v8.0.0 arms dir (read-only)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    mine_root = pathlib.Path(args.mine)
    ref_root = pathlib.Path(args.ref)
    payload: dict = {
        "schema": "v810-bombfar-v800-reproduction/1",
        "producer": ".tmp_v810_bomb/scripts/repro_v800.py",
        "requirement": ("prereg §2 P1's reproduction check, read correctly: v8.0.0's "
                        "100% was measured at a 300-decision / 600-frame cap, so it is "
                        "the 300-decision arm that must reproduce it episode for "
                        "episode; the 600/900/1200-decision tiers are longer horizons "
                        "and cannot reproduce a 600-frame rate by construction"),
        "fields_compared": list(FIELDS),
        "per_seed": {}, "all_equal": False, "status": "failed", "error": None,
    }
    try:
        for seed in (0, 1, 2):
            mine_path = mine_root / f"eval_A3_d300_seed{seed}.jsonl"
            ref_path = ref_root / f"eval_A3_seed{seed}.jsonl"
            entry = {"mine": str(mine_path), "reference": str(ref_path),
                     "mine_exists": mine_path.is_file(),
                     "reference_exists": ref_path.is_file()}
            if mine_path.is_file() and ref_path.is_file():
                entry["mine_sha256"] = sha256_file(mine_path)
                entry["reference_sha256"] = sha256_file(ref_path)
                entry.update(compare(load(mine_path), load(ref_path)))
            payload["per_seed"][str(seed)] = entry
        payload["all_equal"] = bool(payload["per_seed"]
                                    and all(entry.get("all_equal")
                                            for entry in payload["per_seed"].values()))
        payload["status"] = "complete"
    except Exception as exc:                                              # noqa: BLE001
        payload["error"] = f"{type(exc).__name__}: {exc}"
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[repro] status={payload['status']} all_equal={payload['all_equal']} -> {out}")
    return 0 if payload["all_equal"] else 9


if __name__ == "__main__":
    raise SystemExit(main())
