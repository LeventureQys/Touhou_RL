#!/usr/bin/env python3
"""Read-only peek at this round's artefacts (no writes, no engine).

    /root/v400-venv/bin/python .tmp_v560_curr/peek.py [fidelity|ab|diag|tsv|all]
"""
from __future__ import annotations

import json
import pathlib
import sys

WORK = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v560_curr")


def fidelity() -> None:
    path = WORK / "fidelity_v560.json"
    if not path.is_file():
        print("fidelity: MISSING")
        return
    p = json.loads(path.read_text(encoding="utf-8"))
    print(f"fidelity all_pass={p.get('all_pass')} verdict={p.get('verdict')!r}")
    for name, info in (p.get("assertions") or {}).items():
        print(f"  {name}: passed={info.get('passed')}")
    pref = p.get("prefix") or {}
    print(f"  prefix hash_checks={pref.get('hash_checks')} "
          f"mismatches={pref.get('hash_mismatches')} "
          f"final_frame={pref.get('final_frame')}")
    table = p.get("r24_table") or []
    print(f"  r24 {sum(1 for r in table if r['match'])}/{len(table)} match")
    print(f"  deviations={p.get('deviation_log')}")
    cfg = (p.get("data") or {}).get("cfg") or {}
    print(f"  cfg muted_four_zero={cfg.get('muted_four_zero')} "
          f"sha256={str(cfg.get('sha256'))[:16]}")
    eng = p.get("engine") or {}
    print(f"  engine sha256={str(eng.get('sha256'))[:16]} match={eng.get('match')}")


def ab() -> None:
    path = WORK / "ab_compare.json"
    if not path.is_file():
        print("ab_compare: MISSING")
        return
    p = json.loads(path.read_text(encoding="utf-8"))
    print(f"ab verdict={p.get('verdict')} "
          f"before_sha_matches={p.get('runner_before_sha256_matches_expected')}")
    for learner, info in (p.get("pairs") or {}).items():
        r, c = info["records"], info["checkpoint"]
        print(f"  {learner}: records {r['identical_count_string']} "
              f"triple={r['triple_identical']} raw_field_diffs={r['raw_field_diffs']} "
              f"ckpt {c['tensors_equal']}/{c['tensors']} max|d|={c['max_abs_diff']} "
              f"payloads={c['payloads_identical']} done_equal={info['done_equal']} "
              f"-> {info['verdict']}")


def diag() -> None:
    path = WORK / "diagnostics.json"
    if not path.is_file():
        print("diagnostics: MISSING")
        return
    p = json.loads(path.read_text(encoding="utf-8"))
    dev = (p.get("dev") or {}).get("pooled") or {}
    tr = (p.get("train") or {}).get("pooled") or {}
    print(f"dev pooled n={dev.get('n')} mean={dev.get('mean')} "
          f"median={dev.get('median')} max={dev.get('max')} "
          f"full={dev.get('full_segment')} degenerate={dev.get('degenerate')} "
          f"({dev.get('degenerate_fraction')})")
    print(f"  dev marks={dev.get('marks')}")
    print(f"train pooled n={tr.get('n')} mean={tr.get('mean')} "
          f"median={tr.get('median')} degenerate={tr.get('degenerate')} "
          f"({tr.get('degenerate_fraction')})")
    print(f"  train marks={tr.get('marks')}")
    print(f"cells={len((p.get('dev') or {}).get('cells') or {})}")


def tsv() -> None:
    path = WORK / "commands.tsv"
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        print("\t".join(parts[:5]) if len(parts) >= 5 else line)


def main() -> int:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("fidelity", fidelity), ("ab", ab), ("diag", diag), ("tsv", tsv)):
        if what in (name, "all"):
            print(f"===== {name} =====")
            fn()
    return 0


if __name__ == "__main__":
    sys.exit(main())
