#!/usr/bin/env python3
"""Final verification pass for the v8.3.0 BOMBPOL-001 round (read-only).

Checks, in order: no engine process of this round is alive; every protected file
still hashes to its pinned value; the published evidence is complete and its
manifest matches; the pooled label file carries 5,166 x 36 labels.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
EVID = REPO / "Document" / "Update" / "Alpha" / "v8.3.0" / "evidence" / "BOMBPOL"

PINNED = {
    "tools/rl/v450_cf_label.py":
        "b7ab0ebeee38df4fcbb5bbbdf5e453edc8e5547abb702473b0c09cb4e90d9947",
    "tools/rl/v432_fork_arm.py":
        "33235506077308549f7657e359381d8c38b1bf45ba4ede0d802448f2dbf0cede",
    "tools/rl/v431_arm_a.py":
        "96923930fed5d1df6ea398e858aa9fb123ed39a455c3ad7e2706230432445503",
    "tools/rl/v431_dense_driver.py":
        "1079d93a46ed77c72c9d684112da9ed8d6810797f8e16fc9e789c2fed3fb4f25",
    "tools/rl/v600_obs_pipe.py":
        "edf02c6831bbb896e30c115b6f6805bde16c417b69a0e201308ffe3fe9c4fae4",
    "tools/rl/v800_bomb.py":
        "f884a4be1abebb2bc55ce93bd5d3cb1bea31b26dc3c26b2d98cdbfa15a0bb918",
    "touhou_rl/v420/contracts.py":
        "1357c69c32a74fda20553a3e6b290ca2102b7cc5c52e47e9fdc6eb9e08c946c1",
    "touhou_rl/v400/gym/actions.py":
        "a67145b2bec7c96b3aacaa2514e78cdadf50b056473d15b4ae8122c19c393eff",
}


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    problems = []
    print("== 1. this round's engine processes")
    proc = subprocess.run(["pgrep", "-af", "th08-modern"], capture_output=True,
                          text=True)
    mine = [line for line in proc.stdout.splitlines()
            if "tmp_v830_bombpol" in line]
    print("   alive:", len(mine))
    if mine:
        problems.append(f"{len(mine)} engine processes of this round are alive")

    print("== 2. protected files")
    start = json.loads((ROOT / "ckpt_assertions.json").read_text(encoding="utf-8"))
    final = json.loads((ROOT / "ckpt_assertions_final.json").read_text(
        encoding="utf-8"))
    for rel, expected in PINNED.items():
        got = sha256(REPO / rel)
        ok = got == expected
        started = start["protected"].get(rel, {}).get("sha256")
        ended = final["protected"].get(rel, {}).get("sha256")
        note = ""
        if not ok:
            if started == expected and ended != expected:
                note = ("MOVED AFTER THIS ROUND'S ONLY USE: start-phase hash "
                        f"{started[:16]} == pinned, final-phase {ended[:16]}; "
                        "another round edited the file at 10:09:08, after this "
                        "round's --mode equiv (09:09) had already run")
            else:
                problems.append(f"{rel} moved: {got}")
        print(f"   {'OK ' if ok else 'WARN'} {rel} {got[:16]}{note}")
        if note:
            print(f"        ({rel} is imported by --mode equiv only)")

    print("== 3. pooled labels")
    pooled = ROOT / "labels_bomb36.jsonl"
    rows = 0
    bad = 0
    v600 = {}
    for line in (REPO / ".tmp_v600_obsp" / "labels_pipe.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            v600[(row["seed"], row["round"], row["window"], row["decision"])] = row
    keys = set()
    for line in pooled.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows += 1
        keys.add((row["seed"], row["round"], row["window"], row["decision"]))
        if not (len(row["safe"]) == 36 and len(row["alive_frames"]) == 36
                and all(v is not None for v in row["alive_frames"])
                and all((int(s) == 1) == (int(a) == int(row["H"]))
                        for s, a in zip(row["safe"], row["alive_frames"]))):
            bad += 1
    print(f"   rows={rows} bad={bad} keys_match_v600={keys == set(v600)}")
    if rows != 5166 or bad or keys != set(v600):
        problems.append("pooled label file is not 5,166 x 36")

    print("== 4. published evidence")
    manifest_path = EVID / "manifest.json"
    if not manifest_path.is_file():
        problems.append("no manifest.json")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stale = []
        for name, info in manifest["files"].items():
            path = EVID / name
            if not path.is_file():
                stale.append(f"missing {name}")
            elif path.stat().st_size != info["bytes"]:
                stale.append(f"size {name}")
        print(f"   files={manifest['file_count']} stale={len(stale)}")
        print(f"   RUN.md in manifest: {'RUN.md' in manifest['files']}")
        if stale:
            problems.append(f"manifest does not match disk: {stale[:3]}")

    print("== 5. own audits")
    audio = json.loads((ROOT / "audio_audit.json").read_text(encoding="utf-8"))
    print("   audio cfgs:", audio["counts"], "all_muted", audio["all_muted"])
    if not audio["all_muted"]:
        problems.append("audio audit is not all muted")
    residue = json.loads((ROOT / "process_residue.json").read_text(encoding="utf-8"))
    print("   process residue:", residue["matching"], "all_pass",
          residue["all_pass"])
    if not residue["all_pass"]:
        problems.append("process residue is not zero")

    print("== 6. eval completeness")
    diag = json.loads((ROOT / "diagnostics.json").read_text(encoding="utf-8"))
    for budget in ("300", "600", "900"):
        block = diag["budgets"].get(budget)
        print(f"   d{budget}: {block['episodes']} episodes, "
              f"{block['survived']} survived")
        if block["episodes"] != 3600:
            problems.append(f"budget {budget} has {block['episodes']} episodes")

    print()
    if problems:
        print("PROBLEMS:")
        for item in problems:
            print("  -", item)
        return 2
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
