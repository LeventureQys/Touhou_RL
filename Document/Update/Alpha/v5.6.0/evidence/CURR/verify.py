#!/usr/bin/env python3
"""v5.6.0 CURR-001 verify — read-only checks over the published tree.

Writes only `.tmp_v560_curr/verify.out` and its companion copy in the published
directory.  The pass/fail criterion is its own final ``VERDICT:`` line.

    /root/v400-venv/bin/python .tmp_v560_curr/verify.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
DEST = REPO / "Document" / "Update" / "Alpha" / "v5.6.0" / "evidence" / "CURR"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
BEFORE = WORK / "before_run" / "v432_fork_arm.py"
ENGINE = pathlib.Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern")
MANIFEST = DEST / "manifest.json"
RUN_START = "2026-11-21T23:00:00+08:00"

ALLOWED_ROOTS = [str(WORK), str(DEST)]
CODE_TREES = ["tools", "touhou_rl", "tests", "configs"]
ASSETS = [
    ".tmp_v400_d1", ".tmp_v410_s1c", ".tmp_v410_wp05_round1",
    ".tmp_v410_wp05_round2", ".tmp_v410_wp05_round3",
]
ASSET_ABS = ["/root/v400-data", "/root/Touhou_RL/third_party"]
# Writes by OTHER rounds running concurrently in the same worktree.  They are not
# this round's (every command this round ran is in commands.tsv, and its argv only
# ever names paths under .tmp_v560_curr/, tools/rl/v432_fork_arm.py and
# Document/Update/Alpha/v5.6.0/).  They are reported by name, never hidden.
CONCURRENT_PREFIXES = [
    "Document/Update/Alpha/v5.5.0/",
    "Document/Update/Alpha/v5.7.0/",
    ".tmp_analysis_55/",
]
# Individual files another round created (same worktree, same window).  Listed by
# name with mtime + sha256 so the claim is checkable, never just asserted.
CONCURRENT_FILES = {
    "tools/rl/v570_cf600.py": "concurrent v5.7.0 CF600 round (its "
                              "PREREGISTRATION_CF600_001.md is written in the same "
                              "window; this round's argv never mentions the file, "
                              "and tools/rl/__pycache__/v570_cf600.*.pyc appears "
                              "alongside it, i.e. that round imported it)",
}

lines: list[str] = []
failures: list[str] = []
warnings: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)
    print(text, flush=True)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def start_epoch() -> float:
    return datetime.datetime.fromisoformat(RUN_START).timestamp()


def check(name: str, ok: bool, detail: str = "") -> None:
    say(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def ps_lines() -> list[str]:
    try:
        out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                             text=True, timeout=60)
        return out.stdout.splitlines()
    except Exception as exc:                                          # noqa: BLE001
        warnings.append(f"ps failed: {exc}")
        return []


def main() -> int:
    say(f"# v5.6.0 CURR-001 verify — {datetime.datetime.now().astimezone().isoformat()}")
    say(f"# round_start = {RUN_START}")
    say()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) \
        if MANIFEST.is_file() else {}
    if not manifest:
        say("FATAL: manifest.json missing")
        (WORK / "verify.out").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 3

    # ---- 1. every published sha256 recomputed ---------------------------
    say("## 1. published files (manifest -> disk)")
    bad = []
    for entry in manifest.get("published", []):
        path = pathlib.Path(entry["dest"])
        if not path.is_file():
            bad.append(f"missing {path}")
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            bad.append(f"{path.name}: manifest {entry['sha256'][:16]}… != disk "
                       f"{actual[:16]}…")
    check(f"published_sha256_match ({len(manifest.get('published', []))} files)",
          not bad, "; ".join(bad[:4]))

    # ---- 2. no unexpected files in the published dir --------------------
    listed = {pathlib.Path(e["dest"]).name for e in manifest.get("published", [])}
    listed.add("manifest.json")
    listed.update(c["name"] for c in manifest.get("companions", []))
    listed.add("verify.out")      # this file writes itself here; see the manifest note
    on_disk = {p.name for p in DEST.iterdir() if p.is_file()}
    extra = sorted(on_disk - listed)
    check("no_unexpected_files_in_published_dir", not extra, str(extra))

    # ---- 3. this round's engine processes (--data-dir filter) must be 0 --
    procs = [line for line in ps_lines()
             if "th08-modern" in line and str(WORK) in line]
    check("round_engine_processes_zero", not procs, f"{len(procs)}: {procs[:2]}")
    any_engine = [line for line in ps_lines()
                  if "th08-modern" in line and "ps -eo" not in line]
    check("any_engine_processes_zero", not any_engine, f"{len(any_engine)}")

    # ---- 4. code tree: only the runner (and .pyc) may have changed ------
    start = start_epoch()
    concurrent: dict = {}
    touched = []
    for tree in CODE_TREES:
        root = REPO / tree
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if mtime >= start:
                rel = str(path.relative_to(REPO)).replace("\\", "/")
                if rel == "tools/rl/v432_fork_arm.py":
                    continue
                if rel in CONCURRENT_FILES:
                    concurrent[rel] = {
                        "why": CONCURRENT_FILES[rel],
                        "mtime": datetime.datetime.fromtimestamp(
                            mtime).astimezone().isoformat(),
                        "sha256": sha256_file(path)}
                    continue
                touched.append(rel)
    check("code_tree_untouched_except_runner", not touched, str(touched[:6]))

    # ---- 5. writes outside the allowed roots since the round start ------
    # Fast by construction: the code tree and Document/ are recursive (small), the
    # 30 GB asset trees are only touched at maxdepth 2, and __pycache__ is reported
    # as a derived artefact rather than a source edit.
    outside = []
    targets = [str(REPO / tree) for tree in CODE_TREES] + [str(REPO / "Document")]
    try:
        out = subprocess.run(
            ["find", *targets, "-newermt", RUN_START, "-type", "f", "-print"],
            capture_output=True, text=True, timeout=900)
        for line in out.stdout.splitlines():
            if any(line.startswith(root) for root in ALLOWED_ROOTS):
                continue
            rel = line[len(str(REPO)) + 1:]
            if "__pycache__" in rel or rel.endswith(".pyc"):
                warnings.append(f".pyc rewritten (derived): {rel}")
                continue
            if rel == "tools/rl/v432_fork_arm.py":
                continue
            if rel in CONCURRENT_FILES:
                path = REPO / rel
                concurrent[rel] = {
                    "why": CONCURRENT_FILES[rel],
                    "mtime": datetime.datetime.fromtimestamp(
                        path.stat().st_mtime).astimezone().isoformat(),
                    "sha256": sha256_file(path)}
                continue
            if any(rel.startswith(prefix) for prefix in CONCURRENT_PREFIXES):
                path = REPO / rel
                concurrent[rel] = {
                    "why": "concurrent round (matching prefix)",
                    "mtime": datetime.datetime.fromtimestamp(
                        path.stat().st_mtime).astimezone().isoformat(),
                    "sha256": (sha256_file(path)
                               if path.stat().st_size < (8 << 20) else None)}
                continue
            outside.append(rel)
        top = subprocess.run(
            ["find", str(REPO), "-maxdepth", "1", "-type", "f",
             "-newermt", RUN_START, "-print"],
            capture_output=True, text=True, timeout=300)
        for line in top.stdout.splitlines():
            rel = line[len(str(REPO)) + 1:]
            if any(rel.startswith(prefix) for prefix in CONCURRENT_PREFIXES):
                concurrent.setdefault(rel, "concurrent round")
                continue
            outside.append(rel)
    except Exception as exc:                                          # noqa: BLE001
        warnings.append(f"find failed: {exc}")
    check("writes_only_in_allowed_paths", not outside, str(outside[:8]))
    say(f"      concurrent-round writes (not this round, listed by name): "
        f"{sorted(concurrent)}")
    for rel, info in sorted(concurrent.items()):
        say(f"        {rel}: {info.get('mtime')} sha256 "
            f"{str(info.get('sha256'))[:16]}… — {info.get('why')}")

    # ---- 6. assets untouched (top two levels only: 30 GB trees) --------
    asset_hits = []
    for name in ASSETS:
        path = REPO / name
        if not path.is_dir():
            continue
        try:
            out = subprocess.run(
                ["find", str(path), "-maxdepth", "2",
                 "-newermt", RUN_START, "-print"],
                capture_output=True, text=True, timeout=600)
            asset_hits.extend(line for line in out.stdout.splitlines()
                              if line.strip())
        except Exception as exc:                                      # noqa: BLE001
            warnings.append(f"asset find failed for {name}: {exc}")
    for root in ASSET_ABS:
        path = pathlib.Path(root)
        if not path.is_dir():
            continue
        try:
            out = subprocess.run(
                ["find", str(path), "-maxdepth", "1",
                 "-newermt", RUN_START, "-print"],
                capture_output=True, text=True, timeout=600)
            asset_hits.extend(line for line in out.stdout.splitlines()
                              if line.strip())
        except Exception as exc:                                      # noqa: BLE001
            warnings.append(f"asset find failed for {root}: {exc}")
    check("asset_trees_untouched", not asset_hits, str(asset_hits[:5]))

    # ---- 7. identity of the three binaries ------------------------------
    say()
    say("## 2. identities")
    runner_sha = sha256_file(RUNNER)
    before_sha = sha256_file(BEFORE) if BEFORE.is_file() else None
    engine_sha = sha256_file(ENGINE) if ENGINE.is_file() else None
    check("runner_sha256_matches_manifest",
          runner_sha == (manifest.get("runner") or {}).get("sha256"),
          f"{runner_sha[:16]}…")
    check("before_copy_is_the_pre_change_runner",
          before_sha == (manifest.get("runner") or {}).get("before_sha256"),
          f"{str(before_sha)[:16]}…")
    check("engine_sha256_matches_manifest",
          engine_sha == (manifest.get("engine") or {}).get("sha256"),
          f"{str(engine_sha)[:16]}…")
    check("runner_changed_this_round", runner_sha != before_sha)

    # ---- 8. checkpoints present with the registered hashes --------------
    ck_bad = []
    for entry in manifest.get("checkpoints_not_published", []):
        path = pathlib.Path(entry["path"])
        if not path.is_file():
            ck_bad.append(f"missing {path}")
        elif sha256_file(path) != entry["sha256"]:
            ck_bad.append(f"{path.name} hash drift")
    check("checkpoint_hashes_match", not ck_bad, "; ".join(ck_bad))

    # ---- 9. RUN.md's own table is consistent with the manifest ----------
    run_md = DEST / "RUN.md"
    table_bad: list[str] = []
    if run_md.is_file():
        text = run_md.read_text(encoding="utf-8")
        rows = re.findall(r"\| `([A-Za-z0-9_.]+)` \| *(\d+) *\| `([0-9a-f]{64})` \|",
                          text)
        for name, size, digest in rows:
            path = DEST / name
            where = "published"
            if not path.is_file() and (WORK / name).is_file():
                path = WORK / name        # e.g. the checkpoints, kept as assets
                where = "work copy"
            if not path.is_file():
                table_bad.append(f"{name}: listed in RUN.md, not on disk")
                continue
            if path.stat().st_size != int(size):
                table_bad.append(
                    f"{name} ({where}): bytes {path.stat().st_size} != {size}")
            if sha256_file(path) != digest:
                table_bad.append(f"{name} ({where}): sha256 mismatch")
    else:
        table_bad.append("RUN.md missing")
    check(f"run_md_table_matches_disk ({len(re.findall(r'`([0-9a-f]{64})`', run_md.read_text(encoding='utf-8')) if run_md.is_file() else 0)} hashes seen)",
          not table_bad, "; ".join(table_bad[:4]))

    say()
    if warnings:
        say("## warnings (non-fatal)")
        for warning in warnings:
            say(f"- {warning}")
        say()
    say(f"manifest.json sha256 {sha256_file(MANIFEST)}")
    say(f"failures: {len(failures)}")
    verdict = "PASS" if not failures else "FAIL"
    say(f"VERDICT: {verdict}")
    text = "\n".join(lines) + "\n"
    (WORK / "verify.out").write_text(text, encoding="utf-8")
    (DEST / "verify.out").write_text(text, encoding="utf-8")
    return 0 if not failures else 3


if __name__ == "__main__":
    sys.exit(main())
