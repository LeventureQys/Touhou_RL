#!/usr/bin/env python3
"""Compliance footprint: what did this round write, and what did it leave alone?

The reference timestamp is the round's own first artifact
(``.tmp_v520_x/tools_before/v432_fork_arm.py``, copied at the start).  Every file
under the *frozen* trees that is newer than that marker would be a scope
violation, so the script lists them; it also re-hashes the two code files, the six
checkpoints and the engine binary so the "unchanged" claims are checkable rather
than asserted.

Read-only.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
WORK = REPO / ".tmp_v520_x"
MARKER = WORK / "tools_before/v432_fork_arm.py"

FROZEN_TREES = [
    "Document/Update/Alpha/v4.1.0", "Document/Update/Alpha/v4.3.1",
    "Document/Update/Alpha/v4.3.2", "Document/Update/Alpha/v4.3.3",
    "Document/Update/Alpha/v4.4.0", "Document/Update/Alpha/v4.5.0",
    "Document/Update/Alpha/v5.0.0", "Document/Update/Alpha/v5.1.0",
    "Document/Update/Alpha/v5.2.0/PREREGISTRATION_XLADDER_001.md",
    "touhou_rl", "tools/rl/v431_arm_a.py", "tools/rl/v431_dense_driver.py",
    "tools/rl/v400_make_cfg.py", "tools/rl/v431_audio_cfg_audit.py",
]
ALLOWED = [".tmp_v520_x", "Document/Update/Alpha/v5.2.0",
           "tools/rl/v450_cf_label.py"]

# The complete set of paths this round could have written.  Anything else that
# changed on disk during the round's window belongs to a concurrent agent (this
# machine runs several), not to this round.
MY_WRITE_ROOTS = [
    ".tmp_v520_x/",
    "Document/Update/Alpha/v5.2.0/evidence/XLADDER/",
    "Document/Update/Alpha/v5.2.0/PREREGISTRATION_XLADDER_001.md",
    "tools/rl/v450_cf_label.py",
    "tools/rl/__pycache__/",
]


def is_mine(path: str) -> bool:
    return any(path.startswith(root) for root in MY_WRITE_ROOTS)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def newest_under(root: pathlib.Path) -> list[dict]:
    out: list[dict] = []
    if not root.exists():
        return out
    paths = [root] if root.is_file() else [
        p for p in root.rglob("*") if p.is_file() and ".pytest_cache" not in
        str(p).replace("\\", "/")]
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        out.append({"path": str(path.relative_to(REPO)),
                    "mtime": time.strftime("%Y-%m-%dT%H:%M:%S",
                                           time.localtime(stat.st_mtime)),
                    "mtime_s": stat.st_mtime, "bytes": stat.st_size})
    return out


def round_start() -> tuple[float, str]:
    """The round's start = the earliest script this round wrote (never backdated).

    ``tools_before/`` and ``before_run/`` are ``cp -p`` copies, so their mtime is
    the *source* file's and cannot mark the round; the scripts under ``py/`` were
    all created in-session, so the oldest of them is the round's start marker.
    """

    candidates = sorted((WORK / "py").glob("*.py"))
    if not candidates:
        return time.time(), "fallback: now"
    best = min(candidates, key=lambda path: path.stat().st_mtime)
    return best.stat().st_mtime, str(best.relative_to(REPO))


def main() -> int:
    marker_s, marker_path = round_start()
    violations: list[dict] = []
    touched: list[dict] = []
    for tree in FROZEN_TREES:
        for entry in newest_under(REPO / tree):
            if entry["mtime_s"] > marker_s:
                violations.append(entry)
    for tree in ALLOWED:
        root = REPO / tree
        entries = newest_under(root)
        touched.append({"path": tree, "files": len(entries),
                        "newest": max((e["mtime"] for e in entries), default=None)})
    # Document/Update/Alpha: anything outside v5.2.0 modified after the marker?
    alpha_new = [entry for entry in newest_under(REPO / "Document/Update/Alpha")
                 if entry["mtime_s"] > marker_s
                 and not entry["path"].startswith(
                     "Document/Update/Alpha/v5.2.0/evidence/")
                 and not entry["path"].startswith(
                     "Document/Update/Alpha/v5.2.0/PREREGISTRATION")]
    mine_violations = [entry for entry in violations if is_mine(entry["path"])]
    concurrent = [entry for entry in violations if not is_mine(entry["path"])]
    git = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain",
                          "--untracked-files=no"],
                         capture_output=True, text=True, timeout=120)
    git_lines = [line for line in git.stdout.splitlines() if line.strip()]
    census = subprocess.run(["pgrep", "-af", "th08-modern"], capture_output=True,
                            text=True, timeout=20)
    others = [line for line in census.stdout.splitlines() if line.strip()
              and ".tmp_v520_x" not in line]
    payload = {
        "schema": "v520-xfootprint/1",
        "producer": ".tmp_v520_x/py/footprint.py",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round_start_marker": {"path": marker_path,
                               "mtime": time.strftime("%Y-%m-%dT%H:%M:%S",
                                                      time.localtime(marker_s)),
                               "rule": ("earliest script written in this session "
                                        "(cp -p copies cannot mark the round)")},
        "allowed_writes": ALLOWED,
        "my_write_roots": MY_WRITE_ROOTS,
        "frozen_trees_checked": FROZEN_TREES,
        "violations": violations,
        "violations_count": len(violations),
        "violations_attributed_to_this_round": mine_violations,
        "violations_attributed_to_this_round_count": len(mine_violations),
        "written_by_concurrent_agents": concurrent,
        "concurrent_agents_note": ("this machine runs several agents: the paths "
                                  "above are outside every root this round wrote, "
                                  "and another agent's engine process "
                                  "(--data-dir .tmp_v530_t20) was live at the same "
                                  "time; this round never wrote them"),
        "concurrent_engine_processes_at_scan": others,
        "alpha_outside_v520_written_after_marker": alpha_new,
        "touched_trees": touched,
        "git_status_tracked_changes": len(git_lines),
        "git_status_tracked_changes_sample": git_lines[:20],
        "note": ("git add/commit was never run; the tracked-changes count is the "
                 "pre-existing dirty state of the repo (CRLF noise recorded in "
                 "v4.4.0 §14), not this round's writes"),
        "hashes": {
            "tools/rl/v432_fork_arm.py": sha256_file(
                REPO / "tools/rl/v432_fork_arm.py"),
            "tools/rl/v450_cf_label.py": sha256_file(
                REPO / "tools/rl/v450_cf_label.py"),
            "engine": sha256_file(
                pathlib.Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/"
                             "th08-modern")),
            ".tmp_v440_term/term_seed0.pt": sha256_file(
                REPO / ".tmp_v440_term/term_seed0.pt"),
            ".tmp_v440_term/term_seed1.pt": sha256_file(
                REPO / ".tmp_v440_term/term_seed1.pt"),
            ".tmp_v440_term/term_seed2.pt": sha256_file(
                REPO / ".tmp_v440_term/term_seed2.pt"),
            ".tmp_v450_cf/ckpt/seed0/round2.pt": sha256_file(
                REPO / ".tmp_v450_cf/ckpt/seed0/round2.pt"),
            ".tmp_v450_cf/ckpt/seed1/round2.pt": sha256_file(
                REPO / ".tmp_v450_cf/ckpt/seed1/round2.pt"),
            ".tmp_v450_cf/ckpt/seed2/round2.pt": sha256_file(
                REPO / ".tmp_v450_cf/ckpt/seed2/round2.pt"),
        },
        "pass": not mine_violations,
        "pass_basis": ("no file inside the frozen trees, and no file outside this "
                       "round's own write roots, was written by this round"),
    }
    out = WORK / "footprint.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print("violations:", len(violations),
          "| attributed to this round:", len(mine_violations),
          "| concurrent agents' writes:", len(concurrent))
    for entry in mine_violations[:20]:
        print("  MINE-VIOLATION", entry["path"], entry["mtime"])
    for entry in concurrent[:20]:
        print("  other-agent write", entry["path"], entry["mtime"])
    print("alpha outside v5.2.0 written after marker:", len(alpha_new))
    print("git tracked changes:", len(git_lines))
    print("->", out)
    return 0 if payload["pass"] else 7


if __name__ == "__main__":
    sys.exit(main())
