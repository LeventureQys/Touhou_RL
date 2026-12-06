#!/usr/bin/env python3
"""v5.6.0 CURR-001 publish: copy this round's artefacts into
`Document/Update/Alpha/v5.6.0/evidence/CURR/` and write `manifest.json`.

Only **creates** files in a directory this round created.  With ``--refresh`` it
may replace a file only if that file is already this round's own (i.e. it is
listed in the existing manifest), and it records the replaced sha256s.

    /root/v400-venv/bin/python .tmp_v560_curr/publish.py [--refresh]
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import shutil
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
DEST = REPO / "Document" / "Update" / "Alpha" / "v5.6.0" / "evidence" / "CURR"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
BEFORE = WORK / "before_run" / "v432_fork_arm.py"
PREREG = REPO / "Document" / "Update" / "Alpha" / "v5.6.0" / \
    "PREREGISTRATION_CURR_001.md"
ENGINE = pathlib.Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern")
# Anything inside DEST whose mtime is at/after this instant was written by this
# round: the directory `evidence/CURR/` did not exist before it (v5.6.0 held only
# PREREGISTRATION_CURR_001.md), so "mtime >= round start" is proof of ownership.
ROUND_START_EPOCH = datetime.datetime.fromisoformat(
    "2026-11-21T22:55:00+08:00").timestamp()

# everything this round publishes (source name in .tmp_v560_curr -> kept as-is)
PUBLISHED = [
    "train_seed0.jsonl", "train_seed1.jsonl", "train_seed2.jsonl",
    "eval_armA_seed0.jsonl", "eval_armA_seed1.jsonl", "eval_armA_seed2.jsonl",
    "diagnostics.json", "RUN.md",
    "ab_compare.json", "preflight.json", "selfcheck_curr.json",
    "fidelity_v560.json", "audio_cfg_audit_self.json",
    "runner.diff", "diff_stats.json", "commands.tsv",
    "exec.sh", "compare_ab.py", "diagnostics.py", "selfcheck_curr.py",
    "audit_audio_self.py", "preflight.py", "publish.py", "verify.py",
    "make_run_md.py", "make_diff.py", "peek.py", "show_curr.py",
    "report_numbers.py", "recheck.py", "_make_scripts.py",
]
# companion files: copied if they exist, but their hashes are NOT frozen in the
# manifest because they rewrite themselves on every run (their own VERDICT line is
# the check).
COMPANION = ["verify.out"]
# files whose sha256 is recorded but which are NOT published (AGENTS.md §8.2:
# checkpoints are assets and stay in .tmp_v560_curr/)
CKPTS = ["curr_seed0.pt", "curr_seed1.pt", "curr_seed2.pt"]
# read-only inputs this round never modified
READONLY = [
    PREREG,
    REPO / ".tmp_v510_ladder" / "cfair_1200.jsonl",
    REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" / "T20" /
    "eval_armA_seed0.jsonl",
    REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" / "T20" /
    "eval_armA_seed1.jsonl",
    REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" / "T20" /
    "eval_armA_seed2.jsonl",
    REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH" /
    "eval_armA_seed0.jsonl",
    REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH" /
    "eval_armA_seed1.jsonl",
    REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH" /
    "eval_armA_seed2.jsonl",
    REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH" /
    "diagnostics.json",
    REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH" /
    "RUN.md",
    REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" / "T20" /
    "manifest.json",
]


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str]) -> int:
    refresh = "--refresh" in argv
    manifest_path = DEST / "manifest.json"
    previous: dict | None = None
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    DEST.mkdir(parents=True, exist_ok=True)

    created_by_round = set((previous or {}).get("created_by_this_round") or [])
    created_by_round |= {entry["name"] for entry in (previous or {}).get("published", [])}
    problems: list[str] = []
    refreshed: list[dict] = []
    published: list[dict] = []
    for name in PUBLISHED:
        src = WORK / name
        dst = DEST / name
        if not src.is_file():
            problems.append(f"missing source: {src}")
            continue
        src_sha = sha256_file(src)
        if dst.exists():
            dst_sha = sha256_file(dst)
            if dst_sha == src_sha:
                published.append({"name": name, "source": str(src), "dest": str(dst),
                                  "bytes": dst.stat().st_size, "sha256": src_sha,
                                  "copied": False, "already_identical": True})
                created_by_round.add(name)
                continue
            if not refresh or not (name in created_by_round
                                   or dst.stat().st_mtime >= ROUND_START_EPOCH):
                problems.append(
                    f"refusing to overwrite a file this round did not publish: {dst}")
                continue
            ownership = ("manifest" if name in created_by_round
                         else "mtime>=round_start (the directory did not exist "
                              "before this round)")
            shutil.copy2(src, dst)
            refreshed.append({"name": name, "sha256_before": dst_sha,
                              "sha256_after": src_sha, "bytes": dst.stat().st_size,
                              "ownership_evidence": ownership})
            published.append({"name": name, "source": str(src), "dest": str(dst),
                              "bytes": dst.stat().st_size, "sha256": src_sha,
                              "copied": True, "replaced_sha256_before": dst_sha})
            created_by_round.add(name)
            continue
        shutil.copy2(src, dst)
        published.append({"name": name, "source": str(src), "dest": str(dst),
                          "bytes": dst.stat().st_size, "sha256": src_sha,
                          "copied": True})
        created_by_round.add(name)

    ckpts = []
    for name in CKPTS:
        path = WORK / name
        if path.is_file():
            ckpts.append({"name": name, "path": str(path),
                          "bytes": path.stat().st_size, "sha256": sha256_file(path),
                          "published": False,
                          "why": "AGENTS.md §8.2: checkpoints are assets; they stay "
                                 "in .tmp_v560_curr/ and only their sha256 is "
                                 "registered"})
    companions = []
    for name in COMPANION:
        src = WORK / name
        dst = DEST / name
        if src.is_file():
            shutil.copy2(src, dst)
            companions.append({"name": name, "dest": str(dst),
                               "bytes": dst.stat().st_size,
                               "sha256_at_publish": sha256_file(dst),
                               "note": "companion: rewrites itself on every "
                                       "verify run, so its hash is not frozen here — "
                                       "its own VERDICT line is the check"})
    readonly = []
    for path in READONLY:
        readonly.append({"path": str(path), "exists": path.is_file(),
                         "sha256": sha256_file(path) if path.is_file() else None,
                         "bytes": path.stat().st_size if path.is_file() else None})

    diag = json.loads((WORK / "diagnostics.json").read_text(encoding="utf-8")) \
        if (WORK / "diagnostics.json").is_file() else {}
    ab = json.loads((WORK / "ab_compare.json").read_text(encoding="utf-8")) \
        if (WORK / "ab_compare.json").is_file() else {}
    fid = json.loads((WORK / "fidelity_v560.json").read_text(encoding="utf-8")) \
        if (WORK / "fidelity_v560.json").is_file() else {}
    audit = json.loads((WORK / "audio_cfg_audit_self.json").read_text(encoding="utf-8")) \
        if (WORK / "audio_cfg_audit_self.json").is_file() else {}
    selfcheck = json.loads((WORK / "selfcheck_curr.json").read_text(encoding="utf-8")) \
        if (WORK / "selfcheck_curr.json").is_file() else {}
    dev = (diag.get("dev") or {}).get("pooled") or {}
    train = (diag.get("train") or {}).get("pooled") or {}

    manifest = {
        "schema": "v560-curr-manifest/1",
        "round": "v5.6.0 CURR-001",
        "prereg": {"path": str(PREREG),
                   "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
        "generated_by": str(WORK / "publish.py"),
        "refresh": refresh,
        "published": published,
        "companions": companions,
        "created_by_this_round": sorted(created_by_round),
        "refreshed_in_place": refreshed,
        "supersedes_manifest_sha256": (sha256_file(manifest_path)
                                       if previous is not None else None),
        "checkpoints_not_published": ckpts,
        "runner": {
            "path": str(RUNNER), "sha256": sha256_file(RUNNER),
            "lines": len(RUNNER.read_text(encoding="utf-8").splitlines()),
            "before_path": str(BEFORE),
            "before_sha256": sha256_file(BEFORE) if BEFORE.is_file() else None,
            "before_lines": (len(BEFORE.read_text(encoding="utf-8").splitlines())
                             if BEFORE.is_file() else None),
            "change": "adds --learner curr; the default stays frozen",
            "learners": json.loads(
                (WORK / "preflight.json").read_text(encoding="utf-8")
            )["runner"]["learners"] if (WORK / "preflight.json").is_file() else None,
        },
        "engine": {"path": str(ENGINE),
                   "sha256": sha256_file(ENGINE) if ENGINE.is_file() else None},
        "verdicts": {
            "d3_fidelity_all_pass": fid.get("all_pass"),
            "d3_fidelity_assertions": {k: v.get("passed") for k, v
                                       in (fid.get("assertions") or {}).items()},
            "ab_verdict": ab.get("verdict"),
            "ab_per_learner": {k: v["records"]["identical_count_string"]
                               for k, v in (ab.get("pairs") or {}).items()},
            "selfcheck": {"passed": selfcheck.get("passed"),
                          "total": selfcheck.get("total"),
                          "verdict": selfcheck.get("verdict")},
            "audio_audible": audit.get("audible"),
            "audio_four_bytes_all_zero": audit.get("four_bytes_all_zero"),
        },
        "headline_counts": {
            "dev_n": dev.get("n"), "dev_mean": dev.get("mean"),
            "dev_median": dev.get("median"), "dev_max": dev.get("max"),
            "dev_marks": dev.get("marks"), "dev_full_segment": dev.get("full_segment"),
            "dev_degenerate_fraction": dev.get("degenerate_fraction"),
            "train_n": train.get("n"), "train_mean": train.get("mean"),
            "train_marks": train.get("marks"),
            "train_degenerate_fraction": train.get("degenerate_fraction"),
            "note": "counts only; no test, no interval, no p-value",
        },
        "read_only_inputs": readonly,
        "not_published_on_purpose": [
            "the three checkpoints (AGENTS.md §8.2; sha256 above)",
            "the per-run gate.json/summary.json trees under .tmp_v560_curr/work/runs/ "
            "(their sha256 are quoted in RUN.md §3.3 and diagnostics.json)",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"published {len(published)} files -> {DEST}")
    for entry in published:
        flag = " (refreshed)" if entry.get("replaced_sha256_before") else ""
        print(f"  {entry['name']:28s} {entry['bytes']:>9d}  {entry['sha256'][:16]}…"
              f"{flag}")
    for name in problems:
        print(f"PROBLEM: {name}")
    print(f"manifest.json sha256 {sha256_file(manifest_path)}")
    return 0 if not problems else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
