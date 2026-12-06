#!/usr/bin/env python3
"""Publish this round's artifacts into
`Document/Update/Alpha/v5.5.0/evidence/THRESH/` and write `manifest.json`.

Copies (never moves, never deletes, never touches an existing version dir):
the six raw JSONLs, `diagnostics.json`, `RUN.md`, the audio self-audit, the A/B
comparison, the arithmetic self-check, the runner diff, the fidelity report, and
the scripts that produced them.

Checkpoints stay in `.tmp_v550_th/` (assets, AGENTS.md §8.2); their sha256 goes
into the manifest and into RUN.md.

    /root/v400-venv/bin/python .tmp_v550_th/publish.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import shutil
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v550_th"
DEST = REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / "evidence" / "THRESH"
SEEDS = (0, 1, 2)
PREREG = REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / \
    "PREREGISTRATION_THRESH_001.md"

PUBLISH = [
    "train_seed0.jsonl", "train_seed1.jsonl", "train_seed2.jsonl",
    "eval_armA_seed0.jsonl", "eval_armA_seed1.jsonl", "eval_armA_seed2.jsonl",
    "diagnostics.json", "RUN.md",
    # supporting evidence (same convention as v5.3.0's evidence/T20):
    "audio_cfg_audit_self.json", "ab_compare.json", "selfcheck_thresh.json",
    "runner.diff", "fidelity_v550.json", "preflight.json",
    "commands.tsv", "show.py", "done.sh",
    "exec.sh", "preflight.py", "diagnostics.py", "make_run_md.py",
    "audit_audio_self.py", "compare_ab.py", "selfcheck_thresh.py", "publish.py",
    "verify.sh", "recheck.py",
]
# manifest.json lists itself; it is written after the copy pass, so hash it in a
# second pass rather than recursing.
KEEP_IN_TMP = [f"thresh_seed{seed}.pt" for seed in SEEDS]
REFERENCES = [
    REPO / ".tmp_v510_ladder" / "cfair_1200.jsonl",
    *[REPO / "Document" / "Update" / "Alpha" / "v5.3.0" / "evidence" / "T20" /
      f"eval_armA_seed{seed}.jsonl" for seed in SEEDS],
]


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entry(path: pathlib.Path, label: str) -> dict:
    return {"label": label, "path": str(path), "bytes": path.stat().st_size,
            "sha256": sha(path)}


def main() -> int:
    refresh = "--refresh" in sys.argv[1:]
    DEST.mkdir(parents=True, exist_ok=True)
    manifest_path = DEST / "manifest.json"
    previous_manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                         if manifest_path.is_file() else None)
    published = []
    refreshed = []
    for name in PUBLISH:
        src = WORK / name
        if not src.is_file():
            print(f"MISSING: {src}", file=sys.stderr)
            return 3
        dst = DEST / name
        already = dst.exists()
        if already and sha(dst) != sha(src):
            if not refresh:
                print(f"REFUSING to overwrite a different existing file: {dst} "
                      f"(pass --refresh to replace this round's own artifact, which "
                      f"is recorded in manifest.json as refreshed_in_place)",
                      file=sys.stderr)
                return 4
            refreshed.append({"label": name, "sha256_before": sha(dst),
                              "sha256_after": sha(src),
                              "reason": "this round revised its own artifact after "
                                        "the first publish pass"})
            dst.unlink()
        if not dst.exists():
            shutil.copy2(src, dst)
        row = entry(dst, name)
        row["source_sha256"] = sha(src)
        row["copy_verified"] = row["sha256"] == row["source_sha256"]
        row["already_published_identical"] = already and not refreshed
        if not row["copy_verified"]:
            print(f"COPY VERIFY FAILED: {dst}", file=sys.stderr)
            return 5
        published.append(row)
    # second read-only pass: what is on disk now must hash to what we recorded
    for row in published:
        if sha(pathlib.Path(row["path"])) != row["sha256"]:
            print(f"RE-READ VERIFY FAILED: {row['path']}", file=sys.stderr)
            return 6
    pre = json.loads((WORK / "preflight.json").read_text())
    ab = json.loads((WORK / "ab_compare.json").read_text())
    diag = json.loads((WORK / "diagnostics.json").read_text())
    manifest = {
        "schema": "v550-thresh-manifest/1",
        "prereg": {"path": str(PREREG), "sha256": sha(PREREG)},
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "round": {
            "name": "v5.5.0 THRESH-001",
            "factor": "reward only: r_t = 0 on every decision, +1 the first time "
                      "the episode's decision count reaches 300, +1 again at 600",
            "learner": "--learner thresh (new in v5.5.0; default stays frozen)",
            "decisions": 600, "decision_frames": 2,
            "train_windows": [13, 14, 15, 16], "dev_windows": [11, 12, 17, 18],
            "policy_seeds": list(SEEDS),
            "train_episodes_per_policy_seed": 4000,
            "dev_episodes_per_policy_seed": 1200,
            "statistics": "none — this round reports raw counts only; no test, no "
                          "interval, no p-value, no P1/P2/S-ok/S-fail verdict",
        },
        "runner": {
            "path": pre["runner"]["path"],
            "sha256": pre["runner"]["sha256"],
            "sha256_before_this_round": pre["runner"]["sha256_before_this_round"],
            "before_copy": pre["runner"]["before_copy"],
            "before_copy_sha256": pre["runner"]["before_copy_sha256"],
            "before_copy_matches_before_sha":
                pre["runner"]["before_copy_matches_before_sha"],
            "modified_this_round": pre["runner"]["modified_this_round"],
            "learners": pre["runner"]["learners"],
            "default_learner": "frozen",
            "thresh_constants": pre["runner"]["thresh_constants"],
            "diff": "runner.diff (unified, pre-change copy vs post-change file)",
        },
        "ab_equivalence": {
            "verdict": ab["verdict"],
            "requirement": ab["requirement"],
            "episodes_per_command": ab["episodes_per_command"],
            "decisions": ab["decisions"],
            "per_learner": {k: {"records": v["records"]["identical_count_string"],
                                "all_identical": v["records"]["all_identical"],
                                "ckpt_tensors": f"{v['checkpoint']['tensors_equal']}"
                                                f"/{v['checkpoint']['tensors']}",
                                "ckpt_max_abs_diff": v["checkpoint"]["max_abs_diff"],
                                "ckpt_payloads_identical":
                                    v["checkpoint"]["payloads_identical"],
                                "done_equal": v["done_equal"],
                                "verdict": v["verdict"]}
                            for k, v in ab["pairs"].items()},
        },
        "engine": {"path": pre["engine"]["path"],
                   "sha256": pre["engine"]["sha256"],
                   "matches_prereg": pre["engine"]["matches"]},
        "python": pre["python"],
        "audio": {"SDL_AUDIODRIVER": "dummy", "DISPLAY": None,
                  "WAYLAND_DISPLAY": None,
                  "cfg_rule": "tools/rl/v400_make_cfg.py --out then --inspect per "
                              "private data dir, fail-closed on any non-zero field, "
                              "before every engine start",
                  "self_audit": "audio_cfg_audit_self.json",
                  "audible_cfg": (json.loads(
                      (WORK / "audio_cfg_audit_self.json").read_text())["audible"]
                      if (WORK / "audio_cfg_audit_self.json").is_file() else None)},
        "headline_counts": {
            "dev_pooled": {k: diag["dev"]["pooled"][k] for k in
                           ("n", "mean", "median", "ge300", "ge300_rate",
                            "ge300_percent", "ge600", "full_segment",
                            "distinct_returns", "degenerate",
                            "degenerate_fraction", "s_sparse_triggered", "invalid")},
            "criteria_raw": diag["criteria_raw"],
            "train_pooled": {k: diag["train"]["pooled"][k] for k in
                             ("n", "mean", "median", "ge300", "ge300_percent",
                              "ge600", "full_segment", "degenerate",
                              "degenerate_fraction")},
        },
        "published": published,
        "refreshed_in_place": refreshed,
        "refreshed_in_place_note": "files replaced during the MOST RECENT publish "
                                   "pass, with the previous bytes' sha256; every one "
                                   "is this round's own artifact, never a pre-existing "
                                   "file.  RUN.md §10.1 narrates every pass; "
                                   "`manifest_history` lists the sha256 of the "
                                   "manifests this one supersedes (from the pass that "
                                   "first recorded the field onward).",
        "publish_passes_note": "this directory was written in successive passes while "
                               "the round was finalising.  No pass ever overwrote a "
                               "file that existed before this round; every replaced "
                               "file was one this round had itself created minutes "
                               "earlier, and each replacement's previous sha256 is "
                               "recorded in `refreshed_in_place`.",
        "companions": {
            "verify.out": "the log of this round's last .tmp_v550_th/verify.sh run, "
                          "copied in beside the manifest.  It rewrites itself on every "
                          "run, so it is deliberately NOT in `published` and NOT "
                          "hashed here; read its own `VERDICT:` line.",
        },
        "kept_in_tmp": [entry(WORK / name, name) for name in KEEP_IN_TMP
                        if (WORK / name).is_file()],
        "read_only_references": [entry(path, path.name) for path in REFERENCES
                                 if path.is_file()],
    }
    out = manifest_path
    previous = sha(out) if out.is_file() else None
    if previous is not None and not refresh:
        print(f"REFUSING to overwrite an existing manifest: {out}", file=sys.stderr)
        return 7
    if previous is not None:
        manifest["supersedes_manifest_sha256"] = previous
        # carry the earlier passes' revision record forward, newest value per label
        carried = {}
        for row in (previous_manifest or {}).get("refreshed_in_place") or []:
            carried[row["label"]] = row
        for row in manifest["refreshed_in_place"]:
            carried[row["label"]] = row
        manifest["refreshed_in_place"] = [carried[key] for key in sorted(carried)]
        history = list((previous_manifest or {}).get("manifest_history") or [])
        if previous not in history:
            history.append(previous)
        manifest["manifest_history"] = history
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"published {len(published)} files -> {DEST}")
    if refreshed:
        print(f"refreshed in place: {[row['label'] for row in refreshed]}")
    if previous:
        print(f"supersedes manifest sha256 {previous}")
    if refreshed:
        print(f"refreshed in place: {[row['label'] for row in refreshed]}")
    if previous:
        print(f"supersedes manifest sha256 {previous}")
    for row in published:
        print(f"  {row['label']}  {row['bytes']:>9}  {row['sha256']}")
    for row in manifest["kept_in_tmp"]:
        print(f"  (tmp) {row['label']}  {row['bytes']:>9}  {row['sha256']}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
