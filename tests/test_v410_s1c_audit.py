"""WP03.1c tests — clean-train D410-S1 merge + seed-policy audit.

Every fixture is a synthetic shard tree shaped exactly like the real one (obs
``.npy`` planes, shard ``labels.jsonl``, ``shard.json``, a work-level
``labels.jsonl`` carrying the ``verified`` detail and a calibrated
``labels_v410.jsonl``) plus the two relabel manifests the audit merges.  The
fixtures pin the seed-policy contract (the WP03.1b train/dev defect), the
merge/duplicate contract and the fail-closed paths; the real 20-train-seed set
is produced by the WP03.1c collection run and audited into
``Document/Update/Alpha/v4.1.0/evidence/WP03/s1c_full_audit.json``.

No test launches the game, trains or collects data.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS = REPO_ROOT / "tools" / "rl"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import v410_s1c_audit as sa  # noqa: E402  (path bootstrap first)

#: Decisions per fixture shard (tiny: the audit must not need real volume).
DECISIONS = 3
#: ``frames_per_decision`` of every fixture shard.
FRAMES_PER_DECISION = 4


# ---------------------------------------------------------------------------
# fixture builders
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def decision_hash(seed: int, index: int) -> str:
    return hashlib.sha256(f"{seed}:{index}".encode("utf-8")).hexdigest()[:16]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def build_shard(
    root: Path,
    *,
    shard: str,
    seed: int,
    stage: int = 0,
    decisions: int = DECISIONS,
    tamper_obs: bool = False,
    drop_work: bool = False,
    drop_calibrated: bool = False,
    duplicate_index_base: int = 0,
) -> dict:
    """Write one shard tree and return its relabel-manifest entry."""
    shard_dir = root / "d1" / "shards" / shard
    work_dir = root / "work" / shard
    shard_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(abs(hash((shard, seed))) % 2**32)
    planes = {}
    for plane, rest in sa.PLANE_SHAPES.items():
        array = rng.integers(0, 256, size=(decisions, *rest), dtype=np.uint8)
        path = shard_dir / "obs" / sa.PLANE_FILES[plane]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
        planes[plane] = {
            "shape": [decisions, *rest],
            "dtype": "|u1",
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    if tamper_obs:
        path = shard_dir / "obs" / sa.PLANE_FILES["play96x112"]
        array = np.load(path)
        array[0, 0, 0, 0] = (int(array[0, 0, 0, 0]) + 1) % 256
        np.save(path, array)

    label_rows = []
    for index in range(decisions):
        absolute = index + duplicate_index_base
        label_rows.append({
            "kind": "decision",
            "decision": absolute,
            "frame": (index + 1) * FRAMES_PER_DECISION,
            "decision_frame": index * FRAMES_PER_DECISION,
            "hash_pre": {"hash": decision_hash(seed, index), "frames": index * FRAMES_PER_DECISION},
            "hash_post": {"hash": decision_hash(seed, index + 1),
                          "frames": (index + 1) * FRAMES_PER_DECISION},
        })
    write_jsonl(shard_dir / "labels.jsonl", label_rows)

    write_json(shard_dir / "shard.json", {
        "shard": shard,
        "stage_index": stage,
        "seed": seed,
        "start_mode": "shard",
        "decision_count": decisions,
        "frames_per_decision": FRAMES_PER_DECISION,
        "stage_frames": [0, decisions * FRAMES_PER_DECISION],
        "obs_spec_version": sa.OBS_SPEC_VERSION,
        "obs_spec_digest": sa.FROZEN_OBS_SPEC_DIGEST,
        "obs": planes,
        "labels": {"sha256": sha256_file(shard_dir / "labels.jsonl")},
        "stop_reason": "stage_changed",
        "stage_clear": True,
        "deaths_observed": 0,
    })

    work_rows = [{
        "kind": "report",
        "status": "ok",
        "stage": stage,
        "seed": seed,
        "decisions": decisions,
        "committed_frames_per_decision": FRAMES_PER_DECISION,
        "stop_reason": "stage_changed",
        "stage_clear": True,
        "deaths_observed": 0,
    }]
    for index in range(decisions):
        work_rows.append({
            "kind": "decision",
            "decision": index,
            "frame": (index + 1) * FRAMES_PER_DECISION,
            "hash_pre": {"hash": decision_hash(seed, index),
                         "frames": index * FRAMES_PER_DECISION},
            "hash_post": {"hash": decision_hash(seed, index + 1),
                          "frames": (index + 1) * FRAMES_PER_DECISION},
            "verified": [{
                "first_action": 1,
                "duration": 2,
                "died": False,
                "death_frame": None,
                "margin": 16.0,
                "frames_advanced": 32,
                "max_position_error": 0.5,
                "trajectory_matches": True,
                "events": [],
                "end_xy": [168.0, 384.0],
            }],
        })
    work_labels = work_dir / "labels.jsonl"
    if drop_work:
        work_labels.write_text("", encoding="utf-8")
        work_labels.unlink()
    else:
        write_jsonl(work_labels, work_rows)

    calibrated_rows = [
        {
            "decision": index,
            "decision_frame": index * FRAMES_PER_DECISION,
            "query_status": ["verified"],
            "survival_status": ["verified_alive"],
            "verified": work_rows[index + 1]["verified"],
            "obs": {"shard": shard, "row": index,
                    "decision_frame": index * FRAMES_PER_DECISION,
                    "planes": {plane: f"obs/{sa.PLANE_FILES[plane]}"
                               for plane in sa.PLANES}},
        }
        for index in range(decisions)
    ]
    calibrated = root / "relabel" / shard / "labels_v410.jsonl"
    if drop_calibrated:
        pass
    else:
        write_jsonl(calibrated, calibrated_rows)

    return {
        "shard": shard,
        "stage": stage,
        "seed": seed,
        "decisions": decisions,
        "shard_decisions": decisions,
        "work_decisions": decisions,
        "trimmed_decisions": 0,
        "counts": {"alive": decisions, "dead": 0, "unknown": 0,
                   "model_mismatch": 0, "horizon_missing": 0,
                   "verified_plans_total": decisions},
        "inputs": {
            "shard_dir": str(shard_dir),
            "work_dir": str(work_dir),
            "work_labels": {
                "path": str(work_labels),
                "sha256": sha256_file(work_labels) if work_labels.is_file() else None,
                "rows": None if not work_labels.is_file() else decisions + 1,
            },
        },
        "obs": {"planes": {plane: {"sha256": planes[plane]["sha256"]}
                           for plane in sa.PLANES}},
        "labels_output": {
            "path": str(calibrated),
            "sha256": sha256_file(calibrated) if calibrated.is_file() else None,
            "rows": decisions if calibrated.is_file() else None,
            "written": calibrated.is_file(),
        },
        "alignment": {"trimmed_decisions": 0, "verified_pairs": decisions},
    }


def build_manifests(
    root: Path,
    *,
    existing_seeds=(1, 2, 3, 4, 5, 6, 7, 8),
    new_seeds=(9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
    **shard_kwargs,
) -> tuple[dict, dict, Path, Path]:
    existing_entries = [
        build_shard(root, shard=f"d1-s0d1-n3300-seed{seed}-shard", seed=seed, **shard_kwargs)
        for seed in existing_seeds
    ]
    new_entries = [
        build_shard(root, shard=f"d1-s0d1-n3300-seed{seed}-shard", seed=seed, **shard_kwargs)
        for seed in new_seeds
    ]
    existing_manifest = {"schema": "v410-relabel-manifest/1", "shards": existing_entries}
    new_manifest = {"schema": "v410-relabel-manifest/1", "shards": new_entries}
    existing_path = root / "existing_manifest.json"
    new_path = root / "new_manifest.json"
    write_json(existing_path, existing_manifest)
    write_json(new_path, new_manifest)
    return existing_manifest, new_manifest, existing_path, new_path


def audit_of(root: Path, existing_path: Path, new_path: Path) -> dict:
    return sa.build_audit(
        repo_root=root,
        existing_manifest=existing_path,
        new_manifest=new_path,
        hash_obs=True,
        command=["test"],
    )


# ---------------------------------------------------------------------------
# seed policy
# ---------------------------------------------------------------------------
def test_seed_class_train():
    for seed in (1, 9, 20, 999, 1100, 49999):
        assert sa.seed_class(seed) == "train", seed
        assert sa.is_train_seed(seed) is True


def test_seed_class_dev_block():
    for seed in (1000, 1001, 1050, 1099):
        assert sa.seed_class(seed) == "dev", seed
        assert sa.is_train_seed(seed) is False


def test_seed_class_confirm_block():
    for seed in (60000, 60100, 60199):
        assert sa.seed_class(seed) == "confirm", seed
        assert sa.is_train_seed(seed) is False


def test_seed_class_out_of_range():
    for seed in (0, -1, 50000, 70000):
        assert sa.seed_class(seed) == "out_of_range", seed
        assert sa.is_train_seed(seed) is False


def test_seed_class_rejects_bool():
    with pytest.raises(sa.S1CAuditError):
        sa.seed_class(True)  # type: ignore[arg-type]


def test_seed_policy_accepts_clean_train_set():
    report = sa.seed_policy_report(
        range(1, 21), existing_seeds=range(1, 9), new_seeds=range(9, 21)
    )
    assert report["passed"] is True
    assert report["unique_seeds"] == 20
    assert report["rejected_seeds"] == []
    assert report["dev_overlap"] == []
    assert report["confirm_overlap"] == []
    assert all(check["ok"] for check in report["checks"])


def test_seed_policy_rejects_the_wp031b_train_dev_mix():
    """The exact WP03.1b defect: train seeds 1-8 merged with dev seeds 1000-1011."""
    mixed = list(range(1, 9)) + list(range(1000, 1012))
    report = sa.seed_policy_report(mixed)
    assert report["passed"] is False
    assert report["unique_seeds"] == 20  # the count alone would still "pass"
    assert report["dev_overlap"] == list(range(1000, 1012))
    names = {check["name"] for check in report["checks"] if not check["ok"]}
    assert {"seeds_all_train", "seeds_no_dev", "seeds_match_s1c_plan"} <= names
    assert any("dev seeds selected" in reason for reason in report["reasons"])


def test_seed_policy_rejects_confirm_seed():
    seeds = list(range(1, 20)) + [60005]
    report = sa.seed_policy_report(seeds)
    assert report["passed"] is False
    assert report["confirm_overlap"] == [60005]


def test_seed_policy_rejects_out_of_range_seed():
    seeds = list(range(1, 20)) + [50000]
    report = sa.seed_policy_report(seeds)
    assert report["passed"] is False
    assert report["out_of_range"] == [50000]


def test_seed_policy_requires_the_plan_seeds():
    report = sa.seed_policy_report(range(21, 41))
    assert report["passed"] is False
    assert report["missing_from_plan"] == list(range(1, 21))
    assert report["unexpected"] == list(range(21, 41))


# ---------------------------------------------------------------------------
# merge + verdict helpers
# ---------------------------------------------------------------------------
def test_merge_records_detects_duplicate_decision_keys():
    keys = [(1, 0, index) for index in range(3)]
    records = [
        {"shard": "a", "seed": 1, "stage": 0, "decisions": 3,
         "_keys": keys, "_hashes": ["h0", "h1", "h2"], "obs": {},
         "obs_rows_match_decisions": True, "labels_rows_match_decisions": True},
        {"shard": "b", "seed": 1, "stage": 0, "decisions": 3,
         "_keys": keys, "_hashes": ["h0", "h1", "h2"], "obs": {},
         "obs_rows_match_decisions": True, "labels_rows_match_decisions": True},
    ]
    merged = sa.merge_records(records)
    assert merged["duplicate_decision_keys"] == 3
    assert merged["unique_decisions"] == 3
    assert merged["total_decisions"] == 6
    assert merged["duplicate_hash_pre"] == 3


def test_combine_verdict_matrix():
    assert sa.combine_verdict(seed_policy_passed=True, integrity_ok=True,
                              coverage_passed=True, shortfall_decisions=0,
                              shortfall_seeds=0)["status"] == "passed"
    policy = sa.combine_verdict(seed_policy_passed=False, integrity_ok=True,
                                coverage_passed=True, shortfall_decisions=0,
                                shortfall_seeds=0)
    assert policy == {"passed": False, "status": "failed_seed_policy"}
    integrity = sa.combine_verdict(seed_policy_passed=True, integrity_ok=False,
                                   coverage_passed=True, shortfall_decisions=0,
                                   shortfall_seeds=0)
    assert integrity == {"passed": False, "status": "failed_integrity"}
    short = sa.combine_verdict(seed_policy_passed=True, integrity_ok=True,
                               coverage_passed=False, shortfall_decisions=10,
                               shortfall_seeds=0)
    assert short == {"passed": False, "status": "shortfall"}
    broken = sa.combine_verdict(seed_policy_passed=True, integrity_ok=True,
                                coverage_passed=False, shortfall_decisions=0,
                                shortfall_seeds=0)
    assert broken == {"passed": False, "status": "failed_label_coverage"}


# ---------------------------------------------------------------------------
# end-to-end over the fixture manifests
# ---------------------------------------------------------------------------
def test_audit_clean_train_set_is_shortfall_not_passed(tmp_path):
    _old, _new, existing_path, new_path = build_manifests(tmp_path)
    audit = audit_of(tmp_path, existing_path, new_path)

    assert audit["seed_policy"]["passed"] is True
    assert audit["seed_policy"]["seeds"] == list(range(1, 21))
    assert audit["seed_policy"]["dev_overlap"] == []
    assert audit["unique_seeds"] == 20
    assert audit["total_decisions"] == 20 * DECISIONS
    assert audit["observations_present"] is True
    assert audit["duplicate_decision_keys"] == 0
    assert audit["integrity"]["passed"] is True
    # 60 decisions is far below 50,000: shortfall, never a pass.
    assert audit["passed"] is False
    assert audit["status"] == "shortfall"
    assert audit["shortfall_decisions"] == sa.S1_MIN_DECISIONS - 20 * DECISIONS
    assert audit["shortfall_seeds"] == 0
    assert audit["against_s1"]["passed"] is False
    # the S1_REVIEW rejection points are answered, not hidden
    items = {item["id"]: item for item in audit["review_response"]["items"]}
    assert all(item["ok"] for item in items.values())


def test_audit_dev_seed_in_new_side_fails_seed_policy(tmp_path):
    _old, _new, existing_path, new_path = build_manifests(
        tmp_path, new_seeds=(9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 1000)
    )
    audit = audit_of(tmp_path, existing_path, new_path)

    assert audit["passed"] is False
    assert audit["status"] == "failed_seed_policy"
    assert audit["seed_policy"]["dev_overlap"] == [1000]
    assert audit["unique_seeds"] == 20  # still 20 seeds: only the policy catches it
    assert audit["seed_policy"]["passed"] is False
    items = {item["id"]: item for item in audit["review_response"]["items"]}
    assert items["train_dev_mix"]["ok"] is False
    assert items["dev_leak_into_wp05"]["ok"] is False


def test_audit_tampered_obs_fails_integrity(tmp_path):
    _old, _new, existing_path, new_path = build_manifests(tmp_path, tamper_obs=True)
    audit = audit_of(tmp_path, existing_path, new_path)

    assert audit["integrity"]["passed"] is False
    assert audit["passed"] is False
    assert audit["status"] == "failed_integrity"
    assert any("sha256" in problem for problem in audit["integrity"]["problems"])


def test_audit_missing_work_labels_fails_integrity(tmp_path):
    _old, _new, existing_path, new_path = build_manifests(tmp_path, drop_work=True)
    audit = audit_of(tmp_path, existing_path, new_path)

    assert audit["integrity"]["passed"] is False
    assert any("work labels missing" in problem
               for problem in audit["integrity"]["problems"])


def test_audit_missing_calibrated_labels_fails_integrity(tmp_path):
    _old, _new, existing_path, new_path = build_manifests(tmp_path, drop_calibrated=True)
    audit = audit_of(tmp_path, existing_path, new_path)

    assert audit["integrity"]["passed"] is False
    assert any("calibrated labels missing" in problem
               for problem in audit["integrity"]["problems"])


def test_audit_duplicate_seed_fails(tmp_path):
    """A seed collected twice: 20 distinct seeds, but duplicate decision keys."""
    _old, new, existing_path, new_path = build_manifests(tmp_path)
    new["shards"].append(dict(new["shards"][0]))  # seed 9 appears twice
    write_json(new_path, new)
    audit = audit_of(tmp_path, existing_path, new_path)

    assert audit["duplicate_decision_keys"] == DECISIONS
    assert audit["unique_seeds"] == 20
    assert audit["passed"] is False
    names = {check["name"] for check in audit["integrity"]["checks"] if not check["ok"]}
    assert "duplicate_decision_keys_zero" in names


def test_cli_writes_the_audit_and_returns_not_passed(tmp_path):
    _old, _new, existing_path, new_path = build_manifests(tmp_path)
    out = tmp_path / "audit.json"
    code = sa.main([
        "--existing-manifest", str(existing_path),
        "--new-manifest", str(new_path),
        "--out", str(out),
        "--quiet",
    ])
    assert code == sa.EXIT_NOT_PASSED
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == sa.AUDIT_SCHEMA
    assert payload["passed"] is False
    assert payload["seed_policy"]["passed"] is True


def test_cli_missing_manifest_returns_input_error(tmp_path):
    code = sa.main([
        "--existing-manifest", str(tmp_path / "nope.json"),
        "--new-manifest", str(tmp_path / "nope2.json"),
        "--out", str(tmp_path / "audit.json"),
        "--quiet",
    ])
    assert code == sa.EXIT_INPUT_ERROR
    assert not (tmp_path / "audit.json").exists()
