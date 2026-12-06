"""WP01 fail-closed evidence checker tests.

Every evidence directory is synthesised under ``tmp_path`` from the shape of the
real files under ``Document/Update/Alpha/v4.1.0/evidence/WP01``.  The tests do
not launch the game, train, collect data or touch sealed assets.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from touhou_rl.v410 import evidence as ev
from touhou_rl.v410 import wp01

SHA = "a" * 64

PARITY = "parity.json"
CONSISTENCY = "consistency.json"
PIXELS = "pixels.json"
STABILITY = "stability-30min.json"
BOUNDARY = "boundary.json"
BASELINES = "baselines.json"
SEED_SENSITIVITY = "seed_sensitivity.json"


# ---------------------------------------------------------------------------
# synthetic evidence matching the recorded real structure
# ---------------------------------------------------------------------------


def _parity() -> dict[str, Any]:
    return {
        "schema": "v410-wp011a-parity/1",
        "generated_at": "2026-11-12T16:20:17+00:00",
        "tolerances": {"cpu_offline_vs_online": 1e-5, "cpu_vs_cuda": 1e-4},
        "checks": {
            "offline_vs_online_batch1": {
                "check": "offline_vs_online",
                "batch_size": 1,
                "tolerance": 1e-5,
                "max_abs": 0.0,
                "argmax_all_equal": True,
                "argmax_match": 1,
                "argmax_total": 1,
                "passed": True,
            },
            "cpu_vs_cuda_batch1": {
                "check": "cpu_gpu_parity",
                "batch_size": 1,
                "skipped": False,
                "tolerance": 1e-4,
                "max_abs": 2.384185791015625e-07,
                "argmax_all_equal": True,
                "argmax_match": 1,
                "argmax_total": 1,
                "passed": True,
            },
        },
        "cuda_skipped": False,
        "skip_reason": None,
        "environment": {"python": "3.12.10", "cuda_available": True},
        "passed": True,
    }


def _seed_record(seed: int, *, resets: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "seed": seed,
        "frames": 3000,
        "identical": True,
        "mismatch_count": 0,
        "first_mismatch_frame": None,
        "mismatch_details": [],
        "reset_hash_mismatch": False,
        "errors": 0,
        "stale": 0,
    }
    if resets is not None:
        record["resets"] = resets
    return record


def _stability_resets(count: int, *, cut_at: int | None = None) -> list[dict[str, Any]]:
    """Reset records shaped like ``stability-30min.json`` (budget_cut per reset)."""
    resets: list[dict[str, Any]] = []
    for index in range(count):
        cut = index == cut_at
        resets.append(
            {
                "reset": index,
                "iteration": index,
                "requested_frames": 1000,
                "frames": 399 if cut else 1000,
                "mismatch": 0,
                "stale": 0,
                "errors": 0,
                "budget_cut": cut,
            }
        )
    return resets


def _consistency() -> dict[str, Any]:
    return {
        "schema": "v410-consistency/1",
        "status": "pass",
        "generated_utc": "2026-11-12T16:19:00Z",
        "mode": "frames",
        "config": {
            "seeds": [1, 2, 3],
            "resets": 3,
            "frames": 1000,
            "role": "shadow",
            "pattern": "idle",
            "pixel_check": False,
        },
        "seeds": [_seed_record(seed) for seed in (1, 2, 3)],
        "cross_seed": [{"a": 1, "b": 2, "first_divergence_frame": 0, "identical": False}],
        "pixel_check": {"enabled": False, "every": 25, "identical": None, "samples": 0},
        "totals": {"frames": 9000, "resets": 9, "errors": 0, "stale": 0},
        "failures": [],
    }


def _pixels() -> dict[str, Any]:
    return {
        "schema": "v410-consistency/1",
        "status": "pass",
        "mode": "frames",
        "config": {
            "seeds": [1],
            "resets": 2,
            "frames": 200,
            "role": "env",
            "pattern": "idle",
            "pixel_check": True,
        },
        "seeds": [_seed_record(1)],
        "cross_seed": [],
        "pixel_check": {"enabled": True, "every": 25, "identical": True, "samples": 16},
        "totals": {"frames": 400, "resets": 2, "errors": 0, "stale": 0},
        "failures": [],
    }


def _stability() -> dict[str, Any]:
    return {
        "schema": "v410-consistency/1",
        "status": "pass",
        "mode": "stability",
        "config": {
            "seeds": [1, 2, 3],
            "resets": 3,
            "frames": 1000,
            "role": "shadow",
            "minutes": 30.0,
        },
        "seeds": [
            _seed_record(1, resets=_stability_resets(3)),
            _seed_record(2, resets=_stability_resets(3)),
            _seed_record(3, resets=_stability_resets(3)),
        ],
        "cross_seed": [],
        "pixel_check": {"enabled": False, "every": 25, "identical": None, "samples": 0},
        "totals": {"frames": 1038399, "resets": 1039, "errors": 0, "stale": 0},
        "stability": {
            "minutes": 30.0,
            "iterations": 1039,
            "frames": 1038399,
            "errors": 0,
            "stale": 0,
            "wall_seconds": 1800.003,
            "seeds_identical": True,
        },
        "failures": [],
    }


def _boundary() -> dict[str, Any]:
    return {
        "schema": "v410-boundary-evidence/1",
        "wp": "WP01.2a",
        "generated_at": "2026-11-13T00:31:00+08:00",
        "activity": {
            "game_launched": False,
            "trained": False,
            "collected_data": False,
            "touched_sealed_assets": False,
        },
        "pytest": {
            "target": "tests/test_v410_boundary.py",
            "collected": 151,
            "passed": 151,
            "failed": 0,
            "skipped": 0,
            "error": 0,
            "exit_code": 0,
            "counts_kind": "test cases, not game outcomes",
        },
        "policy_stub": {
            "class": "StrictPixelPolicy",
            "status": "interface stub, not a capability claim",
            "capability_claim": False,
            "trained": False,
        },
        "not_claimed": [
            "does not claim policy capability, convergence, win rate or sample efficiency",
            "does not claim CPU/GPU parity",
            "does not claim any engine, retail or real-time behaviour",
            "no game run, no training run and no data collection backs these numbers; "
            "the 151 cases are synthetic unit tests",
        ],
    }


def _baselines(policies: tuple[str, ...] = ("random", "still", "fixed_east", "fixed_west")) -> dict[str, Any]:
    results = [
        {
            "policy": policy,
            "seed": seed,
            "max_frames": 19887,
            "end": "first_death",
            "end_frame": 1410,
            "first_death_frame": 1410,
            "frames": 1410,
            "decisions": 705,
            "deaths_delta": 1.0,
            "status": "ok",
        }
        for policy in policies
        for seed in (1, 2, 3)
    ]
    return {
        "schema": "v410-baselines/1",
        "wp": "WP01.2b",
        "role": "shadow",
        "privilege": "engine_state_readonly",
        "config": {"policies": list(policies), "seeds": [1, 2, 3]},
        "results": results,
        "summary": {"overall": {"runs": len(results), "policies": len(policies), "status": "pass"}},
        "status": "pass",
    }


def _seed_sensitivity() -> dict[str, Any]:
    return {
        "schema": "v410-seed-sensitivity/1",
        "wp": "WP01",
        "status": "verified_with_warning",
        "method": "fixed action (cand=0, bomb=0, 2-frame decisions); compare all 25 STATE fields",
        "probes": {
            "first_life": {
                "source": "seed_probe_first_life.json",
                "resources": "standard",
                "frames": 700,
                "first_non_seed_divergence": None,
            },
            "standard_after_first_death": {
                "source": "seed_probe_standard.json",
                "resources": "standard",
                "frames": 6000,
                "first_non_seed_divergence": {
                    "1_vs_2": {"frame": 906, "field": "score"},
                    "1_vs_3": {"frame": 952, "field": "score"},
                },
            },
            "practice_after_first_death": {
                "source": "seed_probe_practice.json",
                "resources": "practice",
                "first_non_seed_divergence": {"1_vs_2": {"frame": 970, "field": "score"}},
            },
        },
        "policy_rule": {
            "name": "seed_sensitivity_rule",
            "rule": "record the first non-rng divergence before treating seeds as independent samples",
            "not_a_gate": "this is a denominator rule and a warning",
        },
    }


def _default_files() -> dict[str, Any]:
    return {
        PARITY: _parity(),
        CONSISTENCY: _consistency(),
        PIXELS: _pixels(),
        STABILITY: _stability(),
        BOUNDARY: _boundary(),
        BASELINES: _baselines(),
        SEED_SENSITIVITY: _seed_sensitivity(),
        "consistency-independent.json": _consistency(),
        "stability-2min.json": _stability(),
    }


def _write(tmp_path: Path, files: dict[str, Any]) -> Path:
    directory = tmp_path / "WP01"
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        if payload is None:
            continue
        path = directory / name
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8", newline="\n")
        else:
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
            )
    return directory


def _run(tmp_path: Path, files: dict[str, Any], *, strict: bool = True) -> dict[str, Any]:
    return wp01.check_wp01(_write(tmp_path, files), strict=strict)


def _drop(files: dict[str, Any], name: str) -> dict[str, Any]:
    files[name] = None
    return files


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------


def test_all_gates_pass_exit_zero(tmp_path: Path) -> None:
    files = _default_files()
    _drop(files, "consistency-independent.json")
    _drop(files, "stability-2min.json")
    result = _run(tmp_path, files)
    assert result["schema"] == "v410-wp01-check/1"
    assert result["wp"] == "WP01"
    assert result["status"] == "passed"
    assert result["exit_code"] == 0
    assert result["missing"] == []
    assert result["invalid"] == []
    assert set(result["subchecks"]) == {
        "parity",
        "consistency",
        "pixels",
        "stability_30min",
        "boundary",
        "baselines",
        "seed_sensitivity",
    }
    assert all(check["status"] == "passed" for check in result["subchecks"].values())
    # the two soft findings stay visible but never fail the gate
    assert any("privilege" in warning for warning in result["warnings"])
    assert any("verified_with_warning" in warning for warning in result["warnings"])


def test_real_evidence_passes() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    directory = repo_root / "Document" / "Update" / "Alpha" / "v4.1.0" / "evidence" / "WP01"
    result = wp01.check_wp01(directory)
    assert result["status"] == "passed"
    assert result["exit_code"] == 0
    assert result["missing"] == []
    assert result["invalid"] == []


# ---------------------------------------------------------------------------
# required files
# ---------------------------------------------------------------------------


def test_missing_parity_exits_three(tmp_path: Path) -> None:
    result = _run(tmp_path, _drop(_default_files(), PARITY))
    assert result["status"] == "failed"
    assert result["exit_code"] == 3
    assert PARITY in result["missing"]
    assert result["subchecks"]["parity"]["status"] == "failed"


def test_empty_evidence_dir_reports_every_missing_file(tmp_path: Path) -> None:
    result = wp01.check_wp01(tmp_path / "absent")
    assert result["exit_code"] == 3
    assert set(result["missing"]) == {
        PARITY,
        CONSISTENCY,
        PIXELS,
        STABILITY,
        BOUNDARY,
        BASELINES,
        SEED_SENSITIVITY,
    }


def test_bad_json_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[PARITY] = '{"schema": "v410-wp011a-parity/1", "checks": '
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("not parseable JSON" in item for item in result["invalid"])
    assert PARITY not in result["missing"]


def test_wrong_schema_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[PIXELS]["schema"] = "v410-pixels/0"
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("schema" in item for item in result["invalid"])


# ---------------------------------------------------------------------------
# parity subgate
# ---------------------------------------------------------------------------


def test_cuda_skipped_is_invalid(tmp_path: Path) -> None:
    files = _default_files()
    files[PARITY]["cuda_skipped"] = True
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("cuda_skipped" in item for item in result["invalid"])


def test_parity_tolerance_exceeded(tmp_path: Path) -> None:
    files = _default_files()
    files[PARITY]["checks"]["cpu_vs_cuda_batch1"]["max_abs"] = 1e-3
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("cpu_vs_cuda_batch1" in item for item in result["invalid"])


def test_parity_argmax_mismatch(tmp_path: Path) -> None:
    files = _default_files()
    files[PARITY]["checks"]["offline_vs_online_batch1"]["argmax_all_equal"] = False
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("argmax_all_equal" in item for item in result["invalid"])


# ---------------------------------------------------------------------------
# consistency subgate
# ---------------------------------------------------------------------------


def test_consistency_mismatch_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[CONSISTENCY]["seeds"][1]["identical"] = False
    files[CONSISTENCY]["seeds"][1]["mismatch_count"] = 7
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("identical" in item for item in result["invalid"])
    assert any("mismatch_count" in item for item in result["invalid"])


def test_consistency_too_few_seeds(tmp_path: Path) -> None:
    files = _default_files()
    files[CONSISTENCY]["config"]["seeds"] = [1, 2]
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("config.seeds" in item for item in result["invalid"])


def test_consistency_errors_or_stale(tmp_path: Path) -> None:
    files = _default_files()
    files[CONSISTENCY]["totals"]["stale"] = 3
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("totals.stale" in item for item in result["invalid"])


# ---------------------------------------------------------------------------
# pixels subgate
# ---------------------------------------------------------------------------


def test_pixels_not_identical_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[PIXELS]["pixel_check"]["identical"] = False
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("pixel_check.identical" in item for item in result["invalid"])


def test_pixels_disabled_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[PIXELS]["pixel_check"]["enabled"] = False
    files[PIXELS]["pixel_check"]["samples"] = 0
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("pixel_check.enabled" in item for item in result["invalid"])
    assert any("pixel_check.samples" in item for item in result["invalid"])


# ---------------------------------------------------------------------------
# stability subgate
# ---------------------------------------------------------------------------


def test_stability_wall_below_budget_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[STABILITY]["stability"]["wall_seconds"] = 1799.999
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("wall_seconds" in item for item in result["invalid"])


def test_stability_not_seed_identical_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[STABILITY]["stability"]["seeds_identical"] = False
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("seeds_identical" in item for item in result["invalid"])


def test_stability_budget_cut_is_a_warning(tmp_path: Path) -> None:
    files = _default_files()
    files[STABILITY]["stability"]["wall_seconds"] = 1800.5
    files[STABILITY]["budget_cut"] = {"reason": "host preemption", "at_seconds": 1800.5}
    result = _run(tmp_path, files)
    assert result["status"] == "passed"
    assert result["exit_code"] == 0
    assert any("budget_cut" in warning for warning in result["warnings"])


def test_stability_per_reset_budget_cut_is_a_warning(tmp_path: Path) -> None:
    files = _default_files()
    files[STABILITY]["seeds"][1]["resets"] = _stability_resets(3, cut_at=2)
    result = _run(tmp_path, files)
    assert result["status"] == "passed"
    assert result["exit_code"] == 0
    assert any("budget_cut recorded on 1 reset" in warning for warning in result["warnings"])
    assert result["subchecks"]["stability_30min"]["values"]["budget_cut.count"] == 1


def test_stability_wrong_mode_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[STABILITY]["mode"] = "frames"
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("mode" in item for item in result["invalid"])


# ---------------------------------------------------------------------------
# boundary subgate
# ---------------------------------------------------------------------------


def test_boundary_passed_below_floor_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[BOUNDARY]["pytest"]["passed"] = 149
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("pytest.passed" in item for item in result["invalid"])


def test_boundary_skipped_is_not_a_pass(tmp_path: Path) -> None:
    files = _default_files()
    files[BOUNDARY]["pytest"]["skipped"] = 2
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("pytest.skipped" in item for item in result["invalid"])


def test_boundary_not_claimed_empty_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[BOUNDARY]["not_claimed"] = []
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("not_claimed" in item for item in result["invalid"])


def test_boundary_not_claimed_without_stub_semantics_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[BOUNDARY]["not_claimed"] = ["tests were run on a laptop"]
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("not_claimed" in item for item in result["invalid"])


# ---------------------------------------------------------------------------
# baselines subgate
# ---------------------------------------------------------------------------


def test_baselines_missing_policy_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[BASELINES] = _baselines(policies=("random", "still", "fixed_east"))
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("fixed_west" in item for item in result["invalid"])


def test_baselines_fewer_than_twelve_episodes_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    payload = _baselines()
    payload["results"] = payload["results"][:11]
    files[BASELINES] = payload
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("episodes" in item for item in result["invalid"])


def test_baselines_episode_without_end_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[BASELINES]["results"][0]["end"] = None
    files[BASELINES]["results"][1]["frames"] = 0
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("results[0].end" in item for item in result["invalid"])
    assert any("results[1].frames" in item for item in result["invalid"])


def test_baselines_privilege_warns_but_passes(tmp_path: Path) -> None:
    files = _default_files()
    files[BASELINES]["privilege"] = "engine_state_readonly"
    result = _run(tmp_path, files)
    assert result["status"] == "passed"
    assert result["exit_code"] == 0
    assert any("not a strict-pixel" in warning for warning in result["warnings"])


# ---------------------------------------------------------------------------
# seed sensitivity subgate
# ---------------------------------------------------------------------------


def test_seed_sensitivity_missing_exits_three(tmp_path: Path) -> None:
    result = _run(tmp_path, _drop(_default_files(), SEED_SENSITIVITY))
    assert result["exit_code"] == 3
    assert SEED_SENSITIVITY in result["missing"]


def test_seed_sensitivity_first_life_divergence_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[SEED_SENSITIVITY]["probes"]["first_life"]["first_non_seed_divergence"] = {
        "1_vs_2": {"frame": 12, "field": "score"}
    }
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("first_life" in item for item in result["invalid"])


def test_seed_sensitivity_standard_divergence_too_late_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[SEED_SENSITIVITY]["probes"]["standard_after_first_death"]["first_non_seed_divergence"] = {
        "1_vs_2": {"frame": 1300, "field": "score"}
    }
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("1300" in item for item in result["invalid"])


def test_seed_sensitivity_standard_divergence_absent_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[SEED_SENSITIVITY]["probes"]["standard_after_first_death"]["first_non_seed_divergence"] = None
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("standard_after_first_death" in item for item in result["invalid"])


def test_seed_sensitivity_wrong_status_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[SEED_SENSITIVITY]["status"] = "pass"
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("status" in item for item in result["invalid"])


def test_seed_sensitivity_wrong_rule_name_exits_three(tmp_path: Path) -> None:
    files = _default_files()
    files[SEED_SENSITIVITY]["policy_rule"]["name"] = "some_other_rule"
    result = _run(tmp_path, files)
    assert result["exit_code"] == 3
    assert any("policy_rule.name" in item for item in result["invalid"])


# ---------------------------------------------------------------------------
# strict mode
# ---------------------------------------------------------------------------


def test_strict_false_does_not_relax_hard_gates(tmp_path: Path) -> None:
    result = _run(tmp_path, _drop(_default_files(), PARITY), strict=False)
    assert result["status"] == "failed"
    assert result["exit_code"] == 3
    assert PARITY in result["missing"]
    assert result["strict"] is False


def test_strict_advisory_warnings_only(tmp_path: Path) -> None:
    files = _default_files()
    _drop(files, "consistency-independent.json")
    _drop(files, "stability-2min.json")
    strict = _run(tmp_path, files, strict=True)
    lenient = wp01.check_wp01(tmp_path / "WP01", strict=False)
    assert strict["exit_code"] == 0
    assert lenient["exit_code"] == 0
    assert any("auxiliary evidence is absent" in warning for warning in strict["warnings"])
    assert not any("auxiliary evidence" in warning for warning in lenient["warnings"])


# ---------------------------------------------------------------------------
# WP00 regression: the WP00 check and its CLI surface stay unchanged
# ---------------------------------------------------------------------------


def _wp00_evidence(tmp_path: Path) -> Path:
    required = (
        "spec_v410",
        "windows_checkout",
        "wsl_checkout",
        "engine_rl_v3",
        "engine_rl_laser",
        "retail_original",
        "d1_dataset",
        "d1_full_gate",
        "v3_bc1",
        "v3_bc2",
        "v3_full",
        "m1",
        "human_reference",
        "g1_s1n_runs",
        "g1_psn_runs",
        "python_env",
    )
    environment = {"retail_original", "python_env", "engine_rl_v3", "engine_rl_laser"}
    entries: list[dict[str, Any]] = []
    for asset_id in required:
        if asset_id in {"engine_rl_v3", "engine_rl_laser"}:
            entries.append(
                {
                    "id": asset_id,
                    "kind": "environment",
                    "status": "verified",
                    "path": f"/root/Touhou_RL/{asset_id}",
                    "sha256": SHA,
                    "probe": "wsl",
                }
            )
            continue
        if asset_id in {"windows_checkout", "wsl_checkout", "d1_dataset"}:
            target = tmp_path / f"wp00-{asset_id}"
            target.mkdir()
            entries.append(
                {
                    "id": asset_id,
                    "kind": "evidence",
                    "status": "verified",
                    "path": str(target),
                    "sha256": SHA,
                }
            )
            continue
        target = tmp_path / f"wp00-{asset_id}.bin"
        target.write_bytes(b"x")
        entries.append(
            {
                "id": asset_id,
                "kind": "environment" if asset_id in environment else "evidence",
                "status": "verified",
                "path": str(target),
                "sha256": SHA,
            }
        )
    directory = tmp_path / "WP00"
    directory.mkdir()
    (directory / "assets.json").write_text(
        json.dumps({"schema": ev.ASSETS_SCHEMA, "assets": entries}, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    (directory / "resummed.json").write_text(
        json.dumps(
            {
                "schema": ev.RESUMMED_SCHEMA,
                "conclusions": [
                    {"id": "g1_s1n", "source_sha256": SHA, "result": "20/20 clear, 270640 frames"}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return directory


def test_wp00_check_still_passes(tmp_path: Path) -> None:
    directory = _wp00_evidence(tmp_path)
    result = ev.check_wp00(directory, repo_root=tmp_path)
    assert result["schema"] == "v410-wp00-check/1"
    assert result["status"] == "passed"
    assert result["exit_code"] == 0
    assert result["missing"] == []
    assert result["invalid"] == []


def test_wp00_check_still_fails_closed(tmp_path: Path) -> None:
    directory = tmp_path / "WP00"
    directory.mkdir()
    result = ev.check_wp00(directory, repo_root=tmp_path)
    assert result["exit_code"] == 3
    assert "assets.json" in result["missing"]


def _load_cli(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, io.StringIO]:
    path = Path(__file__).resolve().parents[1] / "tools" / "rl" / "v410.py"
    spec = importlib.util.spec_from_file_location("v410_cli_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)
    spec.loader.exec_module(module)
    return module, buffer


def test_cli_wp00_output_fields_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _wp00_evidence(tmp_path)
    module, buffer = _load_cli(monkeypatch)
    code = module.main(["check", "--wp", "WP00", "--evidence", str(directory)])
    payload = json.loads(buffer.getvalue())
    assert code == 0
    assert set(payload) == {
        "schema",
        "wp",
        "status",
        "exit_code",
        "missing",
        "invalid",
        "warnings",
        "resummed",
        "message",
    }
    assert payload["schema"] == "v410-wp00-check/1"
    assert payload["wp"] == "WP00"
    assert payload["status"] == "passed"
    assert payload["exit_code"] == 0
    assert payload["resummed"] == "verified"
    assert payload["message"] == "WP00 assets verified"


def test_cli_wp01_dispatches_to_checker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _write(tmp_path, _default_files())
    module, buffer = _load_cli(monkeypatch)
    code = module.main(["check", "--wp", "WP01", "--evidence", str(directory)])
    payload = json.loads(buffer.getvalue())
    assert code == 0
    assert payload["schema"] == "v410-wp01-check/1"
    assert payload["wp"] == "WP01"
    assert payload["status"] == "passed"
    assert "parity" in payload["subchecks"]


def test_cli_wp01_failure_exits_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _default_files()
    files[PIXELS]["pixel_check"]["identical"] = False
    directory = _write(tmp_path, files)
    module, buffer = _load_cli(monkeypatch)
    code = module.main(["check", "--wp", "WP01", "--evidence", str(directory)])
    payload = json.loads(buffer.getvalue())
    assert code == 3
    assert payload["status"] == "failed"
    assert payload["exit_code"] == 3


def test_cli_other_wp_still_not_implemented(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module, buffer = _load_cli(monkeypatch)
    code = module.main(["check", "--wp", "WP02", "--evidence", str(tmp_path)])
    payload = json.loads(buffer.getvalue())
    assert code == 3
    assert payload["schema"] == "v410-check/1"
    assert payload["status"] == "failed"
    assert "not implemented" in payload["message"]
