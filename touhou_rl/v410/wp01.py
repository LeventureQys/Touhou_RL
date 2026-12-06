"""v4.1.0 WP01 fail-closed evidence checker.

:func:`check_wp01` validates the seven hard WP01 evidence files under
``Document/Update/Alpha/v4.1.0/evidence/WP01``:

* ``parity.json``   -- CPU offline/online and CPU/CUDA model parity
* ``consistency.json`` -- multi-seed / multi-reset shadow consistency
* ``pixels.json``   -- pixel determinism (role=env)
* ``stability-30min.json`` -- 30 minute stability run
* ``boundary.json`` -- information boundary pytest slice
* ``baselines.json`` -- four-policy baselines, twelve episodes
* ``seed_sensitivity.json`` -- first non-rng seed divergence rule

The module only reads JSON.  It never launches the game, trains, collects data
or opens sealed assets.

Fail-closed rules:

* a missing required file is recorded in ``missing``;
* a present but untrustworthy or unsatisfied file is recorded in ``invalid``;
* either one makes the gate ``failed`` with exit code 3; ``skip`` is never a
  pass;
* soft findings (engine-state baselines, an allowed ``budget_cut``, the
  ``verified_with_warning`` seed status, auxiliary evidence) go to ``warnings``
  and do not fail.

``strict=True`` is the default.  It keeps every hard subgate mandatory and adds
advisory findings for the auxiliary evidence files
(``consistency-independent.json``, ``stability-2min.json``).  ``strict=False``
only silences those advisory findings; it never relaxes a hard subgate, so a
missing or invalid subgate still exits 3 in both modes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

__all__ = ["check_wp01"]

EXIT_OK = 0
EXIT_EVIDENCE = 3

CHECK_SCHEMA = "v410-wp01-check/1"
WP = "WP01"

# --- evidence files (Document/Update/Alpha/v4.1.0/evidence/WP01) -------------
PARITY_FILE = "parity.json"
CONSISTENCY_FILE = "consistency.json"
PIXELS_FILE = "pixels.json"
STABILITY_FILE = "stability-30min.json"
BOUNDARY_FILE = "boundary.json"
BASELINES_FILE = "baselines.json"
SEED_SENSITIVITY_FILE = "seed_sensitivity.json"
#: Auxiliary evidence: recorded for WP01, never a hard gate.
AUXILIARY_FILES = ("consistency-independent.json", "stability-2min.json")

# --- schemas recorded by the producing tools --------------------------------
#: ``touhou_rl.v410.parity`` (CPU offline vs online, CPU vs CUDA).
PARITY_SCHEMA = "v410-wp011a-parity/1"
#: ``tools/rl/v410_consistency.py`` writes consistency, pixels and stability.
CONSISTENCY_SCHEMA = "v410-consistency/1"
#: WP01.2a information-boundary pytest slice.
BOUNDARY_SCHEMA = "v410-boundary-evidence/1"
#: ``tools/rl/v410_baselines.py``.
BASELINES_SCHEMA = "v410-baselines/1"
#: Aggregation of the ``probe_seed_*.py`` probes.
SEED_SENSITIVITY_SCHEMA = "v410-seed-sensitivity/1"

# --- thresholds -------------------------------------------------------------
#: CPU offline-vs-online replay tolerance.  Source: ``parity.json``
#: ``tolerances.cpu_offline_vs_online = 1e-5`` (the value the parity tool
#: itself enforces) and the WP01.1a acceptance text.
OFFLINE_VS_ONLINE_MAX_ABS = 1e-5
#: CPU-vs-CUDA tolerance.  Source: ``parity.json``
#: ``tolerances.cpu_vs_cuda = 1e-4``; float32 reduction order differs on GPU.
CPU_VS_CUDA_MAX_ABS = 1e-4
#: WP01.1b asks for at least three seeds, three resets and 1000 frames.
MIN_CONSISTENCY_SEEDS = 3
MIN_CONSISTENCY_RESETS = 3
MIN_CONSISTENCY_FRAMES = 1000
#: WP01.1c asks for a 30 minute stability run (wall clock, seconds).
MIN_STABILITY_WALL_SECONDS = 1800.0
#: WP01.2a recorded 151 passing boundary cases; the gate floor is 150.
MIN_BOUNDARY_PASSED = 150
#: WP01.2b baselines: four policies, twelve episodes, every episode ends.
REQUIRED_BASELINE_POLICIES = ("random", "still", "fixed_east", "fixed_west")
MIN_BASELINE_RUNS = 12
#: WP01.3 rule: the standard start after the first death must diverge within
#: the first 1200 frames or the seeds are not independent samples.
MAX_SEED_DIVERGENCE_FRAME = 1200
#: The seed-sensitivity report is only accepted in its explicit warning state.
SEED_SENSITIVITY_STATUS = "verified_with_warning"
SEED_POLICY_RULE_NAME = "seed_sensitivity_rule"

#: Disclaimer markers allowed in ``boundary.json`` ``not_claimed``.
NOT_CLAIMED_MARKERS = (
    "not claim",
    "does not claim",
    "not a capability",
    "not capability",
    "no claim",
    "stub",
    "synthetic",
)
#: Subjects the disclaimer has to be about (stub / capability semantics).
NOT_CLAIMED_SUBJECTS = ("capability", "capabilities", "stub")


def _number(value: Any) -> float | None:
    """Return a finite float, or ``None`` for bool/str/NaN/inf values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    """Return an int count, rejecting bools and non-integers."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _load_object(
    evidence_dir: Path, file_name: str, expected_schema: str
) -> tuple[dict[str, Any] | None, list[str], bool]:
    """Load one evidence file.

    Returns ``(payload, problems, present)``.  A missing file yields
    ``(None, [], False)``; a present file that cannot be trusted yields
    ``(None, [problem], True)``.
    """
    path = evidence_dir / file_name
    if not path.is_file():
        return None, [], False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"{file_name} is not parseable JSON ({type(exc).__name__}: {exc})"], True
    if not isinstance(payload, dict):
        return None, [f"{file_name} must contain a JSON object, found {type(payload).__name__}"], True
    if payload.get("schema") != expected_schema:
        return None, [f"{file_name} schema is {payload.get('schema')!r}, expected {expected_schema!r}"], True
    return payload, [], True


def _result(
    gate: str,
    file_name: str,
    *,
    present: bool,
    problems: list[str],
    values: dict[str, Any],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "gate": gate,
        "file": file_name,
        "present": present,
        "status": "passed" if present and not problems else "failed",
        "problems": problems,
        "values": values,
        "warnings": list(warnings or []),
    }


def _check_parity(evidence_dir: Path) -> dict[str, Any]:
    payload, problems, present = _load_object(evidence_dir, PARITY_FILE, PARITY_SCHEMA)
    values: dict[str, Any] = {}
    warnings: list[str] = []
    if payload is not None:
        values["passed"] = payload.get("passed")
        if payload.get("passed") is not True:
            problems.append(f"{PARITY_FILE}: passed is {payload.get('passed')!r}, expected true")

        values["cuda_skipped"] = payload.get("cuda_skipped")
        # This machine has a CUDA device (parity.json environment.cuda_available
        # is true), so a skipped CPU/GPU comparison cannot be accepted as pass.
        if payload.get("cuda_skipped") is True:
            problems.append(
                f"{PARITY_FILE}: cuda_skipped is true; a skipped CPU/GPU comparison "
                "is not a pass on a CUDA-capable machine"
            )
        if payload.get("skip_reason"):
            warnings.append(f"{PARITY_FILE}: skip_reason is recorded: {payload.get('skip_reason')!r}")

        checks = payload.get("checks")
        if not isinstance(checks, dict):
            problems.append(f"{PARITY_FILE}: checks is missing or not an object")
            checks = {}
        for key, tolerance, label in (
            ("offline_vs_online_batch1", OFFLINE_VS_ONLINE_MAX_ABS, "CPU offline-vs-online"),
            ("cpu_vs_cuda_batch1", CPU_VS_CUDA_MAX_ABS, "CPU-vs-CUDA"),
        ):
            entry = checks.get(key)
            prefix = f"{PARITY_FILE}: checks.{key}"
            if not isinstance(entry, dict):
                problems.append(f"{prefix} is missing or not an object")
                continue
            max_abs = _number(entry.get("max_abs"))
            values[f"{key}.max_abs"] = entry.get("max_abs")
            if max_abs is None:
                problems.append(f"{prefix}.max_abs is not a finite number ({entry.get('max_abs')!r})")
            elif max_abs > tolerance:
                problems.append(
                    f"{prefix}.max_abs={max_abs:.3e} exceeds {label} tolerance {tolerance:.0e}"
                )
            equal = entry.get("argmax_all_equal")
            values[f"{key}.argmax_all_equal"] = equal
            if equal is not True:
                problems.append(f"{prefix}.argmax_all_equal is {equal!r}, expected true")
            if entry.get("skipped") is True:
                problems.append(f"{prefix}.skipped is true; a skipped comparison is not a pass")
            if entry.get("passed") is False:
                problems.append(f"{prefix}.passed is false")
    return _result("parity", PARITY_FILE, present=present, problems=problems, values=values, warnings=warnings)


def _check_consistency(evidence_dir: Path) -> dict[str, Any]:
    payload, problems, present = _load_object(evidence_dir, CONSISTENCY_FILE, CONSISTENCY_SCHEMA)
    values: dict[str, Any] = {}
    warnings: list[str] = []
    if payload is not None:
        values["status"] = payload.get("status")
        if payload.get("status") != "pass":
            problems.append(f"{CONSISTENCY_FILE}: status is {payload.get('status')!r}, expected 'pass'")

        config = payload.get("config")
        if not isinstance(config, dict):
            problems.append(f"{CONSISTENCY_FILE}: config is missing or not an object")
            config = {}

        seeds_cfg = config.get("seeds")
        values["config.seeds"] = seeds_cfg
        if not isinstance(seeds_cfg, list) or len(seeds_cfg) < MIN_CONSISTENCY_SEEDS:
            problems.append(
                f"{CONSISTENCY_FILE}: config.seeds must list at least "
                f"{MIN_CONSISTENCY_SEEDS} seeds, found {seeds_cfg!r}"
            )
        resets = _count(config.get("resets"))
        values["config.resets"] = config.get("resets")
        if resets is None or resets < MIN_CONSISTENCY_RESETS:
            problems.append(
                f"{CONSISTENCY_FILE}: config.resets={config.get('resets')!r} is below {MIN_CONSISTENCY_RESETS}"
            )
        frames = _count(config.get("frames"))
        values["config.frames"] = config.get("frames")
        if frames is None or frames < MIN_CONSISTENCY_FRAMES:
            problems.append(
                f"{CONSISTENCY_FILE}: config.frames={config.get('frames')!r} is below {MIN_CONSISTENCY_FRAMES}"
            )

        seeds = payload.get("seeds")
        if not isinstance(seeds, list) or not seeds:
            problems.append(f"{CONSISTENCY_FILE}: seeds must be a non-empty list")
            seeds = []
        elif len(seeds) < MIN_CONSISTENCY_SEEDS:
            problems.append(
                f"{CONSISTENCY_FILE}: seeds has {len(seeds)} entries, fewer than {MIN_CONSISTENCY_SEEDS}"
            )
        values["seeds.count"] = len(seeds) if isinstance(seeds, list) else None
        for index, seed in enumerate(seeds):
            prefix = f"{CONSISTENCY_FILE}: seeds[{index}]"
            if not isinstance(seed, dict):
                problems.append(f"{prefix} is not an object")
                continue
            if seed.get("identical") is not True:
                problems.append(f"{prefix}.identical is {seed.get('identical')!r}, expected true")
            mismatch = _count(seed.get("mismatch_count"))
            if mismatch != 0:
                problems.append(f"{prefix}.mismatch_count is {seed.get('mismatch_count')!r}, expected 0")
            for field in ("errors", "stale"):
                if field not in seed:
                    continue
                value = _count(seed.get(field))
                if value != 0:
                    problems.append(f"{prefix}.{field} is {seed.get(field)!r}, expected 0")

        totals = payload.get("totals")
        if not isinstance(totals, dict):
            problems.append(f"{CONSISTENCY_FILE}: totals is missing or not an object")
            totals = {}
        for field in ("errors", "stale"):
            value = _count(totals.get(field))
            values[f"totals.{field}"] = totals.get(field)
            if value != 0:
                problems.append(f"{CONSISTENCY_FILE}: totals.{field} is {totals.get(field)!r}, expected 0")
        failures = payload.get("failures")
        if isinstance(failures, list) and failures:
            problems.append(f"{CONSISTENCY_FILE}: failures is not empty ({len(failures)} entries)")
        role = config.get("role")
        values["config.role"] = role
        if role != "shadow":
            warnings.append(
                f"{CONSISTENCY_FILE}: config.role is {role!r}; consistency.json is expected "
                "to be the shadow-role run"
            )
    return _result("consistency", CONSISTENCY_FILE, present=present, problems=problems, values=values, warnings=warnings)


def _check_pixels(evidence_dir: Path) -> dict[str, Any]:
    payload, problems, present = _load_object(evidence_dir, PIXELS_FILE, CONSISTENCY_SCHEMA)
    values: dict[str, Any] = {}
    warnings: list[str] = []
    if payload is not None:
        values["status"] = payload.get("status")
        if payload.get("status") != "pass":
            problems.append(f"{PIXELS_FILE}: status is {payload.get('status')!r}, expected 'pass'")

        config = payload.get("config")
        if not isinstance(config, dict):
            problems.append(f"{PIXELS_FILE}: config is missing or not an object")
            config = {}
        role = config.get("role")
        values["config.role"] = role
        if role != "env":
            warnings.append(f"{PIXELS_FILE}: config.role is {role!r}; the pixel run is expected to use role='env'")

        pixel_check = payload.get("pixel_check")
        if not isinstance(pixel_check, dict):
            problems.append(f"{PIXELS_FILE}: pixel_check is missing or not an object")
            pixel_check = {}
        enabled = pixel_check.get("enabled")
        values["pixel_check.enabled"] = enabled
        if enabled is not True:
            problems.append(f"{PIXELS_FILE}: pixel_check.enabled is {enabled!r}, expected true")
        identical = pixel_check.get("identical")
        values["pixel_check.identical"] = identical
        if identical is not True:
            problems.append(f"{PIXELS_FILE}: pixel_check.identical is {identical!r}, expected true")
        samples = _count(pixel_check.get("samples"))
        values["pixel_check.samples"] = pixel_check.get("samples")
        if samples is None or samples <= 0:
            problems.append(
                f"{PIXELS_FILE}: pixel_check.samples is {pixel_check.get('samples')!r}, expected a positive count"
            )
    return _result("pixels", PIXELS_FILE, present=present, problems=problems, values=values, warnings=warnings)


def _check_stability(evidence_dir: Path) -> dict[str, Any]:
    payload, problems, present = _load_object(evidence_dir, STABILITY_FILE, CONSISTENCY_SCHEMA)
    values: dict[str, Any] = {}
    warnings: list[str] = []
    if payload is not None:
        values["status"] = payload.get("status")
        if payload.get("status") != "pass":
            problems.append(f"{STABILITY_FILE}: status is {payload.get('status')!r}, expected 'pass'")
        values["mode"] = payload.get("mode")
        if payload.get("mode") != "stability":
            problems.append(f"{STABILITY_FILE}: mode is {payload.get('mode')!r}, expected 'stability'")

        stability = payload.get("stability")
        if not isinstance(stability, dict):
            problems.append(f"{STABILITY_FILE}: stability block is missing or not an object")
            stability = {}
        wall = _number(stability.get("wall_seconds"))
        values["stability.wall_seconds"] = stability.get("wall_seconds")
        if wall is None:
            problems.append(
                f"{STABILITY_FILE}: stability.wall_seconds is not a finite number "
                f"({stability.get('wall_seconds')!r})"
            )
        elif wall < MIN_STABILITY_WALL_SECONDS:
            problems.append(
                f"{STABILITY_FILE}: stability.wall_seconds={wall:.3f} is below the "
                f"{MIN_STABILITY_WALL_SECONDS:.0f} s budget"
            )
        for field in ("errors", "stale"):
            value = _count(stability.get(field))
            values[f"stability.{field}"] = stability.get(field)
            if value != 0:
                problems.append(
                    f"{STABILITY_FILE}: stability.{field} is {stability.get(field)!r}, expected 0"
                )
        seeds_identical = stability.get("seeds_identical")
        values["stability.seeds_identical"] = seeds_identical
        if seeds_identical is not True:
            problems.append(
                f"{STABILITY_FILE}: stability.seeds_identical is {seeds_identical!r}, expected true"
            )

        totals = payload.get("totals")
        if isinstance(totals, dict):
            values["totals.resets"] = totals.get("resets")
            values["totals.frames"] = totals.get("frames")

        # A budget cut is allowed, but it has to stay visible.  The stability
        # tool records it per reset (``seeds[].resets[].budget_cut``) and may
        # also lift it to the report level, so both places are inspected.
        budget_cut = payload.get("budget_cut")
        if budget_cut is None:
            budget_cut = stability.get("budget_cut")
        if budget_cut:
            warnings.append(
                f"{STABILITY_FILE}: budget_cut is recorded ({budget_cut!r}); the run was cut short "
                f"but stability.wall_seconds still meets the {MIN_STABILITY_WALL_SECONDS:.0f} s gate"
            )

        cut_resets: list[dict[str, Any]] = []
        seed_entries = payload.get("seeds")
        if isinstance(seed_entries, list):
            for seed_entry in seed_entries:
                if not isinstance(seed_entry, dict):
                    continue
                resets = seed_entry.get("resets")
                if not isinstance(resets, list):
                    continue
                for reset_index, reset in enumerate(resets):
                    if not isinstance(reset, dict) or reset.get("budget_cut") is not True:
                        continue
                    cut_resets.append(
                        {
                            "seed": seed_entry.get("seed"),
                            "reset": reset_index,
                            "iteration": reset.get("iteration"),
                            "requested_frames": reset.get("requested_frames"),
                            "frames": reset.get("frames"),
                            "mismatch": reset.get("mismatch"),
                        }
                    )
        values["budget_cut.count"] = len(cut_resets)
        values["budget_cut.resets"] = cut_resets
        if cut_resets:
            warnings.append(
                f"{STABILITY_FILE}: budget_cut recorded on {len(cut_resets)} reset(s) "
                f"({cut_resets}); the truncated prefixes stay frame-identical and the "
                f"stability.wall_seconds gate is still met"
            )
    return _result("stability_30min", STABILITY_FILE, present=present, problems=problems, values=values, warnings=warnings)


def _check_boundary(evidence_dir: Path) -> dict[str, Any]:
    payload, problems, present = _load_object(evidence_dir, BOUNDARY_FILE, BOUNDARY_SCHEMA)
    values: dict[str, Any] = {}
    warnings: list[str] = []
    if payload is not None:
        pytest_block = payload.get("pytest")
        if not isinstance(pytest_block, dict):
            problems.append(f"{BOUNDARY_FILE}: pytest block is missing or not an object")
            pytest_block = {}
        passed = _count(pytest_block.get("passed"))
        values["pytest.passed"] = pytest_block.get("passed")
        if passed is None or passed < MIN_BOUNDARY_PASSED:
            problems.append(
                f"{BOUNDARY_FILE}: pytest.passed={pytest_block.get('passed')!r} is below {MIN_BOUNDARY_PASSED}"
            )
        failed = _count(pytest_block.get("failed"))
        values["pytest.failed"] = pytest_block.get("failed")
        if failed != 0:
            problems.append(f"{BOUNDARY_FILE}: pytest.failed is {pytest_block.get('failed')!r}, expected 0")
        skipped = _count(pytest_block.get("skipped"))
        values["pytest.skipped"] = pytest_block.get("skipped")
        if skipped != 0:
            problems.append(f"{BOUNDARY_FILE}: pytest.skipped is {pytest_block.get('skipped')!r}, expected 0")
        if "error" in pytest_block:
            errors = _count(pytest_block.get("error"))
            values["pytest.error"] = pytest_block.get("error")
            if errors != 0:
                problems.append(f"{BOUNDARY_FILE}: pytest.error is {pytest_block.get('error')!r}, expected 0")

        not_claimed = payload.get("not_claimed")
        if not isinstance(not_claimed, list) or not not_claimed:
            problems.append(f"{BOUNDARY_FILE}: not_claimed must be a non-empty list")
            not_claimed = []
        statements = [item for item in not_claimed if isinstance(item, str) and item.strip()]
        values["not_claimed.count"] = len(statements)
        if len(statements) != len(not_claimed):
            problems.append(f"{BOUNDARY_FILE}: not_claimed contains non-string or empty entries")
        text = " ".join(statements).lower()
        if statements:
            if not any(marker in text for marker in NOT_CLAIMED_MARKERS):
                problems.append(
                    f"{BOUNDARY_FILE}: not_claimed does not state any 'not a capability' / stub disclaimer"
                )
            if not any(subject in text for subject in NOT_CLAIMED_SUBJECTS):
                problems.append(
                    f"{BOUNDARY_FILE}: not_claimed does not mention stub/capability semantics"
                )

        policy_stub = payload.get("policy_stub")
        if isinstance(policy_stub, dict) and policy_stub.get("capability_claim") is True:
            problems.append(
                f"{BOUNDARY_FILE}: policy_stub.capability_claim is true; the stub is not a capability claim"
            )

        activity = payload.get("activity")
        if isinstance(activity, dict):
            values["activity.game_launched"] = activity.get("game_launched")
            if activity.get("game_launched") is True:
                warnings.append(
                    f"{BOUNDARY_FILE}: activity.game_launched is true; the boundary slice is "
                    "supposed to be a pure-python pytest slice"
                )
    return _result("boundary", BOUNDARY_FILE, present=present, problems=problems, values=values, warnings=warnings)


def _check_baselines(evidence_dir: Path) -> dict[str, Any]:
    payload, problems, present = _load_object(evidence_dir, BASELINES_FILE, BASELINES_SCHEMA)
    values: dict[str, Any] = {}
    warnings: list[str] = []
    if payload is not None:
        values["status"] = payload.get("status")
        if payload.get("status") != "pass":
            problems.append(f"{BASELINES_FILE}: status is {payload.get('status')!r}, expected 'pass'")

        results = payload.get("results")
        if not isinstance(results, list) or not results:
            problems.append(f"{BASELINES_FILE}: results must be a non-empty list")
            results = []
        values["results.count"] = len(results)
        if len(results) < MIN_BASELINE_RUNS:
            problems.append(
                f"{BASELINES_FILE}: results has {len(results)} episodes, fewer than {MIN_BASELINE_RUNS}"
            )

        covered: set[str] = set()
        for index, run in enumerate(results):
            prefix = f"{BASELINES_FILE}: results[{index}]"
            if not isinstance(run, dict):
                problems.append(f"{prefix} is not an object")
                continue
            policy = run.get("policy")
            if not isinstance(policy, str) or not policy:
                problems.append(f"{prefix}.policy is {policy!r}, expected a policy name")
            else:
                covered.add(policy)
            end = run.get("end")
            if not isinstance(end, str) or not end:
                problems.append(f"{prefix}.end is {end!r}, expected a termination record")
            frames = _count(run.get("frames"))
            if frames is None or frames <= 0:
                problems.append(f"{prefix}.frames is {run.get('frames')!r}, expected a positive frame count")

        missing_policies = [policy for policy in REQUIRED_BASELINE_POLICIES if policy not in covered]
        values["policies"] = sorted(covered)
        if missing_policies:
            problems.append(f"{BASELINES_FILE}: baseline policies are missing {missing_policies}")

        config = payload.get("config")
        if isinstance(config, dict):
            config_policies = config.get("policies")
            values["config.policies"] = config_policies
            if isinstance(config_policies, list):
                declared = {item for item in config_policies if isinstance(item, str)}
                if declared and declared != covered:
                    warnings.append(
                        f"{BASELINES_FILE}: config.policies {sorted(declared)} differ from the "
                        f"policies present in results {sorted(covered)}"
                    )

        summary = payload.get("summary")
        if isinstance(summary, dict):
            overall = summary.get("overall")
            if isinstance(overall, dict):
                values["summary.overall.runs"] = overall.get("runs")
                runs = _count(overall.get("runs"))
                if runs is not None and runs != len(results):
                    warnings.append(
                        f"{BASELINES_FILE}: summary.overall.runs={runs} disagrees with results ({len(results)})"
                    )

        # The baselines are engine-state baselines.  Saying so is required; it is
        # a warning because WP01.2b explicitly accepts engine-state termination.
        privilege = payload.get("privilege")
        values["privilege"] = privilege
        if not isinstance(privilege, str) or not privilege:
            warnings.append(
                f"{BASELINES_FILE}: privilege is not declared; the baseline information privilege is unrecorded"
            )
        elif "strict_pixel" in privilege.lower():
            warnings.append(
                f"{BASELINES_FILE}: privilege={privilege!r} claims a strict-pixel baseline; "
                "the WP01.2b numbers must not be cited as strict-pixel capability"
            )
        else:
            warnings.append(
                f"{BASELINES_FILE}: privilege={privilege!r} is engine-state read-only, not a strict-pixel "
                "measurement; these baseline numbers are not a pixel-only capability claim"
            )
    return _result("baselines", BASELINES_FILE, present=present, problems=problems, values=values, warnings=warnings)


def _check_seed_sensitivity(evidence_dir: Path) -> dict[str, Any]:
    payload, problems, present = _load_object(evidence_dir, SEED_SENSITIVITY_FILE, SEED_SENSITIVITY_SCHEMA)
    values: dict[str, Any] = {}
    warnings: list[str] = []
    if payload is not None:
        status = payload.get("status")
        values["status"] = status
        if status != SEED_SENSITIVITY_STATUS:
            problems.append(
                f"{SEED_SENSITIVITY_FILE}: status is {status!r}, expected {SEED_SENSITIVITY_STATUS!r}"
            )
        else:
            warnings.append(
                f"{SEED_SENSITIVITY_FILE}: status is {SEED_SENSITIVITY_STATUS!r}; the seed "
                "sensitivity warning stays attached to the WP01 evidence"
            )

        probes = payload.get("probes")
        if not isinstance(probes, dict):
            problems.append(f"{SEED_SENSITIVITY_FILE}: probes is missing or not an object")
            probes = {}

        first_life = probes.get("first_life")
        if not isinstance(first_life, dict):
            problems.append(f"{SEED_SENSITIVITY_FILE}: probes.first_life is missing or not an object")
        else:
            divergence = first_life.get("first_non_seed_divergence")
            values["probes.first_life.first_non_seed_divergence"] = divergence
            if divergence is not None:
                problems.append(
                    f"{SEED_SENSITIVITY_FILE}: probes.first_life.first_non_seed_divergence is "
                    f"{divergence!r}, expected null (the first life must be seed-insensitive)"
                )

        standard = probes.get("standard_after_first_death")
        if not isinstance(standard, dict):
            problems.append(
                f"{SEED_SENSITIVITY_FILE}: probes.standard_after_first_death is missing or not an object"
            )
        else:
            divergence = standard.get("first_non_seed_divergence")
            values["probes.standard_after_first_death.first_non_seed_divergence"] = divergence
            if not isinstance(divergence, dict) or not divergence:
                problems.append(
                    f"{SEED_SENSITIVITY_FILE}: probes.standard_after_first_death."
                    f"first_non_seed_divergence is {divergence!r}, expected the recorded divergence frames"
                )
            else:
                frames: dict[str, Any] = {}
                for key, entry in divergence.items():
                    if not isinstance(entry, dict):
                        problems.append(
                            f"{SEED_SENSITIVITY_FILE}: standard divergence {key!r} is not an object"
                        )
                        continue
                    frame = _count(entry.get("frame"))
                    frames[key] = entry.get("frame")
                    if frame is None:
                        problems.append(
                            f"{SEED_SENSITIVITY_FILE}: standard divergence {key!r}.frame is "
                            f"{entry.get('frame')!r}, expected an integer frame"
                        )
                    elif frame > MAX_SEED_DIVERGENCE_FRAME:
                        problems.append(
                            f"{SEED_SENSITIVITY_FILE}: standard divergence {key!r} at frame {frame} "
                            f"exceeds the {MAX_SEED_DIVERGENCE_FRAME} frame limit"
                        )
                values["standard_divergence_frames"] = frames

        policy_rule = payload.get("policy_rule")
        if not isinstance(policy_rule, dict):
            problems.append(f"{SEED_SENSITIVITY_FILE}: policy_rule is missing or not an object")
        else:
            name = policy_rule.get("name")
            values["policy_rule.name"] = name
            if name != SEED_POLICY_RULE_NAME:
                problems.append(
                    f"{SEED_SENSITIVITY_FILE}: policy_rule.name is {name!r}, expected {SEED_POLICY_RULE_NAME!r}"
                )
    return _result(
        "seed_sensitivity",
        SEED_SENSITIVITY_FILE,
        present=present,
        problems=problems,
        values=values,
        warnings=warnings,
    )


_GATES: tuple[tuple[str, Callable[[Path], dict[str, Any]]], ...] = (
    ("parity", _check_parity),
    ("consistency", _check_consistency),
    ("pixels", _check_pixels),
    ("stability_30min", _check_stability),
    ("boundary", _check_boundary),
    ("baselines", _check_baselines),
    ("seed_sensitivity", _check_seed_sensitivity),
)


def _advisory_warnings(evidence_dir: Path) -> list[str]:
    """Report the auxiliary evidence without making it a hard gate."""
    warnings: list[str] = []
    for file_name in AUXILIARY_FILES:
        path = evidence_dir / file_name
        if not path.is_file():
            warnings.append(f"{file_name}: auxiliary evidence is absent; not a hard WP01 gate")
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(
                f"{file_name}: auxiliary evidence is not parseable ({type(exc).__name__}: {exc})"
            )
            continue
        if isinstance(payload, dict):
            status = payload.get("status")
            if status is not None and status != "pass":
                warnings.append(f"{file_name}: auxiliary evidence status is {status!r}")
    return warnings


def check_wp01(evidence_dir: Path, *, strict: bool = True) -> dict[str, Any]:
    """Validate the WP01 evidence directory fail-closed.

    Returns a ``v410-wp01-check/1`` payload.  ``status`` is ``passed`` and
    ``exit_code`` is 0 only when every hard subgate is present and satisfied.
    """
    directory = Path(evidence_dir)
    subchecks: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    invalid: list[str] = []
    warnings: list[str] = []

    for gate, check in _GATES:
        outcome = check(directory)
        subchecks[gate] = outcome
        if not outcome["present"]:
            missing.append(outcome["file"])
        invalid.extend(f"{gate}: {problem}" for problem in outcome["problems"])
        warnings.extend(outcome["warnings"])

    if strict:
        warnings.extend(_advisory_warnings(directory))

    passed = not missing and not invalid
    return {
        "schema": CHECK_SCHEMA,
        "wp": WP,
        "status": "passed" if passed else "failed",
        "exit_code": EXIT_OK if passed else EXIT_EVIDENCE,
        "evidence_dir": str(directory),
        "strict": bool(strict),
        "missing": missing,
        "invalid": invalid,
        "warnings": warnings,
        "subchecks": subchecks,
        "message": "WP01 evidence verified" if passed else "WP01 evidence gate is not satisfied",
    }
