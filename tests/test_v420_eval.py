"""``evaluate`` / ``summarize``: argv, dry-run, Wilson interval, G420-4.

The evaluation itself is **not** tested here and cannot be: it needs the engine,
the game data and a checkpoint, all of which live on the asset host.  What is
tested is what T01 owns — that the argv is the frozen S1N ruler's, that a dry run
starts nothing, that a missing object is named, and that the summary arithmetic
and the gate cannot be talked into a number they did not measure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import eval as E

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE = (REPO_ROOT / "Document" / "Update" / "Alpha" / "v4.1.0"
            / "evidence" / "WP04" / "eval_b0_20.json")
#: The asset host's interpreter.  On the asset host it *is* the file the shipped
#: configuration points at, so the shipped-config test pins the real value.
ASSET_HOST_PYTHON = "/root/v400-venv/bin/python"


# ---------------------------------------------------------------------------
# fixtures: a complete config whose paths do not have to exist unless asked
# ---------------------------------------------------------------------------
def _config(tmp_path: Path, *, with_objects: bool = True,
            py420: str | None = None) -> dict:
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    engine = root / "third_party" / "th08-modern"
    data_dir = root / "v400-data" / "game"
    checkpoint = root / ".tmp_v410_wp04_arms" / "b0_seed0_last.pt"
    evaluator = root / "tools" / "rl" / "v410_student_eval.py"
    if with_objects:
        engine.parent.mkdir(parents=True, exist_ok=True)
        engine.write_bytes(b"engine")
        data_dir.mkdir(parents=True, exist_ok=True)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")
        evaluator.parent.mkdir(parents=True, exist_ok=True)
        evaluator.write_text("# reused evaluator\n", encoding="utf-8")
    v420_data = tmp_path / ".tmp_v420_data"
    if with_objects:
        v420_data.mkdir(parents=True, exist_ok=True)
    return {
        "schema": "v420-legacy-reproduce/1",
        "root420": str(root),
        "py420": (py420 if py420 is not None
                  else (sys.executable if with_objects else ASSET_HOST_PYTHON)),
        "engine420": str(engine),
        "data_dir": str(data_dir),
        "v420_data": str(v420_data),
        "evaluator": "tools/rl/v410_student_eval.py",
        "ruler": {"suite": "S1N", "stage": 0, "difficulty": "normal",
                  "max_frames": E.S1N_MAX_FRAMES, "stop_on_death": True,
                  "obs_window": "consecutive", "device": "cpu", "xvfb": True},
        "dev_seeds": [1000, 1001, 1002],
        "repeats": 2,
        "targets": [
            {"id": "B0", "checkpoint": str(checkpoint), "sha256": "b" * 64,
             "arm": "B0"},
        ],
    }


def _exists_all(path: str) -> bool:
    return True


# ---------------------------------------------------------------------------
# argv construction
# ---------------------------------------------------------------------------
def test_build_legacy_eval_argv_is_the_frozen_s1n_ruler(tmp_path):
    config = _config(tmp_path)
    invocation = E.iter_invocations(config)[0]
    argv = E.build_legacy_eval_argv(invocation)

    assert isinstance(argv, list)
    assert all(isinstance(part, str) for part in argv)
    assert argv[0] == E.XVFB_RUN
    assert argv[1:4] == ["-a", "-s", "-screen 0 1024x768x24"]
    # the reused evaluator, never a v4.2.0 reimplementation
    assert argv[4] == config["py420"]
    assert argv[5] == str(Path(config["root420"]) / "tools" / "rl"
                          / "v410_student_eval.py")
    assert "--engine" in argv
    engine = argv[argv.index("--engine") + 1]
    assert Path(engine).is_absolute()
    assert engine == config["engine420"]
    assert "--data-dir" in argv
    assert Path(argv[argv.index("--data-dir") + 1]).is_absolute()
    assert "--checkpoint" in argv
    assert Path(argv[argv.index("--checkpoint") + 1]).is_absolute()
    # the S1N ruler constants
    assert argv[argv.index("--max-frames") + 1] == "19887"
    assert "--stop-on-death" in argv
    assert argv[argv.index("--obs-window") + 1] == "consecutive"
    assert argv[argv.index("--stage") + 1] == "0"
    assert argv[argv.index("--difficulty") + 1] == "normal"
    # dev seeds, spelled out individually
    assert argv[argv.index("--seeds") + 1] == "1000,1001,1002"
    assert Path(argv[argv.index("--out") + 1]).is_absolute()
    # no shell metacharacters can leak in: this is a list, not a string
    assert not any(part.startswith("bash") or part.startswith("sh -c")
                   for part in argv)


def test_argv_refuses_a_confirm_or_corpus_seed(tmp_path):
    for seeds in ([61000], [60000], [60199], [5]):
        config = {**_config(tmp_path), "dev_seeds": seeds}
        with pytest.raises(C.ContractError):
            E.iter_invocations(config)


def test_argv_uses_the_configs_ruler_and_refuses_a_bad_max_frames(tmp_path):
    config = _config(tmp_path)
    config["ruler"] = {**config["ruler"], "max_frames": 0}
    invocation = {**E.iter_invocations(_config(tmp_path))[0]}
    invocation["ruler"] = config["ruler"]
    with pytest.raises(E.EvalError):
        E.build_legacy_eval_argv(invocation)


# ---------------------------------------------------------------------------
# dry run starts nothing
# ---------------------------------------------------------------------------
def test_dry_run_starts_no_subprocess(tmp_path, monkeypatch):
    def _forbidden(*args, **kwargs):  # pragma: no cover - only on failure
        raise AssertionError(
            "a dry run must not start a subprocess; subprocess.run was called "
            f"with {args!r} {kwargs!r}")

    monkeypatch.setattr(E.subprocess, "run", _forbidden)
    payload, code = E.evaluate(_config(tmp_path), execute=False)
    assert code == E.EXIT_OK
    assert payload["mode"] == "dry-run"
    assert payload["executed"] is False
    assert payload["engine_started"] is False
    assert payload["argv"]
    assert payload["would_write"].endswith(".json")
    assert len(payload["invocations"]) == 2      # two repeats of one target
    assert {entry["repeat"] for entry in payload["invocations"]} == {0, 1}


def test_dry_run_payload_reports_the_reused_evaluator(tmp_path):
    payload, _code = E.evaluate(_config(tmp_path), execute=False)
    assert Path(payload["reused_evaluator"]).parts[-3:] == (
        "tools", "rl", "v410_student_eval.py")
    assert payload["reused_evaluator_exists"] is True
    assert payload["ruler"]["max_frames"] == E.S1N_MAX_FRAMES
    assert payload["seeds"] == [1000, 1001, 1002]


def test_dry_run_names_every_missing_object(tmp_path):
    config = _config(tmp_path, with_objects=False)
    payload, code = E.evaluate(config, execute=False)
    assert code in (E.EXIT_EVIDENCE, E.EXIT_ENVIRONMENT)
    missing = set(payload["missing"])
    assert {"engine420", "data_dir", "checkpoint"} <= missing
    # the argv is still produced: a reviewer wants to read what would run
    assert payload["argv"]


def test_missing_environment_and_missing_evidence_have_different_codes(tmp_path):
    config = _config(tmp_path, with_objects=False)
    payload = E.dry_run_payload(config)
    assert "engine420" in payload["missing_environment"]
    assert "checkpoint" in payload["missing_evidence"]
    # the environment is checked first: the engine is the outer dependency
    assert payload["exit_code"] == E.EXIT_ENVIRONMENT


def test_execute_refuses_when_an_object_is_missing(tmp_path):
    config = _config(tmp_path, with_objects=False)
    payload, code = E.evaluate(config, execute=True)
    assert payload["mode"] == "execute-refused"
    assert payload["executed"] is False
    assert code in (E.EXIT_EVIDENCE, E.EXIT_ENVIRONMENT)
    assert "missing" in payload["message"]


def test_execute_runs_the_prepared_argv(tmp_path):
    """The execute path hands the prepared argv to exactly one runner per run."""

    config = _config(tmp_path)
    invocations = E.iter_invocations(config)
    assert len(invocations) == 2
    seen: list[list[str]] = []

    def fake_runner(invocation):
        argv = E.build_legacy_eval_argv(invocation)
        seen.append(argv)
        Path(invocation["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(invocation["out"]).write_text(json.dumps({
            "schema": "v410-student-eval-smoke/1",
            "episodes": [_episode(seed=1000, clear=True)],
            "suite": {"max_frames": 19887},
        }), encoding="utf-8")
        return {"id": invocation["id"], "argv": argv, "exit_code": 0,
                "timed_out": False, "stdout_tail": "", "stderr_tail": "",
                "error": None, "summary": E.load_summary(invocation["out"])}

    payload, code = E.evaluate(config, execute=True, exists=_exists_all,
                               runner=fake_runner)
    assert code == E.EXIT_OK
    assert payload["executed"] is True
    assert len(seen) == 2
    assert all(argv[argv.index("--max-frames") + 1] == "19887" for argv in seen)
    assert payload["summary"]["aggregate"]["denominator"] == 2


# ---------------------------------------------------------------------------
# Wilson interval
# ---------------------------------------------------------------------------
def test_wilson_interval_is_bounded_and_not_degenerate():
    lower, upper = E.wilson_interval(100, 100)
    assert 0.35 < lower < 1.0
    assert upper > lower
    assert upper <= 1.0
    lower_zero, upper_zero = E.wilson_interval(0, 100)
    assert lower_zero >= 0.0
    assert upper_zero < 0.05
    lower_half, upper_half = E.wilson_interval(50, 100)
    assert lower_half < 0.5 < upper_half
    assert 0.35 < lower_half < 0.45


def test_wilson_refuses_impossible_inputs():
    with pytest.raises(E.EvalError):
        E.wilson_interval(1, 0)
    with pytest.raises(E.EvalError):
        E.wilson_interval(101, 100)
    with pytest.raises(E.EvalError):
        E.wilson_interval(-1, 100)
    with pytest.raises(E.EvalError):
        E.wilson_interval(1.5, 100)


# ---------------------------------------------------------------------------
# summarize: denominator includes the invalid episodes
# ---------------------------------------------------------------------------
def _episode(*, seed: int = 1000, clear: bool = False, stop_reason: str = "death_stop",
             privilege: str = "deploy_pixel", frames: int = 1398) -> dict:
    return {
        "schema": "v410-student-eval-episode/1",
        "seed": seed,
        "arm": "B0",
        "checkpoint": "ckpt.pt",
        "checkpoint_sha256": "c" * 64,
        "frames": frames,
        "steps": frames // 2,
        "stop_reason": stop_reason,
        "stage_clear": clear,
        "stage_start": 0,
        "stage_end": 1 if clear else 0,
        "deaths": 0.0 if clear else 1.0,
        "privilege": privilege,
        "policy_input": "play96x112 + hud 56x160 + act_hist 8x18",
        "max_frames": 19887,
        "stop_on_death": True,
        "wall_s": 1.0,
        "error": None,
    }


def _summary(episodes: list[dict]) -> dict:
    return {
        "schema": "v410-student-eval-smoke/1",
        "episodes": episodes,
        "suite": {"max_frames": 19887, "stop_on_death": True},
        "engine": {"path": "/root/th08-modern"},
    }


def test_invalid_episodes_stay_in_the_denominator():
    episodes = [_episode(seed=1000 + index, clear=(index < 40))
                for index in range(100)]
    for index in (7, 8):
        episodes[index]["stop_reason"] = "error"
        episodes[index]["stage_clear"] = False
    episodes[9]["stop_reason"] = "reset_failed"
    episodes[9]["stage_clear"] = False
    payload = E.summarize_payload([_summary(episodes)])
    aggregate = payload["aggregate"]
    assert aggregate["denominator"] == 100
    assert aggregate["invalid"] == 3
    assert aggregate["numerator"] == 37        # 40 clears minus the 3 that failed
    assert aggregate["invalid_in_denominator"] is True
    assert set(aggregate["invalid_stop_reasons"]) == {"error", "reset_failed"}
    # dropping them would have produced 37/97 = 0.381 instead of 37/100
    assert aggregate["clear_rate"] == pytest.approx(0.37)


def test_summarize_refuses_an_empty_input_list():
    with pytest.raises(E.EvalError):
        E.summarize([])
    assert E.summarize_payload([])["aggregate"]["denominator"] == 0


def test_summarize_refuses_a_foreign_schema(tmp_path):
    path = tmp_path / "foreign.json"
    path.write_text(json.dumps({"schema": "something-else/1", "episodes": []}),
                    encoding="utf-8")
    with pytest.raises(E.EvalError):
        E.load_summary(path)


def test_summarize_reads_the_real_v410_baseline():
    if not BASELINE.is_file():
        pytest.skip(f"v4.1.0 baseline summary not present: {BASELINE}")
    payload, code = E.summarize([BASELINE])
    aggregate = payload["aggregate"]
    assert aggregate["denominator"] == 20
    assert aggregate["invalid"] == 0
    assert payload["sources"][0]["schema"] == "v410-student-eval-smoke/1"
    # a 20-episode descriptive smoke is not a gate, and the gate says so
    assert payload["gate_g420_4"]["status"] == "not_met"
    assert "episodes" in payload["gate_g420_4"]["unmet"]
    assert code == E.EXIT_OK


# ---------------------------------------------------------------------------
# G420-4
# ---------------------------------------------------------------------------
def test_gate_needs_one_hundred_episodes():
    episodes = [_episode(seed=1000 + index, clear=True) for index in range(50)]
    payload = E.summarize_payload([_summary(episodes)])
    gate = payload["gate_g420_4"]
    assert gate["status"] == "not_met"
    assert gate["unmet"] == ["episodes"]
    assert gate["extrapolation"].startswith("none")


def test_gate_needs_fifty_clears_and_a_wilson_lower_bound():
    episodes = [_episode(seed=1000 + index, clear=(index < 40))
                for index in range(100)]
    payload = E.summarize_payload([_summary(episodes)])
    gate = payload["gate_g420_4"]
    assert gate["status"] == "not_met"
    assert "successes" in gate["unmet"]
    assert "wilson_lower" in gate["unmet"]
    assert payload["aggregate"]["wilson"]["lower"] < E.G420_4_WILSON_LOWER

    passed = [_episode(seed=1000 + index, clear=True) for index in range(100)]
    gate_ok = E.summarize_payload([_summary(passed)])["gate_g420_4"]
    assert gate_ok["status"] == "met"
    assert gate_ok["unmet"] == []
    assert gate_ok["conditions"][2]["observed"] > 0.35


def test_gate_rejects_a_privileged_input():
    episodes = [_episode(seed=1000 + index, clear=True) for index in range(100)]
    episodes[42]["privilege"] = "privileged_state"
    payload = E.summarize_payload([_summary(episodes)])
    gate = payload["gate_g420_4"]
    assert gate["status"] == "not_met"
    assert gate["unmet"] == ["deploy_input_only"]
    assert payload["aggregate"]["non_deploy_input_episodes"] == 1


def test_gate_is_recomputed_from_the_numbers_not_a_stored_verdict():
    episodes = [_episode(seed=1000 + index, clear=True) for index in range(100)]
    payload = E.summarize_payload([_summary(episodes)])
    assert payload["gate_g420_4"]["status"] == "met"
    payload["gate_g420_4"] = {"status": "met", "lies": True}
    payload["aggregate"]["denominator"] = 99
    assert E.gate_g420_4(payload)["status"] == "not_met"


# ---------------------------------------------------------------------------
# confirmation mode, via the contract
# ---------------------------------------------------------------------------
def test_confirmation_is_refused_by_default():
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled({"seeds": [61000]}, None, None)


def test_confirmation_with_a_freeze_but_an_exposure_conflict_is_refused():
    freeze = {"frozen": True, "sha256": "d" * 64,
              "checkpoint": ".tmp_v420_data/T07/candidate.pt",
              "batch": "confirm-1"}
    registry = {"batches": {"confirm-1": {"conflicts": ["re-used diagnostic seed"],
                                          "exposed_seeds": [],
                                          "training_feedback": False}}}
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled({"confirm_mode": True,
                                   "confirm_batch": "confirm-1",
                                   "seeds": [61000]}, freeze, registry)


# ---------------------------------------------------------------------------
# local.json is T00's file: it is overlaid when present and never created
# ---------------------------------------------------------------------------
def test_local_config_is_reported_and_never_created_by_resolving(tmp_path):
    config = _config(tmp_path)
    config["local_config"] = "configs/v420/local.json"
    resolved = E.resolve_local(config, config_path=None)
    status = resolved["_local_config"]["status"]
    if status == "applied":
        # the asset host has T00's file: every declared key must come from it
        assert resolved["_local_config"]["keys"]
    else:
        assert status == "missing"
        assert resolved["engine420"] == config["engine420"]


def test_local_config_overlays_declared_keys(tmp_path):
    config = _config(tmp_path)
    local = tmp_path / "local.json"
    local.write_text(json.dumps({
        "root420": "/mnt/d/WorkShop/Touhou_RL",
        "py420": "/root/v400-venv/bin/python",
        "engine420": "/root/Touhou_RL/th08-modern",
        "data_dir": "/root/v400-data/game",
        "v420_data": "/mnt/d/WorkShop/Touhou_RL/.tmp_v420_data",
    }), encoding="utf-8")
    config["local_config"] = str(local)
    resolved = E.resolve_local(config)
    assert resolved["_local_config"]["status"] == "applied"
    assert resolved["engine420"] == "/root/Touhou_RL/th08-modern"
    assert set(resolved["_local_config"]["keys"]) == set(C.REQUIRED_ASSET_KEYS)


# ---------------------------------------------------------------------------
# the shipped configs are auditable and point at the reused evaluator
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["audit-time.json", "legacy-reproduce.json"])
def test_shipped_config_passes_the_input_checks(name):
    path = REPO_ROOT / "configs" / "v420" / name
    config = E.resolve_local(E.load_config(path), path)
    checked = C.check_config_inputs(config, exists=lambda _path: False)
    assert set(C.REQUIRED_ASSET_KEYS) <= set(checked)
    assert checked["root420"].startswith("/mnt/d/") or checked[
        "root420"].endswith("Touhou_RL")


def _posix_absolute(value: str) -> bool:
    """POSIX-absolute, independent of the host running the test."""

    return value.startswith("/")


def test_audit_assets_verifies_the_declared_checkpoint_shas(tmp_path):
    """A reproduction is only a reproduction if the weights are the frozen ones."""

    config = _config(tmp_path)
    config["targets"][0]["sha256"] = "e" * 64          # a wrong pin
    payload = E.verify_assets(config, wp00_check=lambda *a, **k: {
        "status": "passed", "exit_code": 0, "missing": [], "invalid": []})
    entry = payload["checks_by_object"]["checkpoint:B0"]
    assert entry["status"] == "sha-mismatch"
    assert payload["status"] == "fail"
    assert payload["exit_code"] == E.EXIT_EVIDENCE
    assert payload["sha_mismatches"]


def test_audit_assets_does_not_call_the_other_hosts_paths_missing(tmp_path):
    """WP00's Windows-path entries are a host mismatch, not a missing asset."""

    config = _config(tmp_path)
    config["targets"][0].pop("sha256")     # unpinned: presence is all we assert
    fake_wp00 = {
        "status": "failed",
        "exit_code": E.EXIT_EVIDENCE,
        "missing": [],
        "invalid": [
            "windows_checkout: path does not exist: /repo/D:\\WorkShop\\Touhou_RL",
            "python_env: path does not exist: /repo/C:\\Python312\\python.exe",
        ],
    }
    payload = E.verify_assets(config, wp00_check=lambda *a, **k: fake_wp00)
    assert payload["wp00"]["invalid"] == []
    assert len(payload["wp00"]["host_mismatch"]) == 2
    assert payload["wp00"]["status"] == "pass_with_host_mismatch"
    assert payload["status"] == "pass"

    # ... but a genuine missing asset is still a failure
    real_problem = {**fake_wp00,
                    "invalid": ["d1_dataset: path does not exist: /root/v400-data/d1"]}
    payload = E.verify_assets(config, wp00_check=lambda *a, **k: real_problem)
    assert payload["wp00"]["invalid"] == [
        "d1_dataset: path does not exist: /root/v400-data/d1"]
    assert payload["wp00"]["status"] == "failed"


def test_shipped_legacy_config_builds_argv(tmp_path):
    path = REPO_ROOT / "configs" / "v420" / "legacy-reproduce.json"
    config = E.load_config(path)
    invocations = E.iter_invocations(config)
    assert len(invocations) == 2 * 2                    # 2 targets x 2 repeats
    assert {entry["target_id"] for entry in invocations} == {"B0", "20k"}
    argv = E.build_legacy_eval_argv(invocations[0])
    assert "--stop-on-death" in argv
    assert argv[argv.index("--max-frames") + 1] == "19887"
    assert argv[argv.index("--seeds") + 1] == "1000,1001,1002"
    assert _posix_absolute(argv[argv.index("--checkpoint") + 1])
    assert _posix_absolute(argv[argv.index("--engine") + 1])
    assert _posix_absolute(argv[argv.index("--data-dir") + 1])
    assert _posix_absolute(argv[argv.index("--out") + 1])
    # the asset host's interpreter and the reused evaluator are pinned there
    assert argv[4] == ASSET_HOST_PYTHON
    assert argv[5] == "/mnt/d/WorkShop/Touhou_RL/tools/rl/v410_student_eval.py"
