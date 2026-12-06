"""``evaluate`` / ``summarize`` for v4.2.0: reuse the v4.1.0 ruler, do not rewrite it.

The real engine evaluation stays exactly where it is: ``tools/rl/v410_student_eval.py``
run under WSL with ``xvfb-run`` and ``/root/v400-venv/bin/python``.  This module
only

* builds an **argv list** (never a shell string) for that script,
* prints a dry run by default and starts nothing unless ``--execute`` is given,
* normalises the v4.1.0 JSON into a v4.2.0 summary, computes a Wilson interval and
  decides the G420-4 conditions.

Two properties matter more than the code:

* a dry run *cannot* start a subprocess — :func:`evaluate` returns before
  ``subprocess`` is even imported into the payload path, and the test asserts the
  call never happens;
* a missing object is *named*.  "The checkpoint is absent" is a different fact
  from "the run failed", and the exit code says which.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from touhou_rl.v420 import contracts as C

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Exit codes, inherited from v4.1.0 unchanged.
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_EVIDENCE = 3
EXIT_ENVIRONMENT = 4
EXIT_EXECUTION = 5
EXIT_BUDGET = 6

DRY_RUN_SCHEMA = "v420-evaluate/1"
SUMMARY_SCHEMA = "v420-summary/1"

#: The reused ruler.  v4.2.0 never grows a second evaluator.
EVALUATOR = "tools/rl/v410_student_eval.py"
#: Read-only reuse: the evaluator itself is not modified by v4.2.0.
EVALUATOR_SCHEMAS = ("v410-student-eval-smoke/1", "v410-student-eval-arms/1")

#: The S1N ruler constants, frozen for v4.2.0.  ``19887 = ceil(1.5 x 13258)``
#: measured human Stage-1 frames; Stage 1 is ``--stage 0`` (0-based).
S1N_MAX_FRAMES = 19887
S1N_STAGE = 0
S1N_DIFFICULTY = "normal"
S1N_OBS_WINDOW = "consecutive"
S1N_STOP_ON_DEATH = True

#: ``xvfb-run`` wrapper: the engine needs an X display even though it never shows
#: a window to a human.
XVFB_RUN = "xvfb-run"
XVFB_ARGS = ("-a", "-s", "-screen 0 1024x768x24")

#: Objects the invocation needs.  ``environment`` -> exit 4, ``evidence`` -> 3.
REQUIRED_OBJECTS: tuple[tuple[str, str], ...] = (
    ("py420", "environment"),
    ("engine420", "environment"),
    ("data_dir", "environment"),
    ("checkpoint", "evidence"),
    ("evaluator", "evidence"),
)

#: Episodes that are technically invalid.  They stay in the denominator.
INVALID_STOP_REASONS = frozenset({"error", "reset_failed"})
#: The only privilege level a G420-4 episode may claim.
DEPLOY_PRIVILEGE = "deploy_pixel"

#: G420-4 thresholds, pre-registered by the version plan.
G420_4_EPISODES = 100
G420_4_SUCCESSES = 50
G420_4_WILSON_LOWER = 0.35
WILSON_Z = 1.96


class EvalError(RuntimeError):
    """The invocation, the configuration or a summary input is not trustworthy."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> dict[str, Any]:
    """Read a v4.2.0 JSON configuration; a missing or malformed file is fatal."""

    resolved = Path(path)
    if not resolved.is_file():
        raise EvalError(f"config does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError(f"{resolved} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(f"{resolved} must be a JSON object")
    return payload


def resolve_local(config: Mapping[str, Any],
                  config_path: str | Path | None = None) -> dict[str, Any]:
    """Overlay ``configs/v420/local.json`` (T00's file) on the config's own paths.

    The v4.2.0 configs carry a working default for every asset path so a
    configuration is auditable on its own; ``local.json`` exists so the asset
    host can override them without editing the version-controlled protocol.  A
    declared-but-absent ``local.json`` is reported, not fatal: T00 owns that file
    and T01 must not create it.
    """

    merged = dict(config)
    pointer = config.get("local_config")
    if not isinstance(pointer, str) or not pointer.strip():
        merged["_local_config"] = {"path": None, "status": "not_declared"}
        return merged
    path = Path(pointer)
    if not path.is_absolute():
        base = Path(config_path).resolve().parent if config_path is not None else REPO_ROOT
        # ``local_config`` is written repo-relative; try repo first, then the
        # config's own directory so an absolute checkout and a copied config both
        # resolve.
        candidates = [REPO_ROOT / path, base / path]
        path = next((item for item in candidates if item.is_file()), candidates[0])
    if not path.is_file():
        merged["_local_config"] = {"path": str(path), "status": "missing"}
        return merged
    local = load_config(path)
    for key in C.REQUIRED_ASSET_KEYS:
        value = local.get(key)
        if isinstance(value, str) and value.strip():
            merged[key] = value
    merged["_local_config"] = {
        "path": str(path),
        "status": "applied",
        "keys": [key for key in C.REQUIRED_ASSET_KEYS
                 if isinstance(local.get(key), str) and local[key].strip()],
    }
    return merged


def _require_text(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise EvalError(f"config[{key!r}] must be a non-empty string, got {value!r}")
    return value.strip()


def is_absolute_path(value: str) -> bool:
    """Host-independent absolute test.

    ``Path("/mnt/d/x").is_absolute()`` is ``False`` on Windows, so a configuration
    written for the asset host would silently be re-rooted when the same config
    is inspected on the editor host.  String prefixes answer the question the
    configuration actually asks.
    """

    text = value.strip()
    if not text:
        return False
    if text.startswith(("/", "\\\\")):
        return True
    return len(text) >= 2 and text[1] == ":" and text[0].isalpha()


def join_path(root: str, relative: str) -> str:
    """Join a repository-relative path onto ``root`` without reinterpreting it.

    The separator follows the *root*, not the host: a configuration written for
    ``/mnt/d/...`` keeps POSIX separators even when it is inspected on Windows,
    so the argv a reviewer reads is the argv the asset host will run.
    """

    root = root.strip()
    relative = relative.strip()
    if not root:
        return relative
    separator = "\\" if ("\\" in root and "/" not in root) else "/"
    normalised = relative.replace("\\", "/")
    if separator == "\\":
        normalised = normalised.replace("/", "\\")
    if root.endswith(("/", "\\")):
        return root + normalised
    return root + separator + normalised


def _resolve_path(config: Mapping[str, Any], value: str) -> str:
    """Resolve a repo-relative path against ``root420``; keep absolutes as-is."""

    text = str(value).strip()
    if is_absolute_path(text):
        return text
    root = config.get("root420")
    if isinstance(root, str) and root.strip():
        return join_path(root, text)
    return text


def evaluator_path(config: Mapping[str, Any]) -> str:
    return _resolve_path(config, str(config.get("evaluator") or EVALUATOR))


def rulers(config: Mapping[str, Any]) -> dict[str, Any]:
    """The S1N ruler settings, with the frozen values as defaults."""

    block = config.get("ruler") if isinstance(config.get("ruler"), Mapping) else {}
    ruler = {
        "suite": str(block.get("suite") or "S1N"),
        "stage": int(block.get("stage", S1N_STAGE)),
        "difficulty": str(block.get("difficulty") or S1N_DIFFICULTY),
        "max_frames": int(block.get("max_frames", S1N_MAX_FRAMES)),
        "stop_on_death": bool(block.get("stop_on_death", S1N_STOP_ON_DEATH)),
        "obs_window": str(block.get("obs_window") or S1N_OBS_WINDOW),
        "device": str(block.get("device") or "cpu"),
        "timeout": float(block.get("timeout", 240.0)),
        "xvfb": bool(block.get("xvfb", True)),
    }
    if ruler["max_frames"] <= 0:
        raise EvalError(f"ruler.max_frames must be >= 1, got {ruler['max_frames']}")
    if ruler["stage"] < 0:
        raise EvalError(f"ruler.stage must be >= 0, got {ruler['stage']}")
    return ruler


def _seed_spec(seeds: Sequence[int]) -> str:
    """``[1000, 1001, 1002]`` -> ``"1000,1001,1002"`` (explicit, no range ambiguity)."""

    return ",".join(str(int(seed)) for seed in seeds)


def iter_invocations(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand a config into the single-checkpoint invocations ``evaluate`` runs.

    A config with ``targets`` describes a *reproduction matrix*: every target
    (a frozen checkpoint) is run ``repeats`` times on the same seeds, so a repeat
    difference is attributable to the run and not to the seed.  A config without
    ``targets`` describes one invocation.
    """

    seeds = config.get("dev_seeds") or config.get("seeds")
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)) or not seeds:
        raise EvalError("config.dev_seeds must be a non-empty list of dev seeds")
    seed_list = [int(seed) for seed in seeds]
    for seed in seed_list:
        C.assert_seed_allowed(seed, "dev")
    if len(set(seed_list)) != len(seed_list):
        raise EvalError(f"config.dev_seeds has duplicates: {seed_list}")

    repeats = int(config.get("repeats", 1))
    if repeats < 1:
        raise EvalError(f"config.repeats must be >= 1, got {repeats}")

    v420_data = _require_text(config, "v420_data")
    targets = config.get("targets")
    if targets is None:
        target_list = [{
            "id": str(config.get("id") or Path(str(config.get("checkpoint", "run"))).stem),
            "checkpoint": _require_text(config, "checkpoint"),
            "sha256": config.get("checkpoint_sha256"),
            "arm": config.get("arm"),
        }]
        repeats = 1 if repeats == 1 else repeats
    else:
        if not isinstance(targets, Sequence) or isinstance(targets, (str, bytes)) or not targets:
            raise EvalError("config.targets must be a non-empty list")
        target_list = []
        for index, target in enumerate(targets):
            if not isinstance(target, Mapping):
                raise EvalError(f"config.targets[{index}] must be an object")
            target_list.append(dict(target))

    invocations: list[dict[str, Any]] = []
    for target in target_list:
        checkpoint = target.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise EvalError(
                f"target {target.get('id')!r} has no checkpoint path")
        target_id = str(target.get("id") or Path(checkpoint).stem)
        for repeat in range(repeats):
            suffix = f"-r{repeat}" if repeats > 1 else ""
            invocation = dict(config)
            invocation.pop("targets", None)
            invocation.pop("local_config", None)
            invocation.update({
                "id": f"{target_id}{suffix}",
                "target_id": target_id,
                "repeat": repeat,
                "checkpoint": _resolve_path(config, checkpoint.strip()),
                "checkpoint_sha256": target.get("sha256"),
                "arm": target.get("arm"),
                "seeds": seed_list,
                "out": join_path(v420_data,
                                 f"T02/legacy-{target_id}{suffix}.json"),
                "reference": target.get("reference"),
                "reference_sha256": target.get("reference_sha256"),
            })
            invocations.append(invocation)
    if not invocations:
        raise EvalError("config produced no invocation")
    return invocations


# ---------------------------------------------------------------------------
# argv construction (a list, never a shell string)
# ---------------------------------------------------------------------------
def build_legacy_eval_argv(config: Mapping[str, Any]) -> list[str]:
    """The exact argv that runs the v4.1.0 evaluator for one invocation.

    The engine and the data directory are passed as the absolute paths the
    configuration resolves to, the ruler is the frozen S1N one
    (``--max-frames 19887``, ``--stop-on-death``, ``--obs-window consecutive``),
    and the seeds are spelled out individually so a range typo cannot silently
    cover a different split.
    """

    py420 = _require_text(config, "py420")
    engine = _require_text(config, "engine420")
    data_dir = _require_text(config, "data_dir")
    checkpoint = _require_text(config, "checkpoint")
    evaluator = evaluator_path(config)
    out = _resolve_path(config, _require_text(config, "out"))
    seeds = config.get("seeds")
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)) or not seeds:
        raise EvalError("config.seeds must be a non-empty list of dev seeds")
    seed_list = [int(seed) for seed in seeds]
    for seed in seed_list:
        C.assert_seed_allowed(seed, "dev")
    ruler = rulers(config)

    inner = [
        py420,
        evaluator,
        "--engine", engine,
        "--data-dir", data_dir,
        "--checkpoint", checkpoint,
        "--seeds", _seed_spec(seed_list),
        "--stage", str(ruler["stage"]),
        "--difficulty", ruler["difficulty"],
        "--max-frames", str(ruler["max_frames"]),
    ]
    if ruler["stop_on_death"]:
        inner.append("--stop-on-death")
    inner.extend([
        "--obs-window", ruler["obs_window"],
        "--device", ruler["device"],
        "--timeout", str(ruler["timeout"]),
        "--out", out,
    ])
    if config.get("shm_prefix"):
        inner.extend(["--shm-prefix", str(config["shm_prefix"])])
    if ruler["xvfb"]:
        return [XVFB_RUN, *XVFB_ARGS, *inner]
    return inner


# ---------------------------------------------------------------------------
# object presence
# ---------------------------------------------------------------------------
def _path_kind(config: Mapping[str, Any], key: str) -> str:
    for name, kind in REQUIRED_OBJECTS:
        if name == key:
            return kind
    raise KeyError(key)


def check_objects(config: Mapping[str, Any], *,
                  exists: Any = None) -> dict[str, Any]:
    """Report which required objects exist; nothing is created or repaired."""

    probe = exists if exists is not None else (lambda path: Path(path).exists())
    checks: list[dict[str, Any]] = []
    missing_environment: list[str] = []
    missing_evidence: list[str] = []
    for key, kind in REQUIRED_OBJECTS:
        value = (evaluator_path(config) if key == "evaluator"
                 else config.get(key))
        present = False
        detail = None
        if isinstance(value, str) and value.strip():
            present = bool(probe(value))
            detail = value
        else:
            detail = None
        checks.append({"object": key, "kind": kind, "path": detail,
                       "exists": present})
        if present:
            continue
        (missing_environment if kind == "environment"
         else missing_evidence).append(key)
    return {
        "objects": checks,
        "missing_environment": missing_environment,
        "missing_evidence": missing_evidence,
        "missing": missing_environment + missing_evidence,
        "ok": not missing_environment and not missing_evidence,
    }


def _missing_exit_code(missing: Mapping[str, Any]) -> int:
    if missing["missing_environment"]:
        return EXIT_ENVIRONMENT
    if missing["missing_evidence"]:
        return EXIT_EVIDENCE
    return EXIT_OK


def _aggregate_objects(invocations: Sequence[Mapping[str, Any]], *,
                       exists: Any = None) -> dict[str, Any]:
    """Union of the required-object checks over every invocation.

    A reproduction matrix has one checkpoint per target, so "is the object
    present" is a per-invocation question; the aggregate keeps the worst answer
    per object name and keeps each invocation's own list for the report.
    """

    per_invocation: list[dict[str, Any]] = []
    missing_environment: list[str] = []
    missing_evidence: list[str] = []
    seen_objects: dict[str, dict[str, Any]] = {}
    for invocation in invocations:
        result = check_objects(invocation, exists=exists)
        per_invocation.append({"id": invocation.get("id"),
                               "missing": result["missing"],
                               "objects": result["objects"]})
        for name in result["missing_environment"]:
            if name not in missing_environment:
                missing_environment.append(name)
        for name in result["missing_evidence"]:
            if name not in missing_evidence:
                missing_evidence.append(name)
        for entry in result["objects"]:
            previous = seen_objects.get(entry["object"])
            if previous is None or (previous["exists"] and not entry["exists"]):
                seen_objects[entry["object"]] = dict(entry)
    objects = list(seen_objects.values())
    return {
        "objects": objects,
        "per_invocation": per_invocation,
        "missing_environment": missing_environment,
        "missing_evidence": missing_evidence,
        "missing": missing_environment + missing_evidence,
        "ok": not missing_environment and not missing_evidence,
    }


# ---------------------------------------------------------------------------
# dry run / execute
# ---------------------------------------------------------------------------
def dry_run_payload(config: Mapping[str, Any], *,
                    exists: Any = None) -> dict[str, Any]:
    """Describe every invocation without starting anything.

    The payload is produced even when an object is missing: the argv is the thing
    a reviewer wants to read, and the missing list is what makes it actionable.
    """

    invocations = iter_invocations(config)
    missing = _aggregate_objects(invocations, exists=exists)
    entries = []
    for invocation in invocations:
        entries.append({
            "id": invocation["id"],
            "target_id": invocation["target_id"],
            "repeat": invocation["repeat"],
            "checkpoint": invocation["checkpoint"],
            "checkpoint_sha256": invocation.get("checkpoint_sha256"),
            "seeds": invocation["seeds"],
            "argv": build_legacy_eval_argv(invocation),
            "would_write": invocation["out"],
            "reference": invocation.get("reference"),
        })
    by_object = {entry["object"]: entry for entry in missing["objects"]}
    return {
        "schema": DRY_RUN_SCHEMA,
        "mode": "dry-run",
        "executed": False,
        "engine_started": False,
        "contract": C.CONTRACT_VERSION,
        "ruler": rulers(config),
        "reused_evaluator": evaluator_path(invocations[0]),
        "reused_evaluator_exists": by_object.get("evaluator", {}).get("exists", False),
        "local_config": config.get("_local_config"),
        "seeds": invocations[0]["seeds"],
        "invocations": entries,
        "argv": entries[0]["argv"],
        "would_write": entries[0]["would_write"],
        "would_write_all": [entry["would_write"] for entry in entries],
        "objects": missing["objects"],
        "objects_per_invocation": missing["per_invocation"],
        "missing": missing["missing"],
        "missing_environment": missing["missing_environment"],
        "missing_evidence": missing["missing_evidence"],
        "exit_code": _missing_exit_code(missing),
        "notes": [
            "dry run: no subprocess is started and no engine is launched",
            "the evaluator is reused, not reimplemented; --execute is required "
            "for a real run",
            "a repeat is the same seeds on the same checkpoint, so a repeat "
            "difference is attributable to the run",
        ],
    }


def run_invocation(invocation: Mapping[str, Any], *,
                   timeout: float | None = None) -> dict[str, Any]:
    """Run one real invocation of the reused evaluator and normalise its output.

    The child process is the only way v4.2.0 touches the engine: the command line
    is the argv list :func:`build_legacy_eval_argv` produced, with no shell.
    """

    argv = build_legacy_eval_argv(invocation)
    limit = timeout if timeout is not None else rulers(invocation)["timeout"] * 60.0
    started = None
    try:
        completed = subprocess.run(argv, capture_output=True, text=True,
                                   timeout=limit)
        code = int(completed.returncode)
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        return {
            "id": invocation["id"],
            "argv": argv,
            "exit_code": EXIT_EXECUTION,
            "timed_out": True,
            "stdout_tail": _tail(getattr(exc, "stdout", "") or ""),
            "stderr_tail": _tail(getattr(exc, "stderr", "") or ""),
            "error": f"timed out after {limit}s",
            "summary": None,
        }
    out_path = Path(invocation["out"])
    summary = None
    error = None
    if out_path.is_file():
        try:
            summary = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            error = f"{out_path} is not valid JSON: {exc}"
    else:
        error = f"{out_path} was not written"
    return {
        "id": invocation["id"],
        "argv": argv,
        "exit_code": code,
        "timed_out": False,
        "stdout_tail": _tail(stdout),
        "stderr_tail": _tail(stderr),
        "error": error,
        "summary": summary,
        "started": started,
    }


def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.splitlines()[-lines:])


def evaluate(config: Mapping[str, Any], *, execute: bool = False,
             exists: Any = None, out: str | Path | None = None,
             runner: Any = None) -> tuple[dict[str, Any], int]:
    """``evaluate``: dry run by default, real run only with ``execute=True``."""

    if not execute:
        payload = dry_run_payload(config, exists=exists)
        if out is not None:
            write_json(out, payload)
        return payload, int(payload["exit_code"])

    invocations = iter_invocations(config)
    missing = _aggregate_objects(invocations, exists=exists)
    if not missing["ok"]:
        payload = dry_run_payload(config, exists=exists)
        payload["mode"] = "execute-refused"
        payload["executed"] = False
        payload["message"] = (
            "refusing to execute: required objects are missing: "
            f"{missing['missing']}")
        if out is not None:
            write_json(out, payload)
        return payload, _missing_exit_code(missing)

    run = runner if runner is not None else run_invocation
    runs = [run(invocation) for invocation in invocations]
    summaries = [entry["summary"] for entry in runs if entry.get("summary")]
    merged = summarize_payload(summaries,
                               sources=[invocation["out"]
                                        for invocation in invocations])
    failed = [entry for entry in runs
              if entry["exit_code"] not in (EXIT_OK,) or entry.get("error")]
    payload = {
        "schema": "v420-evaluate-run/1",
        "mode": "execute",
        "executed": True,
        "engine_started": any(entry["exit_code"] == EXIT_OK for entry in runs),
        "contract": C.CONTRACT_VERSION,
        "ruler": rulers(config),
        "reused_evaluator": evaluator_path(config),
        "invocations": runs,
        "summary": merged,
        "exit_code": EXIT_OK if not failed else EXIT_EXECUTION,
        "message": ("all invocations completed" if not failed else
                    f"{len(failed)} invocation(s) failed or wrote nothing"),
    }
    if out is not None:
        write_json(out, payload)
    return payload, int(payload["exit_code"])


# ---------------------------------------------------------------------------
# Wilson interval
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, total: int, *, z: float = WILSON_Z
                    ) -> tuple[float, float]:
    """The Wilson score interval for a binomial proportion.

    Wilson rather than the normal approximation because a small development run
    is exactly where the normal interval produces impossible bounds (negative
    lower limits, upper limits above 1) and, at 0/n or n/n, a zero-width interval
    that claims certainty it does not have.
    """

    if isinstance(successes, bool) or not isinstance(successes, int):
        raise EvalError(f"successes must be an int, got {successes!r}")
    if isinstance(total, bool) or not isinstance(total, int):
        raise EvalError(f"total must be an int, got {total!r}")
    if total <= 0:
        raise EvalError(f"total must be >= 1 to form an interval, got {total}")
    if not 0 <= successes <= total:
        raise EvalError(f"successes {successes} outside [0, {total}]")
    if z <= 0:
        raise EvalError(f"z must be > 0, got {z}")
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = (z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
            / denominator)
    return max(0.0, centre - half), min(1.0, centre + half)


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------
def load_summary(path: str | Path) -> dict[str, Any]:
    """Read one v4.1.0 summary; a foreign schema is a refusal, not a skip."""

    resolved = Path(path)
    if not resolved.is_file():
        raise EvalError(f"summary does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError(f"{resolved} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(f"{resolved} must be a JSON object")
    schema = payload.get("schema")
    if schema not in EVALUATOR_SCHEMAS:
        raise EvalError(
            f"{resolved} schema {schema!r} is not one of {list(EVALUATOR_SCHEMAS)}; "
            f"summarize reads the reused evaluator's output only")
    return payload


def _episodes_of(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    episodes = summary.get("episodes")
    if isinstance(episodes, list):
        return [dict(record) for record in episodes if isinstance(record, Mapping)]
    if isinstance(episodes, Mapping):
        out: list[dict[str, Any]] = []
        for arm in sorted(episodes):
            for record in episodes[arm]:
                if isinstance(record, Mapping):
                    out.append(dict(record))
        return out
    raise EvalError(f"summary {summary.get('schema')!r} carries no episode records")


def normalise_episode(record: Mapping[str, Any]) -> dict[str, Any]:
    """One v4.1.0 episode -> the fields a v4.2.0 summary reasons about."""

    stop_reason = str(record.get("stop_reason") or "unknown")
    invalid = stop_reason in INVALID_STOP_REASONS
    privilege = record.get("privilege")
    return {
        "seed": record.get("seed"),
        "arm": record.get("arm"),
        "checkpoint": record.get("checkpoint"),
        "checkpoint_sha256": record.get("checkpoint_sha256"),
        "frames": record.get("frames"),
        "steps": record.get("steps"),
        "stop_reason": stop_reason,
        "stage_clear": bool(record.get("stage_clear")),
        "stage_start": record.get("stage_start"),
        "stage_end": record.get("stage_end"),
        "deaths": record.get("deaths"),
        "privilege": privilege,
        "deploy_input": privilege == DEPLOY_PRIVILEGE,
        "valid": not invalid,
        "invalid_reason": stop_reason if invalid else None,
        "error": record.get("error"),
        "wall_s": record.get("wall_s"),
        "max_frames": record.get("max_frames"),
        "stop_on_death": record.get("stop_on_death"),
    }


def _source_descriptor(path: str | Path) -> dict[str, Any]:
    """Describe one summary input: its path and, when it is readable, its sha256.

    The path used to be recorded under a single ``source`` key and a reader looking
    for ``sources[i].path`` saw ``null``.  Both keys are written now, together with
    the file's sha256, so a merged summary can be traced back to the exact bytes it
    was built from instead of to a name that might have been overwritten since.
    """

    resolved = Path(path)
    descriptor: dict[str, Any] = {"path": str(path), "source": str(path)}
    if resolved.is_file():
        import hashlib

        digest = hashlib.sha256()
        try:
            with resolved.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
        except OSError as exc:  # pragma: no cover - unreadable file
            descriptor.update({"sha256": None, "status": f"unreadable: {exc}"})
            return descriptor
        descriptor.update({"sha256": digest.hexdigest(), "status": "hashed"})
    else:
        descriptor.update({"sha256": None, "status": "missing"})
    return descriptor


def summarize_payload(summaries: Iterable[Mapping[str, Any]], *,
                      sources: Sequence[str | Mapping[str, Any]] | None = None
                      ) -> dict[str, Any]:
    """Merge v4.1.0 summaries into one ``v420-summary/1`` payload.

    The denominator is every episode that was run, including the technically
    invalid ones: dropping a crashed episode would silently raise the clear rate.
    ``invalid`` is reported next to it so the reader sees both numbers.
    """

    merged: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    for index, summary in enumerate(summaries):
        schema = summary.get("schema")
        if schema not in EVALUATOR_SCHEMAS:
            raise EvalError(f"summary #{index} schema {schema!r} is not one of "
                            f"{list(EVALUATOR_SCHEMAS)}")
        records = _episodes_of(summary)
        for record in records:
            merged.append(normalise_episode(record))
        declared = sources[index] if sources and index < len(sources) else None
        if isinstance(declared, Mapping):
            descriptor = dict(declared)
        elif isinstance(declared, str):
            descriptor = _source_descriptor(declared)
        else:
            descriptor = {"path": None, "source": None, "sha256": None,
                          "status": "not_declared"}
        source_rows.append({
            "index": index,
            **descriptor,
            "schema": schema,
            "episodes": len(records),
            "ruler": summary.get("suite"),
            "engine": summary.get("engine"),
        })

    denominator = len(merged)
    successes = sum(1 for record in merged if record["stage_clear"])
    invalid = [record for record in merged if not record["valid"]]
    privileged = [record for record in merged if not record["deploy_input"]]
    if denominator:
        lower, upper = wilson_interval(successes, denominator)
    else:
        lower, upper = 0.0, 1.0
    return {
        "schema": SUMMARY_SCHEMA,
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "sources": source_rows,
        "episodes": merged,
        "aggregate": {
            "denominator": denominator,
            "numerator": successes,
            "success_definition": "stage_clear (Stage 1 cleared within the frame cap)",
            "clear_rate": (successes / denominator) if denominator else None,
            "invalid": len(invalid),
            "invalid_stop_reasons": sorted({record["stop_reason"]
                                           for record in invalid}),
            "invalid_in_denominator": True,
            "deploy_input_episodes": denominator - len(privileged),
            "non_deploy_input_episodes": len(privileged),
            "seeds": sorted({record["seed"] for record in merged
                             if record["seed"] is not None}),
            "arms": sorted({str(record["arm"]) for record in merged
                            if record["arm"] is not None}),
            "wilson": {
                "confidence": 0.95,
                "z": WILSON_Z,
                "lower": lower,
                "upper": upper,
                "definition": "Wilson score interval on numerator/denominator",
            },
        },
        "gate_g420_4": gate_g420_4_parts(denominator, successes, lower,
                                        len(privileged)),
    }


def gate_g420_4_parts(denominator: int, successes: int, wilson_lower: float,
                      non_deploy: int) -> dict[str, Any]:
    """The four pre-registered G420-4 conditions, each with its own verdict."""

    conditions = [
        {
            "id": "episodes",
            "required": f">= {G420_4_EPISODES} episodes",
            "observed": denominator,
            "met": denominator >= G420_4_EPISODES,
        },
        {
            "id": "successes",
            "required": f">= {G420_4_SUCCESSES} cleared episodes",
            "observed": successes,
            "met": successes >= G420_4_SUCCESSES,
        },
        {
            "id": "wilson_lower",
            "required": f">= {G420_4_WILSON_LOWER} Wilson 95% lower bound",
            "observed": round(wilson_lower, 6),
            "met": wilson_lower >= G420_4_WILSON_LOWER,
        },
        {
            "id": "deploy_input_only",
            "required": "every episode's input is pixels + its own history",
            "observed": {"episodes": denominator, "non_deploy": non_deploy},
            "met": non_deploy == 0,
        },
    ]
    unmet = [condition["id"] for condition in conditions if not condition["met"]]
    return {
        "gate": "G420-4",
        "status": "met" if not unmet else "not_met",
        "met": not unmet,
        "conditions": conditions,
        "unmet": unmet,
        "extrapolation": ("none: a run below the pre-registered denominator is "
                          "reported as not_met, never projected to 100 episodes"),
    }


def gate_g420_4(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Re-derive the gate from a summary payload (never trust a stored verdict)."""

    aggregate = summary.get("aggregate")
    if not isinstance(aggregate, Mapping):
        raise EvalError("summary has no aggregate block")
    return gate_g420_4_parts(
        int(aggregate["denominator"]),
        int(aggregate["numerator"]),
        float(aggregate["wilson"]["lower"]),
        int(aggregate["non_deploy_input_episodes"]),
    )


def summarize(inputs: Sequence[str | Path], *, out: str | Path | None = None
              ) -> tuple[dict[str, Any], int]:
    """``summarize``: read the listed summaries, write the merged payload."""

    if not inputs:
        raise EvalError("summarize needs at least one input summary")
    summaries = [load_summary(path) for path in inputs]
    payload = summarize_payload(summaries,
                                sources=[_source_descriptor(path) for path in inputs])
    payload["mode"] = "merge"
    exit_code = EXIT_OK if payload["aggregate"]["denominator"] else EXIT_EVIDENCE
    payload["exit_code"] = exit_code
    if out is not None:
        write_json(out, payload)
    return payload, exit_code


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
    return out_path


# ---------------------------------------------------------------------------
# audit-assets: reuse the v4.1.0 verifier, never rewrite it
# ---------------------------------------------------------------------------
ASSET_AUDIT_SCHEMA = "v420-asset-audit/1"


def verify_assets(config: Mapping[str, Any], *, exists: Any = None,
                  sha256: Any = None,
                  repo_root: str | Path | None = None,
                  wp00_check: Any = None) -> dict[str, Any]:
    """Verify the objects a v4.2.0 run consumes, reusing the v4.1.0 helpers.

    The SHA logic is not reimplemented: :func:`touhou_rl.v410.evidence.sha256_file`
    hashes a file and :func:`touhou_rl.v410.evidence.check_wp00` validates the
    WP00 asset register.  This function only decides *which* objects to hash and
    what to report.  ``ASSET_SYNC.sha256`` is read for its own identity and is
    never written.
    """

    from touhou_rl.v410 import evidence as v410_evidence  # stdlib-only reuse

    probe = exists if exists is not None else (lambda path: Path(path).exists())
    hasher = sha256 if sha256 is not None else v410_evidence.sha256_file
    root = Path(repo_root) if repo_root is not None else REPO_ROOT

    checks: list[dict[str, Any]] = []
    mismatches: list[str] = []
    missing_environment: list[str] = []
    missing_evidence: list[str] = []

    declared = [
        ("py420", "environment", _optional_text(config.get("py420")), None),
        ("engine420", "environment", _optional_text(config.get("engine420")),
         _optional_text(config.get("engine_sha256"))),
        ("data_dir", "environment", _optional_text(config.get("data_dir")), None),
        ("evaluator", "evidence", evaluator_path(config),
         _optional_text(config.get("evaluator_sha256"))),
        ("v420_data", "environment", _optional_text(config.get("v420_data")), None),
    ]
    declared.extend(_declared_checkpoints(config))
    for key, kind, path, expected_sha in declared:
        entry: dict[str, Any] = {"object": key, "kind": kind, "path": path}
        present = bool(path) and bool(probe(path))
        entry["exists"] = present
        if not present:
            entry["status"] = "missing"
            (missing_environment if kind == "environment"
             else missing_evidence).append(key)
            checks.append(entry)
            continue
        if expected_sha:
            if not v410_evidence.is_sha256(expected_sha):
                entry["status"] = "invalid-sha"
                mismatches.append(f"{key}: declared sha256 is not 64 hex characters")
            elif not Path(path).is_file():
                entry["status"] = "not-a-file"
                mismatches.append(f"{key}: declared a sha256 but is not a file")
            else:
                observed = str(hasher(Path(path)))
                entry["sha256_expected"] = expected_sha
                entry["sha256_observed"] = observed
                if observed != expected_sha:
                    entry["status"] = "sha-mismatch"
                    mismatches.append(
                        f"{key}: sha256 {observed} != the declared {expected_sha}")
                else:
                    entry["status"] = "verified"
        else:
            entry["status"] = "present-unhashed"
        checks.append(entry)

    wp00: dict[str, Any] | None = None
    wp00_dir = root / "Document" / "Update" / "Alpha" / "v4.1.0" / "evidence" / "WP00"
    checker = wp00_check if wp00_check is not None else v410_evidence.check_wp00
    if (wp00_dir / "assets.json").is_file():
        try:
            wp00 = checker(wp00_dir, repo_root=root)
        except Exception as exc:  # noqa: BLE001 - any validator failure is a refusal
            wp00 = {"status": "failed", "exit_code": EXIT_EVIDENCE,
                    "message": f"{type(exc).__name__}: {exc}"}
    else:
        wp00 = {"status": "missing", "exit_code": EXIT_EVIDENCE,
                "message": f"{wp00_dir / 'assets.json'} is absent (v4.1.0 evidence "
                           f"tree not present on this host)"}
    wp00 = _classify_wp00_host_mismatch(wp00)

    asset_sync = root / "ASSET_SYNC.sha256"
    asset_sync_block = {
        "path": str(asset_sync),
        "exists": asset_sync.is_file(),
        "sha256": (str(hasher(asset_sync)) if asset_sync.is_file() else None),
        "modified_by_this_command": False,
    }

    if missing_environment or mismatches:
        exit_code = EXIT_ENVIRONMENT if missing_environment else EXIT_EVIDENCE
    elif missing_evidence:
        exit_code = EXIT_EVIDENCE
    else:
        exit_code = EXIT_OK
    status = "pass" if exit_code == EXIT_OK else "fail"
    return {
        "schema": ASSET_AUDIT_SCHEMA,
        "status": status,
        "exit_code": exit_code,
        "contract": C.CONTRACT_VERSION,
        "checks": checks,
        "checks_by_object": {entry["object"]: entry for entry in checks},
        "missing_environment": missing_environment,
        "missing_evidence": missing_evidence,
        "missing": missing_environment + missing_evidence,
        "sha_mismatches": mismatches,
        "wp00": wp00,
        "wp00_status": (wp00 or {}).get("status"),
        "asset_sync": asset_sync_block,
        "local_config": config.get("_local_config"),
        "notes": [
            "reuses touhou_rl.v410.evidence.sha256_file / check_wp00; the SHA "
            "logic is not reimplemented",
            "ASSET_SYNC.sha256 is read for identity only and never rewritten",
            "no asset is created, moved, deleted or repaired",
            "the WP00 register is v4.1.0's own gate and is reported for reference; "
            "an entry naming the other host's absolute path is a host mismatch, "
            "not a missing asset, and never changes this command's exit code",
        ],
    }


def _classify_wp00_host_mismatch(wp00: Mapping[str, Any]) -> dict[str, Any]:
    """Separate "asset absent" from "path written for the other host".

    ``check_wp00`` resolves a non-absolute Windows path against ``repo_root``, and
    on WSL ``Path("D:\\\\WorkShop\\\\...").is_absolute()`` is ``False`` — so two
    host-local register entries are reported as invalid purely because the checker
    is running on the other OS.  That is a fact worth reporting, not a missing
    v4.2.0 object, and it must not be silently swallowed either.
    """

    import re

    reported = list(wp00.get("invalid") or [])
    if not reported:
        return dict(wp00)
    host_mismatch: list[str] = []
    remaining: list[str] = []
    for entry in reported:
        text = str(entry)
        prefix = text.split(":", 1)[0]
        rest = text[len(prefix) + 1:] if ":" in text else ""
        if re.search(r"[A-Za-z]:[\\/]", rest):
            host_mismatch.append(text)
        else:
            remaining.append(text)
    classified = dict(wp00)
    classified["invalid"] = remaining
    classified["host_mismatch"] = host_mismatch
    if host_mismatch and not remaining and not (wp00.get("missing") or []):
        classified["status"] = "pass_with_host_mismatch"
        classified["exit_code"] = EXIT_OK
        classified["message"] = (
            "every required asset is present; "
            f"{len(host_mismatch)} register entr"
            f"{'y names' if len(host_mismatch) == 1 else 'ies name'} the other "
            "host's absolute path")
    return classified


def _optional_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _declared_checkpoints(config: Mapping[str, Any]
                          ) -> list[tuple[str, str, str | None, str | None]]:
    """The checkpoints a configuration pins, as ``(key, kind, path, sha256)``.

    A reproduction is only a reproduction if the weight file is the one the
    reference was produced with, so the declared sha is verified here rather than
    assumed.  A config with ``targets`` pins one checkpoint per target; a single
    target config pins one at the top level.
    """

    entries: list[tuple[str, str, str | None, str | None]] = []
    targets = config.get("targets")
    if isinstance(targets, Sequence) and not isinstance(targets, (str, bytes)):
        for index, target in enumerate(targets):
            if not isinstance(target, Mapping):
                continue
            path = _optional_text(target.get("checkpoint"))
            if path is None:
                continue
            label = str(target.get("id") or f"target{index}")
            entries.append((f"checkpoint:{label}", "evidence",
                            _resolve_path(config, path),
                            _optional_text(target.get("sha256"))))
    top = _optional_text(config.get("checkpoint"))
    if top is not None:
        entries.append(("checkpoint", "evidence", _resolve_path(config, top),
                        _optional_text(config.get("checkpoint_sha256"))))
    return entries


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI shim
    """Minimal shim so ``python -m touhou_rl.v420.eval`` cannot be mistaken for
    the real entry point."""

    print("use tools/rl/v420.py evaluate|summarize", file=sys.stderr)
    return EXIT_USAGE
