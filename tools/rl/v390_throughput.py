"""v3.9.0 SubStage A3: E1 interaction economics on the real game (>= 30 min).

One decision costs time in eight places.  This tool measures them separately so
the 500,000-decision budget can be projected from attribution instead of from a
single aggregate rate:

    python tools/rl/v390_throughput.py --out Document/Update/Alpha/v3.9.0/reports/a3-<ts> \
        [--run-dir third_party/th08/build/rl/v390/a3-<ts>] \
        --minutes 30 [--update-every 300] [--device cuda] [--practice-stage 0] \
        [--difficulty normal] [--dry-run]

Exit codes
    0   every condition held: minutes >= 30, the stability check is ok, and all
        eight phases have samples
    2   usage or precondition error (protocol or SubStage A1/A2 artefacts
        missing, an existing output or run directory, the environment
        self-check failing, another th08 already running, CUDA requested but
        unavailable).  No game process is started.
    3   the run happened but a condition did not hold (minutes < 30, an unstable
        long run, a phase with no samples, a stop reason)
    1   uncaught exception, including a failed ledger append; the run is then not
        citable

What it deliberately does not do: it does not train, does not evaluate a policy
and does not change the game.  The PPO updates it times are the existing v380
recipe, which contains a known behaviour-probability rewrite (design document
P-1); only their cost is measured.  That sentence is written into
``e1-economics.json -> notes`` verbatim, because no number in the file can be
read correctly without it.

Two gates exist because a plausible-looking run can still be worthless evidence:

* the SubStage A2 precondition names five checks and looks them up by name in
  *every* ``reports/a2-*/e1-correctness.json``.  A report's aggregate ``all_ok``
  only describes the checks that report happened to run, so it is printed for
  humans and never used as a gate (problem list Q-19).
* the run directory's identity chain is verified before ``rig.boot()`` and again
  after it: the chain is what makes a run citable (acceptance criterion AC-14),
  and ``LiveFenceRig.boot()`` materialises the game into ``<run-dir>/session``,
  which it wipes first -- keeping the chain at ``<run-dir>`` is what keeps it
  alive.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "tools/rl"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

PROTOCOL_PATH = ROOT / "Document/Update/Alpha/v3.9.0/e0-protocol.json"
REPORTS_ROOT = ROOT / "Document/Update/Alpha/v3.9.0/reports"
LEDGER_CLI = ROOT / "tools/rl/v390_ledger.py"
ENVIRONMENT_CLI = ROOT / "tools/rl/th08_environment.py"
RUN_ROOT = ROOT / "third_party/th08/build/rl/v390"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3

DIFFICULTIES = ("easy", "normal", "hard", "lunatic", "extra")

#: Task book §3.3: the update inside this tool is the v380 recipe, P-1 included,
#: and is only ever a cost measurement.  Written into the JSON and the report.
P1_NOTE = (
    "本工具中的更新是 v380 现有配方，包含已知的行为概率重写（设计文档 P-1），"
    "仅用于测量成本，不用于任何学习结论。"
)

#: Reference rate from the project's own history.  Quoted **only** as the
#: comparison column: the task book forbids reusing it as this run's result.
HISTORICAL_DECISIONS_PER_S = 20.0

#: A stability event every 500 ms, and a decision-trace line every 250 decisions
#: (the trace is what gives the `disk` phase real samples).
STABILITY_INTERVAL_S = 0.5
TRACE_EVERY = 250

#: Task book §3.3 step 3: the run directory's three files, in this order.
RUN_DIR_FILES = ("identity.json", "commands.jsonl", "protocol-copy.json")

#: Where ``LiveFenceRig.boot()`` materialises the game.  It is a *child* of the
#: run directory because ``touhou_rl/session.py:prepare_run_dir`` removes its
#: target first when ``force=True``: booting the rig into the run directory
#: itself would delete the identity chain written just before it (that is how
#: run a3-20261106-100741 lost its three files, problem list Q-19c).  SubStage A2
#: keeps the same layout, so both lanes are auditable the same way.
RIG_SESSION_DIR = "session"

#: Task book §4 (v2): the precondition is five *named* A2 checks, looked up
#: across every A2 report.  ``all_ok``/``failed`` must never gate this run: a
#: report's aggregate only covers the checks that report ran, and A2's first
#: report ran two of six with ``all_ok=true``.
REQUIRED_CORRECTNESS_CHECKS = (
    "step_semantics",
    "action_latency",
    "frame_span",
    "termination_three_way",
    "restart_consistency",
)

#: Booting can fail for reasons outside this tool: TH08 only reaches
#: ``STATE_TITLE_SCREEN`` once its window comes up, and one ``rig.boot()``
#: already spends three launches and ~141 s before it gives up.  Six outer
#: attempts with a 30 s pause cost at most ~17 min of wall clock (no decisions,
#: no GPU work) and survive a transient window-ownership window.  Every attempt
#: is appended to ``run_dir/boot-attempts.jsonl``: the next attempt recreates
#: ``session/`` (``prepare_run_dir(force=True)``), so the session log of the
#: earlier attempts is not the record to rely on.
BOOT_MAX_ATTEMPTS = 6
BOOT_RETRY_SLEEP_S = 30.0
BOOT_ATTEMPT_LOG = "boot-attempts.jsonl"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_id_for(now: datetime | None = None) -> str:
    return "a3-" + (now or datetime.now()).strftime("%Y%m%d-%H%M%S").lower()


def tail(text: str, *, lines: int = 12) -> str:
    rows = [row for row in (text or "").strip().splitlines() if row.strip()]
    return "\n".join(rows[-lines:])


def full_command(argv: list[str]) -> str:
    return "python " + subprocess.list2cmdline(list(argv))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def append_command(
    path: Path, *, argv: list[str], exit_code: int, started_at: str, wall_s: float
) -> None:
    row = {
        "argv": list(argv),
        "exit": int(exit_code),
        "started_at": started_at,
        "wall_s": round(float(wall_s), 3),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def _timed_disk(timer, function, /, *args, **kwargs):
    """Run a write and attribute its wall clock to the `disk` phase."""
    start = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        elapsed_us = (time.perf_counter() - start) * 1_000_000.0
        timer.add("disk", elapsed_us if elapsed_us > 0.0 else 0.0)


def _timed_env_call(timer, function, /, *args, **kwargs):
    """Run ``env.step``/``env.reset`` and attribute the remainder to `overhead`.

    ``render``/``sample``/``keyboard`` are already recorded by the proxies the
    environment itself calls, so this measures the whole call and records what is
    left over.  The subtraction uses the timer's incremental totals, which is why
    :meth:`touhou_rl.v390.timing.PhaseTimer.totals` exists.
    """
    before = timer.totals()
    start = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        elapsed_us = (time.perf_counter() - start) * 1_000_000.0
        if elapsed_us < 0.0:
            elapsed_us = 0.0
        after = timer.totals()
        measured = sum(
            after[phase] - before[phase] for phase in ("render", "sample", "keyboard")
        )
        timer.add("overhead", max(0.0, elapsed_us - measured))


def _actor_input(observation):
    """The tensor an actor consumes (same rule as ``v380.driver._actor_input``)."""
    return getattr(observation, "tensor", observation)


def stage_actor_image(step):
    """``image_of`` for ``pack_windows`` (the v380 trainer's own default)."""
    return getattr(step.observation, "tensor", step.observation)


def directory_bytes(*roots: Path) -> int:
    total = 0
    for root in roots:
        if root is None or not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    continue
    return total


class Precondition(Exception):
    """A precondition that must exit with code 2 and start no game process."""


class BootFailed(RuntimeError):
    """Every boot attempt timed out; nothing was measured, so the run exits 3."""


def boot_with_retries(
    make_rig,
    *,
    run_dir: Path,
    notes: list[str],
    attempt_log: Path,
    attempts: int = BOOT_MAX_ATTEMPTS,
    sleep=None,
) -> tuple[int, object]:
    """Boot through ``make_rig(attempt)`` with pauses; returns ``(attempt, rig)``.

    One ``rig.boot()`` already retries three launches inside
    ``GameSession.start()``, so a failure here means the game did not reach
    ``STATE_TITLE_SCREEN`` for ~141 s.  The pause gives a transient cause time to
    clear, and every attempt gets its own session directory: reusing one would
    need to delete it first, and a failed ``GameSession`` keeps its
    ``rl-session.log`` open inside this process, so the delete fails with
    ``WinError 32`` and every later attempt dies before it even launches
    (observed on run a3-20261106-103751).  Separate directories also keep each
    attempt's session log as evidence.
    """
    if sleep is None:
        sleep = time.sleep
    attempts = int(attempts)
    last_text = ""
    for attempt in range(1, attempts + 1):
        rig = make_rig(attempt)
        try:
            rig.boot()
        except Exception as exc:  # noqa: BLE001 - retried, then reported as exit 3
            last_text = f"{type(exc).__name__}: {exc}"
            line = (
                f"boot attempt {attempt} failed at {time.strftime('%H:%M:%S')}: "
                f"{last_text} (session dir {session_dir_for(run_dir, attempt)})"
            )
            notes.append(line)
            print(f"[boot] {line}", file=sys.stderr, flush=True)
            try:
                with Path(attempt_log).open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "attempt": attempt,
                                "at": iso_now(),
                                "session_dir": str(session_dir_for(run_dir, attempt)),
                                "error": last_text,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    handle.flush()
            except OSError as log_exc:
                print(
                    f"[boot] could not append {attempt_log}: {log_exc}",
                    file=sys.stderr,
                    flush=True,
                )
            # Drop the failed GameSession (and with it the open log handle) so the
            # next attempt does not inherit a locked directory.
            del exc
            gc.collect()
            if attempt < attempts:
                sleep(BOOT_RETRY_SLEEP_S)
            continue
        if attempt > 1:
            line = (
                f"boot 第 {attempt} 次尝试成功（前 {attempt - 1} 次在 ~141 s 后超时；"
                f"每次尝试的目录见 {BOOT_ATTEMPT_LOG}）"
            )
            notes.append(line)
            print(f"[boot] {line}", file=sys.stderr, flush=True)
        return attempt, rig
    raise BootFailed(
        f"{attempts} boot attempts failed (each already retried 3 launches inside "
        f"GameSession.start()); last error: {last_text}. Nothing was measured; see "
        f"run_dir/{BOOT_ATTEMPT_LOG}"
    )


def session_dir_for(run_dir: Path, attempt: int) -> Path:
    """The rig's own directory for boot ``attempt`` (a child of the run directory)."""
    base = Path(run_dir) / RIG_SESSION_DIR
    return base if int(attempt) <= 1 else base.with_name(f"{RIG_SESSION_DIR}-{int(attempt)}")


# ---------------------------------------------------------------------------
# preconditions
# ---------------------------------------------------------------------------
def th08_pids() -> list[int]:
    """PIDs of running ``th08.exe`` processes: the "no second instance" check.

    ``tasklist`` instead of ``Get-Process`` so the check runs from a plain
    subprocess; the question asked is the same one.
    """
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq th08.exe", "/NH", "/FO", "CSV"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    pids: list[int] = []
    for row in (proc.stdout or "").splitlines():
        fields = [field.strip().strip('"') for field in row.split(",")]
        if len(fields) >= 2 and fields[0].lower() == "th08.exe":
            try:
                pids.append(int(fields[1]))
            except ValueError:
                continue
    return pids


def run_environment_check() -> dict:
    """Task book §3.3 step 1: the project's own environment self-check."""
    started_at = iso_now()
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(ENVIRONMENT_CLI)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=900,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "exit": EXIT_USAGE,
            "wall_s": time.perf_counter() - start,
            "started_at": started_at,
            "output": f"could not run {ENVIRONMENT_CLI}: {exc}",
        }
    return {
        "exit": int(proc.returncode),
        "wall_s": time.perf_counter() - start,
        "started_at": started_at,
        "output": (proc.stdout or "") + (proc.stderr or ""),
    }


def correctness_report_paths(explicit: str = "") -> list[Path]:
    """Every ``reports/a2-*/e1-correctness.json`` plus the explicit one, newest first.

    Old reports are kept: a check that only an earlier run exercised is still a
    check that was exercised.  Order is newest-first so that a duplicate check
    name resolves to the most recent verdict.
    """
    paths: list[Path] = []
    if REPORTS_ROOT.is_dir():
        paths.extend(REPORTS_ROOT.glob("a2-*/e1-correctness.json"))
    if explicit:
        candidate = Path(explicit)
        if candidate not in paths:
            paths.append(candidate)

    def newest_first(path: Path):
        try:
            stamp = path.stat().st_mtime
        except OSError:
            stamp = 0.0
        return (-stamp, path.parent.name)

    return sorted(paths, key=newest_first)


def read_correctness_report(path: Path) -> tuple[str, dict]:
    """``(run id, payload)`` for one A2 verdict; an unreadable one is an error.

    Skipping a broken report would be fail-open: the newest report may be the one
    that says a check is ``ok=false``.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Precondition(
            f"cannot read the E1 correctness report {path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise Precondition(f"the E1 correctness report {path} is not a JSON object")
    return Path(path).parent.name, payload


def load_correctness_reports(paths: list[Path]) -> list[tuple[str, dict]]:
    return [read_correctness_report(path) for path in paths]


def merge_correctness(reports: list[tuple[str, dict]]) -> dict[str, dict]:
    """``check name -> {"ok": bool, "source": run id}``; the newest report wins.

    ``reports`` must be ordered newest-first.  ``all_ok``/``failed`` are ignored
    on purpose: they are only meaningful for the checks inside their own report.
    """
    table: dict[str, dict] = {}
    for source, payload in reports:
        for check in (payload or {}).get("checks") or []:
            if not isinstance(check, dict):
                continue
            name = str(check.get("name") or "").strip()
            if not name or name in table:
                continue
            table[name] = {"ok": bool(check.get("ok")), "source": str(source)}
    return table


def correctness_gate(reports: list[tuple[str, dict]]) -> dict:
    """The A2 precondition, expressed as the five names it needs (task book §4)."""
    table = merge_correctness(reports)
    missing = [name for name in REQUIRED_CORRECTNESS_CHECKS if name not in table]
    failed = [
        name
        for name in REQUIRED_CORRECTNESS_CHECKS
        if name in table and not table[name]["ok"]
    ]
    return {
        "required": list(REQUIRED_CORRECTNESS_CHECKS),
        "table": table,
        "missing": missing,
        "failed": failed,
        "ok": not missing and not failed,
    }


def describe_gate(gate: dict) -> str:
    """One line per required check, naming the report its verdict came from."""
    rows = []
    for name in gate["required"]:
        entry = gate["table"].get(name)
        if entry is None:
            rows.append(f"  {name}: MISSING")
        else:
            rows.append(
                "  {}: {} (from {})".format(
                    name, "ok" if entry["ok"] else "NOT OK", entry["source"]
                )
            )
    return "\n".join(rows)


def git_dirty_entries(root: Path, *, limit: int = 200) -> list[str]:
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    entries = [row.rstrip() for row in (proc.stdout or "").splitlines() if row.strip()]
    return entries[:limit]


def load_contract(args) -> dict:
    """Everything that must exist before the game is touched.

    The artefacts belong to SubStage A1 (``identity``/``budget``/protocol/ledger
    CLI) and A2 (``probe``/``e1-correctness.json``).  They are imported, never
    copied: a private copy of the protocol or of the probe would silently make
    this run incomparable with every other run in the batch.
    """
    try:
        from touhou_rl.v390 import identity as identity_module
    except Exception as exc:  # noqa: BLE001 - reported as a precondition, not swallowed
        raise Precondition(
            "touhou_rl/v390/identity.py is missing or unusable (SubStage A1): "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        from touhou_rl.v390 import budget as budget_module
    except Exception as exc:  # noqa: BLE001
        raise Precondition(
            "touhou_rl/v390/budget.py is missing or unusable (SubStage A1): "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        from touhou_rl.v390 import probe as probe_module
    except Exception as exc:  # noqa: BLE001
        raise Precondition(
            "touhou_rl/v390/probe.py is missing or unusable (SubStage A2): "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    source_globs = tuple(getattr(identity_module, "SOURCE_GLOBS", ()))
    if not source_globs:
        raise Precondition(
            "touhou_rl/v390/identity.py exposes no SOURCE_GLOBS; the run identity "
            "would be unattributable (SubStage A1 contract)"
        )
    if not PROTOCOL_PATH.is_file():
        raise Precondition(
            f"protocol not frozen: {PROTOCOL_PATH} does not exist "
            "(run tools/rl/v390_identity.py freeze, SubStage A1)"
        )
    protocol = identity_module.load_protocol(PROTOCOL_PATH)
    protocol_sha256 = identity_module.file_sha256(PROTOCOL_PATH)

    correctness_paths = correctness_report_paths(args.correctness)
    if not correctness_paths:
        raise Precondition(
            "no E1 correctness verdict: pass --correctness or run SubStage A2 first "
            f"(looked for {REPORTS_ROOT}/a2-*/e1-correctness.json)"
        )
    correctness_reports = load_correctness_reports(correctness_paths)
    gate = correctness_gate(correctness_reports)
    if not gate["ok"]:
        raise Precondition(
            "E1 correctness is not established by the five named checks "
            f"({', '.join(REQUIRED_CORRECTNESS_CHECKS)}): "
            f"missing={gate['missing'] or []} failed={gate['failed'] or []}. "
            "Scanned reports (newest first): "
            + ", ".join(source for source, _ in correctness_reports)
            + ". Throughput is not measured on an unverified environment. "
            "(Each report's all_ok/failed is informational only and is ignored here: "
            "a report's aggregate only covers the checks that report ran.)"
        )
    if not LEDGER_CLI.is_file():
        raise Precondition(f"ledger CLI missing: {LEDGER_CLI} (SubStage A1)")

    return {
        "identity": identity_module,
        "budget": budget_module,
        "probe": probe_module,
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "source_globs": source_globs,
        "correctness_paths": correctness_paths,
        "correctness_reports": correctness_reports,
        "correctness_gate": gate,
    }


# ---------------------------------------------------------------------------
# run directory (design document §5.3)
# ---------------------------------------------------------------------------
def write_run_directory(run_dir: Path, *, contract: dict, preflight: dict) -> None:
    """Write ``identity.json`` -> ``commands.jsonl`` -> ``protocol-copy.json``."""
    identity_module = contract["identity"]
    run_dir.mkdir(parents=True, exist_ok=False)

    payload = dict(contract["protocol"])
    payload.update(
        {
            "protocol_sha256": contract["protocol_sha256"],
            "source_snapshot_sha256": identity_module.tree_sha256(
                ROOT, contract["source_globs"]
            ),
            "dirty_entries": git_dirty_entries(ROOT),
            "recorded_at": iso_now(),
        }
    )
    write_json(run_dir / "identity.json", payload)

    commands = run_dir / "commands.jsonl"
    append_command(
        commands,
        argv=[sys.executable, str(ENVIRONMENT_CLI)],
        exit_code=int(preflight["exit"]),
        started_at=str(preflight["started_at"]),
        wall_s=float(preflight["wall_s"]),
    )

    shutil.copyfile(PROTOCOL_PATH, run_dir / "protocol-copy.json")


def verify_run_directory(run_dir: Path, *, protocol_path: Path = PROTOCOL_PATH) -> dict:
    """Assert the identity chain is on disk and its protocol copy is byte-identical.

    Called before ``rig.boot()`` and again after it, because the run directory is
    not owned by this tool alone: ``LiveFenceRig.boot()`` materialises the game
    through ``prepare_run_dir(..., force=True)``, which deletes its own target
    first.  A run directory without the chain is not evidence (AC-14), so a
    violation exits with code 2 instead of producing citable-looking numbers.
    """
    run_dir = Path(run_dir)
    missing = [name for name in RUN_DIR_FILES if not (run_dir / name).is_file()]
    if missing:
        raise Precondition(
            f"run directory {run_dir} is missing {', '.join(missing)}; a run without "
            "its identity chain is not evidence (design document §5.3 / AC-14), so the "
            "game is not started"
        )
    copied = file_sha256(run_dir / "protocol-copy.json")
    expected = file_sha256(protocol_path)
    if copied != expected:
        raise Precondition(
            f"protocol-copy.json in {run_dir} has sha256 {copied} but {protocol_path} has "
            f"{expected}: the run's protocol copy is not the frozen protocol, so its "
            "numbers cannot be compared with the rest of the batch"
        )
    return {
        "run_dir": str(run_dir),
        "protocol_sha256": expected,
        "files": list(RUN_DIR_FILES),
    }


# ---------------------------------------------------------------------------
# the measured update (same composition as v380.trainer.train_iteration)
# ---------------------------------------------------------------------------
def _model_args(args, device: str) -> argparse.Namespace:
    return argparse.Namespace(
        width=args.width,
        depth=args.depth,
        pooled=args.pooled,
        hidden=args.hidden,
        context_dim=args.context_dim,
        init_from=args.init_from,
        epochs=args.epochs,
        windows_per_batch=args.windows_per_batch,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        privileged_critic=bool(args.privileged_critic),
        critic_coef=args.critic_coef,
        device=device,
    )


def build_actor_for(args, device: str):
    """Use the existing v380 constructor; this tool must not own a model recipe."""
    import v380_train

    return v380_train.build_actor(_model_args(args, device))


def build_updater_for(args, actor):
    import v380_train

    return v380_train.build_updater(_model_args(args, str(args.device)), actor)


def build_model(args):
    """Actor and updater on ``args.device`` (used when no game boot intervenes)."""
    actor = build_actor_for(args, str(args.device))
    updater = build_updater_for(args, actor)
    return actor, updater


def update_once(actor, updater, recorder, bootstrap: dict, args) -> int:
    """One PPO update over the accumulated rollout windows; returns supervised rows.

    This is the *same* composition as ``touhou_rl.v380.trainer.train_iteration``
    (windows -> strict mask -> pack -> rebase -> update), calling the same
    functions in the same order, so the update cannot drift from the trainer's
    contract.  ``train_iteration`` itself is not called because it collects its
    own rollout, and this tool has to time collection and update as two separate
    phases of one live loop.
    """
    from touhou_rl.v380.contracts import ContractError
    from touhou_rl.v380.learner import iter_batches, pack_windows
    from touhou_rl.v380.rollout import build_windows
    from touhou_rl.v380.trainer import strict_mask_for

    per_episode = recorder.advantages(
        gamma_frame=args.gamma_frame, lam=args.lam, bootstrap=bootstrap
    )
    advantages = {episode: pair[0] for episode, pair in per_episode.items()}
    returns = {episode: pair[1] for episode, pair in per_episode.items()}
    windows = build_windows(
        recorder.episodes(), length=args.seq_len, burn_in=args.burn_in
    )
    if not windows:
        raise ContractError(
            f"no windows: episodes shorter than burn_in={args.burn_in} or "
            f"seq_len={args.seq_len}"
        )
    steps = max(len(window.steps) for window in windows)
    strict = strict_mask_for(windows, steps, args.burn_in)
    context_dim = int(getattr(getattr(actor, "config", None), "context_dim", 0) or 0)
    privileged_dim = int(getattr(updater.config, "privileged_dim", 0) or 0)

    prepared: list[tuple] = []
    offset = 0
    for group in iter_batches(windows, updater.config.windows_per_batch):
        batch = pack_windows(
            list(group),
            advantages,
            returns,
            image_of=stage_actor_image,
            context_dim=context_dim or None,
            privileged_dim=privileged_dim or None,
        )
        width = int(batch.images.shape[1])
        group_strict = strict[offset : offset + len(group), :width]
        offset += len(group)
        batch, _gap = updater.rebase_old_log_probs(batch, group_strict)
        prepared.append((batch, group_strict))

    rows = 0
    for batch, group_strict in prepared:
        report = updater.update(batch, strict_mask=group_strict, check_version=False)
        rows += int(report.rows)
    return rows


# ---------------------------------------------------------------------------
# the measurement loop
# ---------------------------------------------------------------------------
def stability_event(
    rig, *, started: float, aborts: int, decisions: int, frame_abs: int, state: dict
) -> dict:
    """One stability sample, in the shape ``v390.probe.check_long_run_stability`` reads.

    ``v390/probe.py`` takes ``decisions`` as a cumulative counter and derives the
    long run's decisions/s from it, so it is part of this event even though the A3
    task book's key list does not name it.  ``frame`` is a *monotone* logic-frame
    counter (the relaunch offset is folded in by the caller), which is the other
    half of that check's contract.
    """
    pid_ok = False
    ticket = None
    try:
        fence = getattr(rig, "fence", None)
        session = getattr(rig, "session", None)
        session_pid = int(getattr(session, "pid", 0) or 0) if session is not None else 0
        if fence is not None and session_pid and fence.valid():
            header = fence.header()
            pid_ok = int(header.get("pid", -1)) == session_pid
            ticket = int(fence.ticket)
    except Exception:  # noqa: BLE001 - a failed read **is** the observation
        pid_ok = False
    hold_alive = False
    if ticket is not None:
        previous = state.get("ticket")
        # The first sample after a (re)launch has no baseline; that is not a dead
        # hold.  After it, the game must have moved its ticket on.
        hold_alive = True if previous is None else ticket != previous
        state["ticket"] = ticket
    return {
        "t": round(time.perf_counter() - started, 3),
        "aborts": int(aborts),
        "decisions": int(decisions),
        "frame": int(frame_abs),
        "pid_ok": bool(pid_ok),
        "hold_alive": bool(hold_alive),
    }


def run_live(args, *, run_id: str, out_dir: Path, run_dir: Path, contract: dict) -> int:
    """Boot the game, measure, write the three reports, append the ledger."""
    import torch

    from touhou_rl.v380.contracts import DEFAULT_PERIOD_FRAMES, ContractError, Termination
    from touhou_rl.v380.context import ActionContext
    from touhou_rl.v380.fence_env import FenceStepEnv
    from touhou_rl.v380.pixels import PixelError, TensorObservationEnv
    from touhou_rl.v380.rig import LiveFenceRig
    from touhou_rl.v380.rollout import RolloutRecorder
    from touhou_rl.v380.task import EventSpec, EventTask, RewardSpec
    from touhou_rl.v390.timing import (
        PHASES,
        PhaseTimer,
        TimedKeyboard,
        TimedSampler,
        decisions_per_s,
        extrapolate,
        phase_share,
    )

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise Precondition(
            f"--device {args.device} was requested but torch.cuda.is_available() is false"
        )
    torch.manual_seed(int(args.seed))

    actor, updater = build_model(args)
    event_spec = EventSpec(
        scenario_id=f"practice-stage{int(args.practice_stage)}-{args.difficulty}",
        stage=int(args.practice_stage),
        difficulty=args.difficulty,
        decisions=10**9,  # bounded by wall clock, not by a decision count
        period_frames=DEFAULT_PERIOD_FRAMES,
        reward=RewardSpec(
            survive_per_frame=float(args.survive_reward),
            death_penalty=float(args.death_penalty),
        ),
        death_terminates=True,
    )
    task = EventTask(event_spec)

    timer = PhaseTimer()
    samplers: dict = {"current": None}
    carried = {"missing_render": 0, "implausible_render": 0}
    counters = {
        "decisions": 0,
        "logic_frames": 0,
        "restarts": 0,
        "updates": 0,
        "update_skipped": 0,
        "deaths": 0,
        "aborts": 0,
        "sgd_samples": 0,
        "hold_budget_skips": 0,
        "consecutive_aborts": 0,
        "consecutive_update_failures": 0,
        "updates_disabled": False,
        "update_every": int(args.update_every),
        "oom_retried": False,
    }
    notes: list[str] = [P1_NOTE]
    gate = contract["correctness_gate"]
    notes.append(
        "A2 前置 check 按名字判定，来源报告："
        + "；".join(
            f"{name} <- {gate['table'][name]['source']}"
            for name in REQUIRED_CORRECTNESS_CHECKS
        )
        + "（不使用各报告的 all_ok：它只覆盖该报告跑过的检查项，Q-19）"
    )

    def timed_restart():
        """``(session, sampler)`` of a fresh episode, with both proxies reinstalled."""
        start = time.perf_counter()
        try:
            session, sampler = rig.restart()
        finally:
            elapsed_us = (time.perf_counter() - start) * 1_000_000.0
            timer.add("restart", elapsed_us if elapsed_us > 0.0 else 0.0)
        if not isinstance(session.keyboard, TimedKeyboard):
            session.keyboard = TimedKeyboard(session.keyboard, timer)
        previous = samplers.get("current")
        if isinstance(previous, TimedSampler):
            carried["missing_render"] += previous.missing_render
            carried["implausible_render"] += previous.implausible_render
        if not isinstance(sampler, TimedSampler):
            sampler = TimedSampler(sampler, timer)
        samplers["current"] = sampler
        return session, sampler

    # The game lives in a child of the run directory: rig.boot() wipes whatever
    # directory it is given (see RIG_SESSION_DIR), and the identity chain must
    # survive the boot.  A2 keeps the same layout.  Each boot attempt gets its own
    # child directory (see boot_with_retries).
    def make_rig(attempt: int):
        return LiveFenceRig(
            run_dir=session_dir_for(run_dir, attempt),
            difficulty=args.difficulty,
            practice_stage=int(args.practice_stage),
            hold_max_us=int(args.hold_max_us),
            min_stage_frames=int(args.min_stage_frames),
            wait_alive=float(args.wait_alive),
        )

    rig = None
    env = None
    trace_handle = None
    started = time.perf_counter()
    started_at = iso_now()
    loop_started = None
    frame_base = 0
    last_absolute_frame = 0
    stop_reason: str | None = None
    events: list[dict] = []

    try:
        # Task book §3.3 step 3: the chain is already on disk (write_run_directory
        # ran in main); prove it here too, before a single game frame is pulled.
        verify_run_directory(run_dir)
        _boot_attempt, rig = boot_with_retries(
            make_rig,
            run_dir=run_dir,
            notes=notes,
            attempt_log=run_dir / BOOT_ATTEMPT_LOG,
        )
        # And prove it again: the boot above is what deletes and recreates the
        # directory it owns, so this is the step that would silently poison the run.
        verify_run_directory(run_dir)
        rig.session.keyboard = TimedKeyboard(rig.session.keyboard, timer)
        samplers["current"] = TimedSampler(rig.sampler, timer)
        env = TensorObservationEnv(
            FenceStepEnv(
                rig.session,
                rig.fence,
                samplers["current"],
                period_frames=DEFAULT_PERIOD_FRAMES,
                task=task,
                restart=timed_restart,
            )
        )
        trace_handle = (run_dir / "decisions.jsonl").open("a", encoding="utf-8")

        observation, frame = _timed_env_call(timer, env.reset)
        hidden = actor.initial_hidden()
        context = ActionContext()
        recorder = RolloutRecorder()
        bootstrap: dict[int, float] = {}
        probe_state: dict = {}
        last_skips = 0

        def reopen_episode() -> None:
            """Fresh episode after a death or an abort; also re-arms every proxy."""
            nonlocal observation, frame, hidden, context, last_skips
            observation, frame = _timed_env_call(timer, env.reset)
            counters["restarts"] += 1
            hidden = actor.initial_hidden()
            context = ActionContext()
            bootstrap.clear()
            probe_state.clear()
            last_skips = 0

        loop_started = time.perf_counter()
        deadline = loop_started + float(args.minutes) * 60.0
        last_probe = loop_started
        decisions_since_update = 0

        while time.perf_counter() < deadline:
            now = time.perf_counter()
            if now - last_probe >= STABILITY_INTERVAL_S:
                last_probe = now
                events.append(
                    stability_event(
                        rig,
                        started=started,
                        aborts=counters["aborts"],
                        decisions=counters["decisions"],
                        frame_abs=last_absolute_frame,
                        state=probe_state,
                    )
                )

            # -- one decision: inference, then the step the proxies time
            ctx = context.vector(period_frames=DEFAULT_PERIOD_FRAMES)
            infer_start = time.perf_counter()
            action, log_prob, value, next_hidden = actor.act(
                _actor_input(observation), hidden, context=ctx
            )
            timer.add("inference", (time.perf_counter() - infer_start) * 1_000_000.0)

            step = recorder.begin(
                observation=observation,
                frame=frame,
                action=action,
                log_prob=log_prob,
                value=value,
                hidden=hidden,
                context=ctx,
            )
            try:
                result = _timed_env_call(timer, env.step, action, DEFAULT_PERIOD_FRAMES)
            except PixelError as exc:
                # The game stopped holding (budget, focus, exit): not a decision.
                counters["aborts"] += 1
                counters["consecutive_aborts"] += 1
                cut_episode(recorder, bootstrap)
                notes.append(f"PixelError at decision {counters['decisions']}: {exc}")
                if counters["consecutive_aborts"] >= 3:
                    stop_reason = "3 consecutive aborts (the game stopped holding)"
                    notes.append(f"停止运行：{stop_reason}")
                    break
                try:
                    reopen_episode()
                except Exception as restart_exc:  # noqa: BLE001
                    notes.append(f"restart after PixelError failed: {restart_exc}")
                    if counters["consecutive_aborts"] >= 3:
                        stop_reason = "3 consecutive aborts (restart also failing)"
                        notes.append(f"停止运行：{stop_reason}")
                        break
                continue

            if result.termination is Termination.ABORT:
                counters["aborts"] += 1
                counters["consecutive_aborts"] += 1
                detail = str(result.info.get("reason") or "abort")
                cut_episode(recorder, bootstrap)
                notes.append(f"protocol abort at decision {counters['decisions']}: {detail}")
                if counters["consecutive_aborts"] >= 3:
                    stop_reason = "3 consecutive protocol aborts"
                    notes.append(f"停止运行：{stop_reason}")
                    break
                try:
                    reopen_episode()
                except Exception as restart_exc:  # noqa: BLE001
                    notes.append(f"restart after abort failed: {restart_exc}")
                    if counters["consecutive_aborts"] >= 3:
                        stop_reason = "3 consecutive protocol aborts (restart failing)"
                        notes.append(f"停止运行：{stop_reason}")
                        break
                continue

            if result.termination is Termination.TRUNCATED and result.next_value is None:
                tail_start = time.perf_counter()
                tail_value = float(
                    actor.value(
                        _actor_input(result.next_observation),
                        next_hidden,
                        context=context.vector(period_frames=DEFAULT_PERIOD_FRAMES),
                    )
                )
                timer.add("inference", (time.perf_counter() - tail_start) * 1_000_000.0)
                result = replace(result, next_value=tail_value)

            recorder.commit(step, result)
            counters["decisions"] += 1
            counters["logic_frames"] += int(result.frames)
            counters["consecutive_aborts"] = 0
            decisions_since_update += 1
            context.update(action, int(result.frames))
            hidden = next_hidden
            observation = result.next_observation
            frame = result.next_frame
            last_absolute_frame = frame_base + int(frame)

            skips = result.info.get("holdBudgetSkips")
            if isinstance(skips, int) and skips >= 0:
                # The game's counter is cumulative inside one process and resets
                # with a relaunch, so the total is a sum of per-episode deltas.
                counters["hold_budget_skips"] += (
                    skips - last_skips if skips >= last_skips else skips
                )
                last_skips = skips

            if trace_handle is not None and counters["decisions"] % TRACE_EVERY == 0:
                _timed_disk(
                    timer,
                    append_trace,
                    trace_handle,
                    {
                        "t": round(time.perf_counter() - started, 3),
                        "decision": counters["decisions"],
                        "frame": last_absolute_frame,
                        "action": int(action),
                        "reward": round(float(result.reward), 6),
                        "frames": int(result.frames),
                        "termination": result.termination.value,
                        "hold_budget_skips": counters["hold_budget_skips"],
                    },
                )

            if result.termination is not Termination.NONE:
                if result.termination is Termination.TERMINAL:
                    counters["deaths"] += 1
                frame_base = max(frame_base, last_absolute_frame)
                try:
                    reopen_episode()
                except Exception as restart_exc:  # noqa: BLE001
                    counters["consecutive_aborts"] += 1
                    notes.append(f"restart after episode end failed: {restart_exc}")
                    if counters["consecutive_aborts"] >= 3:
                        stop_reason = "3 consecutive restart failures"
                        notes.append(f"停止运行：{stop_reason}")
                        break
                continue

            if (
                not counters["updates_disabled"]
                and decisions_since_update >= counters["update_every"]
            ):
                decisions_since_update = 0
                bootstrap[recorder.episode] = live_bootstrap(
                    actor, timer, observation, hidden, context, DEFAULT_PERIOD_FRAMES
                )
                update_start = time.perf_counter()
                try:
                    rows = update_once(actor, updater, recorder, bootstrap, args)
                    timer.add("update", (time.perf_counter() - update_start) * 1_000_000.0)
                    counters["updates"] += 1
                    counters["sgd_samples"] += rows * int(updater.config.epochs)
                    counters["consecutive_update_failures"] = 0
                    recorder = RolloutRecorder()
                    bootstrap.clear()
                except torch.cuda.OutOfMemoryError:
                    timer.add("update", (time.perf_counter() - update_start) * 1_000_000.0)
                    torch.cuda.empty_cache()
                    if not counters["oom_retried"]:
                        counters["oom_retried"] = True
                        counters["update_every"] *= 2
                        notes.append(
                            "CUDA OOM during update: cache emptied and update_every "
                            f"doubled to {counters['update_every']} once"
                        )
                    else:
                        counters["updates_disabled"] = True
                        notes.append(
                            "CUDA OOM during update twice: updates stopped, collection "
                            "continues; the GPU component of the cost is not measurable"
                        )
                except ContractError as exc:
                    timer.add("update", (time.perf_counter() - update_start) * 1_000_000.0)
                    counters["update_skipped"] += 1
                    counters["consecutive_update_failures"] += 1
                    notes.append(f"update skipped (ContractError): {exc}")
                    if counters["consecutive_update_failures"] >= 10:
                        counters["updates_disabled"] = True
                        notes.append(
                            "10 consecutive skipped updates: updates stopped, collection "
                            "continues; the update phase is under-measured"
                        )

        events.append(
            stability_event(
                rig,
                started=started,
                aborts=counters["aborts"],
                decisions=counters["decisions"],
                frame_abs=last_absolute_frame,
                state=probe_state,
            )
        )
    finally:
        if trace_handle is not None:
            try:
                trace_handle.close()
            except Exception:  # noqa: BLE001 - closing a trace must not mask the run
                pass
        try:
            if env is not None:
                env.close()
        finally:
            rig.close()

    wall_s = time.perf_counter() - started
    loop_s = (time.perf_counter() - loop_started) if loop_started else 0.0

    current = samplers.get("current")
    missing_render = carried["missing_render"] + (
        current.missing_render if isinstance(current, TimedSampler) else 0
    )
    implausible_render = carried["implausible_render"] + (
        current.implausible_render if isinstance(current, TimedSampler) else 0
    )
    summary = timer.summary()
    totals = timer.totals()
    if float(sum(float(value) for value in totals.values())) <= 0.0:
        raise RuntimeError("no phase recorded a single sample: nothing was measured")

    budget_decisions = int(contract["budget"].TOTALS["decisions"])
    rate = decisions_per_s(counters["decisions"], wall_s)
    projection = extrapolate(rate, budget_decisions=budget_decisions)

    if float(args.minutes) < 30.0:
        notes.append(
            f"--minutes {args.minutes} < 30: 本次是冒烟运行，不能作为正式经济性结论（任务书 §6.4）。"
        )
    if counters["hold_budget_skips"] > 0:
        notes.append(
            f"hold_budget_skips={counters['hold_budget_skips']}: 游戏在等不及 ack 时自行前进，"
            "这些帧不是我们拉取的，等待时间没有进入 phases，吞吐读数因此偏高；该值必须"
            "与 phases 一起读。"
        )
    if missing_render > 0:
        notes.append(
            f"missing_render={missing_render}: 这些样本没有可用的 hold_last_us，render 记 0，"
            "render 分量被低估，sample 分量相应被高估相同的量。"
        )
    if implausible_render > 0:
        notes.append(
            f"implausible_render={implausible_render}: hold_last_us 超过整个 sampler.next() "
            "窗口（两侧时钟不一致），sample 记 0，这些样本的 render 分量等于整个窗口。"
        )
    if counters["updates"] == 0:
        notes.append("没有完成任何一次更新：update 分量无样本（原因见 update_skipped）。")
    if stop_reason:
        notes.append(f"运行提前结束：{stop_reason}")

    check_payload = contract["probe"].check_long_run_stability(
        events, minutes=float(args.minutes)
    ).to_json()
    detail = dict(check_payload.get("detail") or {})

    economics = {
        "schema": 1,
        "stage": "E1",
        "substage": "A3",
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": iso_now(),
        "protocol_sha256": contract["protocol_sha256"],
        "config": {
            "minutes": float(args.minutes),
            "update_every": int(args.update_every),
            "device": str(args.device),
            "practice_stage": int(args.practice_stage),
            "difficulty": str(args.difficulty),
            "period_frames": int(DEFAULT_PERIOD_FRAMES),
        },
        "totals": {
            "wall_s": float(wall_s),
            "decisions": int(counters["decisions"]),
            "logic_frames": int(counters["logic_frames"]),
            "restarts": int(counters["restarts"]),
            "updates": int(counters["updates"]),
            "update_skipped": int(counters["update_skipped"]),
            "deaths": int(counters["deaths"]),
            "aborts": int(counters["aborts"]),
            "decisions_per_s": float(rate),
            "logic_frames_per_s": float(
                counters["logic_frames"] / wall_s if wall_s > 0.0 else 0.0
            ),
        },
        "phases": summary,
        "phase_share": phase_share(
            {phase: float(summary[phase]["total_us"]) for phase in PHASES}
        ),
        "extrapolation": projection,
        "missing_render": int(missing_render),
        "hold_budget_skips": int(counters["hold_budget_skips"]),
        "notes": notes,
        "gpu": {
            "available": bool(torch.cuda.is_available()),
            "device": str(args.device),
            "peak_memory_mib": int(
                torch.cuda.max_memory_allocated() // (1024 * 1024)
                if torch.cuda.is_available() and str(args.device).startswith("cuda")
                else 0
            ),
        },
    }
    stability = {
        "schema": 1,
        "stage": "E1",
        "substage": "A3",
        "run_id": run_id,
        "minutes": float(args.minutes),
        "check": check_payload,
        "samples": len(events),
        "aborts": int(detail.get("aborts", counters["aborts"])),
        "pid_mismatch": int(detail.get("pid_mismatch", 0)),
        "hold_dead": int(detail.get("hold_dead", 0)),
        "frame_regressions": int(detail.get("frame_regressions", 0)),
        "decisions_per_s": float(rate),
    }

    _timed_disk(timer, write_json, out_dir / "e1-economics.json", economics)
    _timed_disk(timer, write_json, out_dir / "e1-stability.json", stability)
    _timed_disk(
        timer,
        write_economics_md,
        out_dir / "e1-economics.md",
        economics=economics,
        stability=stability,
        loop_s=loop_s,
        implausible_render=implausible_render,
    )

    print(
        json.dumps(
            {
                "run_id": run_id,
                "out": str(out_dir),
                "decisions": counters["decisions"],
                "decisions_per_s": round(rate, 3),
                "hours_for_budget": round(projection["hours_for_budget"], 3),
                "phases_without_samples": [
                    phase for phase in PHASES if summary[phase]["n"] == 0
                ],
                "stability_ok": bool(check_payload.get("ok")),
                "stop_reason": stop_reason,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(json.dumps({"notes": notes}, indent=2, ensure_ascii=False))

    ledger_code = ledger_append(
        run_id=run_id,
        argv=sys.argv,
        counters=counters,
        wall_s=wall_s,
        cuda_available=bool(torch.cuda.is_available()),
        disk_bytes=directory_bytes(run_dir, out_dir),
        minutes=float(args.minutes),
        stop_reason=stop_reason,
    )
    if ledger_code != EXIT_OK:
        print("ledger append failed: this run is not citable", file=sys.stderr)
        return EXIT_ERROR

    return exit_code_for(
        minutes=float(args.minutes),
        stability_ok=bool(check_payload.get("ok")),
        phases=summary,
        stop_reason=stop_reason,
    )


def exit_code_for(
    *, minutes: float, stability_ok: bool, phases: dict, stop_reason: str | None
) -> int:
    """Exit code of a *finished* run: 3 unless every condition held (task book §5).

    Separate from the measurement so it can be unit tested without a game: a
    smoke run (``--minutes < 30``) must exit 3 even when the stability check
    itself would have been clean at that duration, and ``e1-stability.json ->
    check.ok`` is false for the same reason (``v390.probe.MIN_LONG_RUN_MINUTES``).
    """
    from touhou_rl.v390.timing import PHASES

    if float(minutes) < 30.0:
        return EXIT_INCOMPLETE
    if not bool(stability_ok):
        return EXIT_INCOMPLETE
    if stop_reason is not None:
        return EXIT_INCOMPLETE
    if any(int((phases.get(phase) or {}).get("n", 0)) <= 0 for phase in PHASES):
        return EXIT_INCOMPLETE
    return EXIT_OK


def append_trace(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def cut_episode(recorder, bootstrap: dict) -> None:
    """Cut the current episode and give it the tail term its last step implies.

    The successor state after an abort was never observed, so there is no honest
    ``V(s_T)`` for it; the value of the last state that *was* observed is the only
    defensible substitute, and supplying it keeps ``advantages`` from refusing the
    window ("cut without a terminal").
    """
    episode = recorder.episode
    steps = [step for step in recorder.steps() if step.episode == episode]
    bootstrap[episode] = float(steps[-1].value) if steps else 0.0
    recorder.close_episode()


def live_bootstrap(actor, timer, observation, hidden, context, period_frames: int) -> float:
    """``V(s_t)`` of the in-flight state, timestamped into the inference phase."""
    start = time.perf_counter()
    try:
        return float(
            actor.value(
                _actor_input(observation),
                hidden,
                context=context.vector(period_frames=period_frames),
            )
        )
    finally:
        timer.add("inference", (time.perf_counter() - start) * 1_000_000.0)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
def _us(value: float) -> str:
    return f"{float(value):.1f}"


def write_economics_md(
    path: Path,
    *,
    economics: dict,
    stability: dict,
    loop_s: float,
    implausible_render: int,
) -> None:
    """Human-readable economics report; the phase table names its own definitions."""
    from touhou_rl.v390.timing import PHASE_DEFINITIONS, PHASES

    totals = economics["totals"]
    summary = economics["phases"]
    share = economics["phase_share"]
    projection = economics["extrapolation"]
    rate = float(totals["decisions_per_s"])
    direction = "升" if rate > HISTORICAL_DECISIONS_PER_S else "降"
    relative = (
        abs(rate / HISTORICAL_DECISIONS_PER_S - 1.0) * 100.0
        if HISTORICAL_DECISIONS_PER_S
        else 0.0
    )

    rows = [
        f"# E1 交互经济性（SubStage A3，run_id {economics['run_id']}）",
        "",
        f"- 起止：{economics['started_at']} → {economics['finished_at']}",
        f"- 命令：`{full_command(sys.argv)}`",
        f"- 协议：`{economics['protocol_sha256']}`",
        f"- 配置：{json.dumps(economics['config'], ensure_ascii=False)}",
        "- 稳定性检查：ok={} ({})".format(
            stability["check"].get("ok"), stability["check"].get("note") or "no note"
        ),
        "",
        "## 1. phase 定义（任务书 §3.2：不能只给标签）",
        "",
        "| phase | 定义 | 来源 |",
        "|---|---|---|",
    ]
    for phase in PHASES:
        text, _, source = PHASE_DEFINITIONS[phase].partition("| measured:")
        rows.append(f"| `{phase}` | {text.strip()} | measured:{source} |")
    rows += [
        "",
        "## 2. 分解表（微秒）",
        "",
        "| phase | n | mean_us | p50_us | p90_us | p99_us | total_us | share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for phase in PHASES:
        row = summary[phase]
        rows.append(
            "| `{phase}` | {n} | {mean} | {p50} | {p90} | {p99} | {total} | {share:.4f} |".format(
                phase=phase,
                n=row["n"],
                mean=_us(row["mean_us"]),
                p50=_us(row["p50_us"]),
                p90=_us(row["p90_us"]),
                p99=_us(row["p99_us"]),
                total=_us(row["total_us"]),
                share=float(share[phase]),
            )
        )
    rows += [
        "",
        f"`disk` 的样本来自每 {TRACE_EVERY} 个决策写一行 `decisions.jsonl`，以及写"
        "`e1-economics.json`/`e1-stability.json` 本身；写本 md 的时间发生在 JSON 落盘之后，"
        "因此不在上表里。",
        "",
        "## 3. 总计",
        "",
        "```json",
        json.dumps(totals, indent=2, ensure_ascii=False),
        "```",
        "",
        f"- 采集循环墙钟（不含 boot）：{loop_s:.3f} s；全程墙钟（含 boot 与重开）："
        f"{totals['wall_s']:.3f} s。`decisions_per_s` 用全程墙钟，因此是下界。",
        "",
        "### phase_share 全文",
        "",
        "```json",
        json.dumps(share, indent=2, ensure_ascii=False),
        "```",
        "",
        "## 4. 外推",
        "",
        "```json",
        json.dumps(projection, indent=2, ensure_ascii=False),
        "```",
        "",
        f"人话结论：按实测 **{rate:.3f} 决策/s**，{projection['budget_decisions']} 个决策需要 "
        f"**{projection['hours_for_budget']:.2f} 小时**（100 决策/s 时只需 "
        f"{projection['hours_at_target_100']:.2f} 小时）；相对历史 "
        f"{HISTORICAL_DECISIONS_PER_S:.0f} 决策/s 是**{direction}** {relative:.1f}%"
        "（历史值只作对照列，本轮实测为准）。",
        "",
        "## 5. 测量质量",
        "",
        f"- `missing_render` = {economics['missing_render']}：这些样本没有可用的 "
        "`telemetry.hold_last_us`，`render` 记 0，`render` 分量被低估、`sample` 分量被高估"
        "相同且未知的量。",
        f"- `implausible_render` = {implausible_render}：`hold_last_us` 超过整个 "
        "`sampler.next()` 窗口（两侧时钟不一致），`sample` 记 0。",
        f"- `hold_budget_skips` = {economics['hold_budget_skips']}：大于 0 时游戏在等不及 ack "
        "时自行前进，被拉取的帧数少于游戏推进的帧数，吞吐读数偏高。",
        f"- `gpu` = {json.dumps(economics['gpu'], ensure_ascii=False)}",
        "",
        "## 6. 口径（禁止事项自查）",
        "",
        f"- `period_frames` = {economics['config']['period_frames']}"
        "（`DEFAULT_PERIOD_FRAMES`，未放大）。",
        "- 栅栏配置由 `LiveFenceRig` 给出（`hold_every=1`、`hold_min_us=0`），本工具未改动。",
        "- 未修改游戏源码或二进制；`sampler.next()` 中的检查与像素拷贝未被跳过。",
        "- 单实例：启动前用进程检查拒绝第二个 `th08.exe`。",
        "- 更新只用于测成本，见下方 notes 第一条（P-1）。",
        "",
        "## 7. notes",
        "",
    ]
    for note in economics["notes"]:
        rows.append(f"- {note}")
    rows.append("")
    path.write_text("\n".join(rows), encoding="utf-8")


def ledger_append(
    *,
    run_id: str,
    argv: list[str],
    counters: dict,
    wall_s: float,
    cuda_available: bool,
    disk_bytes: int,
    minutes: float,
    stop_reason: str | None,
) -> int:
    """Append the run's expenditure; a failure here fails the run (exit 1)."""
    note = f"E1 经济性测量 {minutes:g} min；phases 见 reports/{run_id}/e1-economics.json"
    if stop_reason:
        note += f"；提前结束：{stop_reason}"
    command = [
        sys.executable,
        str(LEDGER_CLI),
        "append",
        "--stage",
        "E1",
        "--substage",
        "A3",
        "--kind",
        "capture",
        "--command",
        full_command(argv),
        "--run-id",
        run_id,
        "--wall-s",
        f"{wall_s:.3f}",
        "--gpu-s",
        f"{(wall_s if cuda_available else 0.0):.3f}",
        "--decisions",
        str(int(counters["decisions"])),
        "--logic-frames",
        str(int(counters["logic_frames"])),
        "--sgd-samples",
        str(int(counters["sgd_samples"])),
        "--disk-bytes",
        str(int(disk_bytes)),
        "--note",
        note,
    ]
    print(f"[ledger] {' '.join(command)}")
    try:
        proc = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"ledger append could not run: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if proc.stdout:
        print(proc.stdout.strip())
    if proc.stderr:
        print(proc.stderr.strip(), file=sys.stderr)
    return EXIT_OK if proc.returncode == 0 else (proc.returncode or EXIT_ERROR)


# ---------------------------------------------------------------------------
# dry run
# ---------------------------------------------------------------------------
def plan_payload(args, *, run_id: str, out_dir: Path, run_dir: Path) -> dict:
    from touhou_rl.v380.contracts import DEFAULT_PERIOD_FRAMES
    from touhou_rl.v390.timing import PHASES

    correctness_paths = correctness_report_paths(args.correctness)
    gate: dict = {"required": list(REQUIRED_CORRECTNESS_CHECKS), "table": {}}
    scanned: list[str] = []
    aggregate: dict[str, object] = {}
    try:
        reports = load_correctness_reports(correctness_paths)
    except Precondition as exc:
        gate["error"] = str(exc)
        reports = []
    for source, payload in reports:
        scanned.append(source)
        aggregate[source] = {
            "all_ok": payload.get("all_ok"),
            "failed": payload.get("failed"),
            "checks": [
                str(check.get("name"))
                for check in (payload.get("checks") or [])
                if isinstance(check, dict)
            ],
        }
    if reports:
        gate = correctness_gate(reports)
    paths = {
        "run_dir": str(run_dir),
        "identity": str(run_dir / RUN_DIR_FILES[0]),
        "commands": str(run_dir / RUN_DIR_FILES[1]),
        "protocol_copy": str(run_dir / RUN_DIR_FILES[2]),
        "session_dir": str(run_dir / RIG_SESSION_DIR),
        "economics_json": str(out_dir / "e1-economics.json"),
        "stability_json": str(out_dir / "e1-stability.json"),
        "economics_md": str(out_dir / "e1-economics.md"),
        "ledger_cli": str(LEDGER_CLI),
    }
    steps = [
        f"python tools/rl/th08_environment.py (exit != 0 -> exit {EXIT_USAGE})",
        "tasklist: refuse to start when another th08.exe is running "
        f"(exit {EXIT_USAGE} with the PID)",
        "gate on the five named A2 checks: "
        + ", ".join(REQUIRED_CORRECTNESS_CHECKS)
        + f" (missing or false -> exit {EXIT_USAGE}); each report's all_ok is printed "
        "for humans only and never gates the run",
        "write run directory: " + " -> ".join(RUN_DIR_FILES),
        f"verify the run directory before and after boot ({RIG_SESSION_DIR}/ is the "
        "rig's own directory, so the boot cannot delete the chain); then "
        f"LiveFenceRig.boot() into run_dir/{RIG_SESSION_DIR}; wrap rig.sampler with "
        "TimedSampler and session.keyboard with TimedKeyboard; FenceStepEnv(task, "
        "restart=timed restart)",
        "build actor/updater with tools/rl/v380_train.py build_actor/build_updater",
        f"loop for {args.minutes} min: per decision inference -> env.step; update every "
        f"{args.update_every} decisions; restart on death/abort; stability event every "
        f"{STABILITY_INTERVAL_S * 1000:.0f} ms; trace line every {TRACE_EVERY} decisions",
        "write e1-economics.json, e1-stability.json, e1-economics.md",
        "python tools/rl/v390_ledger.py append --stage E1 --substage A3 --kind capture",
    ]
    return {
        "mode": "dry-run",
        "stage": "E1",
        "substage": "A3",
        "run_id": run_id,
        "out": str(out_dir),
        "run_dir": str(run_dir),
        "config": {
            "minutes": float(args.minutes),
            "update_every": int(args.update_every),
            "device": str(args.device),
            "practice_stage": int(args.practice_stage),
            "difficulty": str(args.difficulty),
            "period_frames": int(DEFAULT_PERIOD_FRAMES),
        },
        "phases": list(PHASES),
        "steps": steps,
        "paths": paths,
        "inputs": {
            "protocol": {"path": str(PROTOCOL_PATH), "exists": PROTOCOL_PATH.is_file()},
            "identity_module": {
                "path": str(ROOT / "touhou_rl/v390/identity.py"),
                "exists": (ROOT / "touhou_rl/v390/identity.py").is_file(),
            },
            "budget_module": {
                "path": str(ROOT / "touhou_rl/v390/budget.py"),
                "exists": (ROOT / "touhou_rl/v390/budget.py").is_file(),
            },
            "probe_module": {
                "path": str(ROOT / "touhou_rl/v390/probe.py"),
                "exists": (ROOT / "touhou_rl/v390/probe.py").is_file(),
            },
            "environment_cli": {
                "path": str(ENVIRONMENT_CLI),
                "exists": ENVIRONMENT_CLI.is_file(),
            },
            "ledger_cli": {"path": str(LEDGER_CLI), "exists": LEDGER_CLI.is_file()},
            "correctness": {
                "gate": gate,
                "scanned_reports": scanned,
                "explicit": bool(args.correctness),
                "reports_all_ok_not_used_as_gate": aggregate,
            },
        },
        "exit_codes": {
            "0": "minutes >= 30, stability ok, all 8 phases have samples",
            "2": "usage/precondition error; no game process started",
            "3": "the run finished but a condition did not hold (includes minutes < 30)",
            "1": "uncaught exception; the run is not citable",
        },
        "notes": [
            P1_NOTE,
            "dry-run starts no process: paths and module presence are checked with "
            "filesystem calls only.",
            "The A2 precondition is decided per check name across every "
            "reports/a2-*/e1-correctness.json; a report's all_ok only describes the "
            "checks that report ran, so it is printed but never gates the run (Q-19).",
        ],
    }


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "v390-throughput",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", default="", help="reports directory; must not exist")
    parser.add_argument(
        "--replace-out",
        default="",
        help="reports directory that may already exist (smoke runs only; refused for "
        "--minutes >= 30)",
    )
    parser.add_argument(
        "--run-dir", default="", help="run directory; default <run-root>/<run-id>"
    )
    parser.add_argument("--minutes", type=float, default=30.0, help="how long to measure")
    parser.add_argument(
        "--update-every", type=int, default=300, help="decisions per timed PPO update"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--practice-stage", type=int, default=0)
    parser.add_argument("--difficulty", default="normal", choices=DIFFICULTIES)
    parser.add_argument(
        "--correctness",
        default="",
        help="A2 verdict (e1-correctness.json); default: newest reports/a2-*",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit 0")

    model = parser.add_argument_group("model (forwarded to tools/rl/v380_train.py)")
    model.add_argument("--width", type=int, default=8)
    model.add_argument("--depth", type=int, default=2)
    model.add_argument("--pooled", type=int, default=16)
    model.add_argument("--hidden", type=int, default=32)
    model.add_argument("--context-dim", type=int, default=19)
    model.add_argument("--init-from", default="")
    model.add_argument("--epochs", type=int, default=2)
    model.add_argument("--windows-per-batch", type=int, default=2)
    model.add_argument("--learning-rate", type=float, default=3e-4)
    model.add_argument("--entropy-coef", type=float, default=0.01)
    model.add_argument("--privileged-critic", action="store_true")
    model.add_argument("--critic-coef", type=float, default=0.5)

    rollout = parser.add_argument_group("rollout / task")
    rollout.add_argument("--seq-len", type=int, default=8)
    rollout.add_argument("--burn-in", type=int, default=2)
    rollout.add_argument("--gamma-frame", type=float, default=0.9995)
    rollout.add_argument("--lam", type=float, default=0.95)
    rollout.add_argument("--seed", type=int, default=0)
    rollout.add_argument("--survive-reward", type=float, default=0.001)
    rollout.add_argument("--death-penalty", type=float, default=1.0)

    fence = parser.add_argument_group("fence / rig")
    fence.add_argument("--hold-max-us", type=int, default=250_000)
    fence.add_argument("--min-stage-frames", type=int, default=400)
    fence.add_argument("--wait-alive", type=float, default=12.0)
    return parser


def resolve_paths(args, run_id: str) -> tuple[Path, Path]:
    if args.replace_out:
        out_dir = Path(args.replace_out)
    elif args.out:
        out_dir = Path(args.out)
    else:
        out_dir = REPORTS_ROOT / run_id
    run_dir = Path(args.run_dir) if args.run_dir else RUN_ROOT / run_id
    return out_dir, run_dir


def validate(args, parser) -> None:
    if float(args.minutes) <= 0.0:
        parser.error("--minutes must be > 0")
    if args.update_every < 1:
        parser.error("--update-every must be >= 1")
    if args.burn_in >= args.seq_len:
        parser.error(f"--burn-in {args.burn_in} must be < --seq-len {args.seq_len}")
    if not 0.0 < args.gamma_frame <= 1.0:
        parser.error("--gamma-frame must be in (0, 1]")
    if not 0.0 <= args.lam <= 1.0:
        parser.error("--lam must be in [0, 1]")
    if args.init_from and not Path(args.init_from).is_file():
        parser.error(f"--init-from {args.init_from} does not exist")
    if args.out and args.replace_out:
        parser.error("--out and --replace-out are mutually exclusive")
    if args.replace_out and float(args.minutes) >= 30.0:
        parser.error(
            "--replace-out may only be used for smoke runs (--minutes < 30); a formal "
            "run must write a new directory"
        )
    if not args.dry_run and not (args.out or args.replace_out):
        parser.error("--out is required unless --dry-run is used")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    validate(args, parser)

    run_id = run_id_for()
    out_dir, run_dir = resolve_paths(args, run_id)

    if args.dry_run:
        print(
            json.dumps(
                plan_payload(args, run_id=run_id, out_dir=out_dir, run_dir=run_dir),
                indent=2,
                ensure_ascii=False,
            )
        )
        return EXIT_OK

    if not args.replace_out and out_dir.exists():
        print(f"refusing to reuse {out_dir}; choose a new directory", file=sys.stderr)
        return EXIT_USAGE
    if run_dir.exists():
        print(
            f"refusing to reuse run directory {run_dir}; choose a new run id",
            file=sys.stderr,
        )
        return EXIT_USAGE

    # The fence build shifts every image address and touhou_rl.spec reads the
    # address table at import time, so this must precede every game import.  It
    # imports nothing but stdlib itself and starts no process.
    from touhou_rl.v380.rig import use_fence_addresses

    use_fence_addresses()

    try:
        contract = load_contract(args)
    except Precondition as exc:
        print(f"precondition failed: {exc}", file=sys.stderr)
        return EXIT_USAGE

    # The gate above already passed; print it anyway, with the report each verdict
    # came from, so the log answers "which run proved this check?" without a rerun.
    print("[correctness] " + ", ".join(REQUIRED_CORRECTNESS_CHECKS))
    print(describe_gate(contract["correctness_gate"]))
    for source, payload in contract["correctness_reports"]:
        print(
            "[correctness] {} all_ok={} failed={} (informational: covers only that "
            "report's own checks)".format(
                source, payload.get("all_ok"), payload.get("failed") or []
            )
        )

    preflight = run_environment_check()
    print(
        "[preflight] exit={} wall={:.1f}s".format(
            preflight["exit"], float(preflight["wall_s"])
        )
    )
    print(tail(str(preflight["output"])))
    if int(preflight["exit"]) != 0:
        print(
            f"environment self-check exited {preflight['exit']}; not starting the game",
            file=sys.stderr,
        )
        return EXIT_USAGE

    running = th08_pids()
    if running:
        print(
            "another th08.exe is already running (PIDs "
            + ",".join(str(pid) for pid in running)
            + "); a second instance is not allowed",
            file=sys.stderr,
        )
        return EXIT_USAGE

    if str(args.device).startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            print(
                f"--device {args.device} was requested but torch.cuda.is_available() is "
                "false; nothing was started",
                file=sys.stderr,
            )
            return EXIT_USAGE

    if args.replace_out:
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_run_directory(run_dir, contract=contract, preflight=preflight)
    except FileExistsError:
        print(f"refusing to reuse run directory {run_dir}", file=sys.stderr)
        return EXIT_USAGE

    started_at = iso_now()
    started = time.perf_counter()
    code = EXIT_ERROR
    try:
        code = run_live(
            args, run_id=run_id, out_dir=out_dir, run_dir=run_dir, contract=contract
        )
        return code
    except Precondition as exc:
        code = EXIT_USAGE
        print(f"precondition failed: {exc}", file=sys.stderr)
        return code
    except BootFailed as exc:
        # Task book §7 asks for exit 3 when the run happened but a condition did
        # not hold; a game that never reached the title screen measured nothing,
        # so it must not be reported as a clean (0) or as an uncaught bug (1).
        code = EXIT_INCOMPLETE
        print(f"boot failed: {exc}", file=sys.stderr)
        return code
    except Exception:  # noqa: BLE001 - exit 1 is the contract for anything uncaught
        traceback.print_exc()
        return EXIT_ERROR
    finally:
        append_command(
            run_dir / "commands.jsonl",
            argv=[sys.executable, *argv],
            exit_code=code,
            started_at=started_at,
            wall_s=time.perf_counter() - started,
        )


if __name__ == "__main__":
    raise SystemExit(main())
