#!/usr/bin/env python3
"""v4.3.2 FORK-001 — shadow ``PARK -> SPAWN -> CHILD`` fidelity gate and runner.

What this is
------------
The executor for `Document/Update/Alpha/v4.3.2/PREREGISTRATION_FORK_001.md`
(frozen 2026-11-21).  It walks the S1c prefix once in a real single-threaded
``role="shadow"`` engine process, ``PARK``s at engine frame 8,663, and then runs
every episode as a ``SPAWN`` + per-frame ``CHILD <h> STEP`` + ``CHILD <h> STATE``
loop, ending each episode with ``CHILD <h> QUIT`` (a template has exactly 32 child
slots).  One parked parent per data window, at most four at a time.

Modes
-----
=================================  ==================================================
``--mode fidelity``                §2's five assertions, including R24's 18 constant
                                   candidates (18/18) and the 2,165 recorded prefix
                                   hash checkpoints.  Writes one JSON to ``--out``.
``--mode train``                   §3.2 arm A-v2: the frozen REINFORCE update,
                                   episodes rotating over the windows.
``--mode eval``                    the same episodes, no update.
``--mode cfair``                   ``C-fair``: one uniform draw over the 18
                                   candidates per decision (``random.Random``).
``--mode constant``                one fixed candidate for all 300 decisions.
=================================  ==================================================

``--learner`` (v4.3.3 REPAIR-001, added 2026-11-22)
---------------------------------------------------
``frozen`` (default) is v4.3.2's update rule, **verbatim and numerically
untouched**: a single episode return, ``adv = (ret - baseline) / decisions``,
the 0.95/0.05 EMA baseline, ``loss = -(mean(logp) * adv)``.  ``repair`` is the
single factor ``PREREGISTRATION_REPAIR_001.md`` §2 changes: per-decision rewards
(1 alive / 0 on the death decision), returns-to-go with ``gamma = 0.99``,
per-episode standardisation ``(G - mean(G)) / (std(G) + 1e-8)``, entropy bonus
``beta = 0.01`` and **no** EMA baseline.  Nothing else moves: same observation,
model, 18 candidates, 2 frames per decision, 300-decision cap, windows and gate.
``frozen`` is the default, so every command written for v4.3.2 reproduces its
``return_decisions`` / ``frames`` / ``first_death_offset`` bit for bit.

``--learner terminal`` (v4.4.0 TERM-001, added 2026-11-21)
---------------------------------------------------------
The single factor of ``PREREGISTRATION_TERM_001.md`` §2: **the reward only, and
only the reward**.  Every decision pays ``r_t = 0``; the terminal decision pays
``r_T = 1`` **iff** the episode walked all 300 decisions (a full-segment
success).  A death therefore gives an all-zero reward vector.  Returns-to-go are
§2's same recursion (``gamma = 0.99``), so ``G_t = gamma^(T-t)`` on a success and
``0`` on a failure — the advantage carries the success down the whole episode.
Everything else is v4.3.3's ``repair``: per-episode ``(G-mean)/(std+1e-8)``
standardisation, entropy bonus ``beta = 0.01``, Adam ``lr = 3e-3``, grad clip
``1.0``, no EMA baseline.

One thing §2's note requires explicitly: when an episode's ``std(G) < 1e-8``
(this reward makes that exactly the *failed* episodes — a success has
``G_t = gamma^(T-t)``, which is never constant) standardisation degenerates to
zero advantage, so that episode switches to §2's allowed sliding baseline
``b`` = the EMA of the success rate over the recent 200 episodes:
``Gnorm_t = (G_t - b) / (b(1-b) + 1e-8)``.  Every such episode is counted
(``stats["terminal"]["degenerate_episodes"]``) and §3.3's S-degenerate threshold
is applied to that count in the run record, never here.

Red lines this file keeps (all frozen elsewhere, imported, never re-implemented)
-------------------------------------------------------------------------------
* observation ``tools/rl/v431_arm_a.py::build_features`` (106 dims) — imported;
* model ``tools/rl/v431_arm_a.py::Policy`` (Linear->Tanh->Linear->18) — imported;
* the REINFORCE update of §3.2 — copied **verbatim** from ``v431_arm_a.main``'s
  update block (mean logp, ``adv = (ret - baseline) / 300``, baseline EMA
  0.95/0.05, Adam ``lr=3e-3``, grad clip 1.0);
* prefix masks and recorded hashes ``tools/rl/v431_dense_driver.py::build_masks``;
* death semantics ``touhou_rl/v420/counterfactual.py::_terminal_of`` — a first
  death is the frame where ``globals.deaths`` increments, and the offset
  *excludes* that frame, so ``frames_executed == offset + 1``;
* ``STATE`` decoding ``touhou_rl/v400/labels/state.py::state_from_reply`` through
  ``counterfactual._require_state``; ``HAZARDS`` decoding
  ``touhou_rl/v400/gym/protocol.py::parse_hazards_reply``.

Failure policy (prereg §2, fail-closed)
---------------------------------------
Any of §2's five assertions failing voids the **whole run**: the run stops, no
arm-episode record is produced, and the JSON names the assertion that broke.  A
protocol error *inside* an episode is written out as
``{"invalid": true, "error": "..."}`` — never dropped, never retried into a
plausible-looking result.

Not in this file
----------------
* No pixel arms: obs-v3 needs the GL path, which makes ``PARK`` refuse
  (``ERR park-unsafe``), so this runner covers the state arm only.
* No statistics: H1/H2 live in the analysis pass, not in the runner.
* No episode-level parallelism: one episode at a time, so the REINFORCE update
  order and the sampling RNG order stay one-to-one with the episode index.  The
  parallelism is in the *parents* (one parked template per window, up to four),
  which is the cost win the prereg is built on.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v432_arm"
PY = "/root/v400-venv/bin/python"

SCHEMA_FIDELITY = "v432-fork-fidelity-live/1"
SCHEMA_EPISODE = "v432-fork-episode/1"
SCHEMA_RUN = "v432-fork-run/1"
PRODUCER = "tools/rl/v432_fork_arm.py (live engine run, HarnessClient role=shadow)"

ENGINE_DEFAULT = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
ENGINE_SHA256 = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"
DATA_SOURCE_DEFAULT = "/root/v400-data/game"

# -- frozen geometry (prereg §3.1; R24's target 8664 is the first *policy* frame)
PREFIX_FRAMES = 8663          # engine frame to PARK at
TARGET_FRAME = 8664           # R24's recorded decision frame
CHECKPOINTS_IN_PREFIX = 2165  # recorded hash checkpoints at frames 1..8663
R24_SEED = 12                 # the only window R24 measured
R24_OFFSETS: tuple[int, ...] = (
    195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520,
    391, 304,
)

# -- frozen split (prereg §3.1: R28's qualified windows, never re-sampled)
TRAIN_WINDOWS: tuple[int, ...] = (13, 14, 15, 16)
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)
ALL_WINDOWS: tuple[int, ...] = tuple(sorted(TRAIN_WINDOWS + DEV_WINDOWS))

# -- frozen design (prereg §3.2)
DECISION_FRAMES = 2
DEFAULT_DECISIONS = 300
N_CAND = 18
HIDDEN = 64
LR = 3e-3
BASELINE_DECAY = 0.95
CLIP = 1.0
MAX_PARENTS = 4               # §3.1 has four train windows; also the hard cap

# -- v4.3.3 REPAIR-001 §2: the single factor, and only under --learner repair
LEARNERS = ("frozen", "repair", "terminal")
GAMMA = 0.99                  # §2 returns-to-go discount
ENTROPY_BETA = 0.01           # §2 entropy bonus
GNORM_EPS = 1e-8              # §2 (G - mean) / (std + 1e-8)
GNORM_STD_UNBIASED = True     # torch.std default (correction=1); recorded per run

# -- v4.4.0 TERM-001 §2: the terminal reward, only under --learner terminal.
# The reward is the *only* thing §2 changes; the update rule is repair's.
TERMINAL_SUCCESS_REWARD = 1.0     # r_T = 1 iff all 300 decisions were walked
TERM_EMA_SPAN = 200               # §2 note: "the recent 200 episodes' success rate"
TERM_EMA_ALPHA = 2.0 / (TERM_EMA_SPAN + 1.0)   # span-200 EMA: 0.009950…
TERM_EMA_INIT = 0.5               # neutral prior (no episode observed yet)
TERM_DEGENERATE_STD = GNORM_EPS   # §2 note: "when this episode's std < 1e-8"

DEFAULT_TIMEOUT = 300.0


# --------------------------------------------------------------------------- #
# errors / logging / small helpers
# --------------------------------------------------------------------------- #
class ForkError(RuntimeError):
    """The runner cannot continue as specified."""


class FidelityError(ForkError):
    """One of prereg §2's five assertions failed: the whole run is void."""


class EpisodeError(ForkError):
    """One episode failed on the wire; it is recorded as invalid, not dropped."""


_LOG_FH: Any = None


def log(message: str) -> None:
    line = f"[v432] {message}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def fields(reply: str) -> dict[str, str]:
    """``key=value`` tokens of one protocol line (the verb token is dropped)."""

    out: dict[str, str] = {}
    for part in reply.split()[1:]:
        if "=" in part:
            key, value = part.split("=", 1)
            out[key] = value
    return out


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None,
                "min": None, "max": None}
    data = sorted(float(v) for v in values)
    if len(data) >= 2:
        q1, _q2, q3 = statistics.quantiles(data, n=4, method="inclusive")
    else:
        q1 = q3 = data[0]
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4), "q1": round(q1, 4),
            "q3": round(q3, 4), "min": round(data[0], 4),
            "max": round(data[-1], 4)}


def load_module(name: str, path: pathlib.Path):
    """Import a repo script by path (the v431 modules are scripts, not packages)."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ForkError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_head() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None
    except Exception:                                                 # noqa: BLE001
        return None


def _write_jsonl(path: pathlib.Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def _step_fields(reply: str) -> dict[str, Any]:
    """Decode one ``STEP`` reply — it has two shapes (with hash, or exit)."""

    if not reply.startswith("OK "):
        raise EpisodeError(f"STEP reply is not OK: {reply!r}")
    got = fields(reply)
    if "advanced" not in got:
        raise EpisodeError(f"STEP reply has no advanced=: {reply!r}")
    exited = got.get("exit") == "1"
    game_over = got.get("game_over") == "1"
    hash_hex = got.get("hash")
    if hash_hex is None and not (exited or game_over):
        raise EpisodeError(
            f"STEP reply carries neither a hash nor exit/game_over: {reply!r}")
    return {"advanced": int(got["advanced"]),
            "hash": None if hash_hex is None else hash_hex.lower(),
            "exited": exited, "game_over": game_over,
            "frame": int(got["frame"]) if "frame" in got else None,
            "reply": reply}


# --------------------------------------------------------------------------- #
# engine data directory (AGENTS.md §9.3: muted cfg, generated, then inspected)
# --------------------------------------------------------------------------- #
def build_private_data_dir(dst: pathlib.Path, source: pathlib.Path) -> dict[str, Any]:
    """Mirror ``source`` into ``dst`` with a freshly generated muted ``th08.cfg``.

    The two immutable blobs are symlinked (470 MB, read-only); every writable
    file is copied, because the engine rewrites ``score.dat``/``th08.cfg`` on
    start and exit and must never do that inside the asset tree.  Called before
    **every** engine start, so a cfg the engine rewrote cannot leak into the next
    process.
    """

    from touhou_rl.v420.rl import check_data_dir

    if not source.is_dir():
        raise ForkError(f"engine data source not found: {source}")
    dst.mkdir(parents=True, exist_ok=True)
    check_data_dir(str(dst), role="private episode data dir")

    seeded: list[dict[str, Any]] = []
    for entry in sorted(source.iterdir()):
        if entry.name == "th08.cfg":
            continue
        target = dst / entry.name
        if entry.name in ("th08.dat", "thbgm.dat"):
            if target.is_symlink() or target.exists():
                target.unlink()
            target.symlink_to(entry)
            seeded.append({"name": entry.name, "kind": "symlink",
                           "target": str(entry)})
            continue
        if target.exists():
            continue
        if entry.is_dir():
            shutil.copytree(entry, target, symlinks=True)
            seeded.append({"name": entry.name, "kind": "copytree"})
        else:
            shutil.copy2(entry, target)
            seeded.append({"name": entry.name, "kind": "copy"})

    cfg = dst / "th08.cfg"
    maker = REPO / "tools" / "rl" / "v400_make_cfg.py"
    generated = subprocess.run([PY, str(maker), "--out", str(cfg)],
                               capture_output=True, text=True)
    inspected = subprocess.run([PY, str(maker), "--inspect", str(cfg), "--json"],
                               capture_output=True, text=True)
    decoded: dict[str, Any] = {}
    problems: list[Any] = []
    if inspected.stdout.strip():
        payload = json.loads(inspected.stdout)
        decoded = payload.get("fields") or {}
        problems = payload.get("problems") or []
    wanted = ("musicMode", "playSounds", "musicVolume", "sfxVolume")
    values = {key: decoded.get(key) for key in wanted}
    muted = (not problems and cfg.stat().st_size == 60
             and all(int(values[key] or 0) == 0 for key in wanted))
    info: dict[str, Any] = {
        "data_dir": str(dst), "generated_from": str(source), "seeded": seeded,
        "cfg": {"path": str(cfg), "sha256": sha256_file(cfg),
                "bytes": cfg.stat().st_size, "fields": values,
                "problems": problems, "muted_four_zero": muted},
        "cfg_generate": {"rc": generated.returncode,
                         "stdout": generated.stdout.strip(),
                         "stderr": generated.stderr.strip()},
        "cfg_inspect": {"rc": inspected.returncode,
                        "stderr": inspected.stderr.strip()},
    }
    if generated.returncode != 0 or inspected.returncode != 0 or not muted:
        raise ForkError(
            "refusing to start the engine: the generated th08.cfg is not muted "
            f"(AGENTS.md §9.3). info={json.dumps(info)[:1200]}")
    return info


# --------------------------------------------------------------------------- #
# one shadow parent process
# --------------------------------------------------------------------------- #
class ForkParent:
    """One ``role="shadow"`` engine process: prefix walk once, then PARK once."""

    def __init__(self, *, slot: int, window: int, engine: str,
                 data_dir: pathlib.Path, log_dir: pathlib.Path,
                 timeout: float = DEFAULT_TIMEOUT) -> None:
        self.slot = int(slot)
        self.window = int(window)
        self.engine = engine
        self.data_dir = data_dir
        self.log_dir = log_dir
        self.timeout = timeout
        self.client: Any = None
        self.template: int | None = None
        self.park_reply: str | None = None
        self.reset_reply: str | None = None
        self._stderr_fh: Any = None
        self._drain: threading.Thread | None = None
        self.commands = 0
        self.child_commands = 0
        self.wire_s = 0.0

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        from touhou_rl.v400.gym.protocol import HarnessClient

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._stderr_fh = (self.log_dir / f"w{self.window}-stderr.log").open("wb")
        self.client = HarnessClient(self.engine, self.data_dir, role="shadow",
                                    timeout=self.timeout)
        self.client.start()
        proc = self.client._proc
        assert proc is not None and proc.stderr is not None
        handle = self._stderr_fh
        self.pid = int(proc.pid)

        def drain() -> None:
            try:
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        return
                    handle.write(chunk)
                    handle.flush()
            except Exception:                                         # noqa: BLE001
                return

        self._drain = threading.Thread(target=drain, name=f"w{self.window}-stderr",
                                       daemon=True)
        self._drain.start()

    def close(self) -> None:
        try:
            if self.client is not None:
                self.client.close()
        finally:
            if self._stderr_fh is not None:
                try:
                    self._stderr_fh.close()
                except Exception:                                     # noqa: BLE001
                    pass
                self._stderr_fh = None
            self.client = None

    def alive(self) -> bool:
        if self.client is None or self.client._proc is None:
            return False
        return self.client._proc.poll() is None

    # -- transport -------------------------------------------------------
    def ask(self, line: str) -> str:
        """One request, one reply.  ``HarnessError`` on ``ERR``/death."""

        started = time.perf_counter()
        reply = self.client.request(line)
        self.commands += 1
        self.wire_s += time.perf_counter() - started
        return reply

    def child(self, handle: int, command: str) -> str:
        reply = self.ask(f"CHILD {int(handle)} {command}")
        self.child_commands += 1
        return reply

    # -- typed -----------------------------------------------------------
    def hello(self) -> str:
        return self.ask("HELLO")

    def debug(self) -> str:
        return self.ask("DEBUG")

    def frame(self) -> int:
        return int(fields(self.ask("FRAME"))["frame"])

    def state(self) -> tuple[dict[str, Any], str]:
        from touhou_rl.v400.labels.state import state_from_reply
        from touhou_rl.v420 import counterfactual as cf

        reply = self.ask("STATE")
        return cf._require_state(reply, state_from_reply), reply

    def child_state(self, handle: int) -> tuple[dict[str, Any], str]:
        from touhou_rl.v400.labels.state import state_from_reply
        from touhou_rl.v420 import counterfactual as cf

        reply = self.child(handle, "STATE")
        return cf._require_state(reply, state_from_reply), reply

    def child_hazards(self, handle: int) -> Any:
        from touhou_rl.v400.gym import protocol as P

        return P.parse_hazards_reply(self.child(handle, "HAZARDS"))

    def reset(self, seed: int) -> tuple[dict[str, str], str]:
        reply = self.ask(f"RESET 0 1 0 {int(seed)} 0")
        self.reset_reply = reply
        return fields(reply), reply

    def step(self, mask: int) -> dict[str, Any]:
        return _step_fields(self.ask(f"STEP {int(mask)} 1"))

    def park(self) -> str:
        reply = self.ask("PARK")
        self.park_reply = reply
        self.template = int(fields(reply)["template"])
        return reply

    def spawn(self) -> tuple[int, str]:
        if self.template is None:
            raise ForkError(f"window {self.window}: SPAWN before PARK")
        reply = self.ask(f"SPAWN {self.template}")
        if not reply.startswith("OK spawned=1"):
            raise EpisodeError(f"window {self.window}: SPAWN refused: {reply!r}")
        return int(fields(reply)["handle"]), reply

    def quit_child(self, handle: int) -> str:
        try:
            return self.child(handle, "QUIT")
        except Exception as exc:                                      # noqa: BLE001
            return f"ERR {type(exc).__name__}: {exc}"

    # -- prereg §2.3: the prefix walk, every recorded hash checked -------
    def walk_prefix(self, masks: Sequence[int], hashes: dict[int, str],
                    seed: int) -> dict[str, Any]:
        started = time.perf_counter()
        reset_fields, reset_reply = self.reset(seed)
        expected0 = str(hashes.get(0, "")).lower()
        got0 = str(reset_fields.get("hash", "")).lower()
        out: dict[str, Any] = {
            "seed": int(seed), "reset_reply": reset_reply, "reset_hash": got0,
            "reset_hash_expected": expected0,
            "reset_hash_matches_recorded_frame0": bool(expected0) and got0 == expected0,
            "reset_ok": reset_reply.startswith("OK reset=1"),
            "frames_walked": PREFIX_FRAMES, "hash_checks": 0,
            "hash_mismatches": 0, "first_mismatch": None, "mismatch_samples": [],
            "final_frame": None, "final_step_hash": None, "wall_s": None,
        }
        if not out["reset_ok"]:
            raise FidelityError(
                f"window {self.window}: RESET refused: {reset_reply!r}")
        if not out["reset_hash_matches_recorded_frame0"]:
            raise FidelityError(
                f"window {self.window}: reset hash {got0!r} != recorded {expected0!r} "
                f"(§2.3 first checkpoint)")

        for index in range(PREFIX_FRAMES):
            got = self.step(int(masks[index]))
            frame = index + 1
            if got["advanced"] != 1 or got["hash"] is None:
                raise FidelityError(
                    f"window {self.window}: frame {frame} STEP did not advance one "
                    f"frame with a hash: {got['reply']!r}")
            if frame == PREFIX_FRAMES:
                out["final_step_hash"] = got["hash"]
            expected = hashes.get(frame)
            if expected is None:
                continue
            out["hash_checks"] += 1
            if got["hash"] != str(expected).lower():
                out["hash_mismatches"] += 1
                if out["first_mismatch"] is None:
                    out["first_mismatch"] = {
                        "frame": frame, "expected": str(expected).lower(),
                        "got": got["hash"], "mask": int(masks[index])}
                if len(out["mismatch_samples"]) < 10:
                    out["mismatch_samples"].append(
                        {"frame": frame, "expected": str(expected).lower(),
                         "got": got["hash"]})
        out["final_frame"] = self.frame()
        out["wall_s"] = round(time.perf_counter() - started, 3)
        out["frame_ms_mean"] = round(out["wall_s"] * 1000.0 / PREFIX_FRAMES, 4)
        if out["hash_checks"] != CHECKPOINTS_IN_PREFIX:
            raise FidelityError(
                f"window {self.window}: compared {out['hash_checks']} recorded "
                f"checkpoints, expected {CHECKPOINTS_IN_PREFIX}")
        if out["hash_mismatches"]:
            raise FidelityError(
                f"window {self.window}: {out['hash_mismatches']} of "
                f"{out['hash_checks']} recorded hashes differ, first at frame "
                f"{out['first_mismatch']['frame']} (§2.3)")
        if out["final_frame"] != PREFIX_FRAMES:
            raise FidelityError(
                f"window {self.window}: parent reached frame {out['final_frame']}, "
                f"expected {PREFIX_FRAMES}")
        return out


# --------------------------------------------------------------------------- #
# one child run (R24 semantics)
# --------------------------------------------------------------------------- #
def child_trace(parent: ForkParent, handle: int, mask: int, max_frames: int,
                *, stop_at_death: bool = True) -> dict[str, Any]:
    """Per-frame ``CHILD <h> STEP`` + ``CHILD <h> STATE``, R24's offset rule."""

    from touhou_rl.v420 import counterfactual as cf

    out: dict[str, Any] = {
        "handle": int(handle), "mask": int(mask), "trace": [], "frames_executed": 0,
        "first_death_offset": None, "first_death_frame": None, "deaths_start": None,
        "baseline_frame": None, "terminal": None, "terminal_reply": None,
        "error": None, "wall_s": None,
    }
    started = time.perf_counter()
    try:
        baseline, _reply = parent.child_state(handle)
        out["baseline_frame"] = int(baseline["frame"])
        deaths0 = float(baseline["deaths"] or 0.0)
        stage0 = int(baseline["stage"] or 0)
        out["deaths_start"] = deaths0
        for index in range(1, max_frames + 1):
            step = _step_fields(parent.child(handle, f"STEP {int(mask)} 1"))
            if step["hash"] is not None:
                out["trace"].append(step["hash"])
            if step["advanced"] == 1:
                out["frames_executed"] = index
            elif not (step["exited"] or step["game_over"]):
                raise EpisodeError(
                    f"CHILD STEP advanced {step['advanced']} frames: "
                    f"{step['reply']!r}")
            reading, reply = parent.child_state(handle)
            frame = int(reading["frame"])
            term = cf._terminal_of(
                reading, deaths_start=deaths0, stage0=stage0,
                hash_hex=(step["hash"] or ""), frame=frame, exited=step["exited"],
                game_over=step["game_over"])
            if term is not None:
                out["terminal"] = str(term.get("terminal"))
                out["terminal_reply"] = reply
                if term.get("engine_dead"):
                    out["first_death_frame"] = frame
                    out["first_death_offset"] = out["frames_executed"] - 1
                if stop_at_death:
                    break
    except Exception as exc:                                          # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["wall_s"] = round(time.perf_counter() - started, 4)
    return out


def _run_r24_candidates(parent: ForkParent) -> tuple[list[dict[str, Any]],
                                                     dict[int, list[str]]]:
    """§2.4: 18 constant candidates, one fresh SPAWN each, offsets vs R24."""

    from touhou_rl.v420 import contracts as C

    rows: list[dict[str, Any]] = []
    traces: dict[int, list[str]] = {}
    for cand in range(N_CAND):
        mask = int(C.cand_to_mask(cand))
        handle, spawn_reply = parent.spawn()
        run = child_trace(parent, handle, mask, 600)
        quit_reply = parent.quit_child(handle)
        traces[cand] = list(run["trace"])
        offset = run["first_death_offset"]
        rows.append({
            "cand": cand, "mask": mask, "handle": handle,
            "r24_offset": R24_OFFSETS[cand], "shadow_offset": offset,
            "delta": None if offset is None else offset - R24_OFFSETS[cand],
            "frames_executed": run["frames_executed"],
            "death_frame": run["first_death_frame"],
            "death_frame_is_8664_plus_offset": (
                None if run["first_death_frame"] is None
                else run["first_death_frame"] == TARGET_FRAME + offset),
            "frames_executed_equals_r24": run["frames_executed"] == R24_OFFSETS[cand] + 1,
            "match": bool(offset == R24_OFFSETS[cand]),
            "trace_len": len(run["trace"]),
            "first_hash": run["trace"][0] if run["trace"] else None,
            "terminal": run["terminal"], "error": run["error"],
            "wall_s": run["wall_s"], "spawn_reply": spawn_reply,
            "quit_reply": quit_reply,
        })
        log(f"  §2.4 cand {cand:2d} mask {mask:3d}: offset={offset} "
            f"r24={R24_OFFSETS[cand]} match={rows[-1]['match']} "
            f"frames={run['frames_executed']} err={run['error']}")
        if run["error"] is not None:
            raise FidelityError(
                f"§2.4 cand {cand}: the child run failed on the wire: {run['error']}")
    return rows, traces


def _run_duplicates(parent: ForkParent, rows: list[dict[str, Any]],
                    traces: dict[int, list[str]]) -> list[dict[str, Any]]:
    """Two children from the same template + mask must be bit-identical."""

    from touhou_rl.v420 import contracts as C

    out: list[dict[str, Any]] = []
    by_cand = {int(row["cand"]): row for row in rows}
    for cand in (0, 15):
        mask = int(C.cand_to_mask(cand))
        handle, spawn_reply = parent.spawn()
        run = child_trace(parent, handle, mask, 600)
        quit_reply = parent.quit_child(handle)
        primary = by_cand[cand]
        primary_trace = traces[cand]
        n = min(len(primary_trace), len(run["trace"]))
        diffs = [index for index in range(n)
                 if primary_trace[index] != run["trace"][index]]
        out.append({
            "cand": cand, "mask": mask,
            "primary_offset": primary["shadow_offset"],
            "duplicate_offset": run["first_death_offset"],
            "offsets_equal": primary["shadow_offset"] == run["first_death_offset"],
            "frames_compared": n, "hash_mismatches": len(diffs),
            "first_diff_index": diffs[0] if diffs else None,
            "bitwise_identical": bool(n > 0 and not diffs),
            "duplicate_frames_executed": run["frames_executed"],
            "primary_trace_len": len(primary_trace),
            "duplicate_trace_len": len(run["trace"]),
            "error": run["error"], "spawn_reply": spawn_reply,
            "quit_reply": quit_reply, "wall_s": run["wall_s"],
        })
        if run["error"] is not None:
            raise FidelityError(
                f"duplicate spawn of cand {cand} failed: {run['error']}")
    return out


# --------------------------------------------------------------------------- #
# prereg §2 — the fidelity gate
# --------------------------------------------------------------------------- #
ASSERTION_NAMES = ("1_hello_role_shadow", "2_debug_threads_1",
                   "3_prefix_2165_checkpoints", "4_r24_18_constants",
                   "5_park_frame_8663")


def run_gate(args: argparse.Namespace, *, data_dir: pathlib.Path,
             log_dir: pathlib.Path) -> dict[str, Any]:
    """§2's five assertions on one real shadow parent.

    Used by ``--mode fidelity`` (which persists every raw reply, the 18-row R24
    table and the duplicate-spawn traces) and by every other mode as the
    per-run gate that must pass before a single episode is run.  A failure
    raises :class:`FidelityError` and leaves a partially filled report behind.
    """

    from touhou_rl.v400.teacher.engine import check_engine_binary

    drv = load_module("v431_dense_driver",
                      REPO / "tools" / "rl" / "v431_dense_driver.py")
    try:
        masks, hashes, meta = drv.build_masks(R24_SEED, TARGET_FRAME)
    except SystemExit as exc:
        raise ForkError(f"cannot build the R24 window's masks: {exc}") from exc

    engine_gate = dict(check_engine_binary(args.engine, expected=ENGINE_SHA256))
    started = time.perf_counter()
    rec: dict[str, Any] = {
        "schema": SCHEMA_FIDELITY,
        "producer": PRODUCER,
        "note": ("live run: this file was produced by starting the engine; the "
                 "recomputed sibling record evidence/FORK/FIDELITY.json (schema "
                 "v432-fork-fidelity/1) is derived from .tmp_v432_fork/ without "
                 "starting an engine — both must agree on the five assertions"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.3.2/PREREGISTRATION_FORK_001.md §2",
        "mode": args.mode, "seed": R24_SEED, "engine": engine_gate,
        "engine_expected_sha256": ENGINE_SHA256, "source": meta,
        "client": {"class": "touhou_rl.v400.gym.protocol.HarnessClient",
                   "role": "shadow", "argv": "th08-modern --data-dir <dir> "
                                              "--rl-control 0,1 --rl-role shadow"},
        "launch_env": {"SDL_AUDIODRIVER": os.environ.get("SDL_AUDIODRIVER"),
                       "DISPLAY": os.environ.get("DISPLAY"),
                       "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY")},
        "data_dir": str(data_dir),
        "assertions": {}, "assertions_present": [], "all_pass": False,
        "error": None, "r24_table": [], "duplicates": [],
        "post_park_parent": None, "raw": {}, "timings": {}, "wall_s": None,
        "deviations": [],
    }
    parent = ForkParent(slot=0, window=R24_SEED, engine=args.engine,
                        data_dir=data_dir, log_dir=log_dir)
    try:
        t_open = time.perf_counter()
        parent.start()
        rec["raw"]["HELLO"] = parent.hello()
        rec["raw"]["DEBUG_before_reset"] = parent.debug()

        # ---- 1: role=shadow -------------------------------------------
        hello = rec["raw"]["HELLO"]
        rec["assertions"]["1_hello_role_shadow"] = {
            "requirement": "§2.1 HELLO replies role=shadow",
            "passed": fields(hello).get("role") == "shadow",
            "reply": hello}

        # ---- 3: the 2,165-checkpoint prefix ---------------------------
        rec["timings"]["open_s"] = round(time.perf_counter() - t_open, 3)
        prefix = parent.walk_prefix(masks, hashes, R24_SEED)
        rec["prefix"] = prefix
        rec["raw"]["DEBUG_after_walk"] = parent.debug()
        rec["raw"]["FRAME_after_prefix"] = parent.ask("FRAME")
        rec["raw"]["HASH_after_prefix"] = parent.ask("HASH")
        rec["assertions"]["3_prefix_2165_checkpoints"] = {
            "requirement": ("§2.3 walking to frame 8663 matches the S1c recording at "
                            f"all {CHECKPOINTS_IN_PREFIX} checkpoints"),
            "passed": bool(prefix["hash_checks"] == CHECKPOINTS_IN_PREFIX
                           and prefix["hash_mismatches"] == 0
                           and prefix["reset_hash_matches_recorded_frame0"]
                           and prefix["final_frame"] == PREFIX_FRAMES),
            "checkpoints_compared": prefix["hash_checks"],
            "checkpoints_expected": CHECKPOINTS_IN_PREFIX,
            "mismatches": prefix["hash_mismatches"],
            "first_mismatch": prefix["first_mismatch"],
            "reset_reply": prefix["reset_reply"],
            "reset_hash": prefix["reset_hash"],
            "reset_hash_expected": prefix["reset_hash_expected"],
            "final_frame": prefix["final_frame"],
            "final_step_hash": prefix["final_step_hash"],
            "recorded_hash_at_8664": str(hashes.get(TARGET_FRAME, "")).lower(),
            "walk_wall_s": prefix["wall_s"],
            "frame_ms_mean": prefix["frame_ms_mean"]}

        # ---- 2: threads=1, before PARK --------------------------------
        debug_before = parent.debug()
        rec["raw"]["DEBUG_before_park"] = debug_before

        # ---- 5: PARK at frame 8663 ------------------------------------
        t_park = time.perf_counter()
        park = parent.park()
        rec["timings"]["park_ms"] = round((time.perf_counter() - t_park) * 1000.0, 3)
        rec["raw"]["PARK"] = park
        park_fields = fields(park)

        # ---- 2: threads=1, after PARK ---------------------------------
        debug_after = parent.debug()
        rec["raw"]["DEBUG_after_park"] = debug_after
        before_fields, after_fields = fields(debug_before), fields(debug_after)
        rec["assertions"]["2_debug_threads_1"] = {
            "requirement": "§2.2 DEBUG replies threads=1, before and after PARK",
            "passed": bool(before_fields.get("threads") == "1"
                           and after_fields.get("threads") == "1"),
            "before_park": debug_before, "after_park": debug_after,
            "threads_before": before_fields.get("threads"),
            "threads_after": after_fields.get("threads"),
            "subthread_before": before_fields.get("subthread"),
            "subthread_after": after_fields.get("subthread")}

        rec["assertions"]["5_park_frame_8663"] = {
            "requirement": "§2.5 PARK replies OK park=1 … frame=8663",
            "passed": bool(park.startswith("OK park=1")
                           and park_fields.get("frame") == str(PREFIX_FRAMES)),
            "reply": park, "template": parent.template,
            "frame": park_fields.get("frame"),
            "expected_frame": PREFIX_FRAMES}

        # ---- 4: R24's 18 constant candidates --------------------------
        rows, traces = _run_r24_candidates(parent)
        matched = sum(1 for row in rows if row["match"])
        rec["r24_table"] = rows
        rec["assertions"]["4_r24_18_constants"] = {
            "requirement": ("§2.4 the 18 constant candidates reproduce R24's "
                            "first_death_offset 18/18"),
            "passed": bool(matched == N_CAND),
            "matched": matched, "candidates": N_CAND,
            "reference": list(R24_OFFSETS), "table": rows}
        rec["duplicates"] = _run_duplicates(parent, rows, traces)

        # ---- the parent must be untouched by PARK/SPAWN (extra, not §2) --
        step = parent.step(int(masks[PREFIX_FRAMES]))
        expected = str(hashes.get(TARGET_FRAME, "")).lower()
        rec["post_park_parent"] = {
            "frame": PREFIX_FRAMES + 1, "expected_hash": expected,
            "got_hash": step["hash"], "match": step["hash"] == expected,
            "reply": step["reply"]}
        rec["raw"]["DEBUG_end"] = parent.debug()
        rec["timings"]["commands"] = parent.commands
        rec["timings"]["child_commands"] = parent.child_commands
        rec["timings"]["wire_s"] = round(parent.wire_s, 3)
        rec["pid"] = parent.pid
    except FidelityError as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            parent.close()
        except Exception:                                             # noqa: BLE001
            pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)

    rec["assertions_present"] = [name for name in ASSERTION_NAMES
                                 if name in rec["assertions"]]
    rec["all_pass"] = bool(
        rec["error"] is None
        and len(rec["assertions_present"]) == len(ASSERTION_NAMES)
        and all(rec["assertions"][name]["passed"] for name in ASSERTION_NAMES))
    rec["verdict"] = ("PASS: §2.1-§2.5 hold on this binary and data dir"
                      if rec["all_pass"] else
                      f"FAIL: {rec['error'] or 'an assertion is false'}")
    return rec


# --------------------------------------------------------------------------- #
# one episode
# --------------------------------------------------------------------------- #
Decide = Callable[[dict[str, Any], Any, int], tuple[int, Any]]
# ``rewards`` is the per-decision reward list of §2 (1 alive, 0 on the death
# decision).  The frozen learner ignores it — its argument list is otherwise
# identical to v4.3.2's, so its arithmetic cannot move.
Learn = Callable[[list[Any], float, int, int, list[float]], None]


def run_episode(parent: ForkParent, *, mode: str, episode: int, policy_seed: int,
                decisions: int, decide: Decide, learn: Learn | None,
                constant_cand: int | None = None) -> dict[str, Any]:
    """One ``SPAWN -> decisions x 2 frames -> QUIT`` episode on a parked parent.

    ``decide(state, hazards, decision) -> (cand, logp)`` is the only thing the
    arms change (policy logits / uniform random / fixed candidate).  The step
    loop, the death rule and the reward are shared so the arms cannot drift.

    The observation at decision ``d`` is the child's ``STATE`` **after** the last
    frame of decision ``d-1`` (or the spawn state for ``d=0``) plus one
    ``HAZARDS``: no frame advances between them, so this is the same state
    ``v431_arm_a`` reads, at one fewer round trip per decision.
    """

    from touhou_rl.v420 import counterfactual as cf
    from touhou_rl.v420 import contracts as C

    started = time.perf_counter()
    record: dict[str, Any] = {
        "schema": SCHEMA_EPISODE, "mode": mode, "episode": int(episode),
        "policy_seed": int(policy_seed), "window": int(parent.window),
        "decisions_cap": int(decisions), "decision_frames": DECISION_FRAMES,
        "return_decisions": 0.0, "survived": False, "wall_s": None, "frames": 0,
        "first_death_offset": None, "first_death_frame": None, "terminal": None,
        "decisions_executed": 0, "invalid": False, "error": None,
        "spawn_ms": None, "template": parent.template,
    }
    if constant_cand is not None:
        record["constant_cand"] = int(constant_cand)
        record["constant_mask"] = int(C.cand_to_mask(int(constant_cand)))
    handle: int | None = None
    try:
        t_spawn = time.perf_counter()
        handle, spawn_reply = parent.spawn()
        record["spawn_ms"] = round((time.perf_counter() - t_spawn) * 1000.0, 4)
        record["handle"] = int(handle)
        record["spawn_reply"] = spawn_reply

        state, _baseline_reply = parent.child_state(handle)
        deaths0 = float(state["deaths"] or 0.0)
        stage0 = int(state["stage"] or 0)
        record["baseline"] = {"frame": int(state["frame"]), "deaths": deaths0,
                              "lives": float(state["lives_remaining"] or 0.0),
                              "stage": stage0}
        if int(state["frame"]) != PREFIX_FRAMES:
            raise EpisodeError(
                f"spawned child starts at frame {state['frame']}, expected "
                f"{PREFIX_FRAMES}")

        logps: list[Any] = []
        rewards: list[float] = []
        died_at: int | None = None
        terminal: str | None = None
        frames = 0
        # HAZARDS is only needed for the 106-dim feature vector; it never advances
        # a frame, so skipping it on the two baselines cannot change a trajectory.
        needs_observation = mode in ("train", "eval")
        for decision in range(int(decisions)):
            hazards = parent.child_hazards(handle) if needs_observation else None
            cand, logp = decide(state, hazards, decision)
            if logp is not None:
                logps.append(logp)
            cand = int(cand)
            if not 0 <= cand < N_CAND:
                raise EpisodeError(f"decision {decision}: cand {cand} outside [0,18)")
            mask = int(C.cand_to_mask(cand))
            died_here = False
            for _frame in range(DECISION_FRAMES):
                step = _step_fields(parent.child(handle, f"STEP {mask} 1"))
                if step["advanced"] == 1:
                    frames += 1
                reading, reply = parent.child_state(handle)
                term = cf._terminal_of(
                    reading, deaths_start=deaths0, stage0=stage0,
                    hash_hex=(step["hash"] or ""), frame=int(reading["frame"]),
                    exited=step["exited"], game_over=step["game_over"])
                state = reading
                if term is not None:
                    terminal = str(term.get("terminal"))
                    record["terminal_reply"] = reply
                    if term.get("engine_dead"):
                        died_at = frames
                    died_here = True
                    break
            if died_here:
                rewards.append(0.0)
                break
            rewards.append(1.0)
            record["decisions_executed"] = decision + 1

        ret = float(sum(rewards))
        record["return_decisions"] = ret
        record["survived"] = bool(died_at is None
                                  and record["decisions_executed"] >= int(decisions))
        record["frames"] = int(frames)
        record["first_death_offset"] = None if died_at is None else int(died_at) - 1
        record["first_death_frame"] = (None if died_at is None
                                       else PREFIX_FRAMES + int(died_at))
        record["terminal"] = terminal
        if learn is not None:
            learn(logps, ret, int(decisions), int(episode), rewards)
    except Exception as exc:                                          # noqa: BLE001
        record["invalid"] = True
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if handle is not None:
            record["quit_reply"] = parent.quit_child(handle)
        record["wall_s"] = round(time.perf_counter() - started, 4)
        record["parent_alive"] = parent.alive()
    return record


# --------------------------------------------------------------------------- #
# arms
# --------------------------------------------------------------------------- #
def returns_to_go(rewards: Sequence[float], gamma: float = GAMMA) -> list[float]:
    """``G_t = sum_{k=t}^{T} gamma^(k-t) * r_k`` (v4.3.3 REPAIR-001 §2).

    ``T`` is the last decision of the episode: the death decision when the child
    died (its reward is 0), otherwise decision ``300-1`` (all rewards 1).
    """

    g = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = float(rewards[t]) + float(gamma) * running
        g[t] = running
    return g


def normalise_returns(g: Sequence[float], *,
                      unbiased: bool = GNORM_STD_UNBIASED,
                      eps: float = GNORM_EPS) -> dict[str, Any]:
    """``(G_t - mean(G)) / (std(G) + eps)`` (§2), with the std bias made explicit.

    ``std`` is the **unbiased** sample standard deviation (``correction=1``, the
    ``torch.std`` default, ``numpy.std(ddof=1)``), because §2 says ``std(G)``
    without qualification and the update block is torch.  ``n == 1`` (a child
    that died on its very first decision) has no unbiased std — ``torch.std``
    would return NaN there — so ``std`` is taken as 0 and the episode's single
    ``G`` becomes ``0 / (0 + 1e-8) = 0``, i.e. no advantage signal.  Episodes
    this short do not occur in v4.3.2/v4.3.3 (minimum first death is 58
    decisions over the 18 constant candidates) but the guard is explicit so the
    loss can never be NaN.
    """

    n = len(g)
    if n == 0:
        raise ForkError("cannot normalise an empty returns-to-go sequence")
    mean = sum(float(x) for x in g) / n
    if n > 1:
        divisor = (n - 1) if unbiased else n
        var = sum((float(x) - mean) ** 2 for x in g) / divisor
        std = math.sqrt(var)
    else:
        std = 0.0
    normed = [(float(x) - mean) / (std + eps) for x in g]
    return {"mean": mean, "std": std, "std_unbiased": bool(unbiased), "n": n,
            "eps": eps, "normed": normed}


def terminal_rewards(rewards: Sequence[float],
                     decisions: int) -> dict[str, Any]:
    """v4.4.0 TERM-001 §2: replace the per-decision reward with one terminal one.

    ``rewards`` is :func:`run_episode`'s v4.3.2/v4.3.3 reward list, whose
    construction is fixed by that function: one ``1.0`` per decision that
    survived, plus a final ``0.0`` on the decision that died.  Therefore
    ``len(rewards) == decisions and rewards[-1] == 1.0`` is *exactly* "the child
    walked all ``decisions`` decisions", i.e. §2's full-segment success.  The
    returned vector is §2's definition, not a rescaling of the old one:

    * success: ``[0.0] * (n-1) + [1.0]``  → ``G_t = gamma^(T-t)``;
    * failure: ``[0.0] * n``              → ``G_t = 0`` for every ``t``.

    Nothing here touches the frozen/repair path: ``run_episode`` is unchanged and
    its ``rewards`` list keeps its v4.3.2 meaning for every learner.
    """

    n = len(rewards)
    if n == 0:
        raise ForkError("cannot build a terminal reward for an empty episode")
    if n > int(decisions):
        raise ForkError(f"terminal: {n} decision rewards exceeds the "
                        f"{int(decisions)}-decision cap")
    success = bool(n == int(decisions) and float(rewards[-1]) == 1.0)
    out = [0.0] * n
    if success:
        out[-1] = TERMINAL_SUCCESS_REWARD
    return {"rewards": out, "success": success, "n": n, "decisions": int(decisions),
            "source": "run_episode's per-decision rewards (1 survived / 0 died)"}


def ema_baseline(previous: float, success: bool, *,
                 alpha: float = TERM_EMA_ALPHA) -> float:
    """§2's sliding baseline: the EMA of the per-episode success indicator."""

    return (1.0 - float(alpha)) * float(previous) + float(alpha) * (
        1.0 if success else 0.0)


def normalise_returns_ema(g: Sequence[float], b: float, *,
                          eps: float = GNORM_EPS) -> dict[str, Any]:
    """``(G_t - b) / (b(1-b) + eps)`` — §2's degenerate-``std`` fallback."""

    denominator = float(b) * (1.0 - float(b)) + float(eps)
    return {"mean": float(b), "std": None, "n": len(g), "eps": float(eps),
            "b": float(b), "denominator": denominator,
            "normed": [(float(x) - float(b)) / denominator for x in g]}


def learner_config(learner: str) -> dict[str, Any] | None:
    """The exact arithmetic of ``--learner repair`` / ``--learner terminal``.

    Recorded verbatim into every run summary so a result file can never be read
    against the wrong update rule.
    """

    if learner == "terminal":
        return {
            "prereg": "Document/Update/Alpha/v4.4.0/PREREGISTRATION_TERM_001.md §2",
            "reward": "r_t = 0 on every decision; r_T = 1 iff the episode walked "
                      "all 300 decisions (full-segment success); a death gives an "
                      "all-zero reward vector for the whole episode",
            "returns_to_go": "G_t = sum_{k=t}^{T} gamma^(k-t) * r_k, T = last "
                             "decision; so G_t = gamma^(T-t) on a success, 0 on a "
                             "failure",
            "gamma": GAMMA,
            "normalisation": "(G_t - mean(G)) / (std(G) + 1e-8) over the episode's G",
            "normalisation_std_unbiased": GNORM_STD_UNBIASED,
            "normalisation_std_call": "unbiased sample std (correction=1, "
                                      "numpy ddof=1, torch.std default); std=0 when "
                                      "the episode has a single decision",
            "normalisation_eps": GNORM_EPS,
            "degenerate_rule": "iff this episode's std(G) < 1e-8 (with this reward "
                               "that is exactly the all-zero / failed episode) the "
                               "episode uses (G_t - b) / (b(1-b) + 1e-8) instead, "
                               "with b = the EMA of the success indicator",
            "degenerate_std_threshold": TERM_DEGENERATE_STD,
            "ema_span": TERM_EMA_SPAN, "ema_alpha": TERM_EMA_ALPHA,
            "ema_init": TERM_EMA_INIT,
            "ema_update_order": "b is read (used) before this episode's outcome is "
                                "folded in; b covers the episodes before this one",
            "entropy_beta": ENTROPY_BETA,
            "entropy": "mean of torch.distributions.Categorical(logits).entropy() "
                       "over the episode's decisions",
            "loss": "-(mean(logp_t * Gnorm_t)) - beta * mean(H(pi_t))",
            "optimizer": {"name": "Adam", "lr": LR, "clip_grad_norm": CLIP},
            "ema_baseline": None,
            "unchanged": "observation, model, 18 candidates, 2 frames per decision, "
                         "300-decision cap, windows, gate; the update rule is "
                         "v4.3.3 repair with only the reward replaced",
        }
    if learner != "repair":
        return None
    return {
        "prereg": "Document/Update/Alpha/v4.3.3/PREREGISTRATION_REPAIR_001.md §2",
        "reward": "r_t = 1 for every decision that survived, r_T = 0 on the "
                  "decision that died (identical to v4.3.2's per-decision reward)",
        "returns_to_go": "G_t = sum_{k=t}^{T} gamma^(k-t) * r_k, T = last decision",
        "gamma": GAMMA,
        "normalisation": "(G_t - mean(G)) / (std(G) + 1e-8) over the episode's G",
        "normalisation_std_unbiased": GNORM_STD_UNBIASED,
        "normalisation_std_call": "unbiased sample std (correction=1, "
                                  "numpy ddof=1, torch.std default); std=0 when "
                                  "the episode has a single decision",
        "normalisation_eps": GNORM_EPS,
        "entropy_beta": ENTROPY_BETA,
        "entropy": "mean of torch.distributions.Categorical(logits).entropy() "
                   "over the episode's decisions",
        "loss": "-(mean(logp_t * Gnorm_t)) - beta * mean(H(pi_t))",
        "optimizer": {"name": "Adam", "lr": LR, "clip_grad_norm": CLIP},
        "ema_baseline": None,
        "unchanged": "observation, model, 18 candidates, 2 frames per decision, "
                     "300-decision cap, windows, gate, reward",
    }


def make_arm(args: argparse.Namespace) -> dict[str, Any]:
    """Build the per-decision action source for the requested mode.

    ``train``/``eval`` load ``tools/rl/v431_arm_a.py`` and use its ``Policy`` +
    ``build_features`` unchanged.  ``--learner frozen`` (the default) is the
    frozen block from ``v431_arm_a.main``:257-302 (mean logp,
    ``adv=(ret-baseline)/decisions``, EMA 0.95/0.05, Adam lr, clip 1.0) with
    lr = §3.2's 3e-3, byte for byte; ``--learner repair`` is §2 of
    ``PREREGISTRATION_REPAIR_001.md`` and nothing else; ``--learner terminal`` is
    §2 of ``PREREGISTRATION_TERM_001.md`` — repair's update with the reward
    replaced by ``r_T = 1`` iff the full 300-decision segment was walked.
    """

    mode = args.mode
    learner = str(args.learner)
    if mode in ("cfair", "constant"):
        rng = random.Random(int(args.policy_seed))
        fixed = [int(args.deterministic_constant)
                 if args.deterministic_constant is not None else 0]

        def decide(state: dict[str, Any], hazards: Any,
                   decision: int) -> tuple[int, Any]:
            if mode == "constant":
                return int(fixed[0]), None
            return int(rng.randrange(N_CAND)), None

        def set_constant(cand: int) -> None:
            fixed[0] = int(cand)

        return {"kind": mode, "decide": decide, "learn": None, "policy": None,
                "stats": {"updates": 0}, "loaded": None,
                "set_constant": set_constant if mode == "constant" else None,
                "learner": None,          # no weights are learned in this mode
                "learner_flag": learner,
                "learner_config": None,
                "rng": {"kind": "random.Random", "seed": int(args.policy_seed)}
                if mode == "cfair" else {"kind": "fixed", "cand": fixed[0]}}

    import torch

    arm_a = load_module("v431_arm_a", REPO / "tools" / "rl" / "v431_arm_a.py")
    dim = arm_a.feature_dim()
    torch.manual_seed(int(args.policy_seed))
    policy = arm_a.Policy(dim, HIDDEN)
    loaded = None
    if args.load_policy:
        path = pathlib.Path(args.load_policy)
        if not path.is_file():
            raise ForkError(f"--load-policy not found: {path}")
        policy.load_state_dict(torch.load(str(path), map_location="cpu"))
        loaded = {"path": str(path), "sha256": sha256_file(path)}
        log(f"loaded policy {path} (sha256 {loaded['sha256'][:16]}…)")
    opt = torch.optim.Adam(policy.parameters(), lr=float(args.lr))
    baseline = [0.0]
    stats: dict[str, Any] = {"updates": 0, "loss_last": None,
                             "baseline_last": 0.0, "grad_norm_last": None}
    training = not args.eval_only
    # ``--learner repair`` / ``--learner terminal`` only: the decision-time
    # entropies of the episode being built.  Cleared at decision 0 and consumed by
    # ``learn``, so it never holds more than one episode's graph.  Empty (and
    # unused) under ``frozen``.
    entropies: list[Any] = []

    def decide(state: dict[str, Any], hazards: Any,
               decision: int) -> tuple[int, Any]:
        feats, _detail = arm_a.build_features(state=state, hazards=hazards,
                                              decision_index=decision)
        logits = policy(torch.from_numpy(feats).unsqueeze(0))[0]
        dist = torch.distributions.Categorical(logits=logits)
        cand = int(dist.sample())
        logp = dist.log_prob(torch.tensor(cand))
        if learner in ("repair", "terminal"):
            if decision == 0:
                entropies.clear()
            if training:
                entropies.append(dist.entropy())
        return cand, logp

    def learn_frozen(logps: list[Any], ret: float, decisions: int,
                     episode: int, rewards: list[float]) -> None:
        # ---- verbatim from tools/rl/v431_arm_a.py:290-302 (frozen §3.2) ----
        adv = (ret - baseline[0]) / float(max(int(decisions), 1))
        baseline[0] = ret if episode == 0 else BASELINE_DECAY * baseline[0] \
            + (1.0 - BASELINE_DECAY) * ret
        loss = -(torch.stack(logps).mean() * adv)
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), CLIP)
        opt.step()
        # ---- end of the frozen block --------------------------------------
        stats["updates"] += 1
        stats["loss_last"] = float(loss.detach())
        stats["baseline_last"] = float(baseline[0])
        stats["grad_norm_last"] = float(norm)

    def learn_repair(logps: list[Any], ret: float, decisions: int,
                     episode: int, rewards: list[float]) -> None:
        """v4.3.3 REPAIR-001 §2, literally: returns-to-go, standardise, entropy.

        The EMA baseline of §3.2 is **removed** (``baseline`` stays 0 and is
        never read); returns-to-go plus per-episode standardisation are the
        baseline instead, exactly as §2's table says.
        """

        n = len(logps)
        if n != len(rewards):
            raise ForkError(f"repair: {n} log-probs but {len(rewards)} rewards")
        if len(entropies) != n:
            raise ForkError(f"repair: {n} log-probs but {len(entropies)} entropies")
        # r_t: 1 per surviving decision, 0 on the death decision.
        g = returns_to_go(rewards)                          # §2, gamma = 0.99
        norm = normalise_returns(g)                         # §2, unbiased std
        mean_g, std_g = float(norm["mean"]), float(norm["std"])
        gnorm = torch.tensor(norm["normed"], dtype=torch.float32)
        logp_t = torch.stack(logps)
        entropy_t = torch.stack(list(entropies))
        entropies.clear()
        h_mean = entropy_t.mean()
        loss = -(logp_t * gnorm).mean() - ENTROPY_BETA * h_mean
        opt.zero_grad()
        loss.backward()
        norm_clip = torch.nn.utils.clip_grad_norm_(policy.parameters(), CLIP)
        opt.step()
        stats["updates"] += 1
        stats["loss_last"] = float(loss.detach())
        stats["policy_loss_last"] = float(-(logp_t * gnorm).mean().detach())
        stats["entropy_mean_last"] = float(h_mean.detach())
        stats["g_mean_last"] = mean_g
        stats["g_std_last"] = std_g
        stats["g_max_last"] = float(max(g))
        stats["decisions_last"] = int(n)
        stats["baseline_last"] = None            # no EMA baseline under §2
        stats["grad_norm_last"] = float(norm_clip)

    # ---- v4.4.0 TERM-001 §2: the terminal reward, and only that ------------
    # ``b`` is §2's allowed sliding baseline, used **only** when an episode's
    # std(G) < 1e-8 (which this reward makes exactly the failed episodes).  It is
    # read before the episode's own outcome is folded in, so it always describes
    # the episodes *before* the current one.
    ema_state = [float(TERM_EMA_INIT)]
    terminal_stats: dict[str, Any] = {
        "prereg": "Document/Update/Alpha/v4.4.0/PREREGISTRATION_TERM_001.md §2",
        "successes": 0, "failures": 0, "degenerate_episodes": 0,
        "episodes_standardised": 0,
        "degenerate_fraction": None,
        "s_degenerate_threshold": 0.10,
        "s_degenerate_threshold_source": "prereg §3.3 (S-degenerate: > 10% of the "
                                         "episodes) — reported, not decided, here",
        "ema_span": TERM_EMA_SPAN, "ema_alpha": TERM_EMA_ALPHA,
        "ema_init": TERM_EMA_INIT,
        "ema_b_last": float(TERM_EMA_INIT), "ema_b_min": float(TERM_EMA_INIT),
        "ema_b_max": float(TERM_EMA_INIT),
        "gnorm_abs_max": 0.0, "gnorm_b_used_min": None, "gnorm_b_used_max": None,
        "g_std_min": None, "g_std_max": None,
        "degenerate_used_ema": True,
    }

    def learn_terminal(logps: list[Any], ret: float, decisions: int,
                       episode: int, rewards: list[float]) -> None:
        """v4.4.0 TERM-001 §2: only the reward moves; the update is repair's.

        ``r_t = 0`` everywhere, ``r_T = 1`` iff the episode walked all ``decisions``
        decisions.  ``G_t = gamma^(T-t)`` on a success and ``0`` on a failure, so
        §2's note applies to exactly the failed episodes: their ``std(G)`` is 0 and
        per-episode standardisation would hand back a zero advantage, so they use
        the sliding success-rate baseline ``b`` instead.  Every use is counted.
        """

        n = len(logps)
        if n != len(rewards):
            raise ForkError(f"terminal: {n} log-probs but {len(rewards)} rewards")
        if len(entropies) != n:
            raise ForkError(
                f"terminal: {n} log-probs but {len(entropies)} entropies")
        term = terminal_rewards(rewards, int(decisions))     # §2's reward vector
        g = returns_to_go(term["rewards"])                   # §2, gamma = 0.99
        norm = normalise_returns(g)                          # §2, unbiased std
        std_g = float(norm["std"])
        degenerate = bool(std_g < TERM_DEGENERATE_STD)        # §2 note, per episode
        if degenerate:
            b_used = float(ema_state[0])
            normed = normalise_returns_ema(g, b_used)         # (G-b)/(b(1-b)+1e-8)
            terminal_stats["degenerate_episodes"] += 1
            terminal_stats["gnorm_b_used_min"] = (
                b_used if terminal_stats["gnorm_b_used_min"] is None
                else min(float(terminal_stats["gnorm_b_used_min"]), b_used))
            terminal_stats["gnorm_b_used_max"] = (
                b_used if terminal_stats["gnorm_b_used_max"] is None
                else max(float(terminal_stats["gnorm_b_used_max"]), b_used))
        else:
            b_used = None
            normed = norm                                    # (G-mean)/(std+1e-8)
            terminal_stats["episodes_standardised"] += 1
        gnorm = torch.tensor(normed["normed"], dtype=torch.float32)
        logp_t = torch.stack(logps)
        entropy_t = torch.stack(list(entropies))
        entropies.clear()
        h_mean = entropy_t.mean()
        loss = -(logp_t * gnorm).mean() - ENTROPY_BETA * h_mean
        opt.zero_grad()
        loss.backward()
        norm_clip = torch.nn.utils.clip_grad_norm_(policy.parameters(), CLIP)
        opt.step()
        # ---- bookkeeping (the reward/advantage above is §2's, nothing else) --
        ema_state[0] = ema_baseline(ema_state[0], term["success"])
        terminal_stats["successes"] += int(term["success"])
        terminal_stats["failures"] += int(not term["success"])
        done = terminal_stats["successes"] + terminal_stats["failures"]
        terminal_stats["degenerate_fraction"] = (
            round(terminal_stats["degenerate_episodes"] / done, 6) if done else None)
        terminal_stats["ema_b_last"] = float(ema_state[0])
        terminal_stats["ema_b_min"] = min(float(terminal_stats["ema_b_min"]),
                                          float(ema_state[0]))
        terminal_stats["ema_b_max"] = max(float(terminal_stats["ema_b_max"]),
                                          float(ema_state[0]))
        terminal_stats["gnorm_abs_max"] = max(
            float(terminal_stats["gnorm_abs_max"]),
            max(abs(float(x)) for x in normed["normed"]))
        terminal_stats["g_std_min"] = (
            std_g if terminal_stats["g_std_min"] is None
            else min(float(terminal_stats["g_std_min"]), std_g))
        terminal_stats["g_std_max"] = (
            std_g if terminal_stats["g_std_max"] is None
            else max(float(terminal_stats["g_std_max"]), std_g))
        stats["updates"] += 1
        stats["loss_last"] = float(loss.detach())
        stats["policy_loss_last"] = float(-(logp_t * gnorm).mean().detach())
        stats["entropy_mean_last"] = float(h_mean.detach())
        stats["g_mean_last"] = float(normed.get("mean") or 0.0)
        stats["g_std_last"] = std_g
        stats["g_max_last"] = float(max(g))
        stats["decisions_last"] = int(n)
        stats["baseline_last"] = None            # no EMA reward baseline under §2
        stats["grad_norm_last"] = float(norm_clip)
        stats["degenerate_last"] = degenerate
        stats["normalisation_last"] = ("ema_baseline" if degenerate
                                       else "episode_std")
        stats["b_last"] = b_used
        stats["success_last"] = bool(term["success"])

    if learner == "terminal":
        learn = learn_terminal
    elif learner == "repair":
        learn = learn_repair
    else:
        learn = learn_frozen
    if learner == "terminal":
        stats["terminal"] = terminal_stats

    return {"kind": mode, "decide": decide,
            "learn": learn if training else None, "policy": policy,
            "optimizer": opt, "stats": stats, "loaded": loaded,
            "feature_dim": dim, "baseline": baseline,
            "learner": learner, "learner_config": learner_config(learner),
            "terminal_stats": terminal_stats,
            # the live per-episode entropy buffer (repair/terminal only; empty and
            # unused under frozen), exposed so it can be inspected/unit-tested
            "entropies": entropies,
            "arm_a_module": str(REPO / "tools" / "rl" / "v431_arm_a.py")}


# --------------------------------------------------------------------------- #
# run level
# --------------------------------------------------------------------------- #
def assert_windows(seeds: Sequence[int], *, mode: str) -> tuple[int, ...]:
    from touhou_rl.v420 import contracts as C

    out = tuple(int(seed) for seed in seeds)
    if not out:
        raise ForkError("no windows given (--seeds)")
    if mode == "fidelity":
        if out != (R24_SEED,):
            raise ForkError(
                f"--mode fidelity can only gate seed {R24_SEED}: that is the only "
                f"window R24 recorded first_death_offset for (§2.4)")
        return out
    if len(set(out)) != len(out):
        raise ForkError(f"duplicate windows in {list(out)}")
    if len(out) > MAX_PARENTS:
        raise ForkError(
            f"{len(out)} windows exceeds the {MAX_PARENTS}-parent cap; prereg §3.1 "
            f"has four train windows")
    for seed in out:
        if seed not in ALL_WINDOWS:
            raise ForkError(
                f"seed {seed} is not one of the eight frozen FORK-001 windows "
                f"{list(ALL_WINDOWS)} (prereg §3.1: R28's qualified windows, never "
                f"re-sampled)")
        C.assert_seed_allowed(seed, "train")
    if mode == "train":
        bad = [seed for seed in out if seed not in TRAIN_WINDOWS]
        if bad:
            raise ForkError(
                f"--mode train refuses dev windows {bad}: prereg §4.4 forbids using "
                f"a dev window for any training, early stopping or model selection")
    return out


def _check_engine(path: str) -> dict[str, Any]:
    from touhou_rl.v400.teacher.engine import check_engine_binary

    gate = dict(check_engine_binary(path, expected=ENGINE_SHA256))
    if not gate["match"]:
        raise ForkError(f"engine sha256 mismatch: {gate}")
    return gate


def _deviations(args: argparse.Namespace) -> list[str]:
    out: list[str] = []
    if abs(float(args.lr) - LR) > 1e-12:
        out.append(f"--lr {args.lr:g} overrides §3.2's frozen Adam lr {LR:g}")
    if int(args.decisions) != DEFAULT_DECISIONS:
        out.append(f"--decisions {args.decisions} overrides the frozen 300-decision "
                   f"segment")
    if args.mode == "eval" and not args.load_policy:
        out.append("eval without --load-policy: a freshly initialised policy is "
                   "evaluated (control condition, not arm A-v2)")
    return out


def summarise(records: Sequence[dict[str, Any]], *, mode: str,
              windows: Sequence[int], policy_seed: int, decisions: int,
              episodes_requested: int, wall_s: float, gate: dict[str, Any],
              extra: dict[str, Any]) -> dict[str, Any]:
    good = [row for row in records if not row.get("invalid")]
    bad = [row for row in records if row.get("invalid")]
    returns = [float(row["return_decisions"]) for row in good]
    walls = [float(row["wall_s"] or 0.0) for row in good]
    frames = [float(row.get("frames") or 0) for row in good]
    per_window: dict[str, Any] = {}
    for window in windows:
        rows = [row for row in good if int(row["window"]) == int(window)]
        per_window[str(window)] = {
            "n": len(rows),
            "split": "train" if window in TRAIN_WINDOWS else "dev",
            "return": quantiles([float(row["return_decisions"]) for row in rows]),
            "survived": sum(1 for row in rows if row["survived"]),
            "mean_wall_s": (round(statistics.fmean(
                [float(row["wall_s"] or 0.0) for row in rows]), 4) if rows else None)}
    third = max(len(good) // 3, 1)
    first = [float(row["return_decisions"]) for row in good[:third]]
    last = [float(row["return_decisions"]) for row in good[-third:]]
    per_constant: dict[str, Any] | None = None
    cands = sorted({int(row["constant_cand"]) for row in good
                    if row.get("constant_cand") is not None})
    if cands:
        per_constant = {}
        for cand in cands:
            rows = [row for row in good if row.get("constant_cand") == cand]
            per_constant[str(cand)] = {
                "n": len(rows),
                "mean_return": round(statistics.fmean(
                    [float(row["return_decisions"]) for row in rows]), 4),
                "offsets": sorted({int(row["first_death_offset"]) for row in rows
                                   if row["first_death_offset"] is not None}),
                "by_window": {str(row["window"]): float(row["return_decisions"])
                              for row in rows}}
    summary: dict[str, Any] = {
        "schema": SCHEMA_RUN, "mode": mode,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "windows": list(windows),
        "window_split": {str(window): ("train" if window in TRAIN_WINDOWS else "dev")
                         for window in windows},
        "policy_seed": int(policy_seed), "decisions_cap": int(decisions),
        "decision_frames": DECISION_FRAMES,
        "episodes_requested": int(episodes_requested),
        "episodes_valid": len(good), "episodes_invalid": len(bad),
        "invalid_errors": [row.get("error") for row in bad][:20],
        "survived": sum(1 for row in good if row["survived"]),
        "survived_rate": (round(sum(1 for row in good if row["survived"]) / len(good), 4)
                          if good else None),
        "return_decisions": quantiles(returns),
        "mean_wall_s": round(statistics.fmean(walls), 4) if walls else None,
        "mean_frames": round(statistics.fmean(frames), 2) if frames else None,
        "total_episode_wall_s": round(sum(walls), 3),
        "run_wall_s": round(wall_s, 3),
        "per_window": per_window,
        "per_constant": per_constant,
        "trend": {"first_third_mean": (round(statistics.fmean(first), 3)
                                       if first else None),
                  "last_third_mean": (round(statistics.fmean(last), 3)
                                      if last else None),
                  "n_per_third": third},
        "gate": {"all_pass": gate.get("all_pass"), "error": gate.get("error"),
                 "wall_s": gate.get("wall_s"),
                 "assertions": {name: info.get("passed") for name, info
                                in (gate.get("assertions") or {}).items()},
                 "prefix_checks": (gate.get("prefix") or {}).get("hash_checks"),
                 "prefix_mismatches": (gate.get("prefix") or {}).get("hash_mismatches"),
                 "r24_matched": ((gate.get("assertions") or {}).get(
                     "4_r24_18_constants") or {}).get("matched"),
                 "park_reply": (gate.get("raw") or {}).get("PARK")},
    }
    summary.update(extra)
    return summary


def _log_gate(gate: dict[str, Any]) -> None:
    for name in ASSERTION_NAMES:
        info = (gate.get("assertions") or {}).get(name) or {}
        log(f"§2 {name}: passed={info.get('passed')}")
    table = gate.get("r24_table") or []
    if table:
        log("§2.4 offsets: " + " ".join(
            f"c{row['cand']}={row['shadow_offset']}{'ok' if row['match'] else 'BAD'}"
            for row in table))


def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v4.3.2 FORK-001 runner: one parked shadow parent per window, "
                    "every episode a forked child")
    parser.add_argument("--mode", default="fidelity",
                        choices=("fidelity", "train", "eval", "cfair", "constant"))
    parser.add_argument("--seeds", default="",
                        help="comma list of windows; fidelity defaults to 12")
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--decisions", type=int, default=DEFAULT_DECISIONS)
    parser.add_argument("--out", default="",
                        help="JSONL for episode records (fidelity: the JSON report)")
    parser.add_argument("--ckpt", default="", help="save the trained policy here")
    parser.add_argument("--load-policy", default="", help="load a state_dict first")
    parser.add_argument("--deterministic-constant", type=int, default=None,
                        help="candidate 0..17 for --mode constant")
    parser.add_argument("--sweep-constants", action="store_true",
                        help="--mode constant: run all 18 candidates once per window "
                             "in ONE parked session (prereg §3.3's 18 x 1) instead of "
                             "18 processes each paying its own gate and prefix")
    parser.add_argument("--lr", type=float, default=LR,
                        help=f"Adam lr (prereg §3.2 freezes {LR:g})")
    parser.add_argument("--learner", default="frozen", choices=LEARNERS,
                        help="update rule for --mode train/eval.  'frozen' (default) "
                             "is v4.3.2's verbatim REINFORCE block and reproduces its "
                             "episode records bit for bit; 'repair' is v4.3.3 "
                             "REPAIR-001 §2 (returns-to-go gamma=0.99, per-episode "
                             "standardisation, entropy beta=0.01, no EMA baseline); "
                             "'terminal' is v4.4.0 TERM-001 §2 (repair's update with "
                             "the reward replaced: r_t=0 everywhere, r_T=1 iff all "
                             "300 decisions were walked)")
    parser.add_argument("--eval-only", action="store_true",
                        help="run episodes without updating")
    parser.add_argument("--engine", default=ENGINE_DEFAULT)
    parser.add_argument("--data-source", default=DATA_SOURCE_DEFAULT)
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    if args.mode != "train":
        args.eval_only = True
    if args.mode == "constant":
        if args.sweep_constants:
            if args.deterministic_constant is not None:
                raise SystemExit("--sweep-constants runs all 18 candidates; drop "
                                 "--deterministic-constant")
            if int(args.episodes) != 1:
                raise SystemExit("--sweep-constants is exactly one episode per "
                                 "(candidate, window); use --episodes 1")
        else:
            if args.deterministic_constant is None:
                raise SystemExit("--mode constant needs --deterministic-constant "
                                 "<cand> (or --sweep-constants)")
            if not 0 <= int(args.deterministic_constant) < N_CAND:
                raise SystemExit(f"--deterministic-constant must be 0..{N_CAND - 1}")
    elif args.sweep_constants:
        raise SystemExit("--sweep-constants only applies to --mode constant")

    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)

    work = pathlib.Path(args.work_dir)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.tag or f"{args.mode}-{stamp}"
    run_dir = work / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    _LOG_FH = (run_dir / "run.log").open("a", encoding="utf-8")

    seeds = ([int(part) for part in args.seeds.split(",") if part.strip()]
             if args.seeds.strip()
             else ([R24_SEED] if args.mode == "fidelity" else list(TRAIN_WINDOWS)))
    out_path = pathlib.Path(args.out) if args.out else (
        run_dir / ("fidelity.json" if args.mode == "fidelity" else f"{args.mode}.jsonl"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    log(f"mode={args.mode} seeds={seeds} policy_seed={args.policy_seed} "
        f"learner={args.learner} episodes={args.episodes} "
        f"decisions={args.decisions} out={out_path}")
    log(f"engine={args.engine} data_source={args.data_source} run_dir={run_dir}")

    started = time.perf_counter()
    windows = assert_windows(seeds, mode=args.mode)
    engine_gate = _check_engine(args.engine)
    log(f"engine sha256={engine_gate['sha256']} match={engine_gate['match']} "
        f"git_head={git_head()}")

    # ---- data dirs: the gate and window 0 share one; each other window its own
    data_root = work / "data" / tag
    data_root.mkdir(parents=True, exist_ok=True)
    data_dirs = {window: data_root / f"w{index}"
                 for index, window in enumerate(windows)}
    gate_dir = data_dirs[windows[0]]

    # ---- prereg §2 gate: a failure voids the run (no episode is produced)
    data_info = build_private_data_dir(gate_dir, pathlib.Path(args.data_source))
    log(f"gate data dir {gate_dir}: cfg muted={data_info['cfg']['muted_four_zero']} "
        f"sha256={data_info['cfg']['sha256'][:16]}…")
    gate = run_gate(args, data_dir=gate_dir, log_dir=run_dir)
    gate["data"] = data_info
    gate["deviation_log"] = _deviations(args)
    _write_json(run_dir / "gate.json", gate)
    _log_gate(gate)
    log(f"gate all_pass={gate['all_pass']} wall={gate['wall_s']}s error={gate['error']}")

    if args.mode == "fidelity":
        gate["mode"] = "fidelity"
        gate["run_wall_s"] = round(time.perf_counter() - started, 3)
        _write_json(out_path, gate)
        _write_json(run_dir / "fidelity.json", gate)
        table = gate.get("r24_table") or []
        log(f"§2.4 table: {sum(1 for row in table if row['match'])}/18 match; "
            f"deviations={gate['deviation_log']}")
        log(f"FIDELITY {'PASS' if gate['all_pass'] else 'FAIL'} "
            f"wall={gate['run_wall_s']}s -> {out_path}")
        return 0 if gate["all_pass"] else 2

    if not gate["all_pass"]:
        void = {"schema": SCHEMA_RUN, "mode": args.mode, "aborted": True,
                "reason": "prereg §2 fidelity gate failed",
                "gate_error": gate["error"],
                "gate_assertions": {name: info.get("passed") for name, info
                                    in (gate.get("assertions") or {}).items()},
                "windows": list(windows), "engine": engine_gate,
                "run_wall_s": round(time.perf_counter() - started, 3)}
        _write_json(run_dir / "summary.json", void)
        log("RUN VOID: prereg §2 gate failed; no arm result was produced")
        return 2

    # ---- episodes -------------------------------------------------------
    # schedule = list of (episode index, window, constant cand or None).  Episodes
    # rotate over the windows; §3.3's constant sweep is 18 cands x 1 per window.
    if args.mode == "constant" and args.sweep_constants:
        schedule: list[tuple[int, int, int | None]] = [
            (episode, windows[episode % len(windows)], cand)
            for episode, cand in enumerate(
                cand for cand in range(N_CAND) for _ in windows)]
    else:
        schedule = [(episode, windows[episode % len(windows)],
                     int(args.deterministic_constant)
                     if args.mode == "constant" else None)
                    for episode in range(int(args.episodes))]
    arm = make_arm(args)
    records: list[dict[str, Any]] = []
    if out_path.exists():
        out_path.unlink()             # one run per file: never append to an old one
    parents: dict[int, ForkParent] = {}
    aborted: str | None = None
    try:
        for index, window in enumerate(windows):
            info = build_private_data_dir(data_dirs[window],
                                          pathlib.Path(args.data_source))
            parent = ForkParent(slot=index, window=window, engine=args.engine,
                                data_dir=data_dirs[window], log_dir=run_dir)
            parent.start()
            parents[window] = parent
            hello = parent.hello()
            if fields(hello).get("role") != "shadow":
                raise FidelityError(f"window {window}: HELLO role != shadow: {hello!r}")
            log(f"window {window}: parent up pid={parent.pid} "
                f"cfg_muted={info['cfg']['muted_four_zero']}")
            drv = load_module("v431_dense_driver",
                              REPO / "tools" / "rl" / "v431_dense_driver.py")
            masks, hashes, _meta = drv.build_masks(window, TARGET_FRAME)
            prefix = parent.walk_prefix(masks, hashes, window)   # §2.3, per parent
            log(f"window {window}: prefix {prefix['hash_checks']} checkpoints, "
                f"{prefix['hash_mismatches']} mismatches, final frame "
                f"{prefix['final_frame']}, {prefix['wall_s']}s")
            park = parent.park()                                 # §2.5, per parent
            log(f"window {window}: PARK -> {park}")
            if fields(park).get("frame") != str(PREFIX_FRAMES):
                raise FidelityError(
                    f"window {window}: PARK frame {fields(park).get('frame')} != "
                    f"{PREFIX_FRAMES}")
            if fields(parent.debug()).get("threads") != "1":     # §2.2, per parent
                raise FidelityError(f"window {window}: DEBUG threads != 1 after PARK")

        for episode, window, cand in schedule:
            parent = parents[window]
            if cand is not None and arm.get("set_constant") is not None:
                arm["set_constant"](cand)
            record = run_episode(
                parent, mode=args.mode, episode=episode,
                policy_seed=args.policy_seed, decisions=int(args.decisions),
                decide=arm["decide"], learn=arm["learn"],
                constant_cand=cand)
            record["arm_kind"] = arm["kind"]
            records.append(record)
            _write_jsonl(out_path, record)
            if record["invalid"]:
                log(f"ep {episode:4d} window {window}: INVALID {record['error']}")
                if not parent.alive():
                    aborted = (f"window {window}: the parent process died after "
                               f"episode {episode}; its parked template is gone")
                    log(f"ABORT: {aborted}")
                    break
                continue
            if episode % 10 == 0 or episode == len(schedule) - 1:
                stats = arm.get("stats") or {}
                log(f"ep {episode:4d} window {window} "
                    f"cand={record.get('constant_cand')}: "
                    f"ret={record['return_decisions']:.0f} "
                    f"survived={record['survived']} frames={record['frames']} "
                    f"wall={record['wall_s']}s baseline={stats.get('baseline_last')}")
    except FidelityError as exc:
        aborted = f"{type(exc).__name__}: {exc}"
        log(f"RUN VOID: {aborted}")
    finally:
        for window, parent in parents.items():
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass

    extra: dict[str, Any] = {
        "engine": engine_gate,
        "data": {"gate_dir": str(gate_dir),
                 "cfg_sha256": data_info["cfg"]["sha256"]},
        "arm": {"kind": arm["kind"], "class": type(arm.get("policy")).__name__,
                "lr": float(args.lr), "hidden": HIDDEN,
                "feature_dim": arm.get("feature_dim"),
                "arm_a_module": arm.get("arm_a_module"),
                "loaded_policy": arm.get("loaded"),
                "init_seed": int(args.policy_seed),
                "updates": (arm.get("stats") or {}).get("updates"),
                "baseline_last": (arm.get("stats") or {}).get("baseline_last"),
                "learner": arm.get("learner"),
                "learner_flag": arm.get("learner_flag"),
                "learner_config": arm.get("learner_config"),
                "rng": arm.get("rng")},
        "parents": {str(window): {"pid": parent.pid,
                                  "commands": parent.commands,
                                  "child_commands": parent.child_commands,
                                  "wire_s": round(parent.wire_s, 3)}
                    for window, parent in parents.items()},
        "aborted": aborted,
        "out": str(out_path),
        "git_head": git_head(),
        "deviations": _deviations(args),
    }
    if args.learner == "terminal":
        # v4.4.0 only: the live reward/normalisation counters (§2's note).  Gated so
        # the frozen and repair summaries keep exactly their pre-v4.4.0 shape.
        extra["arm"]["terminal"] = dict(arm.get("terminal_stats") or {})
    summary = summarise(records, mode=args.mode, windows=windows,
                        policy_seed=args.policy_seed, decisions=int(args.decisions),
                        episodes_requested=len(schedule),
                        wall_s=time.perf_counter() - started, gate=gate,
                        extra=extra)
    _write_json(run_dir / "summary.json", summary)

    if args.ckpt and arm.get("policy") is not None:
        import torch

        ckpt = pathlib.Path(args.ckpt)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(arm["policy"].state_dict(), str(ckpt))
        log(f"saved policy -> {ckpt} sha256={sha256_file(ckpt)[:16]}…")

    ret_q = summary["return_decisions"]
    log(f"DONE mode={args.mode} requested={summary['episodes_requested']} "
        f"valid={summary['episodes_valid']} invalid={summary['episodes_invalid']} "
        f"survived={summary['survived']} mean_return={ret_q['mean']} "
        f"median={ret_q['median']} q1={ret_q['q1']} q3={ret_q['q3']}")
    log(f"cost: run_wall={summary['run_wall_s']}s "
        f"mean_episode={summary['mean_wall_s']}s mean_frames={summary['mean_frames']} "
        f"gate_wall={gate['wall_s']}s")
    log(f"summary -> {run_dir / 'summary.json'}")
    if aborted:
        return 3
    return 0 if summary["episodes_invalid"] == 0 else 4


if __name__ == "__main__":
    sys.exit(main())
