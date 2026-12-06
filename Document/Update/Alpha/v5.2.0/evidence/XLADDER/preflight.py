#!/usr/bin/env python3
"""v5.2.0 XLADDER-001 preflight: environment, hashes and frozen constants.

Read-only.  Runs before any engine start so the round's arithmetic is pinned:

* the two runner-side files (``v432_fork_arm.py`` unchanged; ``v450_cf_label.py``
  with the one new ``--decisions`` switch) and their before/after sha256;
* the engine binary sha256 (checked against the frozen FORK-001 value);
* the frozen constants that must not move (``DEFAULT_DECISIONS`` = 300, prefix
  8663, target frame 8664, 18 candidates, 2 frames/decision);
* a process snapshot taken *before* the round starts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
WORK = REPO / ".tmp_v520_x"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ENGINE_DEFAULT = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
DATA_SOURCE_DEFAULT = "/root/v400-data/game"
ENGINE_SHA256 = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_or_none(path: pathlib.Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "exists": False, "sha256": None}
    return {"path": str(path), "exists": True,
            "sha256": sha256_file(path), "bytes": path.stat().st_size}


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def my_engine_processes() -> dict:
    """Count ``th08-modern`` processes whose ``--data-dir`` is inside this round."""

    try:
        out = subprocess.run(["pgrep", "-af", "th08-modern"], capture_output=True,
                             text=True, timeout=20)
    except Exception as exc:                                          # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    mine = [line for line in lines if "--data-dir" in line
            and ".tmp_v520_x" in line]
    return {"total": len(lines), "mine": len(mine), "mine_lines": mine,
            "match_rule": "pgrep -af th08-modern | grep -F --data-dir .../.tmp_v520_x"}


def main() -> int:
    from touhou_rl.v400.teacher.engine import check_engine_binary

    import numpy
    import torch

    WORK.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "schema": "v520-xpreflight/1",
        "producer": ".tmp_v520_x/py/preflight.py",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v5.2.0/PREREGISTRATION_XLADDER_001.md",
        "repo": str(REPO),
        "launch_env": {key: os.environ.get(key) for key in
                       ("SDL_AUDIODRIVER", "DISPLAY", "WAYLAND_DISPLAY")},
        "python": {"executable": sys.executable, "version": sys.version.split()[0],
                   "torch": torch.__version__, "numpy": numpy.__version__},
        "files": {
            "v432_fork_arm": sha_or_none(REPO / "tools/rl/v432_fork_arm.py"),
            "v432_fork_arm_before_copy": sha_or_none(
                WORK / "tools_before/v432_fork_arm.py"),
            "v450_cf_label": sha_or_none(REPO / "tools/rl/v450_cf_label.py"),
            "v450_cf_label_before_copy": sha_or_none(
                WORK / "before_run/v450_cf_label.py"),
        },
        "engine": dict(check_engine_binary(ENGINE_DEFAULT, expected=ENGINE_SHA256)),
        "engine_expected_sha256": ENGINE_SHA256,
        "data_source": DATA_SOURCE_DEFAULT,
        "data_source_is_dir": pathlib.Path(DATA_SOURCE_DEFAULT).is_dir(),
        "git_head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   capture_output=True, text=True,
                                   timeout=20).stdout.strip() or None,
    }

    m432 = load_module("v432_probe", REPO / "tools/rl/v432_fork_arm.py")
    m450 = load_module("v450_probe", REPO / "tools/rl/v450_cf_label.py")
    payload["frozen_constants"] = {
        "v432_DEFAULT_DECISIONS": int(m432.DEFAULT_DECISIONS),
        "v432_DEFAULT_DECISIONS_expected": 300,
        "v432_PREFIX_FRAMES": int(m432.PREFIX_FRAMES),
        "v432_TARGET_FRAME": int(m432.TARGET_FRAME),
        "v432_CHECKPOINTS_IN_PREFIX": int(m432.CHECKPOINTS_IN_PREFIX),
        "v432_N_CAND": int(m432.N_CAND),
        "v432_DECISION_FRAMES": int(m432.DECISION_FRAMES),
        "v432_HIDDEN": int(m432.HIDDEN),
        "v432_DEV_WINDOWS": list(m432.DEV_WINDOWS),
        "v450_DECISIONS": int(m450.DECISIONS),
        "v450_DECISIONS_expected": 300,
        "v450_TEMPERATURE": float(m450.TEMPERATURE),
        "v450_has_decisions_switch": "--decisions" in
        __import__("inspect").getsource(m450.main),
        "v450_has_decisions_switch_expected": True,
    }
    payload["round"] = {
        "arms": {"T": "--learner terminal --mode eval (v432 runner; the policy's "
                      "own Categorical sampling, exactly as the v4.4.0 dev eval)",
                 "S": "v450_cf_label.py --mode eval --mode-kind "
                      "{stochastic,greedy} (the v4.5.0 eval subcommand)"},
        "budget_decisions": 600,
        "budget_frames": 1200,
        "episodes_per_seed": 1200,
        "episodes_per_cell": 300,
        "policy_seeds": [0, 1, 2],
        "windows": [11, 12, 17, 18],
        "start_frame": 8663,
        "training_episodes": 0,
    }
    payload["processes_before"] = my_engine_processes()

    out = WORK / "preflight.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps(payload["frozen_constants"], indent=1))
    print("file hashes:", json.dumps({k: (v.get("sha256") or "")[:16]
                                      for k, v in payload["files"].items()}))
    print("engine match:", payload["engine"].get("match"),
          "| processes:", payload["processes_before"])
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
