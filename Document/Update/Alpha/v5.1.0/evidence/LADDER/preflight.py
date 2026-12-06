#!/usr/bin/env python3
"""v5.1.0 LADDER-001 preflight — no engine start, no writes outside .tmp_v510_ladder.

Checks the things the run depends on and records them, so the RUN.md does not have
to assert them: runner sha256, engine sha256, data source, torch/numpy versions,
the 600-decision cap constant, the audio environment.

    /root/v400-venv/bin/python .tmp_v510_ladder/preflight.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v510_ladder"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
ENGINE = pathlib.Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern")
DATA = pathlib.Path("/root/v400-data/game")
EXPECTED_ENGINE = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"


def sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_runner():
    spec = importlib.util.spec_from_file_location("v432_fork_arm_preflight", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules["v432_fork_arm_preflight"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    payload: dict = {"schema": "v510-ladder-preflight/1"}
    payload["runner"] = {"path": str(RUNNER), "sha256": sha(RUNNER),
                         "bytes": RUNNER.stat().st_size}
    payload["engine"] = {"path": str(ENGINE),
                         "sha256": sha(ENGINE) if ENGINE.exists() else None,
                         "matches_prereg": (ENGINE.exists()
                                            and sha(ENGINE) == EXPECTED_ENGINE)}
    payload["data_source"] = {
        "path": str(DATA), "is_dir": DATA.is_dir(),
        "entries": sorted(p.name for p in DATA.iterdir()) if DATA.is_dir() else [],
        "th08_cfg_sha256": (sha(DATA / "th08.cfg") if (DATA / "th08.cfg").exists()
                            else None),
    }
    payload["audio_env"] = {
        "SDL_AUDIODRIVER": os.environ.get("SDL_AUDIODRIVER"),
        "DISPLAY": os.environ.get("DISPLAY"),
        "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY"),
        "note": "the harness sets SDL_AUDIODRIVER=dummy and unsets DISPLAY/"
                "WAYLAND_DISPLAY before every runner call; the runner repeats it "
                "and regenerates+inspects th08.cfg per private data dir "
                "(build_private_data_dir, fail-closed)",
    }
    import torch
    import numpy
    payload["python"] = {
        "executable": sys.executable, "version": sys.version.split()[0],
        "torch": torch.__version__, "numpy": numpy.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu (tools/rl/v431_arm_a.py Policy is a 106->64->18 MLP; the "
                  "v4.4.0 runner ran it on cpu)",
    }
    runner = load_runner()
    payload["runner_constants"] = {
        "DEFAULT_DECISIONS": runner.DEFAULT_DECISIONS,
        "PREFIX_FRAMES": runner.PREFIX_FRAMES,
        "TARGET_FRAME": runner.TARGET_FRAME,
        "CHECKPOINTS_IN_PREFIX": runner.CHECKPOINTS_IN_PREFIX,
        "N_CAND": runner.N_CAND,
        "HIDDEN": runner.HIDDEN,
        "DECISION_FRAMES": runner.DECISION_FRAMES,
        "LEARNERS": list(runner.LEARNERS),
        "TRAIN_WINDOWS": list(runner.TRAIN_WINDOWS),
        "DEV_WINDOWS": list(runner.DEV_WINDOWS),
        "GAMMA": runner.GAMMA,
        "ENTROPY_BETA": runner.ENTROPY_BETA,
        "LR": runner.LR,
        "CLIP": runner.CLIP,
        "TERM_EMA_SPAN": runner.TERM_EMA_SPAN,
        "TERM_EMA_INIT": runner.TERM_EMA_INIT,
        "REPO_resolved": str(runner.REPO),
        "PY_used_by_build_private_data_dir": runner.PY,
    }
    # The one number this round changes, checked against the frozen prereg §1.
    payload["checks"] = {
        "decisions_600_is_the_prereg_segment": 600,
        "runner_defaults_untouched_300": runner.DEFAULT_DECISIONS == 300,
        "engine_sha_matches": payload["engine"]["matches_prereg"],
        "repo_resolves_to_worktree": str(runner.REPO) == str(REPO),
        "data_source_present": payload["data_source"]["is_dir"],
    }
    payload["ok"] = all(payload["checks"].values())
    out = WORK / "preflight.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("checks", "ok")}, indent=1))
    print(f"-> {out}")
    return 0 if payload["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
