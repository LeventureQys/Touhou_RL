#!/usr/bin/env python3
"""v5.5.0 THRESH-001 preflight — records the artefacts' identity **before** any
result exists.  No engine, no episode.

    /root/v400-venv/bin/python .tmp_v550_th/preflight.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import platform
import subprocess
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v550_th"
OUT = WORK / "preflight.json"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
BEFORE = WORK / "before_run" / "v432_fork_arm.py"
ENGINE = pathlib.Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern")
PREREG = REPO / "Document" / "Update" / "Alpha" / "v5.5.0" / \
    "PREREGISTRATION_THRESH_001.md"
BEFORE_SHA = "ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b"
ENGINE_SHA = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"


def sha(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> int:
    runner = load("v432_fork_arm", RUNNER)
    ab_path = WORK / "ab_compare.json"
    ab = json.loads(ab_path.read_text()) if ab_path.is_file() else None
    payload = {
        "schema": "v550-thresh-preflight/1",
        "prereg": {"path": str(PREREG), "exists": PREREG.is_file(),
                   "sha256": sha(PREREG) if PREREG.is_file() else None},
        "runner": {
            "path": str(RUNNER),
            "sha256": sha(RUNNER),
            "sha256_before_this_round": BEFORE_SHA,
            "before_copy": str(BEFORE),
            "before_copy_exists": BEFORE.is_file(),
            "before_copy_sha256": sha(BEFORE) if BEFORE.is_file() else None,
            "before_copy_matches_before_sha": (BEFORE.is_file()
                                               and sha(BEFORE) == BEFORE_SHA),
            "modified_this_round": sha(RUNNER) != BEFORE_SHA,
            "change": "adds --learner thresh; the default stays frozen",
            "learners": list(runner.LEARNERS),
            "thresh_constants": {
                "marks": list(runner.THRESH_MARKS),
                "reward_per_mark": runner.THRESH_REWARD,
                "min_decisions": runner.THRESH_MIN_DECISIONS,
                "ema_span": runner.THRESH_EMA_SPAN,
                "ema_alpha": runner.THRESH_EMA_ALPHA,
                "ema_init": runner.THRESH_EMA_INIT,
                "degenerate_std": runner.THRESH_DEGENERATE_STD,
                "sparse_threshold": runner.THRESH_SPARSE_THRESHOLD,
                "gamma": runner.GAMMA, "entropy_beta": runner.ENTROPY_BETA,
                "lr": runner.LR, "clip": runner.CLIP,
                "gnorm_eps": runner.GNORM_EPS,
                "gnorm_std_unbiased": runner.GNORM_STD_UNBIASED},
        },
        "ab": ({"path": str(ab_path), "sha256": sha(ab_path),
                "verdict": ab.get("verdict"),
                "per_learner": {k: v["records"]["identical_count_string"]
                                for k, v in (ab.get("pairs") or {}).items()},
                "before_sha_matches": ab.get("runner_before_sha256_matches_expected")}
               if ab else None),
        "engine": {"path": str(ENGINE), "exists": ENGINE.is_file(),
                   "sha256": sha(ENGINE) if ENGINE.is_file() else None,
                   "expected": ENGINE_SHA,
                   "matches": ENGINE.is_file() and sha(ENGINE) == ENGINE_SHA},
        "python": {"executable": sys.executable, "version": platform.python_version(),
                   "torch": _version("torch"), "numpy": _version("numpy")},
        "git_head": _git_head(),
        "audio": {"SDL_AUDIODRIVER": "dummy (set by exec.sh and by the runner)",
                  "DISPLAY": None, "WAYLAND_DISPLAY": None,
                  "cfg_rule": "tools/rl/v400_make_cfg.py --out then --inspect in "
                              "build_private_data_dir, before every engine start; "
                              "fail-closed on any non-zero field"},
        "design": {"decisions": 600, "decision_frames": 2,
                   "train_windows": [13, 14, 15, 16],
                   "dev_windows": [11, 12, 17, 18],
                   "train_episodes_per_policy_seed": 4000,
                   "dev_episodes_per_policy_seed": 1200,
                   "policy_seeds": [0, 1, 2]},
    }
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("runner", "ab", "engine", "python")},
                     indent=1, ensure_ascii=False)[:2400])
    print(f"-> {OUT}")
    return 0 if (payload["engine"]["matches"]
                 and payload["runner"]["before_copy_matches_before_sha"]) else 3


def _version(name: str):
    try:
        module = __import__(name)
        return getattr(module, "__version__", None)
    except Exception:                                                 # noqa: BLE001
        return None


def _git_head():
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except Exception:                                                 # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
