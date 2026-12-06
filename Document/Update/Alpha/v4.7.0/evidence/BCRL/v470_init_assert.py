#!/usr/bin/env python3
"""v4.7.0 BCRL-001 §2 — init-load assertions (``max|dparam| == 0``).

The single factor of v4.7.0 is the *initialisation*: RL seed ``k`` starts from
v4.5.0's supervision checkpoint ``.tmp_v450_cf/ckpt/seed<k>/round2.pt`` instead of
a random ``torch.manual_seed`` init (``PREREGISTRATION_BCRL_001.md`` §2).

This script adds the assertion the prereg requires **without touching the
runner**: it imports ``tools/rl/v432_fork_arm.py`` unmodified and calls its own
``make_arm()``, i.e. the exact code path ``--load-policy`` takes
(``torch.manual_seed(policy_seed)`` -> ``arm_a.Policy(106, 64)`` ->
``policy.load_state_dict(torch.load(...))``).  For every seed it records

  * the checkpoint's file sha256 (and whether it matches the sha256 that
    ``Document/Update/Alpha/v4.5.0/evidence/CF/train_index.json`` registered),
  * the ``state_dict`` key set, per-key shape and per-tensor sha256 **before**
    (fresh random init) and **after** the load, plus the checkpoint's own,
  * ``max|dparam|`` after-load vs checkpoint  -> **must be exactly 0.0**,
  * ``max|dparam|`` before -> after (sanity: the load really moved the weights),
  * ``learner_config("terminal")`` so the run can never be read against a
    different update rule / lr.

Fail-closed: a missing checkpoint, a shape mismatch, a key-set mismatch or a
non-zero ``max|dparam|`` makes the process exit non-zero (``S-init``).

Usage
-----
  python .tmp_v470_bcrl/v470_init_assert.py \
      --out .tmp_v470_bcrl/init_assertions.json \
      [--e2e-dir .tmp_v470_bcrl/e2e_init]   # optional episode-0 end-to-end checkpoints

``--e2e-dir`` looks for ``ep0_seed<k>.pt`` (written by a real
``v432_fork_arm.py --mode eval --episodes 0 --ckpt ... --load-policy ...`` run)
and asserts that those state_dicts are *also* bit-identical to the source
checkpoint — the end-to-end version of the same assertion.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch                                                          # noqa: E402

RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
ARM_A = REPO / "tools" / "rl" / "v431_arm_a.py"
INDEX = (REPO / "Document" / "Update" / "Alpha" / "v4.5.0" / "evidence"
         / "CF" / "train_index.json")
CKPT_DIR = REPO / ".tmp_v450_cf" / "ckpt"

SEEDS = (0, 1, 2)


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: Any) -> str:
    """sha256 of the tensor's raw little-endian bytes (dtype + shape in the record)."""
    array = tensor.detach().to("cpu").contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(tuple(array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def snapshot(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                  "numel": int(value.numel()),
                  "sha256": tensor_sha256(value)}
            for key, value in sorted(state_dict.items())}


def state_sha256(snap: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(snap):
        digest.update(key.encode())
        digest.update(snap[key]["sha256"].encode())
    return digest.hexdigest()


def max_abs_delta(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    if set(a) != set(b):
        return None
    worst = 0.0
    for key in a:
        if list(a[key].shape) != list(b[key].shape):
            return None
        delta = (a[key].detach().to("cpu") - b[key].detach().to("cpu")).abs()
        worst = max(worst, float(delta.max()) if delta.numel() else 0.0)
    return worst


def load_state_dict_file(path: pathlib.Path) -> dict[str, Any]:
    payload = torch.load(str(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise SystemExit(f"{path}: not a state_dict (got {type(payload).__name__})")
    return payload


def check_seed(seed: int, runner, arm_a, index: dict[str, Any],
               *, expected_sha: str | None) -> dict[str, Any]:
    ckpt = CKPT_DIR / f"seed{seed}" / "round2.pt"
    record: dict[str, Any] = {
        "policy_seed": seed,
        "source": str(ckpt),
        "supervision_origin": "v4.5.0 CF round2 (counterfactual supervision)",
        "exists": ckpt.is_file(),
        "bytes": ckpt.stat().st_size if ckpt.is_file() else None,
        "failures": [],
    }
    if not ckpt.is_file():
        record["failures"].append("S-init: checkpoint file is missing")
        record["passed"] = False
        return record

    source_sha = sha256_file(ckpt)
    record["sha256"] = source_sha
    record["sha256_expected_v450_train_index"] = expected_sha
    record["sha256_matches_v450_index"] = bool(expected_sha == source_sha)
    if expected_sha is not None and expected_sha != source_sha:
        record["failures"].append(
            "checkpoint sha256 does not match v4.5.0 train_index.json")

    saved = load_state_dict_file(ckpt)

    # ---- before: the random init the runner would have used --------------
    dim = arm_a.feature_dim()
    torch.manual_seed(seed)
    fresh = arm_a.Policy(dim, runner.HIDDEN)
    before = {key: value.detach().clone()
              for key, value in fresh.state_dict().items()}
    before_snap = snapshot(before)

    # ---- the runner's own --load-policy code path ------------------------
    args = argparse.Namespace(
        mode="eval", learner="terminal", policy_seed=seed,
        deterministic_constant=None, load_policy=str(ckpt),
        lr=runner.LR, eval_only=True, sweep_constants=False, decisions=300)
    arm = runner.make_arm(args)
    policy = arm["policy"]
    after = {key: value.detach().clone()
             for key, value in policy.state_dict().items()}
    after_snap = snapshot(after)

    loaded_meta = arm.get("loaded") or {}

    # ---- assertions ------------------------------------------------------
    keys_ckpt = set(saved)
    keys_fresh = set(before)
    keys_after = set(after)
    record["keys"] = {
        "count_ckpt": len(keys_ckpt),
        "count_fresh": len(keys_fresh),
        "count_after_load": len(keys_after),
        "identical_ckpt_vs_after_load": bool(keys_ckpt == keys_after),
        "identical_ckpt_vs_fresh": bool(keys_ckpt == keys_fresh),
        "only_ckpt": sorted(keys_ckpt - keys_after),
        "only_after_load": sorted(keys_after - keys_ckpt),
        "names": sorted(keys_after),
    }
    record["shapes"] = {
        name: {"ckpt": list(saved[name].shape) if name in saved else None,
               "fresh": list(before[name].shape) if name in before else None,
               "after_load": list(after[name].shape) if name in after else None}
        for name in sorted(keys_ckpt | keys_fresh | keys_after)
    }
    shapes_ok = all(
        name in saved and name in after and name in before
        and list(saved[name].shape) == list(after[name].shape)
        == list(before[name].shape)
        for name in keys_ckpt | keys_after | keys_fresh)
    record["shape_sets_identical"] = bool(shapes_ok)

    per_tensor = {}
    for name in sorted(keys_ckpt | keys_after):
        entry = {"ckpt": None, "fresh": None, "after_load": None,
                 "sha_ckpt_equals_after_load": None, "max_abs_delta": None}
        if name in saved:
            entry["ckpt"] = tensor_sha256(saved[name])
        if name in before:
            entry["fresh"] = tensor_sha256(before[name])
        if name in after:
            entry["after_load"] = tensor_sha256(after[name])
        if name in saved and name in after:
            entry["sha_ckpt_equals_after_load"] = bool(
                entry["ckpt"] == entry["after_load"])
            entry["max_abs_delta"] = float(
                (saved[name].detach().to("cpu")
                 - after[name].detach().to("cpu")).abs().max())
        per_tensor[name] = entry
    record["per_tensor"] = per_tensor
    record["all_tensor_sha256_identical"] = bool(
        all(entry["sha_ckpt_equals_after_load"] for entry in per_tensor.values()))
    record["tensor_sha256_mismatches"] = sorted(
        name for name, entry in per_tensor.items()
        if not entry["sha_ckpt_equals_after_load"])

    delta_ckpt = max_abs_delta(saved, after)
    delta_pre = max_abs_delta(before, after)
    record["max_abs_delta_param"] = delta_ckpt          # the prereg's assertion
    record["max_abs_delta_before_to_after"] = delta_pre  # the load really happened
    record["state_sha256"] = {"ckpt": state_sha256(snapshot(saved)),
                              "fresh": state_sha256(before_snap),
                              "after_load": state_sha256(after_snap)}
    record["changed_tensors"] = sorted(
        name for name in per_tensor
        if per_tensor[name]["fresh"] != per_tensor[name]["after_load"])
    record["unchanged_tensors"] = sorted(
        name for name in per_tensor
        if per_tensor[name]["fresh"] == per_tensor[name]["after_load"])
    record["changed_tensor_count"] = len(record["changed_tensors"])
    record["runner_loaded_meta"] = loaded_meta
    record["runner_recorded_sha256_matches_file"] = bool(
        loaded_meta.get("sha256") == source_sha)

    if not record["keys"]["identical_ckpt_vs_after_load"]:
        record["failures"].append("S-init: state_dict key sets differ after load")
    if not shapes_ok:
        record["failures"].append("S-init: state_dict shapes differ after load")
    if not record["all_tensor_sha256_identical"]:
        record["failures"].append("S-init: per-tensor sha256 differs after load")
    if delta_ckpt != 0.0:
        record["failures"].append(
            f"S-init: max|dparam| = {delta_ckpt!r} != 0.0")
    if not record["runner_recorded_sha256_matches_file"]:
        record["failures"].append("S-init: runner's recorded sha256 != file sha256")
    if record["changed_tensor_count"] == 0:
        record["failures"].append(
            "S-init: the load changed no tensor (suspect silent no-op)")

    record["assertions"] = {
        "A1_checkpoint_present": True,
        "A2_ckpt_sha256_matches_v450_index": record["sha256_matches_v450_index"]
        if expected_sha is not None else None,
        "A3_key_sets_identical": record["keys"]["identical_ckpt_vs_after_load"],
        "A4_shapes_identical": bool(shapes_ok),
        "A5_per_tensor_sha256_identical": record["all_tensor_sha256_identical"],
        "A6_max_abs_delta_param_is_zero": delta_ckpt == 0.0,
        "A7_load_changed_weights": record["changed_tensor_count"] > 0,
        "A8_runner_recorded_sha256_matches_file":
            record["runner_recorded_sha256_matches_file"],
    }
    record["passed"] = bool(
        not record["failures"]
        and all(value is not False for value in record["assertions"].values()))
    return record


def check_e2e(seed: int, path: pathlib.Path,
              source: dict[str, Any]) -> dict[str, Any]:
    """Compare a checkpoint written by a real ``--episodes 0`` runner run."""
    entry: dict[str, Any] = {"policy_seed": seed, "path": str(path),
                             "exists": path.is_file(), "failures": []}
    if not path.is_file():
        entry["failures"].append("e2e: checkpoint missing")
        entry["passed"] = False
        return entry
    saved = load_state_dict_file(path)
    entry["sha256"] = sha256_file(path)
    entry["bytes"] = path.stat().st_size
    delta = max_abs_delta(source, saved)
    entry["max_abs_delta_param_vs_source"] = delta
    entry["per_tensor_sha256"] = snapshot(saved)
    entry["state_sha256"] = state_sha256(entry["per_tensor_sha256"])
    entry["identical_per_tensor"] = bool(
        entry["per_tensor_sha256"]
        == {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                  "numel": int(value.numel()),
                  "sha256": tensor_sha256(value)}
            for key, value in sorted(source.items())})
    if delta != 0.0:
        entry["failures"].append(
            f"e2e: max|dparam| = {delta!r} != 0.0 vs the source checkpoint")
    if not entry["identical_per_tensor"]:
        entry["failures"].append("e2e: per-tensor sha256 differs from source")
    entry["passed"] = bool(not entry["failures"])
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="v4.7.0 BCRL-001 §2 init-load assertions (max|dparam| == 0)")
    parser.add_argument("--out", default=str(REPO / ".tmp_v470_bcrl"
                                            / "init_assertions.json"))
    parser.add_argument("--e2e-dir", default="",
                        help="dir with ep0_seed<k>.pt from a real --episodes 0 run")
    args = parser.parse_args(argv)

    runner = load_module("v432_fork_arm_v470assert", RUNNER)
    arm_a = load_module("v431_arm_a_v470assert", ARM_A)

    index: dict[str, Any] = {}
    if INDEX.is_file():
        index = json.loads(INDEX.read_text(encoding="utf-8"))

    seeds = []
    for seed in SEEDS:
        expected = (((index.get("runs") or {}).get(f"seed{seed}_round2") or {})
                    .get("ckpt") or {}).get("sha256")
        record = check_seed(seed, runner, arm_a, index, expected_sha=expected)
        seeds.append(record)
        status = "PASS" if record["passed"] else "FAIL"
        print(f"seed{seed}: {status} sha256={record.get('sha256')} "
              f"max|dparam|={record.get('max_abs_delta_param')!r} "
              f"changed={record.get('changed_tensor_count')} "
              f"failures={record['failures']}", flush=True)

    e2e: list[dict[str, Any]] = []
    if args.e2e_dir:
        e2e_dir = pathlib.Path(args.e2e_dir)
        for seed in SEEDS:
            ckpt = CKPT_DIR / f"seed{seed}" / "round2.pt"
            if not ckpt.is_file():
                continue
            source = load_state_dict_file(ckpt)
            entry = check_e2e(seed, e2e_dir / f"ep0_seed{seed}.pt", source)
            e2e.append(entry)
            print(f"e2e seed{seed}: {'PASS' if entry['passed'] else 'FAIL'} "
                  f"max|dparam|={entry.get('max_abs_delta_param_vs_source')!r} "
                  f"failures={entry['failures']}", flush=True)

    payload = {
        "schema": "v470-bcrl-init-assertions/1",
        "prereg": ("Document/Update/Alpha/v4.7.0/PREREGISTRATION_BCRL_001.md "
                   "§2 (single factor: initialisation)"),
        "runner": {"path": str(RUNNER), "sha256": sha256_file(RUNNER),
                   "modified_by_this_round": False,
                   "code_path": "v432_fork_arm.make_arm() --load-policy branch, "
                                "unmodified"},
        "assertions": [
            "A1 checkpoint present (missing -> S-init stop, exit != 0)",
            "A2 ckpt sha256 equals the value registered in v4.5.0 train_index.json",
            "A3 state_dict key set identical (ckpt vs after load)",
            "A4 per-key shape identical (ckpt vs after load)",
            "A5 per-tensor sha256 identical (ckpt vs after load)",
            "A6 max|dparam| == 0.0 exactly (ckpt vs after load)",
            "A7 the load actually changed the random init",
            "A8 the runner's own recorded ckpt sha256 equals the file sha256",
        ],
        "tensor_sha256_definition":
            "sha256(dtype_str || shape_str || little-endian raw bytes), "
            "CPU contiguous, float32 parameters/buffers",
        "learner_config_terminal": runner.learner_config("terminal"),
        "lr_used": runner.LR,
        "hidden": runner.HIDDEN,
        "feature_dim": arm_a.feature_dim(),
        "model": "tools/rl/v431_arm_a.py::Policy(106, 64) -> 18 candidates",
        "source_index": str(INDEX),
        "source_index_sha256": sha256_file(INDEX) if INDEX.is_file() else None,
        "seeds": seeds,
        "e2e_episode0": e2e,
        "all_pass": bool(all(record["passed"] for record in seeds)
                         and all(entry["passed"] for entry in e2e)),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"{'PASS' if payload['all_pass'] else 'FAIL'} -> {out}")
    return 0 if payload["all_pass"] else 5


if __name__ == "__main__":
    sys.exit(main())
