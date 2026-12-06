#!/usr/bin/env python3
"""v7.0.0 CTRLFREQ-001 — frozen-input assertions (fail closed).

Two phases, one evidence file (``--out``):

``--phase start``   the three v4.5.0 ``S`` checkpoints, the engine binary and the
                    two runners **before** the change.  Any mismatch exits 2.
``--phase final``   re-checks the same checkpoints and engine, and asserts the two
                    runners **after** the change against the sha256 given on the
                    command line.  Merges into the file written by ``start``.

Nothing here is a tautology: every expected value is either the registered
v4.5.0 manifest value or a value recorded *before* the change and then compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
ENGINE = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
ENGINE_SHA256 = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"
ENGINE_SHA256_SOURCE = ("tools/rl/v432_fork_arm.py::ENGINE_SHA256 and "
                        "tools/rl/v450_cf_label.py::ENGINE_SHA256")

# v4.5.0 evidence/CF/train/seed{k}_round2.json -> ckpt.sha256  (registered values)
CKPTS = {
    0: "4abee069d087872e0a2d726cc975850d760e90a705ddcbee60ea91268e5e61dc",
    1: "a93746bb5d123165e77e0271edfc1efcdb21931e9e2d706e5a22d613c5476ca4",
    2: "c69960fcbbd888e9b252d3fa685c22a6730f8dd637dcfc9edab45491d218fa01",
}
CKPT_SOURCE = "Document/Update/Alpha/v4.5.0/evidence/CF/train/seed{k}_round2.json"
CKPT_BYTES = 34387

RUNNERS = {
    "v432_fork_arm.py": REPO / "tools" / "rl" / "v432_fork_arm.py",
    "v450_cf_label.py": REPO / "tools" / "rl" / "v450_cf_label.py",
}


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions() -> dict:
    out: dict = {"python": sys.version.split()[0]}
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception as exc:                                     # noqa: BLE001
        out["torch"] = f"unavailable: {type(exc).__name__}"
    try:
        import numpy
        out["numpy"] = numpy.__version__
    except Exception as exc:                                     # noqa: BLE001
        out["numpy"] = f"unavailable: {type(exc).__name__}"
    return out


def check_engine() -> dict:
    path = pathlib.Path(ENGINE)
    got = sha256_file(path) if path.is_file() else None
    return {"path": str(path), "sha256": got, "expected": ENGINE_SHA256,
            "expected_source": ENGINE_SHA256_SOURCE,
            "match": got == ENGINE_SHA256, "bytes": path.stat().st_size
            if path.is_file() else None}


def check_ckpts() -> dict:
    out: dict = {}
    for seed, expected in CKPTS.items():
        path = REPO / ".tmp_v450_cf" / "ckpt" / f"seed{seed}" / "round2.pt"
        got = sha256_file(path) if path.is_file() else None
        out[str(seed)] = {
            "path": str(path), "sha256": got, "expected": expected,
            "expected_source": CKPT_SOURCE.format(k=seed),
            "bytes": path.stat().st_size if path.is_file() else None,
            "bytes_expected": CKPT_BYTES,
            "match": bool(got == expected
                          and path.stat().st_size == CKPT_BYTES)}
    return out


def check_runners(expected: dict) -> dict:
    out: dict = {}
    for name, path in RUNNERS.items():
        got = sha256_file(path)
        out[name] = {"path": str(path), "sha256": got,
                     "expected": expected.get(name), "bytes": path.stat().st_size,
                     "match": got == expected.get(name)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("start", "final"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expect-v432", default="")
    parser.add_argument("--expect-v450", default="")
    parser.add_argument("--work-dir", default=str(REPO / ".tmp_v700_cf"))
    args = parser.parse_args(argv)

    out_path = pathlib.Path(args.out)
    engine = check_engine()
    ckpts = check_ckpts()
    expected = {"v432_fork_arm.py": args.expect_v432.lower(),
                "v450_cf_label.py": args.expect_v450.lower()}
    runners = check_runners(expected)
    ok = bool(engine["match"] and all(c["match"] for c in ckpts.values())
              and all(r["match"] for r in runners.values()))

    work = pathlib.Path(args.work_dir)
    entries = sorted(p.name for p in work.iterdir()) if work.is_dir() else []

    if args.phase == "start":
        payload = {
            "schema": "v700-cf-ckpt-assertions/1",
            "producer": ".tmp_v700_cf/py/assertions.py",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "prereg": "Document/Update/Alpha/v7.0.0/PREREGISTRATION_CTRLFREQ_001.md §1",
            "requirement": ("the v4.5.0 `S` checkpoints must be the registered bytes "
                            "(.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt) and the engine "
                            "must be the frozen rl_v3 binary; a mismatch stops the "
                            "round"),
            "engine": engine, "checkpoints": ckpts,
            "runners": {"before": runners},
            "framework": versions(), "repo": str(REPO),
            "work_dir": {"path": str(work), "entries_at_start": entries},
            "all_pass": ok, "problems": [],
        }
        if not ok:
            payload["problems"] = [
                name for name, row in [("engine", engine)] +
                [(f"ckpt seed{s}", c) for s, c in ckpts.items()] +
                [(f"runner {n}", r) for n, r in runners.items()]
                if not row["match"]]
    else:
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        payload["runners"]["after"] = runners
        payload["recheck"] = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "engine": engine, "checkpoints": ckpts,
            "checkpoints_unchanged_since_start": all(
                payload["checkpoints"][s]["sha256"] == ckpts[s]["sha256"]
                for s in ckpts),
            "engine_unchanged_since_start": bool(
                payload["engine"]["sha256"] == engine["sha256"]),
            "runners_after_match_expected": all(r["match"]
                                                for r in runners.values()),
        }
        payload["all_pass"] = bool(
            payload.get("all_pass") and ok
            and payload["recheck"]["checkpoints_unchanged_since_start"]
            and payload["recheck"]["engine_unchanged_since_start"])
        payload["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if not ok:
            payload.setdefault("problems", []).extend(
                [f"final: {n}" for n, r in runners.items() if not r["match"]])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"[assertions:{args.phase}] all_pass={payload['all_pass']} "
          f"engine={engine['match']} "
          f"ckpts={[c['match'] for c in ckpts.values()]} "
          f"runners={[r['match'] for r in runners.values()]} -> {out_path}")
    return 0 if payload["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
