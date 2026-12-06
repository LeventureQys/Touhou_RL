#!/usr/bin/env python3
"""v5.0.0 REG-001 executor — the supervised target becomes ``alive_frames / H``.

What this is
------------
The executor for `Document/Update/Alpha/v5.0.0/PREREGISTRATION_REG_001.md`
(frozen 2026-11-21, before any v5.0.0 training).  v4.5.0 labelled every candidate
of every visited state with **two** numbers — ``safe`` and ``alive_frames`` — but
trained only on the binary ``safe = (alive_frames == H)``, which throws away the
difference between "lived 3 frames" and "lived 119 frames".  This arm changes
**exactly one thing**: the regression target

    y[c] = alive_frames[c] / H        (18 dims, values in [0, 1])

with ``SmoothL1Loss(beta=0.1)`` averaged over the 18 outputs.  Everything else —
data, features, model, optimiser, epochs, evaluation episodes — is frozen and
imported, not re-implemented.

Modes
-----
=================================  ===============================================
``--mode recheck``                 rebuild every published label row's 106-dim
                                   feature vector from its stored ``obs`` through
                                   **v4.5.0's own** ``features_of`` path and compare
                                   ``features_sha256``.  S-feat: more than 0.5% of
                                   rows failing stops the round (exit 2).  No engine.
``--mode train --seed k``          alive_frames/H regression on seed ``k``'s labels
                                   (rounds 0+1+2), Adam 1e-3, batch 256, 200 epochs,
                                   ``default_rng(k)`` permutation, no early stopping.
``--mode eval --mode-kind K --seed k``  one parked parent per dev window, 300 episodes
                                   per (seed, window); ``greedy`` = argmax value,
                                   ``stochastic`` = multinomial(softmax(value / 1.0)).
``--mode merge``                   concatenate the six per-(kind, seed) JSONLs into the
                                   two evidence files and tabulate every (seed, window)
                                   cell.  Counts only — no statistics.
``--mode audit``                   decode every ``th08.cfg`` **this run created** and
                                   refuse to call the run muted unless all four audio
                                   fields are 0 (AGENTS.md §9.3).

Red lines this file keeps (imported, never re-implemented)
---------------------------------------------------------
* ``tools/rl/v450_cf_label.py`` — imported as a module for ``features_of`` /
  ``rebuild_hazards`` / ``features_sha256`` / ``arm_a`` / ``load_policy`` /
  ``start_parent`` / ``prepare_data_dir`` / ``prepare_env`` / ``check_engine``.
  Its ``build_features`` call is the *only* feature path that exists here, so the
  frozen 106-dim vector cannot drift from the one the labels were collected under.
  The file itself is **not modified**.
* ``tools/rl/v432_fork_arm.py`` — the parked parent, its SPAWN/CHILD/QUIT
  transport, the muted private data dir and ``run_episode`` (the evaluation episode:
  spawn one child, 2 frames per decision, 300-decision cap, R24's death rule).
* ``tools/rl/v431_arm_a.py::Policy`` (106 -> 64 -> 18) and
  ``v431_dense_driver.build_masks`` — the frozen model and prefix masks.

The one permitted interface adaptation (prereg §1, must be in RUN.md)
--------------------------------------------------------------------
v4.5.0 sampled the stochastic policy from ``softmax(logits / 1.0)``.  This arm has
no logits — its 18 outputs are values in [0, 1] — so the evaluation takes
``softmax(value / 1.0)`` instead, i.e. **the same form with the regression value in
place of the logit** and the same temperature.  ``greedy`` is ``argmax_c value(c)``
with ties to the smallest index (``torch.argmax``).  Both are selection rules over
the same 18 outputs; no other line of the evaluation moves.

Not in this file
----------------
* No statistics: raw rows, counts and rates only.  P1/P2's tests (Clopper-Pearson,
  the 12-cell grid comparison) belong to the analysis pass.
* No engine time for training, no new labels, no parameter search, no dev reading
  during training.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import statistics
import sys
import time
from typing import Any, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v500_reg"
EVIDENCE = REPO / "Document" / "Update" / "Alpha" / "v5.0.0" / "evidence" / "REG"
LABELS_DIR = REPO / "Document" / "Update" / "Alpha" / "v4.5.0" / "evidence" / "CF"
V450_WORK = REPO / ".tmp_v450_cf"
V450_MANIFEST = LABELS_DIR / "manifest.json"

PREREG = "Document/Update/Alpha/v5.0.0/PREREGISTRATION_REG_001.md"
PRODUCER = "tools/rl/v500_reg_label.py"

SCHEMA_RECHECK = "v500-reg-features-recheck/1"
SCHEMA_TRAIN = "v500-reg-train/1"
SCHEMA_EVAL = "v500-reg-eval/1"
SCHEMA_EVAL_SUMMARY = "v500-reg-eval-summary/1"
SCHEMA_AUDIT = "v500-reg-audio-audit/1"
SCHEMA_MERGE = "v500-reg-merge/1"

# -- frozen design (prereg §1; every constant asserted equal to v4.5.0's in
#    ``preflight()`` so a silent fork cannot happen)
ROUNDS: tuple[int, ...] = (0, 1, 2)
TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2)
N_CAND = 18
HIDDEN = 64
LR = 1e-3
BATCH = 256
EPOCHS = 200
BETA = 0.1                    # SmoothL1 beta (prereg §2)
TEMPERATURE = 1.0             # softmax(value / T), prereg §1
DECISIONS = 300
EPISODES = 300
DECISION_FRAMES = 2
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)
PREFIX_FRAMES = 8663
SFEAT_MAX_FAIL_FRACTION = 0.005   # prereg §3.2 S-feat

_CF: Any = None
_LOG_FH: Any = None


class RegError(RuntimeError):
    """The run cannot continue as specified."""


# --------------------------------------------------------------------------- #
# logging / io / helpers
# --------------------------------------------------------------------------- #
def log(message: str) -> None:
    line = f"[v500] {message}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RegError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cf450():
    """``tools/rl/v450_cf_label.py`` — imported for its frozen feature path."""

    global _CF
    if _CF is None:
        _CF = load_module("v450_cf_label", REPO / "tools" / "rl" / "v450_cf_label.py")
        _CF._LOG_FH = _LOG_FH
        _CF.m432()._LOG_FH = _LOG_FH
    return _CF


def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def write_jsonl_line(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    data = sorted(float(v) for v in values)
    return {"n": len(data), "mean": round(statistics.fmean(data), 6),
            "median": round(statistics.median(data), 6),
            "min": round(data[0], 6), "max": round(data[-1], 6)}


def preflight() -> dict[str, Any]:
    """Assert this arm's frozen constants are v4.5.0's.  Fail closed."""

    c = cf450()
    checks = {
        "N_CAND": (N_CAND, c.N_CAND),
        "HIDDEN": (HIDDEN, c.HIDDEN),
        "LR": (LR, c.LR),
        "BATCH": (BATCH, c.BATCH),
        "EPOCHS": (EPOCHS, c.EPOCHS),
        "TEMPERATURE": (TEMPERATURE, c.TEMPERATURE),
        "DECISIONS": (DECISIONS, c.DECISIONS),
        "DECISION_FRAMES": (DECISION_FRAMES, c.DECISION_FRAMES),
        "DEV_WINDOWS": (DEV_WINDOWS, tuple(c.DEV_WINDOWS)),
        "TRAIN_SEEDS": (TRAIN_SEEDS, tuple(c.TRAIN_SEEDS)),
        "PREFIX_FRAMES": (PREFIX_FRAMES, c.PREFIX_FRAMES),
    }
    mismatched = {name: {"v500": got[0], "v450": got[1]}
                  for name, got in checks.items() if got[0] != got[1]}
    if mismatched:
        raise RegError(f"frozen constants differ from v4.5.0: {mismatched}")
    return {"constants_checked": sorted(checks), "all_equal_to_v450": True,
            "feature_dim": c.arm_a().feature_dim()}


# --------------------------------------------------------------------------- #
# labels: load, rebuild the 106-dim vector, check the recorded hash
# --------------------------------------------------------------------------- #
def label_path(rnd: int) -> pathlib.Path:
    return LABELS_DIR / f"labels_round{int(rnd)}.jsonl"


def load_rows() -> list[dict[str, Any]]:
    """Every published v4.5.0 label row, in file order, tagged with its round."""

    rows: list[dict[str, Any]] = []
    for rnd in ROUNDS:
        path = label_path(rnd)
        if not path.is_file():
            raise RegError(f"missing v4.5.0 labels file: {path}")
        text = path.read_text(encoding="utf-8")
        count = 0
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["H"]) <= 0:
                raise RegError(f"{path}: H={row.get('H')!r} is not positive")
            if len(row["alive_frames"]) != N_CAND:
                raise RegError(f"{path}: alive_frames has {len(row['alive_frames'])} "
                               f"entries, expected {N_CAND}")
            if len(row["safe"]) != N_CAND:
                raise RegError(f"{path}: safe has {len(row['safe'])} entries")
            row["_round"] = int(rnd)
            row["_source"] = str(path.relative_to(REPO))
            rows.append(row)
            count += 1
        if count == 0:
            raise RegError(f"{path}: no rows")
    return rows


def build_xy(rows: Sequence[dict[str, Any]]):
    """Features through v4.5.0's own path + ``y = alive_frames / H``."""

    import numpy as np

    c = cf450()
    dim = c.arm_a().feature_dim()
    x = np.zeros((len(rows), dim), dtype=np.float32)
    y = np.zeros((len(rows), N_CAND), dtype=np.float32)
    alive = np.zeros((len(rows), N_CAND), dtype=np.int32)
    horizon = np.zeros((len(rows),), dtype=np.int32)
    hashes: list[str] = []
    bad: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        h = int(row["H"])
        horizon[index] = h
        frames = [int(value) for value in row["alive_frames"]]
        if any(not 0 <= value <= h for value in frames):
            raise RegError(f"row {index} ({row['_source']} seed {row['seed']} window "
                           f"{row['window']} frame {row['frame']}): alive_frames "
                           f"outside [0, {h}]: {frames}")
        vector = c.features_of(row["obs"], int(row["decision"]))
        got = c.features_sha256(vector)
        hashes.append(got)
        if got != row["features_sha256"]:
            bad.append({"index": index, "source": row["_source"],
                        "round": row["_round"], "seed": row["seed"],
                        "window": row["window"], "frame": row["frame"],
                        "decision": row["decision"],
                        "expected": row["features_sha256"], "got": got})
        x[index] = vector
        alive[index] = np.asarray(frames, dtype=np.int32)
        y[index] = np.asarray(frames, dtype=np.float32) / float(h)
    return x, y, alive, horizon, hashes, bad


def _counts(rows: Sequence[dict[str, Any]], key) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        label = key(row)
        out[str(label)] = out.get(str(label), 0) + 1
    return dict(sorted(out.items()))


def verify_source_labels() -> dict[str, Any]:
    """Cross-check the published labels against v4.5.0's per-seed source files.

    The published ``labels_round*.jsonl`` are the three per-seed files concatenated,
    so their own sha256 cannot equal a single source's.  When ``.tmp_v450_cf`` is
    still on disk this re-hashes every recorded source and reports it; when the work
    tree is gone it says so instead of pretending the check happened.
    """

    if not V450_MANIFEST.is_file():
        return {"available": False, "reason": f"no {V450_MANIFEST}"}
    manifest = json.loads(V450_MANIFEST.read_text(encoding="utf-8"))
    sources = manifest.get("sources") or {}
    result: dict[str, Any] = {"available": V450_WORK.is_dir(), "files": {}}
    for name in sorted(sources):
        entries = []
        for entry in sources[name]:
            path = REPO / entry["path"]
            if not path.is_file():
                entries.append({"path": entry["path"], "present": False,
                                "recorded": entry["sha256"]})
                continue
            digest = sha256_file(path)
            entries.append({"path": entry["path"], "present": True,
                            "recorded": entry["sha256"], "got": digest,
                            "match": digest == entry["sha256"]})
        result["files"][name] = {
            "sources": entries,
            "all_match": all(e.get("match") for e in entries)}
    return result


# --------------------------------------------------------------------------- #
# mode: recheck (prereg §2 feature check / §3.2 S-feat)
# --------------------------------------------------------------------------- #
def mode_recheck(args: argparse.Namespace) -> int:
    """Rebuild every row's features; S-feat trips above 0.5% failures.  No engine."""

    import numpy as np

    started = time.perf_counter()
    rows = load_rows()
    x, y, alive, horizon, hashes, bad = build_xy(rows)
    total = len(rows)
    failures = len(bad)
    fraction = failures / total if total else 0.0
    tripped = bool(fraction > SFEAT_MAX_FAIL_FRACTION)

    per_round: dict[str, Any] = {}
    for rnd in ROUNDS:
        index = [i for i, row in enumerate(rows) if row["_round"] == rnd]
        round_bad = sum(1 for item in bad if item["round"] == rnd)
        per_round[str(rnd)] = {
            "rows": len(index), "mismatches": round_bad,
            "match_rate": round((len(index) - round_bad) / len(index), 6)
            if index else None}
    per_seed: dict[str, Any] = {}
    for seed in TRAIN_SEEDS:
        index = [i for i, row in enumerate(rows) if int(row["seed"]) == seed]
        seed_bad = sum(1 for item in bad if int(item["seed"]) == seed)
        per_seed[str(seed)] = {
            "rows": len(index), "mismatches": seed_bad,
            "windows": _counts([rows[i] for i in index], lambda r: r["window"]),
            "rounds": _counts([rows[i] for i in index], lambda r: r["_round"]),
            "match_rate": round((len(index) - seed_bad) / len(index), 6)
            if index else None}

    safe_disagreements = sum(
        1 for i, row in enumerate(rows)
        if [int(v) for v in row["safe"]]
        != [1 if int(v) == int(row["H"]) else 0 for v in row["alive_frames"]])
    horizons = _counts(rows, lambda r: r["H"])
    flat_y = y.reshape(-1)
    flat_alive = alive.reshape(-1)
    target = {
        "H_values": horizons,
        "alive_frames": {"min": int(flat_alive.min()), "max": int(flat_alive.max()),
                         "mean": round(float(flat_alive.mean()), 6),
                         "distinct_values": int(len(set(flat_alive.tolist())))},
        "y": {"min": round(float(flat_y.min()), 6),
              "max": round(float(flat_y.max()), 6),
              "mean": round(float(flat_y.mean()), 6),
              "std": round(float(flat_y.std()), 6),
              "fraction_y_eq_1": round(float((flat_y == 1.0).mean()), 6),
              "fraction_y_eq_0": round(float((flat_y == 0.0).mean()), 6),
              "labels": int(flat_y.size)},
        "safe_is_alive_frames_eq_H": {
            "checked": total, "disagreements": int(safe_disagreements),
            "agree": bool(safe_disagreements == 0)},
        "states_all_safe": int(sum(1 for row in rows if all(int(v) == 1 for v in row["safe"]))),
        "states_all_unsafe": int(sum(1 for row in rows
                                     if not any(int(v) == 1 for v in row["safe"]))),
    }

    labels_meta = {}
    for rnd in ROUNDS:
        path = label_path(rnd)
        labels_meta[path.name] = {"bytes": path.stat().st_size,
                                  "sha256": sha256_file(path),
                                  "rows": per_round[str(rnd)]["rows"]}

    payload: dict[str, Any] = {
        "schema": SCHEMA_RECHECK, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": PREREG + " §2 (feature recompute) / §3.2 (S-feat)",
        "requirement": ("every published label row's 106-dim vector must be rebuilt "
                        "from its stored obs through v4.5.0's own build_features path "
                        "and reproduce its recorded features_sha256; more than "
                        f"{SFEAT_MAX_FAIL_FRACTION:.1%} failing rows stops the round"),
        "engine_started": False,
        "labels": labels_meta,
        "source_label_verification": verify_source_labels(),
        "preflight": preflight(),
        "totals": {"rows": total, "labels": int(flat_y.size),
                   "features_recomputed": total, "mismatches": failures,
                   "match_rate": round((total - failures) / total, 6) if total else None,
                   "max_fail_fraction": SFEAT_MAX_FAIL_FRACTION,
                   "fail_fraction": round(fraction, 8),
                   "s_feat_tripped": tripped},
        "per_round": per_round, "per_seed": per_seed,
        "per_seed_round": {
            str(seed): {str(rnd): sum(1 for row in rows if int(row["seed"]) == seed
                                      and row["_round"] == rnd) for rnd in ROUNDS}
            for seed in TRAIN_SEEDS},
        "mismatch_examples": bad[:5],
        "target": target,
        "feature_dim": int(x.shape[1]),
        "wall_s": round(time.perf_counter() - started, 3),
        "verdict": ("STOP (S-feat): features do not reproduce" if tripped else
                    f"PASS: {total - failures}/{total} rows reproduce "
                    f"features_sha256 ({fraction:.4%} failures, limit "
                    f"{SFEAT_MAX_FAIL_FRACTION:.1%})"),
    }
    out = pathlib.Path(args.out) if args.out else WORK / "features_recheck.json"
    write_json(out, payload)
    log(f"recheck: {total} rows, {failures} mismatches ({fraction:.4%}), "
        f"s_feat_tripped={tripped} wall={payload['wall_s']}s -> {out}")
    log(f"  target: y mean={target['y']['mean']} ==1 {target['y']['fraction_y_eq_1']:.4f} "
        f"==0 {target['y']['fraction_y_eq_0']:.4f}, "
        f"safe==(alive==H) disagreements={safe_disagreements}")
    log(payload["verdict"])
    return 2 if tripped else 0


# --------------------------------------------------------------------------- #
# correlation helpers (descriptive only — no test, no interval)
# --------------------------------------------------------------------------- #
def pearson(a: Any, b: Any) -> float | None:
    import numpy as np

    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2:
        return None
    if float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 6)


# --------------------------------------------------------------------------- #
# mode: train (alive_frames/H regression, fixed 200 epochs, dev never read)
# --------------------------------------------------------------------------- #
def mode_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    seed = int(args.seed)
    if seed not in TRAIN_SEEDS:
        raise RegError(f"--seed must be one of {TRAIN_SEEDS}, got {seed}")
    all_rows = load_rows()
    rows = [row for row in all_rows if int(row["seed"]) == seed]
    if not rows:
        raise RegError(f"seed {seed}: no label rows")
    log(f"train seed {seed}: {len(rows)} states x {N_CAND} candidates from "
        f"{len(ROUNDS)} rounds (its own seed only)")

    x_np, y_np, alive, horizon, hashes, bad = build_xy(rows)
    if bad:
        raise RegError(f"{len(bad)} of {len(rows)} seed-{seed} rows do not reproduce "
                       f"their recorded features_sha256 (first: {bad[0]}); refusing "
                       f"to train on features that are not the labelled ones")
    log(f"train seed {seed}: every features_sha256 reproduced "
        f"({len(rows)}/{len(rows)})")

    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    torch.manual_seed(seed)
    arm = cf450().arm_a()
    policy = arm.Policy(arm.feature_dim(), HIDDEN)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    loss_fn = torch.nn.SmoothL1Loss(beta=BETA)
    rng = np.random.default_rng(seed)
    epoch_losses: list[float] = []
    epoch_wall: list[float] = []
    started = time.perf_counter()
    batch = int(BATCH)
    for epoch in range(int(EPOCHS)):
        t_epoch = time.perf_counter()
        perm = torch.from_numpy(rng.permutation(len(rows)))
        total = 0.0
        policy.train()
        for start in range(0, len(rows), batch):
            index = perm[start:start + batch]
            values = policy(x.index_select(0, index))
            loss = loss_fn(values, y.index_select(0, index))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * int(index.numel())
        epoch_losses.append(total / len(rows))
        epoch_wall.append(round(time.perf_counter() - t_epoch, 4))
        if (epoch + 1) % 25 == 0:
            log(f"  seed {seed} epoch {epoch + 1}/{EPOCHS}: "
                f"loss={epoch_losses[-1]:.6f}")
    wall = round(time.perf_counter() - started, 3)

    policy.eval()
    with torch.no_grad():
        pred = policy(x).numpy().astype(np.float64)
        final_loss = float(loss_fn(torch.from_numpy(pred), y))
    target = y_np.astype(np.float64)
    abs_err = np.abs(pred - target)
    per_candidate_mae = abs_err.mean(axis=0)
    per_state_mae = abs_err.mean(axis=1)
    mean_predictor = target.mean(axis=0, keepdims=True)
    mean_predictor_mae = float(np.abs(mean_predictor - target).mean())
    r_per_candidate = [pearson(pred[:, c], target[:, c]) for c in range(N_CAND)]
    argmax_counts = np.bincount(pred.argmax(axis=1), minlength=N_CAND)
    pred_flat = pred.reshape(-1)
    target_flat = target.reshape(-1)
    pred_std_per_candidate = pred.std(axis=0)
    constant_floor = 1e-4
    distribution = {
        "overall": quantiles(pred_flat.tolist()),
        "std_overall": round(float(pred.std()), 8),
        "q05": round(float(np.quantile(pred_flat, 0.05)), 6),
        "q50": round(float(np.quantile(pred_flat, 0.50)), 6),
        "q95": round(float(np.quantile(pred_flat, 0.95)), 6),
        "per_candidate": [
            {"cand": c, "mean": round(float(pred[:, c].mean()), 6),
             "std": round(float(pred[:, c].std()), 8),
             "min": round(float(pred[:, c].min()), 6),
             "max": round(float(pred[:, c].max()), 6)}
            for c in range(N_CAND)],
        "max_std_across_candidates": round(float(pred_std_per_candidate.max()), 8),
        "min_std_across_candidates": round(float(pred_std_per_candidate.min()), 8),
        "constant_prediction": bool(float(pred_std_per_candidate.max()) < constant_floor),
        "constant_floor": constant_floor,
        "distinct_greedy_actions_over_states": int(argmax_counts.astype(bool).sum()),
        "argmax_histogram": {str(c): int(argmax_counts[c]) for c in range(N_CAND)},
        "target_overall": quantiles(target_flat.tolist()),
        "target_std_per_candidate": [round(float(target[:, c].std()), 6)
                                     for c in range(N_CAND)],
        "mean_predictor_mae": round(mean_predictor_mae, 6),
        "mae_minus_mean_predictor": round(float(abs_err.mean()) - mean_predictor_mae, 6),
    }

    ckpt = (pathlib.Path(args.ckpt) if args.ckpt
            else WORK / "ckpt" / f"seed{seed}" / "reg.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), str(ckpt))

    report: dict[str, Any] = {
        "schema": SCHEMA_TRAIN, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": PREREG + " §2",
        "seed": seed, "rounds_used": list(ROUNDS),
        "states": len(rows), "labels": int(len(rows) * N_CAND),
        "rows_by_round": {str(k): sum(1 for row in rows if row["_round"] == k)
                          for k in ROUNDS},
        "rows_by_window": {str(w): sum(1 for row in rows if int(row["window"]) == w)
                           for w in sorted({int(row["window"]) for row in rows})},
        "target": {
            "definition": "y[c] = alive_frames[c] / H",
            "y_mean": round(float(target.mean()), 6),
            "y_std": round(float(target.std()), 6),
            "fraction_y_eq_1": round(float((target == 1.0).mean()), 6),
            "fraction_y_eq_0": round(float((target == 0.0).mean()), 6),
            "H_values": sorted({int(h) for h in horizon.tolist()}),
            "per_candidate_mean": [round(float(target[:, c].mean()), 6)
                                   for c in range(N_CAND)],
        },
        "loss": (f"torch.nn.SmoothL1Loss(beta={BETA}), mean over the 18 outputs and "
                 f"the batch"),
        "loss_beta": BETA,
        "optimizer": {"name": "Adam", "lr": LR, "batch": batch, "epochs": EPOCHS,
                      "early_stopping": None,
                      "shuffle": "numpy default_rng(seed), one permutation/epoch"},
        "init": {"torch_manual_seed": seed, "hidden": HIDDEN,
                 "feature_dim": arm.feature_dim()},
        "epoch_losses": [round(value, 8) for value in epoch_losses],
        "epoch_batch_sizes": [min(batch, len(rows) - start)
                              for start in range(0, len(rows), batch)],
        "loss_first_epoch": round(epoch_losses[0], 8),
        "loss_last_epoch": round(epoch_losses[-1], 8),
        "final_train_loss_full_set": round(final_loss, 8),
        "final_metrics": {
            "mae_overall": round(float(abs_err.mean()), 6),
            "mae_per_candidate_over_states": [round(float(v), 6) for v in per_candidate_mae],
            "mae_worst_candidate": int(per_candidate_mae.argmax()),
            "mae_best_candidate": int(per_candidate_mae.argmin()),
            "per_state_mean_abs_error": quantiles(per_state_mae.tolist()),
            "per_state_mean_abs_error_p90": round(
                float(np.quantile(per_state_mae, 0.90)), 6),
            "pearson_r_per_candidate_over_states": r_per_candidate,
            "pearson_r_flattened": pearson(pred_flat, target_flat),
            "pearson_r_per_candidate_median": (
                round(float(np.median([v for v in r_per_candidate if v is not None])), 6)
                if any(v is not None for v in r_per_candidate) else None),
            "mean_predictor_mae": distribution["mean_predictor_mae"],
            "mae_minus_mean_predictor": distribution["mae_minus_mean_predictor"],
        },
        "prediction_distribution": distribution,
        "features_verified": len(rows),
        "ckpt": {"path": str(ckpt), "sha256": sha256_file(ckpt),
                 "bytes": ckpt.stat().st_size},
        "waterfall": {"train_wall_s": wall,
                      "epoch_wall_s_mean": round(float(np.mean(epoch_wall)), 4)},
        "wall_s": wall,
        "deviations": [],
    }
    out = (pathlib.Path(args.out) if args.out
           else EVIDENCE / f"train_seed{seed}.json")
    write_json(out, report)
    log(f"train seed {seed}: states={len(rows)} loss "
        f"{report['loss_first_epoch']:.6f} -> {report['loss_last_epoch']:.6f} "
        f"(final {report['final_train_loss_full_set']:.6f}), "
        f"MAE={report['final_metrics']['mae_overall']:.6f} "
        f"(mean predictor {distribution['mean_predictor_mae']:.6f}), "
        f"r={report['final_metrics']['pearson_r_flattened']}, "
        f"pred std={distribution['std_overall']:.6f}, constant="
        f"{distribution['constant_prediction']}, greedy actions distinct="
        f"{distribution['distinct_greedy_actions_over_states']}, wall={wall}s")
    log(f"  -> {out}  ckpt sha256={report['ckpt']['sha256'][:16]}…")
    return 0


# --------------------------------------------------------------------------- #
# mode: eval (300 episodes per (seed, window); greedy and stochastic)
# --------------------------------------------------------------------------- #
def load_policy(ckpt: pathlib.Path, *, seed: int) -> Any:
    import torch

    arm = cf450().arm_a()
    if not ckpt.is_file():
        raise RegError(f"policy checkpoint not found: {ckpt}")
    torch.manual_seed(int(seed))
    policy = arm.Policy(arm.feature_dim(), HIDDEN)
    policy.load_state_dict(torch.load(str(ckpt), map_location="cpu",
                                      weights_only=True))
    policy.eval()
    return policy


def policy_action(policy: Any, feats: Any, kind: str,
                  generator: Any = None) -> int:
    """``greedy`` = argmax value (ties to the smallest); ``stochastic`` = softmax(value/T)."""

    import torch

    with torch.no_grad():
        values = policy(torch.from_numpy(feats).unsqueeze(0))[0]
        if kind == "greedy":
            return int(torch.argmax(values).item())
        if kind != "stochastic":
            raise RegError(f"unknown action kind {kind!r}")
        probs = torch.softmax(values / TEMPERATURE, dim=-1)
        if generator is None:
            return int(torch.multinomial(probs, 1).item())
        return int(torch.multinomial(probs, 1, generator=generator).item())


def mode_eval(args: argparse.Namespace) -> int:
    import torch

    c = cf450()
    seed = int(args.seed)
    kind = str(args.mode_kind)
    split = str(args.split)
    if seed not in TRAIN_SEEDS:
        raise RegError(f"--seed must be one of {TRAIN_SEEDS}, got {seed}")
    if kind not in ("greedy", "stochastic"):
        raise RegError(f"--mode-kind must be greedy or stochastic, got {kind!r}")
    if split != "dev":
        raise RegError("prereg §1 evaluates the 4 dev windows only")
    episodes = int(args.episodes)
    if episodes != EPISODES and not args.out:
        raise RegError("a non-default --episodes is a diagnostic and needs an explicit "
                       "--out so it can never write into a production file")
    engine = c.check_engine(args.engine)
    ckpt = (pathlib.Path(args.ckpt) if args.ckpt
            else WORK / "ckpt" / f"seed{seed}" / "reg.pt")
    policy = load_policy(ckpt, seed=seed)
    ckpt_info = {"path": str(ckpt), "sha256": sha256_file(ckpt)}

    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.tag or f"eval-{kind}-dev-s{seed}-{stamp}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    out_path = (pathlib.Path(args.out) if args.out
                else WORK / "eval" / f"seed{seed}" / f"eval_{kind}_dev.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    generator = None
    if kind == "stochastic":
        generator = torch.Generator()
        generator.manual_seed(seed * 1000 + 7)

    m = c.m432()
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "schema": SCHEMA_EVAL_SUMMARY, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": PREREG + " §1 (evaluation) / §2 (regression values)",
        "seed": seed, "mode_kind": kind, "split": split,
        "windows": list(DEV_WINDOWS), "episodes_per_window": episodes,
        "ckpt": ckpt_info, "engine": engine, "launch_env": c.prepare_env(),
        "selection": ({"kind": "argmax", "note": "greedy = argmax_c value(c), ties to "
                       "the smallest index (torch.argmax)"}
                      if kind == "greedy" else
                      {"kind": "torch.multinomial", "temperature": TEMPERATURE,
                       "generator_seed": seed * 1000 + 7,
                       "note": "softmax(value / 1.0) — v4.5.0's softmax(z/1.0) form "
                               "with the regression value in place of the logit"}),
        "out": str(out_path), "per_window": {}, "status": "failed",
        "error": None, "wall_s": None, "deviations": [],
    }
    parents: list[Any] = []
    handle = out_path.open("w", encoding="utf-8")
    try:
        for slot, window in enumerate(DEV_WINDOWS):
            from touhou_rl.v420 import contracts as C

            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = c.prepare_data_dir(data_root, window, args.data_source)
            log(f"eval {kind} s{seed} w{window}: cfg muted="
                f"{data_info['cfg']['muted_four_zero']} "
                f"sha256={data_info['cfg']['sha256'][:16]}…")
            parent, gate = c.start_parent(slot=slot, window=window,
                                          engine=args.engine, data_dir=data_dir,
                                          log_dir=run_dir)
            parents.append(parent)

            def decide(state: dict[str, Any], hazards: Any,
                       decision: int) -> tuple[int, Any]:
                feats, _detail = c.arm_a().build_features(
                    state=state, hazards=hazards, decision_index=decision)
                return policy_action(policy, feats, kind, generator), None

            rows = []
            for episode in range(episodes):
                record = m.run_episode(
                    parent, mode="eval", episode=episode, policy_seed=seed,
                    decisions=DECISIONS, decide=decide, learn=None)
                record.update({"schema": SCHEMA_EVAL, "seed": seed,
                               "mode_kind": kind, "split": split,
                               "ckpt_sha256": ckpt_info["sha256"]})
                record.pop("terminal_reply", None)
                write_jsonl_line(handle, record)
                rows.append(record)
                if record.get("invalid"):
                    raise RegError(f"seed {seed} window {window} episode {episode} "
                                   f"is invalid: {record.get('error')}")
                if (episode + 1) % 100 == 0:
                    done = sum(1 for row in rows if row["survived"])
                    log(f"  eval {kind} s{seed} w{window}: {episode + 1}/{episodes} "
                        f"episodes, survived={done}")
            survived = sum(1 for row in rows if row["survived"])
            summary["per_window"][str(window)] = {
                "window": int(window), "episodes": len(rows),
                "survived": survived,
                "success_rate": round(survived / len(rows), 6) if rows else None,
                "return_decisions": quantiles([float(row["return_decisions"])
                                               for row in rows]),
                "first_death_offset": quantiles(
                    [float(row["first_death_offset"]) for row in rows
                     if row["first_death_offset"] is not None]),
                "distinct_outcomes": len({(row["survived"], row["return_decisions"],
                                           row["first_death_offset"]) for row in rows}),
                "cfg_muted": data_info["cfg"]["muted_four_zero"],
                "gate": {key: gate[key] for key in ("hello_role_shadow", "park_ok",
                                                    "park_frame", "threads_1",
                                                    "all_pass")},
                "gate_prefix": gate["prefix"],
            }
            log(f"eval {kind} seed {seed} window {window}: survived {survived}/"
                f"{len(rows)} mean_return="
                f"{summary['per_window'][str(window)]['return_decisions']['mean']}")
        summary["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["status"] = "failed"
        log(f"EVAL FAILED seed {seed} {kind}: {summary['error']}")
    finally:
        handle.close()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        summary["wall_s"] = round(time.perf_counter() - started, 3)
        total_episodes = sum(int(v["episodes"]) for v in summary["per_window"].values())
        total_survived = sum(int(v["survived"]) for v in summary["per_window"].values())
        summary["episodes_total"] = total_episodes
        summary["survived_total"] = total_survived
        summary["pooled_success_rate"] = (round(total_survived / total_episodes, 6)
                                          if total_episodes else None)
        if out_path.is_file():
            summary["out_sha256"] = sha256_file(out_path)
            summary["out_bytes"] = out_path.stat().st_size
        write_json(out_path.with_suffix(".summary.json"), summary)
    log(f"eval {kind} seed {seed} dev: status={summary['status']} "
        f"survived={summary.get('survived_total')}/{summary.get('episodes_total')} "
        f"wall={summary['wall_s']}s -> {out_path}")
    return 0 if summary["status"] == "complete" else 4


# --------------------------------------------------------------------------- #
# mode: merge (six per-seed JSONLs -> the two evidence files; counts only)
# --------------------------------------------------------------------------- #
def mode_merge(args: argparse.Namespace) -> int:
    """Concatenate per-(kind, seed) JSONLs and tabulate; no test of any kind."""

    started = time.perf_counter()
    out_dir = pathlib.Path(args.out) if args.out else EVIDENCE
    out_dir.mkdir(parents=True, exist_ok=True)
    tables: dict[str, Any] = {}
    for kind in ("greedy", "stochastic"):
        merged = out_dir / f"eval_{kind}.jsonl"
        parts: list[pathlib.Path] = []
        cells: dict[str, dict[str, int]] = {}
        with merged.open("w", encoding="utf-8") as out:
            for seed in TRAIN_SEEDS:
                part = WORK / "eval" / f"seed{seed}" / f"eval_{kind}_dev.jsonl"
                if not part.is_file():
                    raise RegError(f"missing {part}; cannot merge {kind}")
                summary_path = part.with_suffix(".summary.json")
                if summary_path.is_file():
                    meta = json.loads(summary_path.read_text(encoding="utf-8"))
                    if meta.get("status") != "complete":
                        raise RegError(f"{part}: eval did not complete "
                                       f"({meta.get('status')}, {meta.get('error')})")
                parts.append(part)
                text = part.read_text(encoding="utf-8")
                out.write(text)
                if text and not text.endswith("\n"):
                    out.write("\n")
        # re-read what was merged so the table is derived from the published bytes
        with merged.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                cell = cells.setdefault(str(row["window"]), {"episodes": 0,
                                                             "survived": 0})
                cell["episodes"] += 1
                if row["survived"]:
                    cell["survived"] += 1
                cell.setdefault("seeds", {})
                per_seed = cell["seeds"].setdefault(str(row["seed"]),
                                                    {"episodes": 0, "survived": 0})
                per_seed["episodes"] += 1
                if row["survived"]:
                    per_seed["survived"] += 1
        episodes = sum(cell["episodes"] for cell in cells.values())
        survived = sum(cell["survived"] for cell in cells.values())
        winning_cells = sum(1 for window in cells for seed in cells[window]["seeds"]
                            if cells[window]["seeds"][seed]["survived"] > 0)
        winning_windows = sorted(int(window) for window in cells
                                 if cells[window]["survived"] > 0)
        tables[kind] = {
            "out": str(merged), "bytes": merged.stat().st_size,
            "sha256": sha256_file(merged),
            "parts": [{"path": str(p), "sha256": sha256_file(p),
                       "bytes": p.stat().st_size} for p in parts],
            "episodes": episodes, "survived": survived,
            "pooled_success_rate": round(survived / episodes, 6) if episodes else None,
            "per_window_pooled": {
                window: {"episodes": cell["episodes"], "survived": cell["survived"],
                         "success_rate": round(cell["survived"] / cell["episodes"], 6)}
                for window, cell in sorted(cells.items(), key=lambda kv: int(kv[0]))},
            "per_cell": {
                f"seed{seed}_w{window}": dict(cells[window]["seeds"][seed])
                for window in sorted(cells, key=int) for seed in sorted(cells[window]["seeds"])
            },
            "winning_cells": winning_cells,
            "winning_windows": winning_windows,
            "winning_window_count": len(winning_windows),
        }
        log(f"merge {kind}: {survived}/{episodes} pooled "
            f"({100.0 * survived / episodes:.4f}%), cells "
            f"{winning_cells}/12, windows {winning_windows} "
            f"({len(winning_windows)}/4) -> {merged}")
        for window, cell in sorted(cells.items(), key=lambda kv: int(kv[0])):
            log(f"    w{window}: {cell['survived']}/{cell['episodes']} "
                f"({100.0 * cell['survived'] / cell['episodes']:.4f}%) "
                f"seeds={ {s: v['survived'] for s, v in sorted(cell['seeds'].items())} }")

    payload = {
        "schema": SCHEMA_MERGE, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": PREREG + " §1",
        "note": ("counts and rates only: no confidence interval, no hypothesis test, "
                 "no comparison of arms in this file"),
        "episodes_per_cell": EPISODES, "decisions": DECISIONS,
        "decision_frames": DECISION_FRAMES, "start_frame": PREFIX_FRAMES,
        "windows": list(DEV_WINDOWS), "seeds": list(TRAIN_SEEDS),
        "kinds": tables,
        "wall_s": round(time.perf_counter() - started, 3),
    }
    write_json(WORK / "merge_summary.json", payload)
    log(f"merge -> {out_dir} (summary {WORK / 'merge_summary.json'})")
    return 0


# --------------------------------------------------------------------------- #
# mode: audit (AGENTS.md §9.3, this run's own data dirs only)
# --------------------------------------------------------------------------- #
def mode_audit(args: argparse.Namespace) -> int:
    """Decode every ``th08.cfg`` under this run's work dir.  Never touches a shared file."""

    root = pathlib.Path(args.work_dir)
    module = load_module("v431_audio_cfg_audit",
                         REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    cfgs = sorted(root.rglob("th08.cfg")) if root.is_dir() else []
    rows = []
    for path in cfgs:
        try:
            decoded = module.decode(path)
        except OSError as exc:
            decoded = {"path": str(path), "error": str(exc)}
        if decoded:
            decoded["root"] = str(path.parent.parent.name)
            rows.append(decoded)
    ok = [row for row in rows if "error" not in row]
    muted = [row for row in ok if row["muted"]]
    audible = [row for row in ok if not row["muted"]]
    payload = {
        "schema": SCHEMA_AUDIT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md §9.3: every private data dir of this run must "
                        "carry musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0"),
        "scope": str(root),
        "shared_audit_untouched":
            "Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json",
        "counts": {"cfg_files": len(rows), "decoded": len(ok),
                   "errors": len(rows) - len(ok), "muted": len(muted),
                   "audible": len(audible)},
        "audible": audible, "muted_paths": [row["path"] for row in muted],
        "by_root": {},
        "all_muted": bool(ok and not audible and len(ok) == len(rows)),
    }
    for row in ok:
        bucket = payload["by_root"].setdefault(row["root"], {"muted": 0, "audible": 0})
        bucket["muted" if row["muted"] else "audible"] += 1
    out = pathlib.Path(args.out) if args.out else root / "audio_audit.json"
    write_json(out, payload)
    log(f"audit: {payload['counts']} -> {out}")
    return 0 if payload["all_muted"] else 5


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v5.0.0 REG-001: alive_frames/H regression on v4.5.0's labels")
    parser.add_argument("--mode", required=True,
                        choices=("recheck", "train", "eval", "merge", "audit"))
    parser.add_argument("--seed", type=int, default=0,
                        help="training seed 0/1/2: its own labels, init and ckpt")
    parser.add_argument("--ckpt", default="", help="train/eval: checkpoint path")
    parser.add_argument("--mode-kind", default="greedy",
                        choices=("greedy", "stochastic"))
    parser.add_argument("--split", default="dev", choices=("dev",))
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--out", default="")
    parser.add_argument("--engine", default="", help="blank = v4.5.0's ENGINE_DEFAULT")
    parser.add_argument("--data-source", default="", help="blank = v4.5.0's default")
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    if not args.engine:
        args.engine = cf450().ENGINE_DEFAULT
    if not args.data_source:
        args.data_source = cf450().DATA_SOURCE_DEFAULT

    engine_modes = ("eval",)
    if args.mode in engine_modes:
        cf450().prepare_env()
    if args.mode in engine_modes:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tag = args.tag or f"{args.mode}-{stamp}"
        args.tag = tag
        log_dir = pathlib.Path(args.work_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        _LOG_FH = (log_dir / f"{args.mode}-{tag}.log").open("a", encoding="utf-8")
        cf450()._LOG_FH = _LOG_FH
        cf450().m432()._LOG_FH = _LOG_FH

    try:
        if args.mode == "recheck":
            return mode_recheck(args)
        if args.mode == "train":
            return mode_train(args)
        if args.mode == "eval":
            return mode_eval(args)
        if args.mode == "merge":
            return mode_merge(args)
        return mode_audit(args)
    except RegError as exc:
        log(f"FAILED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
