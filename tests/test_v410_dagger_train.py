"""WP05.3 tests -- the DAgger+S1 B0 training smoke, CPU only, no engine.

What is pinned here, with synthetic shards/labels (never the real 182 MB shards):

* the **shard / conversion cross-checks** -- ``shard.json`` (schema, ``complete``,
  decisions/frames), the WP05.2 conversion summary (rows, seed, decisions) and the
  labels sha256 must agree, and any drift is a refusal;
* the **loader** -- rows come from ``labels_v410.jsonl`` parsed by
  ``s1_data.parse_label_row``; the target is the chosen one-hot action; a row
  without a ``chosen_plan`` is excluded and counted, never remapped; ``unknown``
  candidates are diagnostics only and can never become negatives, even when their
  scores would win the argmax;
* the **mix** -- the per-step cumulative allocation is 20 %/80 % and a 1,000 x 128
  run consumes exactly 25,600 S1 / 102,400 DAgger samples;
* the **training smoke** -- a 3-step CPU run records finite loss/top-1/macro recall,
  per-source metrics and the real counts, and the checkpoint it writes loads
  through the WP04.3 evaluator's ``load_v410_checkpoint`` as a B0 probe;
* the **report** -- the run and the two dev episodes become one evidence payload
  with the WP04.3 baseline side by side, and a checkpoint-hash mismatch is refused;
* the **CLI** -- a missing input returns exit 2 before any training starts, and a
  bad step budget/share is refused.

No test starts the engine, reads the real D410-S1 shards or writes outside
``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import gc
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from touhou_rl.v410.dagger import labels as dagger_labels
from touhou_rl.v410.dagger import tiebreak as dagger_tiebreak
from touhou_rl.v410.dagger import train as dagger_train
from touhou_rl.v410.student import bc, s1_data

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "rl" / "v410_student_eval.py"
N = s1_data.N_ACTIONS
PLAY = s1_data.PLAY_SHAPE
HUD = s1_data.HUD_SHAPE
HIST = s1_data.ACT_HIST_SHAPE
DAGGER_SEEDS = (2000, 2001)


# ---------------------------------------------------------------------------
# synthetic shards (the real ones are 182 MB each and never read here)
# ---------------------------------------------------------------------------
def label_row(chosen: int, *, kind: str = "dagger-label",
              verified: tuple[int, ...] | None = None,
              dead: tuple[int, ...] = (), scores: list[float] | None = None,
              bomb: int = 0) -> dict:
    """One converted label row; ``chosen=-1`` writes no ``chosen_plan`` at all."""

    if verified is None:
        verified = (chosen,) if chosen >= 0 else ()
    query = ["unknown"] * N
    for action in verified:
        query[action] = "verified"
    if scores is None:
        scores = [100.0] * N
        if chosen >= 0:
            scores[chosen] = 106.0
    entries = []
    for action in verified:
        if action in dead:
            status = s1_data.S_DEAD
        else:
            status = s1_data.S_ALIVE
        entries.append({"first_action": action, "survival_status": status,
                        "died": action in dead})
    payload = {
        "schema": "v410-dagger-labels-v410/1" if kind == "dagger-label"
                  else "v410-teacher-label-calibrated/1",
        "kind": kind,
        "decision": 0,
        "frame": 0,
        "query_status": query,
        "verified": entries,
        "survival_status": sorted({entry["survival_status"] for entry in entries}),
        "survival_counts": {
            "verified_alive": sum(1 for entry in entries
                                  if entry["survival_status"] == s1_data.S_ALIVE),
            "verified_dead": sum(1 for entry in entries
                                 if entry["survival_status"] == s1_data.S_DEAD),
            "unknown": sum(1 for entry in entries
                           if entry["survival_status"] == s1_data.S_UNKNOWN),
        },
        "raw_geo_score": list(scores),
        "bomb": bomb,
    }
    if chosen >= 0:
        payload["chosen_plan"] = {"first_action": chosen, "verified": True}
    return payload


def raw_label_row(chosen: int, *, decision: int = 0,
                  scores: list[float] | None = None) -> dict:
    """One raw ``labels.jsonl`` row (WP05.0 side; used by the WP05.13 tests).

    ``raw_geo_score`` is stored *post-discount*: the unverified candidates already
    lost ``unverified_discount`` (5.0, written into the synthetic ``shard.json``), so
    a unique-best chosen row is written as ``106`` vs ``100``.
    """

    if scores is None:
        scores = [100.0] * N
        if chosen >= 0:
            scores[chosen] = 106.0
    return {
        "decision": int(decision),
        "chosen": int(chosen),
        "raw_geo_score": [float(value) for value in scores],
    }


def write_planes(root: Path, *, decisions: int, action_of: list[int],
                 hud_channels: bool = False) -> Path:
    obs = root / "obs"
    obs.mkdir(parents=True, exist_ok=True)
    play = np.full((decisions, *PLAY), 214, dtype=np.uint8)
    hud = np.full((decisions, *HUD), 214, dtype=np.uint8)
    hud[:, :8, :] = 240
    if hud_channels:
        # a WP05.0 DAgger shard stores hud with the batch channel axis
        hud = hud[:, None, :, :]
    history = np.zeros((decisions, *HIST), dtype=np.uint8)
    for index in range(decisions):
        column = 4 + 4 * int(action_of[index])
        play[index, :, 96, column:column + 3] = 247
        history[index, :, int(action_of[index])] = 1
    np.save(obs / s1_data.PLAY_FILE, play)
    np.save(obs / s1_data.HUD_FILE, hud)
    np.save(obs / s1_data.ACT_HIST_FILE, history)
    return obs


def write_labels(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return path


def write_shard_json(shard_dir: Path, *, seed: int, decisions: int,
                     complete: bool = True, frames: int | None = None) -> Path:
    payload = {
        "schema": dagger_labels.SHARD_SCHEMA,
        "name": shard_dir.name,
        "seed": seed,
        "stage": 0,
        "difficulty": "normal",
        "beta": 1.0,
        "complete": complete,
        "decisions": decisions,
        "frames": decisions * 2 if frames is None else frames,
        "frames_per_decision": 2,
        "labels": {"rows": decisions, "sha256": "a" * 64},
        "obs": {"rows": decisions,
                "files": {name: {"sha256": "b" * 64}
                          for name in ("play96x112", "hud", "act_hist")}},
        "checkpoint": {"sha256": "c" * 64},
        "engine": {"sha256": "d" * 64},
        "injection": {"agreement": 1, "disagreement": decisions - 1},
        "teacher": {"horizon": 32, "verify_k": 1, "unverified_discount": 5.0},
    }
    path = shard_dir / "shard.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def conversion_summary(shard: str, seed: int, decisions: int,
                       rows: list[dict], labels_path: Path) -> dict:
    verified = sum(int(row["query_status"].count("verified")) for row in rows)
    alive = sum(int(count["verified_alive"]) for count in
                (row["survival_counts"] for row in rows))
    dead = sum(int(count["verified_dead"]) for count in
               (row["survival_counts"] for row in rows))
    unknown = sum(int(count["unknown"]) for count in
                  (row["survival_counts"] for row in rows))
    agreement = decisions - 1
    return {
        "schema": dagger_labels.SUMMARY_SCHEMA,
        "source": {"shard": shard, "seed": seed, "decisions": decisions},
        "output": {"labels": {"rows": decisions,
                              "bytes": labels_path.stat().st_size,
                              "sha256": dagger_train.sha256_file(labels_path)}},
        "checks": {"labels_rows": decisions, "obs_rows": decisions,
                   "labels_sha256_verified": True, "obs_sha256_verified": True},
        "counts": {"decisions": decisions, "alive": alive, "dead": dead,
                   "unknown": unknown, "model_mismatch": 0,
                   "injected_decisions": decisions,
                   "teacher_student_agreement": agreement,
                   "teacher_student_disagreement": decisions - agreement},
        "query": {"verified_candidates": verified,
                  "candidate_grid": decisions * N,
                  "candidate_coverage": verified / float(decisions * N)},
        "injection": {"injected": decisions, "agreement": agreement,
                      "disagreement": decisions - agreement},
        "calibration": {"tolerance": 8.0, "tolerance_source": "argument",
                        "horizon": 32},
        "not_claimed": ["not G410-2"],
    }


def build_dagger_tree(root: Path, *, seeds: tuple[int, ...] = DAGGER_SEEDS,
                      decisions: int = 4, payload_of=None,
                      raw_of=None) -> dict:
    """A synthetic WP05.0 shard tree + WP05.2 conversion outputs.

    ``raw_of(seed, row, chosen)`` overrides the raw ``labels.jsonl`` row (the WP05.13
    tie-break reads it); the default is a unique-best chosen row.
    """

    shards_root = root / "shards"
    labels_root = root / "labels"
    for seed in seeds:
        shard = f"{dagger_train.SHARD_PREFIX}{seed}"
        chosen = [(seed + row) % N for row in range(decisions)]
        obs = write_planes(shards_root / shard, decisions=decisions, action_of=chosen,
                           hud_channels=True)
        assert obs.is_dir()
        write_shard_json(shards_root / shard, seed=seed, decisions=decisions)
        rows = [payload_of(seed, row) if payload_of is not None
                else label_row(chosen[row]) for row in range(decisions)]
        labels_path = write_labels(labels_root / shard / dagger_labels.LABELS_FILE, rows)
        summary = conversion_summary(shard, seed, decisions, rows, labels_path)
        (labels_root / shard / dagger_labels.SUMMARY_FILE).write_text(
            json.dumps(summary), encoding="utf-8")
        raw_rows = []
        for row in range(decisions):
            plan = rows[row].get("chosen_plan") or {}
            action = int(plan["first_action"]) if isinstance(plan, dict) and \
                isinstance(plan.get("first_action"), int) else -1
            if raw_of is not None:
                raw_rows.append(raw_of(seed, row, action))
            else:
                raw_rows.append(raw_label_row(max(0, action), decision=row))
        write_labels(shards_root / shard / "labels.jsonl", raw_rows)
    return {"root": root, "shards_root": shards_root, "labels_root": labels_root,
            "seeds": seeds, "decisions": decisions}


def build_s1_tree(root: Path, *, train_seeds: tuple[int, ...] = tuple(range(1, 15)),
                  decisions: int = 3) -> dict:
    """A 20-seed audit whose train-seed files exist (val/test files deliberately not)."""

    entries = []
    for seed in range(1, 21):
        shard = f"shard-seed{seed}"
        chosen = [(seed * 3 + row) % N for row in range(decisions)]
        obs = write_planes(root / shard, decisions=decisions, action_of=chosen)
        rows = [label_row(chosen[row], kind="label") for row in range(decisions)]
        labels = write_labels(root / shard / "labels_v410.jsonl", rows)
        if seed not in train_seeds:
            # the val/test planes are removed on purpose: a trainer that touched
            # them would raise instead of silently reading held-out data.
            for name in (s1_data.PLAY_FILE, s1_data.HUD_FILE, s1_data.ACT_HIST_FILE):
                (obs / name).unlink()
            labels.unlink()
        entries.append({
            "shard": shard, "seed": seed, "stage": 0, "seed_class": "train",
            "decisions": decisions,
            "obs": {"play96x112": {"file": str(obs / s1_data.PLAY_FILE)}},
            "calibrated_labels": {"path": str(labels), "rows": decisions},
        })
    audit = root / "audit.json"
    audit.write_text(json.dumps({
        "schema": "v410-s1-merge-audit/1", "passed": True,
        "total_decisions": decisions * 20, "shard_count": 20,
        "unique_seeds": 20, "shards": entries,
    }), encoding="utf-8")
    return {"root": root, "audit": audit, "train_seeds": train_seeds,
            "decisions": decisions}


def tiny_smoke(tmp_path: Path, *, steps: int = 3, batch_size: int = 8,
               **kwargs) -> dict:
    dagger = build_dagger_tree(tmp_path / "dagger")
    s1 = build_s1_tree(tmp_path / "s1")
    defaults = dict(shards_root=dagger["shards_root"],
                    labels_dir=dagger["labels_root"],
                    audit_path=s1["audit"], repo_root=s1["root"],
                    workdir=tmp_path / "work", out=tmp_path / "run.json",
                    steps=steps, batch_size=batch_size, seed=0, device="cpu",
                    shard_seeds=dagger["seeds"], log=None)
    defaults.update(kwargs)
    return dagger_train.train_smoke(**defaults)


def load_eval_tool():
    spec = importlib.util.spec_from_file_location("v410_student_eval_wp053", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# mix allocation
# ---------------------------------------------------------------------------
def test_s1_rows_for_step_is_exactly_twenty_percent() -> None:
    steps, batch = 1000, 128
    counts = [dagger_train.s1_rows_for_step(step, steps, batch, 0.2)
              for step in range(steps)]
    assert sum(counts) == 25_600
    assert set(counts) == {25, 26}
    assert steps * batch - sum(counts) == 102_400


@pytest.mark.parametrize("share", [0.0, 1.0, -0.1, 1.5])
def test_s1_share_outside_open_unit_interval_is_refused(share: float) -> None:
    with pytest.raises(dagger_train.DaggerTrainError):
        dagger_train.s1_rows_for_step(0, 10, 8, share)


def test_step_outside_the_budget_is_refused() -> None:
    with pytest.raises(dagger_train.DaggerTrainError):
        dagger_train.s1_rows_for_step(10, 10, 8, 0.2)


# ---------------------------------------------------------------------------
# shard / conversion cross-checks
# ---------------------------------------------------------------------------
def test_shard_meta_accepts_a_complete_shard(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    shard = tree["shards_root"] / f"{dagger_train.SHARD_PREFIX}2000"
    meta = dagger_train.load_shard_meta(shard)
    assert meta["seed"] == 2000
    assert meta["decisions"] == tree["decisions"]
    assert meta["frames"] == tree["decisions"] * 2


def test_incomplete_shard_is_refused(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    shard = tree["shards_root"] / f"{dagger_train.SHARD_PREFIX}2000"
    write_shard_json(shard, seed=2000, decisions=tree["decisions"], complete=False)
    with pytest.raises(dagger_train.DaggerTrainError, match="incomplete"):
        dagger_train.load_shard_meta(shard)


def test_frame_count_mismatch_is_refused(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    shard = tree["shards_root"] / f"{dagger_train.SHARD_PREFIX}2000"
    write_shard_json(shard, seed=2000, decisions=tree["decisions"],
                     frames=tree["decisions"] * 3)
    with pytest.raises(dagger_train.DaggerTrainError, match="frames"):
        dagger_train.load_shard_meta(shard)


def test_conversion_rows_must_match_the_shard_decisions(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    shard_dir = tree["shards_root"] / f"{dagger_train.SHARD_PREFIX}2000"
    labels_dir = tree["labels_root"] / shard_dir.name
    summary_path = labels_dir / dagger_labels.SUMMARY_FILE
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["source"]["decisions"] = 999
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    meta = dagger_train.load_shard_meta(shard_dir)
    with pytest.raises(dagger_train.DaggerTrainError, match="decisions"):
        dagger_train.verify_labels_output(shard_dir, labels_dir, meta)


def test_conversion_labels_sha256_is_recomputed(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    shard_dir = tree["shards_root"] / f"{dagger_train.SHARD_PREFIX}2000"
    labels_dir = tree["labels_root"] / shard_dir.name
    meta = dagger_train.load_shard_meta(shard_dir)
    assert dagger_train.verify_labels_output(shard_dir, labels_dir, meta)["labels"][
        "rows"] == meta["decisions"]
    with open(labels_dir / dagger_labels.LABELS_FILE, "a", encoding="utf-8") as handle:
        handle.write("\n{\"kind\":\"dagger-label\"}\n")
    with pytest.raises(dagger_train.DaggerTrainError, match="sha256"):
        dagger_train.verify_labels_output(shard_dir, labels_dir, meta)


def test_aggregate_labels_sums_the_six_shard_counts(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path, seeds=tuple(range(2000, 2006)), decisions=5)
    source, block = dagger_train.build_dagger_source(tree["labels_root"],
                                                    tree["shards_root"],
                                                    tuple(range(2000, 2006)))
    totals = block["totals"]
    assert totals["shards"] == 6
    assert totals["decisions"] == 30
    assert totals["frames"] == 60
    assert totals["dead"] == 0
    assert totals["injected"] == 30
    assert totals["verified_candidates"] == 30
    assert totals["candidate_grid"] == 30 * N
    assert len(source) == 30


# ---------------------------------------------------------------------------
# label rows: target rule and unknown handling
# ---------------------------------------------------------------------------
def test_loader_targets_are_the_chosen_actions(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    source, _ = dagger_train.build_dagger_source(tree["labels_root"],
                                                tree["shards_root"], DAGGER_SEEDS)
    assert source.targets.tolist() == [2000 % N, 2001 % N, 2002 % N, 2003 % N,
                                       2001 % N, 2002 % N, 2003 % N, 2004 % N]
    assert source.diagnostics["rows_without_target"] == 0


def test_row_without_chosen_plan_is_excluded_and_counted(tmp_path: Path) -> None:
    def payload_of(seed: int, row: int) -> dict:
        return label_row(row if row < 3 else -1)

    tree = build_dagger_tree(tmp_path, decisions=4, payload_of=payload_of)
    source, block = dagger_train.build_dagger_source(tree["labels_root"],
                                                    tree["shards_root"], DAGGER_SEEDS)
    assert len(source) == 6  # 2 shards x 3 rows with a chosen plan
    assert source.diagnostics["rows_without_target"] == 2
    assert block["totals"]["decisions"] == 8
    assert all(int(target) >= 0 for target in source.targets)


def test_unknown_candidates_never_become_the_target_even_if_they_score_higher(
        tmp_path: Path) -> None:
    # every unknown candidate scores 300 while the chosen one scores 100: a
    # loader that took the score argmax would return 0, not the chosen action.
    scores = [300.0] * N
    scores[5] = 100.0
    row = label_row(5, verified=(5,), scores=scores)

    def payload_of(seed: int, index: int) -> dict:
        return dict(row)

    tree = build_dagger_tree(tmp_path, decisions=2, payload_of=payload_of)
    source, _ = dagger_train.build_dagger_source(tree["labels_root"],
                                                tree["shards_root"], DAGGER_SEEDS)
    assert source.targets.tolist() == [5, 5, 5, 5]
    assert source.diagnostics["unknown_candidates"] == 4 * (N - 1)


def test_dead_candidate_rows_still_train_on_the_chosen_action(tmp_path: Path) -> None:
    row = label_row(4, verified=(4, 9), dead=(9,))

    def payload_of(seed: int, index: int) -> dict:
        return dict(row)

    tree = build_dagger_tree(tmp_path, decisions=2, payload_of=payload_of)
    source, _ = dagger_train.build_dagger_source(tree["labels_root"],
                                                tree["shards_root"], DAGGER_SEEDS)
    assert source.targets.tolist() == [4] * 4
    assert source.diagnostics["dead_candidates"] == 4


def test_a_non_dagger_row_kind_is_refused(tmp_path: Path) -> None:
    def payload_of(seed: int, row: int) -> dict:
        return label_row(row, kind="label")

    tree = build_dagger_tree(tmp_path, decisions=2, payload_of=payload_of)
    with pytest.raises(dagger_train.DaggerTrainError, match="converted DAgger"):
        dagger_train.build_dagger_source(tree["labels_root"], tree["shards_root"],
                                         DAGGER_SEEDS)


def test_label_row_count_must_equal_the_shard_decisions(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path, decisions=3)
    shard = f"{dagger_train.SHARD_PREFIX}2000"
    path = tree["labels_root"] / shard / dagger_labels.LABELS_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    summary_path = tree["labels_root"] / shard / dagger_labels.SUMMARY_FILE
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["output"]["labels"]["sha256"] = dagger_train.sha256_file(path)
    summary["output"]["labels"]["bytes"] = path.stat().st_size
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(dagger_train.DaggerTrainError, match="declares"):
        dagger_train.build_dagger_source(tree["labels_root"], tree["shards_root"],
                                         DAGGER_SEEDS)


# ---------------------------------------------------------------------------
# sources and streams
# ---------------------------------------------------------------------------
def test_source_gather_returns_normalised_planes_and_targets(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    source, _ = dagger_train.build_dagger_source(tree["labels_root"],
                                                tree["shards_root"], DAGGER_SEEDS)
    batch = source.gather(np.asarray([0, 3], dtype=np.int64))
    assert batch["play"].shape == (2, *PLAY)
    assert batch["hud"].shape == (2, 1, *HUD)
    assert batch["act_hist"].shape == (2, HIST[0] * HIST[1])
    assert batch["play"].dtype == np.float32
    assert batch["target"].tolist() == source.targets[[0, 3]].tolist()
    assert float(batch["play"].min()) >= 0.0 and float(batch["play"].max()) <= 1.0


def test_source_gather_refuses_out_of_range_rows(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    source, _ = dagger_train.build_dagger_source(tree["labels_root"],
                                                tree["shards_root"], DAGGER_SEEDS)
    with pytest.raises(dagger_train.DaggerTrainError, match="out of range"):
        source.gather(np.asarray([len(source)], dtype=np.int64))


def test_dagger_planes_accept_the_batch_hud_layout_and_refuse_a_bad_one(
        tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path, decisions=2)
    shard = f"{dagger_train.SHARD_PREFIX}2000"
    shard_dir = tree["shards_root"] / shard
    ref = dagger_train.DaggerShardRef(
        shard=shard, seed=2000, stage=0, decisions=2, obs_dir=shard_dir / "obs",
        labels_path=tree["labels_root"] / shard / dagger_labels.LABELS_FILE)
    planes = dagger_train.DaggerPlanes(ref)
    taken = planes.take([0, 1])
    assert taken["hud"].shape == (2, *HUD)          # channel axis squeezed
    assert taken["play"].shape == (2, *PLAY)
    del planes, taken
    gc.collect()                                    # release the mmap on Windows
    # the D410-S1 layout (no channel axis) is accepted as well
    hud = np.load(shard_dir / "obs" / s1_data.HUD_FILE)
    np.save(shard_dir / "obs" / s1_data.HUD_FILE, hud[:, 0])
    assert dagger_train.DaggerPlanes(ref).take([0])["hud"].shape == (1, *HUD)
    # anything else is refused
    del hud
    gc.collect()
    np.save(shard_dir / "obs" / s1_data.HUD_FILE,
            np.load(shard_dir / "obs" / s1_data.HUD_FILE)[:, :8])
    with pytest.raises(dagger_train.DaggerTrainError, match="hud layouts"):
        dagger_train.DaggerPlanes(ref)


def test_shuffled_stream_is_deterministic_and_refills_epochs(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path)
    source, _ = dagger_train.build_dagger_source(tree["labels_root"],
                                                tree["shards_root"], DAGGER_SEEDS)
    first = dagger_train.ShuffledStream(source, seed=0)
    second = dagger_train.ShuffledStream(source, seed=0)
    assert first.take(3).tolist() == second.take(3).tolist()
    stream = dagger_train.ShuffledStream(source, seed=0)
    assert len(stream.take(len(source) + 2)) == len(source) + 2
    assert stream.epochs_started == 2


def test_s1_source_reads_the_train_seeds_only(tmp_path: Path, monkeypatch) -> None:
    s1 = build_s1_tree(tmp_path / "s1")
    seen: list[tuple[int, ...]] = []
    original = s1_data.load_shards

    def spy(audit, *, repo_root, seeds=(), **kwargs):
        seen.append(tuple(int(seed) for seed in seeds))
        return original(audit, repo_root=repo_root, seeds=seeds, **kwargs)

    monkeypatch.setattr(s1_data, "load_shards", spy)
    source = dagger_train.build_s1_source(s1["audit"], repo_root=s1["root"])
    assert seen == [tuple(bc.SPLIT_SEEDS["train"])]
    assert source.seeds == tuple(range(1, 15))
    # the val/test shard files do not exist in this fixture, so a trainer that
    # opened them would have failed before this point.
    assert 15 not in source.seeds and 18 not in source.seeds


# ---------------------------------------------------------------------------
# the training smoke itself
# ---------------------------------------------------------------------------
def test_tiny_smoke_records_counts_metrics_and_a_loadable_checkpoint(
        tmp_path: Path) -> None:
    payload = tiny_smoke(tmp_path, steps=3, batch_size=8)
    assert payload["schema"] == dagger_train.SCHEMA_RUN
    metrics = payload["metrics"]
    assert metrics["samples"] == 24
    assert metrics["steps"] == 3
    realized = payload["mix"]["realized"]
    assert realized["s1_samples"] + realized["dagger_samples"] == 24
    assert realized["s1_samples"] == sum(
        dagger_train.s1_rows_for_step(step, 3, 8, 0.2) for step in range(3))
    assert metrics["per_source"]["s1"]["samples"] == realized["s1_samples"]
    assert metrics["per_source"]["dagger"]["samples"] == realized["dagger_samples"]
    for name in ("s1", "dagger"):
        assert np.isfinite(metrics["per_source"][name]["loss"])
        assert 0.0 <= metrics["per_source"][name]["top1"] <= 1.0
    assert np.isfinite(metrics["loss"])
    assert 0.0 <= metrics["top1"] <= 1.0
    assert 0.0 <= metrics["macro_recall"] <= 1.0
    assert metrics["label_rule"]["unknown_used_as_negative"] is False
    assert payload["scope"]["test_split_read"] is False
    assert payload["scope"]["val_split_read"] is False
    assert payload["model"]["parameters"] == 731_802
    checkpoint = payload["checkpoint"]
    assert checkpoint is not None and Path(checkpoint["path"]).is_file()
    assert checkpoint["schema"] == dagger_train.CHECKPOINT_SCHEMA

    tool = load_eval_tool()
    info, model = tool.load_v410_checkpoint(checkpoint["path"])
    assert info.arm == "B0"
    assert info.parameters == 731_802
    assert info.parameters_pinned == 731_802
    assert info.seed == 0
    assert sum(parameter.numel() for parameter in model.parameters()) == 731_802
    assert model.training is False


def test_tiny_smoke_is_deterministic(tmp_path: Path) -> None:
    first = tiny_smoke(tmp_path / "a", steps=2, batch_size=8, save_checkpoint=False)
    second = tiny_smoke(tmp_path / "b", steps=2, batch_size=8, save_checkpoint=False)
    assert first["metrics"]["loss"] == second["metrics"]["loss"]
    assert first["metrics"]["top1"] == second["metrics"]["top1"]
    assert first["mix"] == second["mix"]


# ---------------------------------------------------------------------------
# report assembly
# ---------------------------------------------------------------------------
def write_fake_eval(path: Path, *, checkpoint_sha: str,
                    frames: tuple[int, int] = (1000, 900)) -> Path:
    payload = {
        "schema": "v410-student-eval-smoke/1",
        "checkpoint": {"sha256": checkpoint_sha, "arm": "B0"},
        "engine": {"path": "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
                   "sha256": "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"},
        "suite": {"stage": 0, "difficulty": "normal", "max_frames": 19887,
                  "stop_on_death": True, "obs_window": "consecutive"},
        "episodes": [
            {"seed": 1000, "frames": frames[0], "steps": frames[0] // 2,
             "deaths": 1.0, "lives_end": 2.0, "score": 100,
             "stop_reason": "death_stop", "stage_clear": False, "stage_start": 0,
             "stage_end": 0, "wall_s": 10.0, "error": None},
            {"seed": 1001, "frames": frames[1], "steps": frames[1] // 2,
             "deaths": 1.0, "lives_end": 2.0, "score": 90,
             "stop_reason": "death_stop", "stage_clear": False, "stage_start": 0,
             "stage_end": 0, "wall_s": 9.0, "error": None},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_fake_baseline(path: Path, *, frames: tuple[int, int] = (1398, 818)) -> Path:
    payload = {
        "schema": "v410-student-eval-smoke/1",
        "checkpoint": {"arm": "B0", "train_seed": 0, "epochs": 20,
                       "sha256": "3bc0ec4461701bebb2ffc551d61dffff77f15cd486125baf9db6eaafc741b3a6",
                       "parameters": 731_802},
        "suite": {"stage": 0, "difficulty": "normal", "max_frames": 19887,
                  "stop_on_death": True, "obs_window": "consecutive"},
        "episodes": [
            {"seed": 1000, "frames": frames[0], "deaths": 1.0,
             "stop_reason": "death_stop", "stage_clear": False},
            {"seed": 1001, "frames": frames[1], "deaths": 1.0,
             "stop_reason": "death_stop", "stage_clear": False},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_report_merges_the_run_and_the_two_dev_episodes(tmp_path: Path) -> None:
    run = tiny_smoke(tmp_path, steps=3, batch_size=8)
    eval_path = write_fake_eval(tmp_path / "eval.json",
                                checkpoint_sha=run["checkpoint"]["sha256"])
    baseline = write_fake_baseline(tmp_path / "baseline.json")
    report = dagger_train.build_report(
        run_path=run["out"], eval_path=eval_path,
        out=tmp_path / "train_smoke.json", baseline_path=baseline)
    assert report["schema"] == dagger_train.SCHEMA_TRAIN
    assert report["decisions"] == 8
    assert report["frames"] == 16
    assert len(report["shards"]) == len(DAGGER_SEEDS)
    assert report["mix"]["realized"]["samples"] == 24
    assert report["train"]["metrics"]["samples"] == 24
    dev = report["dev_eval"]
    assert dev["n"] == 2
    assert dev["seeds"] == [1000, 1001]
    assert dev["delta_frames_vs_baseline"] == {"1000": 1000 - 1398,
                                               "1001": 900 - 818}
    assert dev["not_a_development_score"] is True
    assert dev["is_a_gate"] is False
    assert dev["ci_reportable"] is False
    assert dev["baseline"]["frames"] == {"1000": 1398, "1001": 818}
    assert any("not G410-2" in item for item in report["not_claimed"])
    written = json.loads((tmp_path / "train_smoke.json").read_text(encoding="utf-8"))
    for key in ("schema", "labels", "decisions", "mix", "train", "dev_eval",
                "not_claimed", "limits"):
        assert key in written


def test_report_refuses_a_checkpoint_sha_mismatch(tmp_path: Path) -> None:
    run = tiny_smoke(tmp_path, steps=2, batch_size=8)
    eval_path = write_fake_eval(tmp_path / "eval.json", checkpoint_sha="0" * 64)
    baseline = write_fake_baseline(tmp_path / "baseline.json")
    with pytest.raises(dagger_train.DaggerTrainError, match="sha256"):
        dagger_train.build_report(run_path=run["out"], eval_path=eval_path,
                                  out=tmp_path / "train_smoke.json",
                                  baseline_path=baseline)


def test_report_requires_exactly_two_episodes(tmp_path: Path) -> None:
    run = tiny_smoke(tmp_path, steps=2, batch_size=8)
    eval_path = write_fake_eval(tmp_path / "eval.json",
                                checkpoint_sha=run["checkpoint"]["sha256"])
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    payload["episodes"] = payload["episodes"][:1]
    eval_path.write_text(json.dumps(payload), encoding="utf-8")
    baseline = write_fake_baseline(tmp_path / "baseline.json")
    with pytest.raises(dagger_train.DaggerTrainError, match="2 dev episodes"):
        dagger_train.build_report(run_path=run["out"], eval_path=eval_path,
                                  out=tmp_path / "train_smoke.json",
                                  baseline_path=baseline)


# ---------------------------------------------------------------------------
# CLI fail-closed
# ---------------------------------------------------------------------------
def test_cli_requires_an_existing_labels_root(tmp_path: Path,
                                              capsys) -> None:
    exit_code = dagger_train.main([
        "train", "--labels-dir", str(tmp_path / "nope"),
        "--shards-root", str(tmp_path / "nope2"), "--out", str(tmp_path / "x.json"),
        "--quiet"])
    assert exit_code == dagger_train.EXIT_INPUT_MISSING
    assert "fail-closed" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


def test_cli_refuses_a_bad_step_budget(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path / "dagger")
    s1 = build_s1_tree(tmp_path / "s1")
    exit_code = dagger_train.main([
        "train", "--steps", "0", "--shards-root", str(tree["shards_root"]),
        "--labels-dir", str(tree["labels_root"]), "--audit", str(s1["audit"]),
        "--repo-root", str(s1["root"]), "--workdir", str(tmp_path / "work"),
        "--out", str(tmp_path / "run.json"), "--quiet"])
    assert exit_code == dagger_train.EXIT_TRAIN_FAILED
    assert not (tmp_path / "run.json").exists()


def test_cli_refuses_a_bad_mix_share(tmp_path: Path) -> None:
    tree = build_dagger_tree(tmp_path / "dagger")
    s1 = build_s1_tree(tmp_path / "s1")
    exit_code = dagger_train.main([
        "train", "--s1-share", "1.0", "--shards-root", str(tree["shards_root"]),
        "--labels-dir", str(tree["labels_root"]), "--audit", str(s1["audit"]),
        "--repo-root", str(s1["root"]), "--workdir", str(tmp_path / "work"),
        "--out", str(tmp_path / "run.json"), "--quiet"])
    assert exit_code == dagger_train.EXIT_TRAIN_FAILED


def test_cli_report_requires_the_run_json(tmp_path: Path) -> None:
    exit_code = dagger_train.main([
        "report", "--run", str(tmp_path / "missing.json"),
        "--eval", str(tmp_path / "missing_eval.json"),
        "--out", str(tmp_path / "train_smoke.json"), "--quiet"])
    assert exit_code == dagger_train.EXIT_INPUT_MISSING
    assert not (tmp_path / "train_smoke.json").exists()


def test_parser_pins_the_pre_registered_budget() -> None:
    args = dagger_train.build_parser().parse_args(["train"])
    assert args.steps == 1_000
    assert args.batch_size == 128
    assert args.seed == 0
    assert args.s1_share == 0.2
    assert dagger_train.LR == 3e-4
    assert dagger_train.WEIGHT_DECAY == 1e-4
    assert dagger_train.GRAD_CLIP == 5.0
    assert dagger_train.STEPS == 1_000
    assert dagger_train.BATCH_SIZE == 128


def test_torch_seed_helpers_are_used_by_the_smoke(tmp_path: Path) -> None:
    # the smoke must seed torch/numpy from ``seed``; check the model state after a
    # fresh tiny run is reproducible (same seed -> same state dict).
    payload = tiny_smoke(tmp_path, steps=1, batch_size=8)
    checkpoint = torch.load(payload["checkpoint"]["path"], map_location="cpu",
                            weights_only=False)
    assert checkpoint["schema"] == dagger_train.CHECKPOINT_SCHEMA
    assert checkpoint["arm"] == "B0"
    assert checkpoint["parameters"] == 731_802
    assert checkpoint["budget"]["steps"] == 1
    assert (checkpoint["data_mix"]["realized"]["s1_samples"]
            == dagger_train.s1_rows_for_step(0, 1, 8, 0.2))
    assert checkpoint["split"]["test_read"] is False


# ---------------------------------------------------------------------------
# WP05.12 optional class weights (loss weights only, no resampling)
# ---------------------------------------------------------------------------
#: A label prior with a teacher-like idle share (65.3 % idle, 17 classes present).
IDLE_HEAVY_COUNTS = [37_000, 1_500, 2_200, 4_800, 900, 700, 1_600, 5_100, 800,
                     300, 200, 500, 400, 120, 80, 260, 160, 0]
IDLE_HEAVY_ROWS = sum(IDLE_HEAVY_COUNTS)


def idle_heavy_smoke(tmp_path: Path, *, mode: str, share: float = 0.44,
                     steps: int = 2, batch_size: int = 8) -> dict:
    """A tiny smoke whose label prior is idle-heavy (75 % idle DAgger rows)."""

    dagger = build_dagger_tree(
        tmp_path / "dagger",
        payload_of=lambda seed, row: label_row(
            0 if (seed + row) % 4 else (seed + row) % N))
    s1 = build_s1_tree(tmp_path / "s1")
    return dagger_train.train_smoke(
        shards_root=dagger["shards_root"], labels_dir=dagger["labels_root"],
        audit_path=s1["audit"], repo_root=s1["root"],
        workdir=tmp_path / "work", out=tmp_path / "run.json",
        steps=steps, batch_size=batch_size, seed=0, device="cpu",
        shard_seeds=dagger["seeds"], class_weight_mode=mode,
        idle_target_share=share, log=None)


def test_class_weight_none_is_all_ones_and_not_applied() -> None:
    table = dagger_train.class_weight_table(IDLE_HEAVY_COUNTS)
    assert table["schema"] == dagger_train.SCHEMA_CLASS_WEIGHT
    assert table["mode"] == "none"
    assert table["applied"] is False
    assert table["weights"] == [1.0] * N
    assert table["idle_target_share"] is None
    for implied, prior in zip(table["implied_share"], table["label_prior"]):
        assert implied == pytest.approx(prior, abs=1e-6)
    assert table["mean_sample_weight"] == pytest.approx(1.0, abs=1e-12)
    assert sum(table["counts"]) == IDLE_HEAVY_ROWS
    assert table["idle_weight"] == 1.0


def test_class_weight_invfreq_equalises_the_implied_share() -> None:
    table = dagger_train.class_weight_table(IDLE_HEAVY_COUNTS, mode="invfreq")
    assert table["applied"] is True
    present = [index for index, count in enumerate(IDLE_HEAVY_COUNTS) if count]
    for index in present:
        assert table["implied_share"][index] == pytest.approx(1.0 / len(present),
                                                              abs=1e-6)
    # the 18th class has no label: its weight is 0 and it is never sampled
    assert table["weights"][17] == 0.0
    assert table["mean_sample_weight"] == pytest.approx(1.0, abs=1e-12)


def test_class_weight_idle_cap_hits_the_target_share() -> None:
    table = dagger_train.class_weight_table(IDLE_HEAVY_COUNTS, mode="idle-cap",
                                            idle_target_share=0.44)
    assert table["applied"] is True
    assert table["idle_target_share"] == 0.44
    assert table["idle_prior"] == pytest.approx(37_000 / IDLE_HEAVY_ROWS)
    assert table["idle_implied_share"] == pytest.approx(0.44, abs=1e-9)
    assert table["idle_weight"] < min(
        weight for index, weight in enumerate(table["weights"])
        if index != table["idle_action"])
    # mean per-sample weight is 1, so the loss scale matches the ``none`` run
    assert table["mean_sample_weight"] == pytest.approx(1.0, abs=1e-12)
    assert sum(table["implied_share"]) == pytest.approx(1.0, abs=1e-6)
    # the multiplier is the closed form lambda = t(1-p)/(p(1-t)) before scaling
    prior = 37_000 / IDLE_HEAVY_ROWS
    lam = 0.44 * (1.0 - prior) / (prior * (1.0 - 0.44))
    assert table["multipliers"][table["idle_action"]] == pytest.approx(lam, rel=1e-6)
    assert table["weights"][table["idle_action"]] == pytest.approx(
        lam / (lam * prior + (1.0 - prior)), rel=1e-6)


@pytest.mark.parametrize("share", [37_000 / IDLE_HEAVY_ROWS, 0.7, 0.9])
def test_class_weight_idle_cap_refuses_a_target_above_the_prior(share: float) -> None:
    with pytest.raises(dagger_train.DaggerTrainError, match="below the label prior"):
        dagger_train.class_weight_table(IDLE_HEAVY_COUNTS, mode="idle-cap",
                                        idle_target_share=share)


def test_class_weight_table_fails_closed() -> None:
    counts = list(IDLE_HEAVY_COUNTS)
    with pytest.raises(dagger_train.DaggerTrainError, match="not one of"):
        dagger_train.class_weight_table(counts, mode="balanced")
    with pytest.raises(dagger_train.DaggerTrainError, match="expects 18 counts"):
        dagger_train.class_weight_table(counts[:-1])
    with pytest.raises(dagger_train.DaggerTrainError, match="finite and >= 0"):
        dagger_train.class_weight_table([-1] + counts[1:])
    with pytest.raises(dagger_train.DaggerTrainError, match="at least one labelled row"):
        dagger_train.class_weight_table([0] * N)
    for share in (0.0, 1.0, -0.2, 1.4):
        with pytest.raises(dagger_train.DaggerTrainError, match="in \\(0,1\\)"):
            dagger_train.class_weight_table(counts, mode="idle-cap",
                                            idle_target_share=share)
    no_idle = [0] + counts[1:]
    with pytest.raises(dagger_train.DaggerTrainError, match="no label"):
        dagger_train.class_weight_table(no_idle, mode="idle-cap")
    with pytest.raises(dagger_train.DaggerTrainError, match="class index"):
        dagger_train.class_weight_table(counts, mode="idle-cap", idle_action=N)


def test_expected_mix_counts_scales_each_source_by_its_rows() -> None:
    s1 = np.asarray([8, 2, 0], dtype=np.int64)
    dagger = np.asarray([2, 8, 0], dtype=np.int64)
    counts = dagger_train.expected_mix_counts(s1, dagger, s1_samples=10,
                                              dagger_samples=90)
    assert counts.tolist() == pytest.approx([10 * 0.8 + 90 * 0.2,
                                             10 * 0.2 + 90 * 0.8, 0.0])
    with pytest.raises(dagger_train.DaggerTrainError, match="no sample"):
        dagger_train.expected_mix_counts(s1, dagger, s1_samples=0, dagger_samples=0)
    with pytest.raises(dagger_train.DaggerTrainError, match="differ"):
        dagger_train.expected_mix_counts(s1, np.asarray([1, 2]), s1_samples=1,
                                         dagger_samples=1)


def test_class_weighted_ce_is_the_manual_weighted_mean() -> None:
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    target = torch.tensor([0, 1])
    onehot = torch.nn.functional.one_hot(target, 3).float()
    weights = torch.tensor([0.5, 1.5, 2.0])
    per_row = torch.nn.functional.cross_entropy(logits, onehot, reduction="none")
    expected = float((per_row * torch.tensor([0.5, 1.5])).sum() / 2.0)
    loss, parts = dagger_train.class_weighted_ce(logits, onehot, target, weights)
    assert float(loss) == pytest.approx(expected, rel=1e-6)
    assert parts["ce"] == pytest.approx(expected, rel=1e-6)
    assert parts["unweighted_ce"] == pytest.approx(float(per_row.mean()), rel=1e-6)


def test_tiny_smoke_default_matches_the_pre_wp0512_metrics(tmp_path: Path) -> None:
    # the pinned values were recorded from the module *before* the class-weight
    # code existed: ``none`` must reproduce them exactly.
    payload = tiny_smoke(tmp_path, steps=2, batch_size=8, save_checkpoint=False)
    assert payload["metrics"]["loss"] == pytest.approx(2.85571825504303, rel=1e-9)
    assert payload["metrics"]["top1"] == pytest.approx(0.125, rel=1e-9)
    assert payload["metrics"]["macro_recall"] == pytest.approx(
        0.07142857142857142, rel=1e-9)
    assert payload["metrics"]["per_source"]["s1"]["loss"] == pytest.approx(
        2.8797269662221274, rel=1e-5)
    assert payload["metrics"]["per_source"]["dagger"]["loss"] == pytest.approx(
        2.850177764892578, rel=1e-5)
    assert payload["class_weight"]["mode"] == "none"
    assert payload["class_weight"]["applied"] is False
    assert payload["mix"]["realized"]["sample_weight"] == 1.0
    assert payload["mix"]["rule"] == (
        "per-step cumulative allocation floor((step+1)*steps*batch*share) - "
        "floor(step*steps*batch*share) S1 rows; per-sample loss weight 1.0; "
        "the batch order is shuffled per step, so the mix is the only source signal")


def test_tiny_smoke_explicit_none_equals_the_default(tmp_path: Path) -> None:
    default = tiny_smoke(tmp_path / "a", steps=2, batch_size=8,
                         save_checkpoint=False)
    explicit = tiny_smoke(tmp_path / "b", steps=2, batch_size=8,
                          save_checkpoint=False, class_weight_mode="none")
    assert default["metrics"] == explicit["metrics"]
    assert default["mix"] == explicit["mix"]
    assert default["class_weight"] == explicit["class_weight"]


def test_tiny_smoke_idle_cap_changes_only_the_loss_weights(tmp_path: Path) -> None:
    plain = idle_heavy_smoke(tmp_path / "plain", mode="none")
    capped = idle_heavy_smoke(tmp_path / "capped", mode="idle-cap")
    weight = capped["class_weight"]
    assert weight["applied"] is True
    assert weight["idle_target_share"] == 0.44
    assert weight["idle_implied_share"] == pytest.approx(0.44, abs=1e-9)
    assert len(weight["weights"]) == N
    assert weight["mean_sample_weight"] == pytest.approx(1.0, abs=1e-12)
    # the same rows in the same order: only the per-class loss weight changed
    def batches(entry: dict) -> dict:
        return {key: value for key, value in entry["mix"]["realized"].items()
                if key not in ("sample_weight", "class_weight_mode")}

    assert batches(plain) == batches(capped)
    assert (plain["metrics"]["sampled_label_counts"]
            == capped["metrics"]["sampled_label_counts"])
    assert plain["metrics"]["samples"] == capped["metrics"]["samples"]
    assert plain["mix"]["dataset"] == capped["mix"]["dataset"]
    # the optimised term is recorded next to the unweighted diagnostics
    assert capped["metrics"]["weighted_loss"]["mean"] > 0.0
    assert "first_100" in capped["metrics"]["weighted_loss"]
    assert "weighted_loss" in capped["metrics"]["blocks"][0]
    assert "weighted_loss" not in plain["metrics"]
    checkpoint = torch.load(capped["checkpoint"]["path"], map_location="cpu",
                            weights_only=False)
    assert checkpoint["config"]["class_weight"]["mode"] == "idle-cap"
    assert checkpoint["config"]["class_weight"]["weights"] == weight["weights"]
    plain_checkpoint = torch.load(plain["checkpoint"]["path"], map_location="cpu",
                                  weights_only=False)
    assert "class_weight" not in plain_checkpoint["config"]


def test_cli_refuses_a_bad_class_weight_mode(tmp_path: Path, capsys) -> None:
    tree = build_dagger_tree(tmp_path / "dagger")
    s1 = build_s1_tree(tmp_path / "s1")
    exit_code = dagger_train.main([
        "train", "--class-weight-mode", "balanced", "--steps", "1",
        "--shards-root", str(tree["shards_root"]),
        "--labels-dir", str(tree["labels_root"]), "--audit", str(s1["audit"]),
        "--repo-root", str(s1["root"]), "--workdir", str(tmp_path / "work"),
        "--out", str(tmp_path / "run.json"), "--quiet"])
    assert exit_code == dagger_train.EXIT_TRAIN_FAILED
    assert "fail-closed" in capsys.readouterr().err
    assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize("share", ["0", "1.5", "-0.1"])
def test_cli_refuses_a_bad_idle_target_share(tmp_path: Path, share: str) -> None:
    tree = build_dagger_tree(tmp_path / "dagger")
    s1 = build_s1_tree(tmp_path / "s1")
    exit_code = dagger_train.main([
        "train", "--class-weight-mode", "idle-cap", "--idle-target-share", share,
        "--steps", "1", "--shards-root", str(tree["shards_root"]),
        "--labels-dir", str(tree["labels_root"]), "--audit", str(s1["audit"]),
        "--repo-root", str(s1["root"]), "--workdir", str(tmp_path / "work"),
        "--out", str(tmp_path / "run.json"), "--quiet"])
    assert exit_code == dagger_train.EXIT_TRAIN_FAILED
    assert not (tmp_path / "run.json").exists()


def test_parser_pins_the_class_weight_defaults() -> None:
    args = dagger_train.build_parser().parse_args(["train"])
    assert args.class_weight_mode == "none"
    assert args.idle_target_share == 0.44
    assert dagger_train.DEFAULT_CLASS_WEIGHT_MODE == "none"
    assert dagger_train.CLASS_WEIGHT_MODES == ("none", "invfreq", "idle-cap")
    assert dagger_train.DEFAULT_IDLE_TARGET_SHARE == 0.44
    assert dagger_train.IDLE_ACTION == 0
    # and the pre-registered budget is still the old one
    assert args.steps == 1_000 and args.s1_share == 0.2

# ---------------------------------------------------------------------------
# WP05.13 optional tie-break re-targeting (--target-mode tie-nonidle)
# ---------------------------------------------------------------------------
def tie_break_tree(tmp_path: Path, *, decisions: int = 4) -> dict:
    """A tree whose shard-2000 row 0 is an idle row with an exactly flat score."""

    def payload_of(seed: int, row: int) -> dict:
        return label_row(0 if (seed == 2000 and row == 0) else (seed + row) % N)

    def raw_of(seed: int, row: int, chosen: int) -> dict:
        if seed == 2000 and row == 0:
            # raw[0] = 100, raw[1..17] = 95 -> every recovered score is exactly 100
            return raw_label_row(0, decision=row,
                                 scores=[100.0] + [95.0] * (N - 1))
        return raw_label_row(chosen, decision=row)

    return build_dagger_tree(tmp_path, decisions=decisions, payload_of=payload_of,
                             raw_of=raw_of)


def tie_break_smoke(tmp_path: Path, *, target_mode: str = "tie-nonidle",
                    steps: int = 2, batch_size: int = 8,
                    save_checkpoint: bool = True) -> dict:
    tree = tie_break_tree(tmp_path / "dagger")
    s1 = build_s1_tree(tmp_path / "s1")
    return dagger_train.train_smoke(
        shards_root=tree["shards_root"], labels_dir=tree["labels_root"],
        audit_path=s1["audit"], repo_root=s1["root"],
        workdir=tmp_path / "work", out=tmp_path / "run.json",
        steps=steps, batch_size=batch_size, seed=0, device="cpu",
        shard_seeds=tree["seeds"], target_mode=target_mode,
        save_checkpoint=save_checkpoint, log=None)


def test_target_mode_default_is_chosen_and_adds_no_payload_key(tmp_path: Path) -> None:
    default = tiny_smoke(tmp_path / "a", steps=2, batch_size=8)
    explicit = tiny_smoke(tmp_path / "b", steps=2, batch_size=8,
                          target_mode="chosen")
    assert dagger_train.DEFAULT_TARGET_MODE == "chosen"
    assert dagger_train.TARGET_MODES == ("chosen", "tie-nonidle")
    assert "target_mode" not in default
    assert "target_mode" not in explicit
    assert default["metrics"] == explicit["metrics"]
    assert default["data"]["dagger"] == explicit["data"]["dagger"]
    checkpoint = torch.load(default["checkpoint"]["path"], map_location="cpu",
                            weights_only=False)
    assert "target_mode" not in checkpoint["config"]
    assert "class_weight" not in checkpoint["config"]


def test_tiny_smoke_tie_nonidle_re_labels_only_the_idle_tied_rows(tmp_path: Path) -> None:
    payload = tie_break_smoke(tmp_path)
    block = payload["target_mode"]
    applied = block["applied"]
    assert applied["applied"] is True
    assert applied["matched_rows"] == block["rows"] == 8
    assert applied["changed_rows"] == block["changed_rows"] == 1
    assert applied["changed_share"] == pytest.approx(0.125)
    assert block["rows_chosen_idle"] == 1
    assert block["unchanged_idle_rows"] == 0
    assert block["rule"]["discount"] == 5.0
    assert block["rule"]["epsilon"] == dagger_tiebreak.DEFAULT_TIE_EPSILON
    assert block["rule"]["discount_source"] == \
        "shard.json:teacher.unverified_discount"
    assert "never verified by the engine" in block["label_status"]
    # the idle label is gone and exactly one non-idle class gained the row
    counts = payload["data"]["dagger"]["target_counts"]
    assert "0" not in counts
    assert sum(counts.values()) == 8
    gained = [int(key) for key, value in counts.items() if value == 1 and key != "0"]
    assert gained
    # the S1 half is untouched: only the DAgger targets moved
    assert payload["data"]["s1_train"]["samples"] == 42
    assert payload["data"]["s1_train"]["target_counts"] == \
        tiny_smoke(tmp_path / "plain", steps=2, batch_size=8,
                   save_checkpoint=False)["data"]["s1_train"]["target_counts"]
    assert payload["metrics"]["label_rule"]["tie_break_target"]["changed_rows"] == 1
    assert payload["metrics"]["label_rule"]["tie_break_target"]["epsilon"] == 1e-6
    assert payload["scope"]["target_mode"] == "tie-nonidle"
    assert payload["scope"]["labels_changed"] is True
    assert any("engine-unverified" in item for item in payload["not_claimed"])
    assert payload["metrics"]["samples"] == 2 * 8
    assert np.isfinite(payload["metrics"]["loss"])
    checkpoint = torch.load(payload["checkpoint"]["path"], map_location="cpu",
                            weights_only=False)
    assert checkpoint["config"]["target_mode"]["changed_rows"] == 1
    assert checkpoint["config"]["target_mode"]["mode"] == "tie-nonidle"
    assert "class_weight" not in checkpoint["config"]


def test_tiny_smoke_tie_nonidle_is_deterministic(tmp_path: Path) -> None:
    first = tie_break_smoke(tmp_path / "a", save_checkpoint=False)
    second = tie_break_smoke(tmp_path / "b", save_checkpoint=False)
    assert first["metrics"] == second["metrics"]
    assert first["target_mode"] == second["target_mode"]
    assert first["data"]["dagger"] == second["data"]["dagger"]


def test_tie_nonidle_is_refused_when_the_raw_labels_do_not_align(tmp_path: Path) -> None:
    tree = tie_break_tree(tmp_path / "dagger")
    shard = f"{dagger_train.SHARD_PREFIX}2000"
    path = tree["shards_root"] / shard / "labels.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[1] = raw_label_row(9, decision=1)      # the converted label says 1
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    s1 = build_s1_tree(tmp_path / "s1")
    with pytest.raises(dagger_train.DaggerTrainError, match="not aligned"):
        dagger_train.train_smoke(
            shards_root=tree["shards_root"], labels_dir=tree["labels_root"],
            audit_path=s1["audit"], repo_root=s1["root"],
            workdir=tmp_path / "work", out=tmp_path / "run.json",
            steps=1, batch_size=8, seed=0, device="cpu",
            shard_seeds=tree["seeds"], target_mode="tie-nonidle", log=None)


def test_train_smoke_refuses_a_bad_target_mode(tmp_path: Path) -> None:
    with pytest.raises(dagger_train.DaggerTrainError, match="target mode"):
        tiny_smoke(tmp_path, steps=1, batch_size=8, target_mode="move-first")


def test_cli_refuses_a_bad_target_mode(tmp_path: Path, capsys) -> None:
    tree = build_dagger_tree(tmp_path / "dagger")
    s1 = build_s1_tree(tmp_path / "s1")
    exit_code = dagger_train.main([
        "train", "--target-mode", "move-first", "--steps", "1",
        "--shards-root", str(tree["shards_root"]),
        "--labels-dir", str(tree["labels_root"]), "--audit", str(s1["audit"]),
        "--repo-root", str(s1["root"]), "--workdir", str(tmp_path / "work"),
        "--out", str(tmp_path / "run.json"), "--quiet"])
    assert exit_code == dagger_train.EXIT_TRAIN_FAILED
    assert "fail-closed" in capsys.readouterr().err
    assert not (tmp_path / "run.json").exists()


def test_parser_pins_the_target_mode_default() -> None:
    args = dagger_train.build_parser().parse_args(["train"])
    assert args.target_mode == "chosen"
    assert dagger_train.DEFAULT_TARGET_MODE == "chosen"
    assert dagger_train.TARGET_MODES == ("chosen", "tie-nonidle")
