"""WP05.13 tests -- tie-break re-targeting of DAgger label rows, CPU only, no engine.

What is pinned here, on synthetic shard directories (never the real 182 MB shards):

* the **score recovery** -- ``true[i] = raw_geo_score[i] + discount * (i != chosen)``,
  with the discount taken from ``shard.json:teacher.unverified_discount`` and any
  refusal path (missing block, missing key, negative/non-finite value, mixed values
  across shards) raising instead of assuming 5.0;
* the **maximiser set** -- ``{i : max - true[i] <= epsilon}``, the recorded epsilon
  and the fact that a tighter epsilon yields a subset;
* the **gate** -- only ``chosen == 0`` rows that are *in* their own maximiser set
  and have at least one non-idle maximiser are re-labelled; a non-idle ``chosen``
  row, an idle row whose tie set is ``{0}``, and a row whose chosen is not a
  maximiser at all all keep their original label;
* the **rotation** -- ``(row_index + stable_row_hash) % len(non_idle_tied)`` covers
  the whole tied set (not its first member) and is reproducible across calls;
* the **alignment** -- ``apply_to_targets`` refuses a key the plan does not cover, a
  label target that disagrees with the plan's ``chosen``, and a length mismatch;
* the **audit** -- the plan keeps the original chosen and the full tie set per row,
  writes a per-row JSONL, and its histograms sum to the plan rows;
* the **CLI** -- a plan is written, and a bad input returns the fail-closed exit code.

No test starts the engine, reads the real shards or writes outside ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from touhou_rl.v410.dagger import tiebreak

N = tiebreak.N_ACTIONS
SEED = 2000
SHARD = f"{tiebreak.SHARD_PREFIX}{SEED}"
DISCOUNT = 5.0


# ---------------------------------------------------------------------------
# synthetic raw shards
# ---------------------------------------------------------------------------
def raw_row(chosen: int, *, decision: int = 0, scores: list[float] | None = None
            ) -> dict:
    """One raw ``labels.jsonl`` row (the *discounted* score array)."""

    if scores is None:
        scores = [100.0] * N
        if chosen >= 0:
            scores[chosen] = 106.0
    return {
        "decision": int(decision),
        "chosen": int(chosen),
        "raw_geo_score": [float(value) for value in scores],
    }


def flat_idle_row(decision: int = 0) -> dict:
    """chosen == 0 with an exactly flat *undiscounted* score (all 18 tied).

    ``raw[0] = 100`` and ``raw[i] = 95`` for the 17 unverified candidates: adding
    the 5.0 discount back makes every recovered score 100.
    """

    return raw_row(0, decision=decision, scores=[100.0] + [95.0] * (N - 1))


def idle_unique_row(decision: int = 0) -> dict:
    """chosen == 0 with a strictly better score than every other candidate."""

    return raw_row(0, decision=decision)


def move_row(action: int, decision: int = 0) -> dict:
    """A non-idle ``chosen`` that is strictly the best action."""

    return raw_row(action, decision=decision)


def idle_tied_with_move_row(action: int, decision: int = 0) -> dict:
    """chosen == 0 whose only tied non-idle candidate is ``action``."""

    scores = [90.0] * N
    scores[0] = 100.0
    scores[action] = 95.0
    return raw_row(0, decision=decision, scores=scores)


def write_shard(root: Path, rows: list[dict], *, seed: int = SEED,
                discount: float | None = DISCOUNT, name: str | None = None,
                decisions: int | None = None) -> Path:
    shard = name or f"{tiebreak.SHARD_PREFIX}{seed}"
    shard_dir = root / shard
    shard_dir.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "schema": tiebreak.SHARD_SCHEMA,
        "name": shard,
        "seed": seed,
        "stage": 0,
        "complete": True,
        "decisions": len(rows) if decisions is None else int(decisions),
        "frames": (len(rows) if decisions is None else int(decisions)) * 2,
        "frames_per_decision": 2,
        "labels": {"rows": len(rows), "sha256": "a" * 64},
        "obs": {"rows": len(rows)},
        "teacher": {"horizon": 32, "verify_k": 1},
    }
    if discount is not None:
        payload["teacher"]["unverified_discount"] = float(discount)
    (shard_dir / "shard.json").write_text(json.dumps(payload), encoding="utf-8")
    with open(shard_dir / "labels.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return shard_dir


# ---------------------------------------------------------------------------
# score recovery
# ---------------------------------------------------------------------------
def test_score_recovery_adds_the_discount_back_on_the_unverified_candidates() -> None:
    raw = [100.0] * N
    raw[3] = 106.0
    true = tiebreak.recover_true_scores(raw, 3, DISCOUNT)
    assert true[3] == pytest.approx(106.0)
    assert all(value == pytest.approx(105.0) for index, value in enumerate(true)
               if index != 3)
    assert tiebreak.maximiser_set(true) == (3,)
    # a zero discount is the identity: the stored array is already undiscounted
    assert tiebreak.recover_true_scores(raw, 3, 0.0) == raw


def test_score_recovery_fails_closed_on_bad_inputs() -> None:
    raw = [100.0] * N
    with pytest.raises(tiebreak.TieBreakError, match="not an int"):
        tiebreak.recover_true_scores(raw, True, DISCOUNT)
    with pytest.raises(tiebreak.TieBreakError, match="candidate index"):
        tiebreak.recover_true_scores(raw, N, DISCOUNT)
    with pytest.raises(tiebreak.TieBreakError, match="negative"):
        tiebreak.recover_true_scores(raw, 0, -1.0)
    with pytest.raises(tiebreak.TieBreakError, match="not finite"):
        tiebreak.recover_true_scores(raw, 0, float("nan"))
    with pytest.raises(tiebreak.TieBreakError, match="expected 18"):
        tiebreak.recover_true_scores(raw[:-1], 0, DISCOUNT)
    broken = list(raw)
    broken[4] = float("inf")
    with pytest.raises(tiebreak.TieBreakError, match="raw_geo_score\\[4\\]"):
        tiebreak.recover_true_scores(broken, 0, DISCOUNT)


# ---------------------------------------------------------------------------
# maximiser set / epsilon
# ---------------------------------------------------------------------------
def test_maximiser_set_uses_the_recorded_epsilon() -> None:
    scores = [10.0] + [10.0 - 5e-7] + [10.0 - 2e-6] + [9.0] * (N - 3)
    assert tiebreak.maximiser_set(scores, 1e-6) == (0, 1)
    assert tiebreak.maximiser_set(scores, 1e-9) == (0,)
    assert tiebreak.maximiser_set(scores, 0.0) == (0,)
    assert tiebreak.maximiser_set(scores, 1e-3) == (0, 1, 2)
    assert tiebreak.maximiser_set(scores, 0.5) == (0, 1, 2)
    assert tiebreak.maximiser_set(scores, 1.5) == tuple(range(N))
    with pytest.raises(tiebreak.TieBreakError, match="negative"):
        tiebreak.maximiser_set(scores, -1e-6)
    with pytest.raises(tiebreak.TieBreakError, match="expected 18"):
        tiebreak.maximiser_set([1.0, 2.0])


# ---------------------------------------------------------------------------
# the gate: only idle-tied rows move
# ---------------------------------------------------------------------------
def test_only_idle_rows_with_a_non_idle_maximiser_are_re_targeted(tmp_path: Path) -> None:
    write_shard(tmp_path, [
        flat_idle_row(0),          # flat: the tie set is {0..17}
        idle_unique_row(1),        # idle is the unique best
        move_row(5, 2),            # non-idle chosen: never re-labelled
    ])
    plan = tiebreak.build_overrides(tmp_path, [SEED])
    chosen = [row.chosen for row in plan.rows]
    targets = [row.target for row in plan.rows]
    assert chosen == [0, 0, 5]
    assert targets[1] == 0                      # idle is the unique best: unchanged
    assert targets[2] == 5                      # non-idle chosen: never re-labelled
    assert targets[0] != 0 and 1 <= targets[0] < N
    assert plan.rows[0].tie_set == tuple(range(N))
    assert plan.summary()["changed_rows"] == 1
    assert plan.summary()["rows_chosen_idle"] == 2
    assert plan.summary()["unchanged_idle_rows"] == 1
    # the original chosen is preserved for audit even on a changed row
    assert plan.rows[0].as_json()["chosen"] == 0
    assert plan.rows[0].as_json()["changed"] is True


def test_the_target_is_always_inside_the_tie_set_and_non_idle(tmp_path: Path) -> None:
    rows = [flat_idle_row(index) for index in range(6)]
    rows.append(idle_tied_with_move_row(2, 6))
    write_shard(tmp_path, rows)
    plan = tiebreak.build_overrides(tmp_path, [SEED])
    for row in plan.rows:
        assert row.chosen == 0
        assert row.target in row.tie_set
        assert row.target != 0
    # the one targeted tied move is candidate 2, and only candidate 2
    assert plan.rows[6].target == 2


# ---------------------------------------------------------------------------
# rotation coverage / determinism
# ---------------------------------------------------------------------------
def test_rotation_covers_the_whole_tie_set_deterministically(tmp_path: Path) -> None:
    rows = [flat_idle_row(index) for index in range(17 * 10)]
    write_shard(tmp_path, rows)
    first = tiebreak.build_overrides(tmp_path, [SEED])
    again = tiebreak.build_overrides(tmp_path, [SEED])
    targets = [row.target for row in first.rows]
    assert [row.target for row in again.rows] == targets        # reproducible
    assert set(targets) == set(range(1, N))                     # every tier covered
    counts = [targets.count(index) for index in range(1, N)]
    assert sum(counts) == 17 * 10
    # the SHA-256 ordinal is uniform only in expectation: assert it is not collapsed
    # onto a subset (the exact per-row mapping is checked below).
    assert min(counts) >= 3 and max(counts) <= 25
    # the ordinal is exactly the documented formula over the ascending tie set
    pool = list(range(1, N))
    for row_index, target in enumerate(targets):
        ordinal = (row_index + tiebreak.stable_row_hash(SHARD, row_index)) % len(pool)
        assert target == pool[ordinal]


def test_stable_row_hash_is_process_independent() -> None:
    assert tiebreak.stable_row_hash(SHARD, 7) == tiebreak.stable_row_hash(SHARD, 7)
    assert tiebreak.stable_row_hash(SHARD, 7) != tiebreak.stable_row_hash(SHARD, 8)
    assert tiebreak.stable_row_hash(SHARD, 7) != tiebreak.stable_row_hash("other", 7)
    # the documented construction: the first 16 hex digits of sha256("<shard>:<row>")
    import hashlib
    expected = int(hashlib.sha256(f"{SHARD}:7".encode("utf-8")).hexdigest()[:16], 16)
    assert tiebreak.stable_row_hash(SHARD, 7) == expected


# ---------------------------------------------------------------------------
# the plan: discount source, counts, per-row audit
# ---------------------------------------------------------------------------
def test_plan_reads_the_discount_from_the_shard_and_keeps_the_tie_set(tmp_path: Path) -> None:
    write_shard(tmp_path, [flat_idle_row(0), idle_unique_row(1), move_row(4, 2)],
                discount=5.0)
    plan = tiebreak.build_overrides(tmp_path, [SEED])
    summary = plan.summary()
    assert summary["schema"] == tiebreak.SCHEMA_PLAN
    assert summary["rule"]["discount"] == 5.0
    assert summary["rule"]["discount_source"] == "shard.json:teacher.unverified_discount"
    assert summary["rule"]["epsilon"] == tiebreak.DEFAULT_TIE_EPSILON
    assert summary["rule"]["verify_k"] == 1
    assert summary["rows"] == 3
    assert sum(summary["targets_before"]) == 3
    assert sum(summary["targets_after"]) == 3
    assert summary["aggregates"]["idle_before"] == pytest.approx(2 / 3)
    assert summary["aggregates"]["idle_after"] == pytest.approx(1 / 3)
    assert summary["not_claimed"]
    row = plan.rows[0]
    assert row.tie_set == tuple(range(N)) and row.chosen == 0
    rows_path = plan.write_rows(tmp_path / "rows.jsonl")
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    stored = json.loads(lines[0])
    assert stored["chosen"] == 0 and stored["tie_set"] == list(range(N))
    assert stored["target"] == row.target


def test_plan_records_the_explicit_discount_argument(tmp_path: Path) -> None:
    write_shard(tmp_path, [flat_idle_row(0)], discount=None)
    plan = tiebreak.build_overrides(tmp_path, [SEED], discount=5.0)
    assert plan.summary()["rule"]["discount_source"] == "argument"
    assert plan.summary()["rule"]["discount"] == 5.0


# ---------------------------------------------------------------------------
# fail-closed paths
# ---------------------------------------------------------------------------
def test_plan_fails_closed_on_a_missing_or_bad_shard(tmp_path: Path) -> None:
    with pytest.raises(tiebreak.TieBreakError, match="missing DAgger shards root"):
        tiebreak.build_overrides(tmp_path / "nope", [SEED])
    with pytest.raises(tiebreak.TieBreakError, match="missing DAgger shard"):
        tiebreak.build_overrides(tmp_path, [SEED])
    shard_dir = write_shard(tmp_path, [raw_row(0)])
    (shard_dir / "labels.jsonl").unlink()
    with pytest.raises(tiebreak.TieBreakError, match="missing raw labels"):
        tiebreak.build_overrides(tmp_path, [SEED])


def test_plan_fails_closed_when_the_discount_cannot_be_read(tmp_path: Path) -> None:
    write_shard(tmp_path, [raw_row(0)], discount=None)
    with pytest.raises(tiebreak.TieBreakError, match="unverified_discount is missing"):
        tiebreak.build_overrides(tmp_path, [SEED])


def test_plan_fails_closed_on_a_negative_or_non_finite_discount(tmp_path: Path) -> None:
    write_shard(tmp_path, [raw_row(0)], discount=-5.0)
    with pytest.raises(tiebreak.TieBreakError, match="negative"):
        tiebreak.build_overrides(tmp_path, [SEED])
    write_shard(tmp_path, [raw_row(0)], discount=float("inf"))
    with pytest.raises(tiebreak.TieBreakError, match="not finite"):
        tiebreak.build_overrides(tmp_path, [SEED])


def test_plan_fails_closed_on_mixed_discounts(tmp_path: Path) -> None:
    write_shard(tmp_path, [raw_row(0)], seed=2000, discount=5.0)
    write_shard(tmp_path, [raw_row(0)], seed=2001, discount=4.0)
    with pytest.raises(tiebreak.TieBreakError, match="mixed plan|!="):
        tiebreak.build_overrides(tmp_path, [2000, 2001])


def test_plan_fails_closed_on_bad_rows(tmp_path: Path) -> None:
    write_shard(tmp_path, [raw_row(0)], decisions=2)
    with pytest.raises(tiebreak.TieBreakError, match="declares 2 decisions"):
        tiebreak.build_overrides(tmp_path, [SEED])
    write_shard(tmp_path, [{"decision": 0, "chosen": N,
                            "raw_geo_score": [100.0] * N}])
    with pytest.raises(tiebreak.TieBreakError, match="candidate index"):
        tiebreak.build_overrides(tmp_path, [SEED])
    write_shard(tmp_path, [raw_row(0, scores=[100.0] * (N - 1))])
    with pytest.raises(tiebreak.TieBreakError, match="expected 18"):
        tiebreak.build_overrides(tmp_path, [SEED])
    write_shard(tmp_path, [{"decision": 0, "chosen": 0,
                            "raw_geo_score": [100.0] * (N - 1) + ["x"]}])
    with pytest.raises(tiebreak.TieBreakError, match="not a number"):
        tiebreak.build_overrides(tmp_path, [SEED])
    write_shard(tmp_path, [{"decision": 0, "chosen": "0",
                            "raw_geo_score": [100.0] * N}])
    with pytest.raises(tiebreak.TieBreakError, match="chosen"):
        tiebreak.build_overrides(tmp_path, [SEED])
    (tmp_path / SHARD / "labels.jsonl").write_text('{"chosen": 0}\n\n', encoding="utf-8")
    with pytest.raises(tiebreak.TieBreakError, match="blank line"):
        tiebreak.build_overrides(tmp_path, [SEED])


def test_a_row_whose_chosen_is_not_a_maximiser_is_left_untouched(tmp_path: Path) -> None:
    # a score array that breaks the documented convention is *not* a tie row: it
    # keeps its label and is counted, never re-labelled from a set it is not in.
    rows = [{"decision": 0, "chosen": 0, "raw_geo_score": [100.0] * N}]
    rows[0]["raw_geo_score"][1] = 200.0
    write_shard(tmp_path, rows)
    plan = tiebreak.build_overrides(tmp_path, [SEED])
    assert plan.rows[0].chosen == 0 and plan.rows[0].target == 0
    summary = plan.summary()
    assert summary["rows_chosen_not_maximiser"] == 1
    assert summary["rows_idle_tied"] == 0
    assert summary["changed_rows"] == 0


def test_plan_refuses_bad_seeds_and_epsilon(tmp_path: Path) -> None:
    write_shard(tmp_path, [raw_row(0)])
    for seeds in ([], [0], [-1], [True], [2000, 2000]):
        with pytest.raises(tiebreak.TieBreakError):
            tiebreak.build_overrides(tmp_path, seeds)
    with pytest.raises(tiebreak.TieBreakError, match="negative"):
        tiebreak.build_overrides(tmp_path, [SEED], epsilon=-1e-6)
    with pytest.raises(tiebreak.TieBreakError, match="not finite"):
        tiebreak.build_overrides(tmp_path, [SEED], epsilon=float("nan"))


def test_parse_seed_spec_accepts_ranges_and_lists() -> None:
    assert tiebreak.parse_seed_spec("2025-2027") == [2025, 2026, 2027]
    assert tiebreak.parse_seed_spec("2025,2027") == [2025, 2027]
    assert tiebreak.parse_seed_spec("2025-2026,2030") == [2025, 2026, 2030]
    with pytest.raises(tiebreak.TieBreakError, match="reversed"):
        tiebreak.parse_seed_spec("2027-2025")
    with pytest.raises(tiebreak.TieBreakError, match="duplicate"):
        tiebreak.parse_seed_spec("2025,2025")


# ---------------------------------------------------------------------------
# alignment against the trainer's own label rows
# ---------------------------------------------------------------------------
def test_apply_to_targets_re_labels_and_verifies_alignment(tmp_path: Path) -> None:
    write_shard(tmp_path, [flat_idle_row(0), idle_unique_row(1), move_row(3, 2)])
    plan = tiebreak.build_overrides(tmp_path, [SEED])
    keys = [(SHARD, row) for row in range(3)]
    targets = [0, 0, 3]
    new, audit = tiebreak.apply_to_targets(plan, keys, targets)
    assert len(new) == 3
    assert new[0] != 0 and new[1] == 0 and new[2] == 3
    assert audit["matched_rows"] == 3 and audit["changed_rows"] == 1
    assert audit["targets_before"][0] == 2 and audit["targets_after"][0] == 1
    assert audit["alignment"]["mismatched_rows"] == 0
    assert audit["per_shard_changed"] == {SHARD: 1}
    # unchanged rows are literally the same integers
    assert new[1] == targets[1] and new[2] == targets[2]


def test_apply_to_targets_fails_closed_on_misalignment(tmp_path: Path) -> None:
    write_shard(tmp_path, [flat_idle_row(0), move_row(4, 1)])
    plan = tiebreak.build_overrides(tmp_path, [SEED])
    keys = [(SHARD, 0), (SHARD, 1)]
    with pytest.raises(tiebreak.TieBreakError, match="targets: cannot align"):
        tiebreak.apply_to_targets(plan, keys, [0])
    with pytest.raises(tiebreak.TieBreakError, match="not covered"):
        tiebreak.apply_to_targets(plan, [(SHARD, 9)], [0])
    with pytest.raises(tiebreak.TieBreakError, match="not aligned"):
        tiebreak.apply_to_targets(plan, keys, [0, 9])
    with pytest.raises(tiebreak.TieBreakError, match="not aligned"):
        tiebreak.apply_to_targets(plan, [(SHARD, 0)], [5])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_writes_the_plan_and_the_optional_row_audit(tmp_path: Path) -> None:
    write_shard(tmp_path / "shards", [flat_idle_row(0), move_row(7, 1)])
    out = tmp_path / "plan.json"
    rows_out = tmp_path / "rows.jsonl"
    code = tiebreak.main(["--shards-root", str(tmp_path / "shards"),
                          "--seeds", "2000", "--out", str(out),
                          "--rows-out", str(rows_out), "--quiet"])
    assert code == tiebreak.EXIT_OK
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == tiebreak.SCHEMA_PLAN
    assert payload["rows"] == 2 and payload["changed_rows"] == 1
    assert payload["rows_out"] == str(rows_out)
    assert len(rows_out.read_text(encoding="utf-8").splitlines()) == 2


def test_cli_fails_closed_and_writes_nothing(tmp_path: Path, capsys) -> None:
    write_shard(tmp_path, [raw_row(0)], discount=None)
    out = tmp_path / "plan.json"
    code = tiebreak.main(["--shards-root", str(tmp_path), "--seeds", "2000",
                          "--out", str(out), "--quiet"])
    assert code == tiebreak.EXIT_TIEBREAK_FAILED
    assert "fail-closed" in capsys.readouterr().err
    assert not out.exists()
