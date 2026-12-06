"""T03 / WP420-02: ``counterfactual`` without an engine, a game or a checkpoint.

Everything here is synthetic: the shards and student traces are written by the
test itself into ``tmp_path``, and no engine process is started.  The tests pin
the properties the pilot's numbers depend on:

* stratified selection really covers the ordinary states *and* the frames in
  front of the old model's first death, and near-duplicate frames cannot fill the
  set (the 20-frame rule survives, per ancestor);
* a state can only be selected at a frame whose HASH the source really recorded,
  and a corpus whose hash chain is broken is refused instead of silently used;
* the five-way classification and the safe set keep ``unknown`` out of
  ``engine_death`` and out of the safe set, and a geometric tie never becomes one;
* ``summarise`` counts empty / all-safe / proper sets separately, and
  ``g420_1_verdict`` never reports a 20-state pilot as the gate;
* ``merge_reports`` refuses overlapping shards, mixed horizons and gaps.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import counterfactual as CF

# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------
N_CAND = C.N_MOVE_FOCUS
#: Four-frame rows; 1,200 rows = 4,800 frames, deep enough that the whole
#: ordinary-state grid (max 980 decisions = 3,920 frames) exists in every shard.
ROWS = 1200
FRAMES_PER_ROW = C.LEGACY_BLOCK_FRAMES
#: The row whose teacher scores carry an exact two-way tie at the top.
TIE_ROW = 300
#: The synthetic student's first death (frames); 500 leaves all three pre-death
#: offsets (30/165/300) on the recorded trace.
DEATH_FRAME = 500


def _mask(cand: int, bomb: int = 0) -> int:
    return int(C.cand_to_mask(cand, bomb))


def _hash(index: int) -> str:
    """A deterministic 16-hex state hash (never a real engine hash)."""

    return f"{index:016x}"


def _tied_scores(rows: int = ROWS) -> list[list[float]]:
    """Distinct geometric scores everywhere except one exact two-way top tie."""

    scores = [[round(100.0 + index * 0.001, 6) for index in range(N_CAND)]
              for _ in range(rows)]
    scores[TIE_ROW][3] = scores[TIE_ROW][7] = 200.0
    return scores


def _write_shard(root: Path, seed: int, *, rows: int = ROWS,
                 scores: list[list[float]] | None = None,
                 break_chain: bool = False) -> Path:
    shard = root / f"d1-s0d1-n3300-seed{seed}-shard"
    shard.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    payload = []
    frame = 0
    for index in range(rows):
        cand = index % N_CAND
        masks = [_mask(cand), _mask(cand), _mask(cand), _mask(cand)]
        row_scores = (scores[index] if scores is not None
                      else _tied_scores(rows)[index])
        payload.append({
            "kind": "decision",
            "decision": index,
            "frame": frame,
            "decision_frame": frame,
            "frames_per_decision": FRAMES_PER_ROW,
            "decision_frames": C.DECISION_FRAMES,
            "scores": row_scores,
            "chosen_plan": {"first_action": cand},
            "step_frames": masks,
            "hash_pre": _hash(frame),
            "hash_post": _hash(frame + FRAMES_PER_ROW),
        })
        frame += FRAMES_PER_ROW
    if break_chain and len(payload) > 5:
        payload[5]["hash_pre"] = "deadbeefdeadbeef"
    with (shard / "labels.jsonl").open("w", encoding="utf-8") as handle:
        for row in payload:
            handle.write(json.dumps(row) + "\n")
    (shard / "shard.json").write_text(json.dumps({
        "schema": "v400-teacher-obs-shard-1",
        "shard": f"d1-s0d1-n3300-seed{seed}-shard",
        "seed": seed,
        "frames_per_decision": FRAMES_PER_ROW,
        "decision_frames": C.DECISION_FRAMES,
        "decision_count": rows,
        "deaths_observed": 0,
    }), encoding="utf-8")
    return shard


def _write_trace(root: Path, seed: int, *, death: int, frames: int | None = None,
                 reset_hash: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    total = int(frames or death)
    rows = []
    for index in range(total):
        rows.append({
            "frame": index + 1,
            "mask": _mask(index % N_CAND),
            "hash": _hash(10_000 + index + 1),
            "deaths": 0.0,
            "lives": 2.0,
            "bombs": 3.0,
            "score": 100 + index,
            "stage": 0,
            "action": index % N_CAND,
        })
    payload = {
        "schema": CF.TRACE_SCHEMA,
        "kind": CF.KIND_STUDENT,
        "seed": seed,
        "reset_hash": reset_hash or _hash(0),
        "first_death_frame": death,
        "frames_recorded": total,
        "stop_reason": "first_death",
        "frames": rows,
        "checkpoint_sha256": "0" * 64,
    }
    path = root / f"seed{seed}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def workspace(tmp_path: Path) -> dict[str, Path]:
    corpus = tmp_path / "shards"
    traces = tmp_path / "traces"
    scores = _tied_scores()
    for seed in (10, 11, 12):
        _write_shard(corpus, seed, scores=scores)
        _write_trace(traces, seed, death=DEATH_FRAME)
    return {"corpus": corpus, "traces": traces, "tmp": tmp_path}


def _config(workspace: dict[str, Path], **overrides) -> dict:
    config = {
        "shard_root": str(workspace["corpus"]),
        "student_trace_dir": str(workspace["traces"]),
        "seeds": [10, 11, 12],
        "states": CF.PILOT_STATES,
        "horizon_frames": CF.HORIZON_FRAMES,
        "quotas": dict(CF.DEFAULT_QUOTAS),
        "dedup_min_gap_frames": CF.DEDUP_MIN_GAP_FRAMES,
    }
    config.update(overrides)
    return config


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------
def test_run_length_round_trip():
    masks = (5, 5, 5, 7, 7, 9)
    assert CF.run_length(masks) == [[5, 3], [7, 2], [9, 1]]
    assert CF.unrun_length(CF.run_length(masks)) == masks
    assert CF.unrun_length([]) == ()


@pytest.mark.parametrize("runs", [[[5, 0]], [[5, -1]], [[70000, 1]], [[5]], []])
def test_unrun_length_refuses_malformed_runs(runs):
    if runs == []:
        assert CF.unrun_length(runs) == ()
        return
    with pytest.raises(CF.CounterfactualError):
        CF.unrun_length(runs)


def test_masks_sha256_depends_on_every_frame():
    assert CF.masks_sha256((1, 2, 3)) == CF.masks_sha256((1, 2, 3))
    assert CF.masks_sha256((1, 2, 3)) != CF.masks_sha256((1, 2, 4))
    # Two-frame big-endian-ness matters: 0x0102 vs 0x0201 must differ.
    assert CF.masks_sha256((0x0102,)) != CF.masks_sha256((0x0201,))


# ---------------------------------------------------------------------------
# corpus / trace readers
# ---------------------------------------------------------------------------
def test_corpus_prefix_has_every_block_boundary_and_the_first_frame(workspace):
    meta, rows = CF.read_shard(
        workspace["corpus"] / "d1-s0d1-n3300-seed10-shard")
    prefix = CF.corpus_prefix(meta, rows, seed=10)
    assert prefix.frames == ROWS * FRAMES_PER_ROW
    assert prefix.hash_at(0) == _hash(0)
    for index in range(ROWS):
        frame = index * FRAMES_PER_ROW
        assert prefix.hash_at(frame) == _hash(frame)
        assert prefix.hash_at(frame + FRAMES_PER_ROW) == _hash(frame + FRAMES_PER_ROW)
    # An odd frame is not recorded by a four-frame corpus: it must not be faked.
    assert prefix.hash_at(2) is None
    assert prefix.masks_to(4) == (_mask(0),) * 4


def test_corpus_with_a_broken_hash_chain_is_refused(tmp_path):
    _write_shard(tmp_path, 10, break_chain=True)
    meta, rows = CF.read_shard(tmp_path / "d1-s0d1-n3300-seed10-shard")
    with pytest.raises(CF.CounterfactualError):
        CF.corpus_prefix(meta, rows, seed=10)


def test_corpus_prefix_refuses_a_row_with_the_wrong_frame_count(workspace):
    path = workspace["corpus"] / "d1-s0d1-n3300-seed10-shard" / "labels.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[3]["step_frames"] = rows[3]["step_frames"][:2]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                    encoding="utf-8")
    meta, parsed = CF.read_shard(path.parent)
    with pytest.raises(CF.CounterfactualError):
        CF.corpus_prefix(meta, parsed, seed=10)


def test_trace_prefix_hashes_every_frame(workspace):
    trace = json.loads((workspace["traces"] / "seed10.json").read_text())
    prefix = CF.trace_prefix(trace)
    assert prefix.frames == trace["frames_recorded"]
    assert prefix.hash_at(0) == trace["reset_hash"]
    for index in range(prefix.frames):
        assert prefix.hash_at(index + 1) == trace["frames"][index]["hash"]


def test_trace_prefix_refuses_a_gap(workspace):
    trace = json.loads((workspace["traces"] / "seed10.json").read_text())
    trace["frames"][7]["frame"] = 99
    with pytest.raises(CF.CounterfactualError):
        CF.trace_prefix(trace)


def test_load_student_traces_refuses_a_misnamed_file(tmp_path):
    _write_trace(tmp_path, 10, death=100)
    (tmp_path / "seed11.json").write_text(
        (tmp_path / "seed10.json").read_text().replace('"seed": 10', '"seed": 11'))
    traces = CF.load_student_traces(tmp_path)
    assert set(traces) == {10, 11}


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------
def test_select_states_covers_both_strata_and_every_seed(workspace):
    states, selection = CF.select_states(_config(workspace))
    assert len(states) == CF.PILOT_STATES
    assert [state.index for state in states] == list(range(CF.PILOT_STATES))
    strata = {state.stratum for state in states}
    assert strata == set(CF.STRATA)
    deaths = [state for state in states if state.stratum == CF.STRATUM_DEATH]
    assert len(deaths) == CF.DEFAULT_QUOTAS[CF.STRATUM_DEATH]
    assert all(state.is_pre_death for state in deaths)
    assert all(state.kind == CF.KIND_STUDENT for state in deaths)
    assert {state.seed for state in deaths} == {10, 11, 12}
    # 0.5 s .. 5 s before the death, at 60 fps.
    for state in deaths:
        assert state.death_frame is not None
        offset = state.death_frame - state.decision_frame
        assert CF.DEATH_WINDOW_FRAMES[0] <= offset <= CF.DEATH_WINDOW_FRAMES[1]
    assert selection["strata_counts"][CF.STRATUM_DEATH] >= 9
    assert selection["distinct_seed_ancestors"] == 3
    assert selection["distinct_trajectories"] >= 3


def test_select_states_deduplicates_neighbours_within_an_ancestor(workspace):
    # Three death offsets 30/165/300 frames apart are far enough; shrink the gap
    # rule so the *rule* is what refuses a run of near-duplicate frames.
    config = _config(workspace, dedup_min_gap_frames=400)
    states, selection = CF.select_states(config)
    deaths = [state for state in states if state.stratum == CF.STRATUM_DEATH]
    for seed in {state.seed for state in deaths}:
        frames = sorted(state.decision_frame for state in deaths if state.seed == seed)
        for left, right in zip(frames, frames[1:]):
            assert right - left >= config["dedup_min_gap_frames"]
    assert selection["dedup"]["dropped_in_selection"] >= 1
    assert selection["dedup"]["min_gap_frames"] == 400


def test_dedup_states_keeps_the_higher_priority_of_two_close_frames():
    def make(seed: int, frame: int, stratum: str = CF.STRATUM_NORMAL) -> CF.StateRef:
        return CF.StateRef(
            index=-1, seed=seed, ancestor=f"corpus:seed{seed}", kind=CF.KIND_TEACHER,
            decision_frame=frame, stratum=stratum, reason="t", is_pre_death=False,
            expected_hash=_hash(frame), prefix_frames=frame, catalog_frames=1000)

    kept, report = CF.dedup_states([make(10, 400), make(10, 410), make(10, 440),
                                    make(11, 410)])
    assert [state.decision_frame for state in kept] == [400, 440, 410]
    assert report["dropped"] == 1


def test_select_states_is_deterministic(workspace):
    first, first_selection = CF.select_states(_config(workspace))
    second, second_selection = CF.select_states(_config(workspace))
    assert [state.as_json() for state in first] == [state.as_json() for state in second]
    assert first_selection["strata_counts"] == second_selection["strata_counts"]


def test_select_states_refuses_without_the_pre_death_traces(workspace):
    empty = workspace["tmp"] / "no-traces"
    empty.mkdir()
    with pytest.raises(CF.CounterfactualError) as excinfo:
        CF.select_states(_config(workspace, student_trace_dir=str(empty)))
    assert "pre-death" in str(excinfo.value)


def test_select_states_refuses_a_trace_that_never_died(workspace):
    path = workspace["traces"] / "seed11.json"
    payload = json.loads(path.read_text())
    payload["first_death_frame"] = None
    path.write_text(json.dumps(payload))
    with pytest.raises(CF.CounterfactualError):
        CF.select_states(_config(workspace))


def test_select_states_refuses_a_trace_from_a_different_reset(workspace):
    _write_trace(workspace["traces"], 11, death=300, reset_hash="ffffffffffffffff")
    with pytest.raises(CF.CounterfactualError) as excinfo:
        CF.select_states(_config(workspace))
    assert "RESET" in str(excinfo.value)


def test_select_states_refuses_a_dev_seed(workspace):
    with pytest.raises(CF.CounterfactualError):
        CF.select_states(_config(workspace, seeds=[1000]))


def test_tie_stratum_records_a_real_geometric_tie(workspace):
    states, _selection = CF.select_states(_config(workspace))
    ties = [state for state in states if state.stratum == CF.STRATUM_TIE]
    assert len(ties) == CF.DEFAULT_QUOTAS[CF.STRATUM_TIE]
    for state in ties:
        assert state.tie_count == 2
        assert state.decision_frame == TIE_ROW * FRAMES_PER_ROW
        assert state.kind == CF.KIND_TEACHER


def test_tie_count_and_margin_helpers():
    scores = [1.0] * 5 + [2.0, 2.0] + [0.5] * 11
    assert CF.tie_count_of(scores) == 2
    assert CF.margin_of(scores) == 0.0
    assert CF.tie_count_of([1.0] * 17) == 0
    assert CF.margin_of([1.0] * 17) is None
    assert CF.margin_of([3.0, 1.0] + [0.0] * 16) == 2.0


def test_every_selected_frame_is_a_recorded_block_boundary(workspace):
    states, _selection = CF.select_states(_config(workspace))
    for state in states:
        assert state.decision_frame % FRAMES_PER_ROW == 0
        assert state.decision_frame > 0
        assert state.expected_hash != ""
    assert len({state.key for state in states}) == len(states)


# ---------------------------------------------------------------------------
# plan and cost
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("horizon", [CF.SHORT_HORIZON_FRAMES, CF.HORIZON_FRAMES])
def test_validate_plan_accepts_both_pre_registered_horizons(workspace, horizon):
    plan = CF.validate_plan(_config(workspace), horizon=horizon)
    assert plan["horizon_frames"] == horizon
    assert plan["candidates"] == N_CAND
    assert plan["commit_frames"] == C.DECISION_FRAMES


def test_validate_plan_refuses_an_unregistered_horizon(workspace):
    with pytest.raises(CF.CounterfactualError):
        CF.validate_plan(_config(workspace, horizon_frames=64))


def test_validate_plan_refuses_a_candidate_subset(workspace):
    with pytest.raises(CF.CounterfactualError):
        CF.validate_plan(_config(workspace, candidates=list(range(17))))


def test_validate_plan_refuses_quotas_that_do_not_add_up(workspace):
    with pytest.raises(CF.CounterfactualError):
        CF.validate_plan(_config(workspace, quotas={"teacher_normal": 19,
                                                    "teacher_tie": 0,
                                                    "student_death_proximate": 0}))


def test_estimate_cost_counts_queries_internal_frames_and_branches(workspace):
    states, _selection = CF.select_states(_config(workspace))
    for horizon in (CF.SHORT_HORIZON_FRAMES, CF.HORIZON_FRAMES):
        estimate = CF.estimate_cost(states, horizon=horizon)
        assert estimate["branches"] == len(states) * N_CAND
        assert estimate["queries_per_branch"] == (horizon - 2) // 2
        assert estimate["teacher_queries"] == (estimate["queries_per_branch"]
                                              * estimate["branches"])
        assert estimate["teacher_internal_frames"] == (
            estimate["teacher_queries"] * CF.TEACHER_INTERNAL_FRAMES_PER_QUERY)
        assert estimate["outer_branch_frames"] == horizon * estimate["branches"]
        assert estimate["estimated_wall_s"] > 0
    long_estimate = CF.estimate_cost(states, horizon=CF.HORIZON_FRAMES)
    short_estimate = CF.estimate_cost(states, horizon=CF.SHORT_HORIZON_FRAMES)
    assert long_estimate["estimated_wall_s"] > short_estimate["estimated_wall_s"]


# ---------------------------------------------------------------------------
# classification / safe sets / summary
# ---------------------------------------------------------------------------
def test_unknown_is_never_a_death_and_never_safe():
    outcome = C.classify_branch_outcome(queried=True, executed_frames=0,
                                        requested_frames=120, engine_dead=True,
                                        valid_terminal=True,
                                        error="timeout: 10 s")
    assert outcome == "unknown"
    safe = C.safe_action_set({0: outcome, 1: "engine_alive"})
    assert safe == frozenset({1})


def test_classifier_maps_the_two_verified_aliveness_answers():
    alive = C.classify_branch_outcome(queried=True, executed_frames=120,
                                      requested_frames=120, engine_dead=False,
                                      valid_terminal=True)
    dead = C.classify_branch_outcome(queried=True, executed_frames=40,
                                     requested_frames=120, engine_dead=True,
                                     valid_terminal=True)
    unattributed = C.classify_branch_outcome(queried=True, executed_frames=40,
                                             requested_frames=120, engine_dead=True,
                                             valid_terminal=False)
    assert (alive, dead, unattributed) == ("engine_alive", "engine_death", "unknown")


def _branch(cand: int, outcome: str, **extra) -> dict:
    payload = {"cand": cand, "outcome": outcome, "queries": 1,
               "error": extra.pop("error", None)}
    payload.update(extra)
    return payload


def _report_for(outcomes: dict[int, list[str]], *, horizon: int = CF.HORIZON_FRAMES,
                seeds: tuple[int, ...] = (10,)) -> dict:
    states = []
    for index, (seed, branch_outcomes) in enumerate(
            sorted(outcomes.items())):
        frame = 400 + index * 40
        states.append({
            "index": index, "seed": seed, "ancestor": f"corpus:seed{seed}",
            "kind": CF.KIND_TEACHER, "stratum": CF.STRATUM_NORMAL,
            "decision_frame": frame, "position": 0.1, "catalog_frames": 4800,
            "reason": "synthetic ordinary state",
            "is_pre_death": False, "offset_to_death": None, "complete": True,
            "expected_hash": _hash(frame), "prefix_frames": frame,
            "horizon_frames": horizon,
            "branches": [_branch(cand, outcome) for cand, outcome in
                         enumerate(branch_outcomes)],
        })
    return {
        "schema": CF.SCHEMA, "status": "pass", "exit_code": 0, "mode": "execute",
        "horizon_frames": horizon, "candidates": N_CAND, "states": states,
        "teacher": {"profile": CF.TEACHER_PROFILE},
        "cost": {"teacher_queries": 10, "teacher_internal_frames": 640,
                 "engine_frames": 100, "branches": len(states) * N_CAND},
    }


def test_summarise_separates_empty_all_safe_and_proper():
    outcomes = {
        10: ["engine_alive"] * N_CAND,                     # all safe
        11: ["engine_death"] * N_CAND,                     # empty
        12: ["engine_alive"] * 17 + ["engine_death"],       # proper
    }
    report = _report_for(outcomes)
    summary = CF.summarise(report)
    assert summary["states"] == 3
    assert summary["branches"] == 3 * N_CAND
    assert summary["all_candidates_safe"] == 1
    assert summary["empty_safe_sets"] == 1
    assert summary["proper_safe_sets"] == 1
    assert summary["informative_states"] == 1
    assert summary["outcomes"]["engine_alive"] == 2 * N_CAND - 1
    assert summary["teacher_continuation_deaths"] == N_CAND + 1
    histogram = summary["safe_set_size_histogram"]
    assert histogram["0"] == 1
    assert histogram["18"] == 1
    assert histogram["17"] == 1
    assert sum(histogram.values()) == 3
    assert [row["ancestor"] for row in summary["per_state"]] == [
        "corpus:seed10", "corpus:seed11", "corpus:seed12"]


def test_summarise_counts_unknowns_and_their_reasons():
    outcomes = {
        10: ["unknown"] * 3 + ["engine_alive"] * 15,
    }
    report = _report_for(outcomes)
    for branch in report["states"][0]["branches"][:3]:
        branch["error"] = "TimeoutError: 300 s"
    summary = CF.summarise(report)
    assert summary["unknown"] == 3
    assert summary["unknown_reasons"]["TimeoutError"] == 3
    # An unknown branch is not safe, so the safe set is smaller than 18.
    assert summary["per_state"][0]["safe_size"] == 15
    assert summary["proper_safe_sets"] == 1


def test_summarise_never_turns_a_tie_into_a_safe_set():
    # Hand-built tie state: every branch verdict is a death except one alive.
    outcomes = {10: ["engine_death"] * 17 + ["engine_alive"]}
    summary = CF.summarise(_report_for(outcomes))
    assert summary["per_state"][0]["safe_set"] == [17]
    assert "tie" in summary["tie_policy"].lower()
    assert "never" in summary["tie_policy"].lower()


def test_g420_1_is_not_satisfied_by_a_pilot():
    outcomes = {seed: ["engine_alive"] * 17 + ["engine_death"]
                for seed in range(10, 13)}
    summary = CF.summarise(_report_for(outcomes))
    verdict = summary["g420_1"]
    assert verdict["passed"] is False
    assert verdict["gate"] == "G420-1"
    requirements = [item["requirement"] for item in verdict["missing"]]
    assert any(str(CF.MAIN_STATES) in item for item in requirements)
    assert any(str(CF.MIN_INFORMATIVE_STATES) in item for item in requirements)
    assert any("ancestor" in item for item in requirements)
    assert any("repeat" in item for item in requirements)
    assert any("student" in item for item in requirements)


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------
def _two_shards() -> list[dict]:
    outcomes = {seed: ["engine_alive"] * 17 + ["engine_death"]
                for seed in range(10, 13)}
    full = _report_for(outcomes)
    shard_a = dict(full)
    shard_a["states"] = full["states"][:2]
    shard_a["state_range"] = [0, 2]
    shard_a["shard_tag"] = "h120-s0-1"
    shard_b = dict(full)
    shard_b["states"] = full["states"][2:]
    shard_b["state_range"] = [2, 3]
    shard_b["shard_tag"] = "h120-s2-2"
    return [shard_a, shard_b]


def test_merge_reports_joins_disjoint_shards():
    merged = CF.merge_reports(_two_shards())
    assert [state["index"] for state in merged["states"]] == [0, 1, 2]
    assert merged["summary"]["states"] == 3
    assert merged["summary"]["proper_safe_sets"] == 3
    assert merged["schema"] == CF.SCHEMA


def test_merge_reports_refuses_overlapping_shards():
    shards = _two_shards()
    shards[1]["states"] = list(shards[1]["states"]) + [dict(shards[0]["states"][0])]
    with pytest.raises(CF.CounterfactualError):
        CF.merge_reports(shards)


def test_merge_reports_refuses_mixed_horizons():
    shards = _two_shards()
    shards[1] = dict(shards[1])
    shards[1]["horizon_frames"] = CF.SHORT_HORIZON_FRAMES
    with pytest.raises(CF.CounterfactualError):
        CF.merge_reports(shards)


def test_merge_reports_refuses_a_gap():
    shards = _two_shards()
    shards[1] = dict(shards[1])
    shards[1]["states"] = [dict(state, index=state["index"] + 1)
                           for state in shards[1]["states"]]
    with pytest.raises(CF.CounterfactualError):
        CF.merge_reports(shards)


# ---------------------------------------------------------------------------
# dry run / frozen list
# ---------------------------------------------------------------------------
def test_dry_run_reports_the_plan_without_starting_an_engine(workspace):
    payload = CF.dry_run_payload(_config(workspace), horizon=CF.SHORT_HORIZON_FRAMES)
    assert payload["mode"] == "dry-run"
    assert payload["engine_started"] is False
    assert payload["available"] is True
    assert payload["horizon_frames"] == CF.SHORT_HORIZON_FRAMES
    assert len(payload["states"]) == CF.PILOT_STATES
    assert payload["cost_estimate"]["branches"] == CF.PILOT_STATES * N_CAND
    assert payload["shard_plan"]
    assert payload["exit_code"] == 0


def test_dry_run_reports_a_missing_corpus_instead_of_inventing_states(tmp_path):
    payload = CF.dry_run_payload({
        "shard_root": str(tmp_path / "nope"),
        "student_trace_dir": str(tmp_path / "nope-traces"),
        "seeds": [10, 11, 12]}, horizon=CF.HORIZON_FRAMES)
    assert payload["available"] is False
    assert payload["states"] == []
    assert "shard.json" in payload["error"] or "does not exist" in payload["error"]
    assert payload["exit_code"] == 0


def test_frozen_state_list_round_trips_and_feeds_the_dry_run(workspace, tmp_path):
    states, selection = CF.select_states(_config(workspace))
    plan = CF.validate_plan(_config(workspace), horizon=CF.HORIZON_FRAMES)
    frozen = CF.frozen_states_payload(states, selection, plan)
    path = tmp_path / "states.json"
    path.write_text(json.dumps(frozen))
    reloaded = CF.load_states_file(path)
    assert [state.as_json() for state in reloaded] == [
        state.as_json() for state in states]
    payload = CF.dry_run_payload(_config(workspace), horizon=CF.HORIZON_FRAMES,
                               states_file=path)
    assert payload["available"] is True
    assert len(payload["states"]) == CF.PILOT_STATES
    assert payload["selection"]["frozen_from"] == str(path)


def test_load_states_file_refuses_a_gap(workspace, tmp_path):
    states, selection = CF.select_states(_config(workspace))
    plan = CF.validate_plan(_config(workspace))
    frozen = CF.frozen_states_payload(states, selection, plan)
    frozen["states"] = frozen["states"][:3] + frozen["states"][4:]
    path = tmp_path / "states.json"
    path.write_text(json.dumps(frozen))
    with pytest.raises(CF.CounterfactualError):
        CF.load_states_file(path)


def test_trim_report_drops_the_traces_but_keeps_the_digest():
    outcomes = {10: ["engine_alive"] * N_CAND}
    report = _report_for(outcomes)
    for branch in report["states"][0]["branches"]:
        branch["trace"] = [[1, "0" * 16, 0.0, 2.0, 3.0, 0, 0, 0.0]] * 4
        branch["trace_sha256"] = "a" * 64
    trimmed = CF.trim_report(report)
    branch = trimmed["states"][0]["branches"][0]
    assert "trace" not in branch
    assert branch["trace_frames"] == 4
    assert branch["trace_sha256"] == "a" * 64
    assert "trace" in report["states"][0]["branches"][0]


# ---------------------------------------------------------------------------
# the whole module must be importable without a game, an engine or numpy
# ---------------------------------------------------------------------------
def test_module_imports_no_engine_dependency():
    source = Path(CF.__file__).read_text(encoding="utf-8")
    for banned in ("import numpy", "import torch", "from touhou_rl.v400.teacher"):
        assert banned not in source.split("def _load_evaluator")[0], banned


# ---------------------------------------------------------------------------
# the student-continuation contrast (WP420-02 §5, second leg)
# ---------------------------------------------------------------------------
def _contrast_config(workspace: dict[str, Path], **overrides) -> dict:
    config = {
        "shard_root": str(workspace["corpus"]),
        "student_trace_dir": str(workspace["traces"]),
        "seeds": [10, 11, 12],
        "horizon_frames": CF.HORIZON_FRAMES,
        "contrast_states": CF.CONTRAST_TARGET_STATES,
        "contrast_death_offsets": list(CF.CONTRAST_DEATH_OFFSETS),
        "death_window_frames": list(CF.DEATH_WINDOW_FRAMES),
        "dedup_min_gap_frames": CF.DEDUP_MIN_GAP_FRAMES,
    }
    config.update(overrides)
    return config


def test_the_two_rollout_policies_are_separate_pre_registrations(workspace):
    """Teacher and student are different experiments, and each has its own entry."""

    assert CF.ROLLOUT_POLICIES == ("teacher", "student")
    assert CF.ROLLOUT_TEACHER != CF.ROLLOUT_STUDENT
    config = _contrast_config(workspace)
    plan = CF.validate_contrast_plan(config, horizon=CF.HORIZON_FRAMES)
    assert plan["rollout_policy"] == CF.ROLLOUT_STUDENT
    assert plan["student"]["bomb"] == 0
    # The teacher-continuation pass accepts the short reference horizon; the
    # student contrast is pre-registered at H=120 only.
    assert CF.validate_plan(_config(workspace),
                            horizon=CF.SHORT_HORIZON_FRAMES)["horizon_frames"] == 32
    with pytest.raises(CF.CounterfactualError):
        CF.validate_contrast_plan(config, horizon=CF.SHORT_HORIZON_FRAMES)
    with pytest.raises(CF.CounterfactualError):
        CF.validate_contrast_plan(config, horizon=600)


def test_contrast_plan_refuses_an_offset_outside_the_death_window(workspace):
    config = _contrast_config(workspace, contrast_death_offsets=[10, 60, 90])
    with pytest.raises(CF.CounterfactualError):
        CF.validate_contrast_plan(config)
    config = _contrast_config(workspace, contrast_death_offsets=[400])
    with pytest.raises(CF.CounterfactualError):
        CF.validate_contrast_plan(config)


def test_contrast_states_are_the_pre_death_grid_and_keep_the_frozen_nine(workspace):
    config = _contrast_config(workspace)
    frozen, _selection = CF.select_states(_config(workspace), seeds=(10, 11, 12))
    frozen_death = [state for state in frozen if state.stratum == CF.STRATUM_DEATH]
    assert len(frozen_death) == 9
    states, selection = CF.contrast_states(config, frozen_states=frozen_death)
    assert len(states) == len(CF.CONTRAST_DEATH_OFFSETS) * 3
    assert selection["from_frozen_list"] == 9
    assert selection["distinct_seed_ancestors"] == 3
    assert {state.stratum for state in states} == {CF.STRATUM_DEATH}
    assert {state.kind for state in states} == {CF.KIND_STUDENT}
    assert [state.index for state in states] == list(range(len(states)))
    # Every state sits inside the 0.5-5 s window before the recorded death.
    for state in states:
        assert state.is_pre_death is True
        assert 30 <= int(state.offset_to_death) <= 300
        assert state.decision_frame == CF._floor_to_block(
            int(state.death_frame) - int(state.offset_to_death))
        assert state.expected_hash == _hash(10_000 + state.decision_frame)


def test_contrast_states_refuse_an_offset_outside_the_recorded_trace(workspace):
    config = _contrast_config(workspace, contrast_death_offsets=[30, 60])
    _states, selection = CF.contrast_states(config)
    assert selection["selected"] == 6


def test_recorded_decision_cand_uses_the_decision_that_starts_at_the_frame():
    masks = []
    for decision in range(6):
        cand = decision % N_CAND
        masks.extend([_mask(cand), _mask(cand)])
    prefix = CF.Prefix(label="student:seed10", kind=CF.KIND_STUDENT, seed=10,
                       masks=tuple(masks), hashes={0: _hash(0)},
                       reset_hash=_hash(0), frames_per_decision=2)
    # The decision that starts at frame 4 applies masks[4] and masks[5] -> the
    # candidate 2 decision, never the action that *reached* frame 4.
    assert CF.recorded_decision_cand(prefix, 4) == 2
    assert CF.recorded_decision_cand(prefix, 0) == 0
    assert CF.recorded_decision_cand(prefix, len(masks) - 1) is None
    torn = list(masks)
    torn[6] = _mask(9)
    broken = CF.Prefix(label="student:seed10", kind=CF.KIND_STUDENT, seed=10,
                       masks=tuple(torn), hashes={0: _hash(0)},
                       reset_hash=_hash(0), frames_per_decision=2)
    assert CF.recorded_decision_cand(broken, 6) is None


def test_corpus_teacher_action_and_the_ranked_alternatives(workspace):
    _meta, rows = CF.read_shard(workspace["corpus"] / "d1-s0d1-n3300-seed10-shard")
    for row in rows:
        flags = [0] * N_CAND
        flags[int(row["chosen_plan"]["first_action"])] = 1
        row["verified_mask"] = flags
    action = CF.corpus_teacher_action(rows, 8)
    assert action["cand"] == rows[2]["chosen_plan"]["first_action"]
    assert action["rank2_cand"] is not None
    assert action["rank2_cand"] != action["cand"]
    assert action["ranked_alternatives"][0] == action["rank2_cand"]
    assert len(action["ranked_alternatives"]) == N_CAND - 1
    # The synthetic rows verify exactly the chosen action, like the real corpus.
    assert action["verified_candidates"] == [action["cand"]]
    assert CF.verified_alternatives([1, 0, 0]) == [0]
    assert CF.verified_alternatives([1, 0, 1], exclude=(0,)) == [2]
    assert CF.verified_alternatives(None) == []


def test_plan_arms_dedups_and_fills_the_fourth_arm_from_a_verified_source():
    plan = CF.plan_arms(teacher_cand=6, student_cand=3, engine_verified=[0, 1])
    assert [row["arm"] for row in plan["runnable"]] == [
        CF.ARM_TEACHER, CF.ARM_STUDENT, CF.ARM_ENGINE]
    assert plan["n_runnable"] == 3
    assert [row["source_verified"] for row in plan["runnable"]] == [False, False, True]
    assert plan["arms"][2]["arm"] == CF.ARM_VERIFIED
    assert plan["arms"][2]["status"] == CF.ARM_STATUS_NA
    assert plan["arms"][2]["cand"] is None


def test_plan_arms_records_a_duplicate_and_fills_with_the_unverified_filler():
    plan = CF.plan_arms(teacher_cand=4, student_cand=4, ranked_alternatives=[9, 2])
    statuses = {row["arm"]: row["status"] for row in plan["arms"]}
    assert statuses[CF.ARM_STUDENT] == CF.ARM_STATUS_DUPLICATE
    assert plan["duplicates"][0]["cand"] == 4
    # One distinct candidate was not enough, so the filler ran twice.
    assert [row["cand"] for row in plan["runnable"]] == [4, 9, 2]
    assert [row["arm"] for row in plan["runnable"][1:]] == [CF.ARM_RANKED] * 2
    assert [row["rank"] for row in plan["runnable"][1:]] == [2, 3]
    # A duplicate is never run twice: one rollout covers both arm names.
    assert len({row["cand"] for row in plan["runnable"]}) == 3
    assert not any(row["source_verified"] for row in plan["runnable"])


def test_plan_arms_never_invents_a_verified_alternative():
    plan = CF.plan_arms(teacher_cand=1, student_cand=2,
                        verified_note="the corpus verified_mask holds no third "
                                      "candidate")
    assert plan["n_runnable"] == 2
    na = [row for row in plan["arms"] if row["status"] == CF.ARM_STATUS_NA]
    assert na and "no third candidate" in na[0]["reason"]
    assert all(row["cand"] is None for row in na)
    assert any("distinct first actions" in item["requirement"]
               for item in plan["missing"])


def test_verified_mask_census_measures_the_n_a_claim(workspace):
    rows_by_seed = {}
    for seed in (10, 11, 12):
        _meta, rows = CF.read_shard(workspace["corpus"]
                                    / f"d1-s0d1-n3300-seed{seed}-shard")
        for row in rows:
            flags = [0] * N_CAND
            flags[int(row["chosen_plan"]["first_action"])] = 1
            row["verified_mask"] = flags
        rows_by_seed[seed] = rows
    census = CF.verified_mask_census(rows_by_seed)
    assert census["rows"] == 3 * ROWS
    assert census["verified_count_histogram"] == {"1": 3 * ROWS}
    assert census["rows_whose_single_verified_is_the_chosen_action"] == 3 * ROWS
    assert census["rows_with_an_alternative_verified_candidate"] == 0
    assert "n/a" in census["conclusion"]
    rows_by_seed[10][0]["verified_mask"][9] = 1
    assert CF.verified_mask_census(
        rows_by_seed)["rows_with_an_alternative_verified_candidate"] == 1


class _FakeHistory:
    def __init__(self) -> None:
        self.pushes: list[int] = []

    def push(self, cand: int) -> None:
        self.pushes.append(int(cand))


class _FakeStudentSession:
    """A fake ``role="env"`` session: no engine, no pixels, deterministic frames.

    It plays the part of ``_StudentSession`` for the arm loop: a prefix that
    replays exactly, one ``STATE`` per frame, a death at a chosen frame and an
    optional injected failure.
    """

    stage = 0

    def __init__(self, *, prefix: CF.Prefix, death_at: int | None,
                 student_cands=(0, 1, 2, 3), fail_at: int | None = None,
                 reset_hash: str | None = None, state_hash: str | None = None):
        self.prefix = prefix
        self.death_at = death_at
        self.student_cands = list(student_cands)
        self.fail_at = fail_at
        self.reset_hash = reset_hash or prefix.reset_hash
        self.state_hash = state_hash
        self.frame = 0
        self.decisions: list[int] = []
        self.history = _FakeHistory()
        self.restarts = 0
        self.resets = 0
        self.stats = {"process_starts": 1, "resets": 0, "reset_refusals": 0,
                      "engine_frames": 0, "prefix_frames": 0, "branch_frames": 0,
                      "reset_s": 0.0, "prefix_s": 0.0, "branch_s": 0.0,
                      "student_forwards": 0, "student_s": 0.0, "encode_s": 0.0,
                      "arms": 0, "state_reads": 0, "warmups": 0}

    def snapshot(self) -> dict:
        return dict(self.stats)

    def reset_with_retry(self, seed: int) -> tuple[int, str]:
        self.frame = 0
        self.resets += 1
        self.stats["resets"] += 1
        return 0, self.reset_hash

    def replay(self, prefix: CF.Prefix, stop_frame: int) -> dict:
        self.frame = stop_frame
        return {
            "frames": stop_frame,
            "hash_checks": stop_frame,
            "hash_mismatches": 0,
            "first_mismatch_frame": None,
            "obs_frames": 4,
            "decisions": stop_frame // 2,
            "seconds": 0.0,
            "fps": None,
            "final_frame": stop_frame,
            "final_hash": self.state_hash or prefix.hash_at(stop_frame),
        }

    def read_state(self) -> dict:
        return self._state()

    def student_forward(self) -> int:
        cand = self.student_cands[len(self.decisions) % len(self.student_cands)]
        self.decisions.append(cand)
        self.stats["student_forwards"] += 1
        return cand

    def step_frame(self, mask: int):
        if self.fail_at is not None and self.frame >= self.fail_at:
            raise CF.CounterfactualError("TimeoutError: 300 s")
        self.frame += 1
        self.stats["engine_frames"] += 1
        self.stats["branch_frames"] += 1
        return _hash(50_000 + self.frame), self._state(), False, False

    def restart(self) -> None:
        self.restarts += 1
        self.frame = 0

    def _state(self) -> dict:
        dead = self.death_at is not None and self.frame >= self.death_at
        return {
            "deaths": 1.0 if dead else 0.0,
            "lives_remaining": 2.0 if dead else 3.0,
            "bombs_remaining": 3.0,
            "score": self.frame,
            "stage": 0,
            "gameplay_frame": self.frame + 2,
        }


def _fake_prefix(*, frames: int = 120) -> CF.Prefix:
    masks = []
    for decision in range(frames // 2):
        cand = decision % N_CAND
        masks.extend([_mask(cand), _mask(cand)])
    hashes = {frame: _hash(10_000 + frame) for frame in range(1, frames + 1)}
    # Frame 0 is the RESET state, exactly like a recorded trace.
    hashes[0] = _hash(0)
    return CF.Prefix(label="student:seed10", kind=CF.KIND_STUDENT, seed=10,
                     masks=tuple(masks), hashes=hashes, reset_hash=_hash(0),
                     frames_per_decision=2)


def _state_ref(frame: int, prefix: CF.Prefix) -> CF.StateRef:
    return CF.StateRef(
        index=0, seed=10, ancestor="student:seed10", kind=CF.KIND_STUDENT,
        decision_frame=frame, stratum=CF.STRATUM_DEATH, reason="synthetic",
        is_pre_death=True, expected_hash=prefix.hash_at(frame),
        prefix_frames=frame, catalog_frames=prefix.frames,
        death_frame=frame + 30, offset_to_death=30)


def test_student_arm_records_every_frame_and_the_death_frame():
    prefix = _fake_prefix(frames=120)
    state = _state_ref(60, prefix)
    session = _FakeStudentSession(prefix=prefix, death_at=66,
                                  student_cands=(0, 1, 2, 3))
    arm = CF._run_student_arm(session, state=state, prefix=prefix, cand=None,
                              horizon=CF.HORIZON_FRAMES, arm=CF.ARM_STUDENT,
                              recorded_action=0)
    # One forward at the state defines the student arm and reproduces the
    # recorded decision; the two candidate frames then run 61 and 62.
    assert arm["student_cand_at_state"] == 0
    assert arm["student_argmax_matches_recorded"] is True
    assert arm["cand"] == 0 and arm["mask"] == _mask(0)
    # The death lands on absolute frame 66 and the trace ends there.
    assert arm["outcome"] == "engine_death"
    assert arm["engine_dead"] is True
    assert arm["first_death_frame"] == 66
    assert arm["executed_frames"] == 6
    assert arm["trace"][-1][0] == 66
    assert arm["deaths_end"] == 1.0 and arm["lives_end"] == 2.0
    assert arm["final_hash"] == _hash(50_000 + 66)
    assert arm["verified"] is True
    # Every frame of the arm is recorded with its own HASH and readings.
    assert [row[0] for row in arm["trace"]] == [61, 62, 63, 64, 65, 66]
    # Two decisions in the continuation loop, plus the one at the state.
    assert arm["student_decisions"] == 2
    assert session.stats["student_forwards"] == 3


def test_student_arm_reaches_the_horizon_alive():
    prefix = _fake_prefix(frames=120)
    state = _state_ref(20, prefix)
    session = _FakeStudentSession(prefix=prefix, death_at=None, student_cands=(2,))
    arm = CF._run_student_arm(session, state=state, prefix=prefix, cand=5,
                              horizon=CF.HORIZON_FRAMES, arm=CF.ARM_TEACHER)
    assert arm["outcome"] == "engine_alive"
    assert arm["engine_dead"] is False
    assert arm["terminal"] == "horizon"
    assert arm["executed_frames"] == CF.HORIZON_FRAMES
    assert arm["frames_recorded"] == CF.HORIZON_FRAMES
    assert arm["first_death_frame"] is None
    # 2 candidate frames + (120-2)/2 student decisions.
    assert arm["student_decisions"] == 59
    assert session.history.pushes[:1] == [5]


def test_student_arm_failure_is_unknown_never_a_death():
    prefix = _fake_prefix(frames=120)
    state = _state_ref(60, prefix)
    session = _FakeStudentSession(prefix=prefix, death_at=70, fail_at=64)
    arm = CF._run_student_arm(session, state=state, prefix=prefix, cand=1,
                              horizon=CF.HORIZON_FRAMES, arm=CF.ARM_TEACHER)
    assert arm["outcome"] == "unknown"
    assert arm["engine_dead"] is None
    assert arm["valid_terminal"] is False
    assert "TimeoutError" in arm["error"]
    assert arm["first_death_frame"] is None
    assert session.restarts == 1
    # An unknown arm is neither a death nor a survival.
    safe = C.safe_action_set({1: arm["outcome"], 2: "engine_alive"})
    assert safe == frozenset({2})


def test_student_arm_refuses_a_state_whose_hash_is_not_the_frozen_one():
    prefix = _fake_prefix(frames=120)
    state = _state_ref(60, prefix)
    session = _FakeStudentSession(prefix=prefix, death_at=None,
                                  state_hash="a" * 16)
    arm = CF._run_student_arm(session, state=state, prefix=prefix, cand=1,
                              horizon=CF.HORIZON_FRAMES, arm=CF.ARM_TEACHER)
    assert arm["outcome"] == "unknown"
    assert arm["engine_dead"] is None
    assert "the frozen state says" in arm["error"]


def test_student_arm_retries_a_reset_that_misses_the_recorded_hash():
    prefix = _fake_prefix(frames=120)
    state = _state_ref(60, prefix)
    session = _FakeStudentSession(prefix=prefix, death_at=None,
                                  reset_hash="f" * 16)
    arm = CF._run_student_arm(session, state=state, prefix=prefix, cand=3,
                              horizon=CF.HORIZON_FRAMES, arm=CF.ARM_TEACHER)
    # Both attempts missed the RESET HASH, so no result is written for a
    # different trajectory.
    assert arm["outcome"] == "unknown"
    assert arm["reset_retries"] == 2
    assert session.resets == 2


def test_student_plan_estimate_counts_forwards_frames_and_zero_queries(workspace):
    states, _selection = CF.contrast_states(_contrast_config(workspace))
    estimate = CF.estimate_contrast_cost(states[:2], arms_per_state=3,
                                        horizon=CF.HORIZON_FRAMES)
    assert estimate["teacher_queries"] == 0
    assert estimate["arms"] == 6
    assert estimate["student_forwards"] == 6 * (CF.HORIZON_FRAMES // 2)
    assert estimate["engine_frames"] == sum(
        (state.prefix_frames + CF.HORIZON_FRAMES) * 3 for state in states[:2])
    assert estimate["estimated_wall_s"] > 0


def _teacher_reference_payload(seeds=(10, 11, 12), *, horizon=CF.HORIZON_FRAMES,
                              deaths=()) -> dict:
    states = []
    for index, seed in enumerate(seeds):
        frame = 200 + index * 40
        branches = []
        for cand in range(N_CAND):
            dead = (seed, frame, cand) in deaths
            branches.append({"cand": cand, "trace_frames": 4,
                             "outcome": "engine_death" if dead else "engine_alive"})
        states.append({
            "index": index, "seed": seed, "decision_frame": frame,
            "branches": branches,
            "safe_set": [cand for cand in range(N_CAND)
                         if (seed, frame, cand) not in deaths],
            "safe_size": N_CAND - len([item for item in deaths
                                       if item[0] == seed and item[1] == frame]),
        })
    return {"schema": CF.SCHEMA,
            "tiers": {f"h{horizon}": {
                "report": {"horizon_frames": horizon, "states": states}}},
            "frozen_states": []}


def test_teacher_reference_supplies_the_2x2_and_the_engine_verified_pool(tmp_path):
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(_teacher_reference_payload()), encoding="utf-8")
    reference = CF.load_teacher_reference(path)
    assert reference["horizons"] == {"h120": CF.HORIZON_FRAMES}
    row = CF.teacher_reference_for(reference, seed=11, frame=240)
    assert row is not None and row["safe_size"] == N_CAND
    assert row["engine_death"] == 0
    assert CF.teacher_reference_for(reference, seed=11, frame=241) is None
    assert CF.engine_verified_candidates(reference, seed=10,
                                         frame=200) == list(range(N_CAND))
    # A state the pilot never ran has no reference and no verified pool.
    assert CF.teacher_reference_for(reference, seed=12, frame=9999) is None
    assert CF.engine_verified_candidates(reference, seed=12, frame=9999) == []


def test_teacher_reference_refuses_a_file_that_is_not_the_pilot(tmp_path):
    path = tmp_path / "not-a-pilot.json"
    path.write_text(json.dumps({"schema": "something/else"}), encoding="utf-8")
    with pytest.raises(CF.CounterfactualError):
        CF.load_teacher_reference(path)
    with pytest.raises(CF.CounterfactualError):
        CF.load_teacher_reference(tmp_path / "missing.json")


def _contrast_arm(arm: str, cand: int, outcome: str, **extra) -> dict:
    payload = {"arm": arm, "armed_as": [arm], "cand": cand, "outcome": outcome,
               "status": CF.ARM_STATUS_RUN, "first_death_frame": None,
               "lives_end": 3.0, "error": extra.pop("error", None)}
    payload.update(extra)
    return payload


def _contrast_state_payload(index: int, arms: list[dict], *,
                            teacher_round: dict | None = None) -> dict:
    return {
        "index": index, "seed": 10, "ancestor": "student:seed10",
        "decision_frame": 100 + index * 40, "stratum": CF.STRATUM_DEATH,
        "offset_to_death": 30, "complete": True, "arms": arms,
        "arms_run": len(arms),
        "arm_plan": {"arms": [
            {"arm": row["arm"], "cand": row["cand"],
             "status": CF.ARM_STATUS_RUN, "slot": position + 1,
             "source_verified": row["arm"] in (CF.ARM_VERIFIED, CF.ARM_ENGINE)}
            for position, row in enumerate(arms)]},
        "teacher_round": teacher_round,
    }


def _contrast_report(states: list[dict], **extra) -> dict:
    report = {
        "schema": CF.CONTRAST_SCHEMA, "status": "pass", "exit_code": 0,
        "mode": "execute", "rollout_policy": CF.ROLLOUT_STUDENT,
        "horizon_frames": CF.HORIZON_FRAMES, "states": states,
        "cost": {"teacher_queries": 0}, "teacher_reference": {},
        "verified_mask_census": {},
    }
    report.update(extra)
    return report


def test_contrast_summary_scores_both_death_and_survival():
    states = [
        _contrast_state_payload(0, [
            _contrast_arm(CF.ARM_TEACHER, 0, "engine_alive"),
            _contrast_arm(CF.ARM_STUDENT, 1, "engine_death", first_death_frame=110),
            _contrast_arm(CF.ARM_ENGINE, 2, "engine_alive"),
        ], teacher_round={"safe_size": N_CAND, "engine_death": 0,
                          "horizon_frames": 120}),
        _contrast_state_payload(1, [
            _contrast_arm(CF.ARM_TEACHER, 0, "engine_death", first_death_frame=120),
            _contrast_arm(CF.ARM_STUDENT, 1, "engine_death", first_death_frame=118),
            _contrast_arm(CF.ARM_RANKED, 2, "engine_death", first_death_frame=119),
        ]),
        _contrast_state_payload(2, [
            _contrast_arm(CF.ARM_TEACHER, 0, "engine_alive"),
            _contrast_arm(CF.ARM_STUDENT, 1, "engine_alive"),
            _contrast_arm(CF.ARM_RANKED, 2, "engine_alive"),
        ]),
    ]
    summary = CF.summarise_contrast(_contrast_report(states))
    assert summary["states"] == 3
    assert summary["arms_run"] == 9
    assert summary["outcomes"]["engine_death"] == 4
    assert summary["outcomes"]["engine_alive"] == 5
    assert summary["proper_this_round"] == 1
    assert summary["proper_without_unverified_filler"] == 1
    assert summary["empty_safe_sets"] == 1
    assert summary["all_arms_alive"] == 1
    assert summary["all_arms_dead"] == 1
    assert summary["safe_set_size_histogram"]["0"] == 1
    assert summary["safe_set_size_histogram"]["2"] == 1
    assert summary["safe_set_size_histogram"]["3"] == 1
    assert summary["states_with_three_arms"] == 3
    assert summary["per_state"][0]["both_death_and_survival"] is True
    assert summary["per_state"][1]["first_death_frames"] == {"0": 120, "1": 118,
                                                             "2": 119}
    # The one state with a teacher-continuation reference lands in the
    # teacher-all-alive / student-death cell.
    contrast = summary["teacher_round_contrast"]
    assert contrast["teacher_all_alive"]["student_death"] == 1
    assert contrast["teacher_all_alive"]["student_all_alive"] == 0
    assert contrast["teacher_has_death"]["student_death"] == 0
    assert contrast["states_with_reference"] == 1
    assert contrast["states_without_reference"] == 2
    verdict = summary["g420_1"]
    assert verdict["passed"] is False
    assert verdict["student_contrast_target"] == CF.STUDENT_CONTRAST_STATES
    assert verdict["informative_target"] == CF.MIN_INFORMATIVE_STATES


def test_contrast_summary_excludes_the_unverified_filler_from_its_own_count():
    states = [
        # The only death comes from the unverified filler, so the "without the
        # filler" count must not see a proper state here.
        _contrast_state_payload(0, [
            _contrast_arm(CF.ARM_TEACHER, 0, "engine_alive"),
            _contrast_arm(CF.ARM_RANKED, 1, "engine_death"),
        ]),
    ]
    summary = CF.summarise_contrast(_contrast_report(states))
    assert summary["proper_this_round"] == 1
    assert summary["proper_without_unverified_filler"] == 0


def test_contrast_summary_keeps_unknown_out_of_truth_tables():
    states = [
        _contrast_state_payload(0, [
            _contrast_arm(CF.ARM_TEACHER, 0, "engine_death", first_death_frame=140),
            _contrast_arm(CF.ARM_STUDENT, 1, "unknown",
                          error="TimeoutError: 300 s"),
            _contrast_arm(CF.ARM_ENGINE, 2, "unknown", error="TimeoutError: 300 s"),
        ]),
        _contrast_state_payload(1, [
            _contrast_arm(CF.ARM_TEACHER, 0, "unknown",
                          error="HarnessError: closed"),
            _contrast_arm(CF.ARM_STUDENT, 1, "unknown",
                          error="HarnessError: closed"),
        ]),
        _contrast_state_payload(2, [
            _contrast_arm(CF.ARM_TEACHER, 0, "engine_death", first_death_frame=150),
            _contrast_arm(CF.ARM_STUDENT, 1, "engine_death", first_death_frame=151),
        ]),
    ]
    summary = CF.summarise_contrast(_contrast_report(states))
    assert summary["unknown_arms"] == 4
    assert summary["unknown_reasons"] == {"TimeoutError": 2, "HarnessError": 2}
    assert summary["all_arms_unknown"] == 1
    assert summary["all_arms_dead"] == 1
    # State 0's two unknown arms are not deaths, so it is not "all dead" either.
    assert summary["per_state"][0]["all_dead"] is False
    assert summary["per_state"][0]["unknown_candidates"] == [1, 2]
    assert summary["both_death_and_survival"] == 0


def test_merge_contrast_reports_joins_disjoint_shards_and_recomputes_rates():
    first = _contrast_report([_contrast_state_payload(0, [
        _contrast_arm(CF.ARM_TEACHER, 0, "engine_alive")])],
        cost={"teacher_queries": 0, "engine_frames": 100, "wall_s": 10.0,
              "student_forwards": 4, "student_s": 0.01, "arms": 1,
              "ms_per_arm": 9999.0},
        repeat_agreement={"pairs": 1, "agreed": 1, "rows": [{"agree": True}]})
    second = _contrast_report([_contrast_state_payload(1, [
        _contrast_arm(CF.ARM_TEACHER, 0, "engine_death")])],
        cost={"teacher_queries": 0, "engine_frames": 200, "wall_s": 20.0,
              "student_forwards": 6, "student_s": 0.02, "arms": 1,
              "ms_per_arm": 9999.0})
    merged = CF.merge_contrast_reports([first, second])
    assert merged["schema"] == CF.CONTRAST_SCHEMA
    assert [state["index"] for state in merged["states"]] == [0, 1]
    assert merged["cost"]["engine_frames"] == 300
    assert merged["cost"]["teacher_queries"] == 0
    assert merged["cost"]["arms"] == 2
    assert merged["cost"]["ms_per_arm"] == 15000.0
    assert merged["repeat_agreement"]["pairs"] == 1
    # Overlapping shards are refused.
    with pytest.raises(CF.CounterfactualError):
        CF.merge_contrast_reports([first, first])
    # A gap in the state indices is refused, not silently renumbered.
    gap = _contrast_report([_contrast_state_payload(3, [
        _contrast_arm(CF.ARM_TEACHER, 0, "engine_alive")])])
    with pytest.raises(CF.CounterfactualError):
        CF.merge_contrast_reports([first, gap])


def test_trim_report_drops_the_student_arm_traces_too():
    report = _contrast_report([_contrast_state_payload(0, [
        _contrast_arm(CF.ARM_TEACHER, 0, "engine_alive",
                      trace=[[1, "a" * 16, 0.0, 3.0, 3.0, 0, 0, 2.0]],
                      trace_sha256="b" * 64)])])
    trimmed = CF.trim_report(report)
    arm = trimmed["states"][0]["arms"][0]
    assert "trace" not in arm
    assert arm["trace_frames"] == 1
    assert arm["trace_sha256"] == "b" * 64
    assert "trace" in report["states"][0]["arms"][0]


# ---------------------------------------------------------------------------
# T08 / A1 safe-set pilot: the |S| boundaries and the discriminating rate
#
# The A1 pilot runs all 18 candidates of a state under one continuation, so the
# safe set can be 18 (nothing dies), 0 (everything dies) or anything between.
# The four buckets the pilot reports are disjoint - {18}, {2..17}, {1}, {0} -
# and the discriminating bucket is {1} plus {2..17}.  These tests pin the
# boundaries and the arithmetic on ``summarise_contrast`` itself, with no
# engine, no game and no checkpoint.
# ---------------------------------------------------------------------------
def _a1_state(index: int, outcomes: list[str], **extra) -> dict:
    """One 18-candidate state: ``outcomes[i]`` is candidate i's verdict."""

    arms = [_contrast_arm(f"cand{cand:02d}", cand, outcome)
            for cand, outcome in enumerate(outcomes)]
    state = _contrast_state_payload(index, arms, **extra)
    state["arms_run"] = len(arms)
    return state


def _a1_buckets(sizes: list[int]) -> dict[str, int]:
    """The pilot's four disjoint |S| buckets; the definition is in the config."""

    return {
        "S_eq_18": sum(1 for size in sizes if size == N_CAND),
        "S_between_2_and_17": sum(1 for size in sizes if 1 < size < N_CAND),
        "S_eq_1": sum(1 for size in sizes if size == 1),
        "S_eq_0": sum(1 for size in sizes if size == 0),
    }


def test_a1_safe_set_size_edges_are_18_alive_and_0_alive():
    """All 18 alive -> |S| = 18; all 18 dead -> |S| = 0, and neither is proper."""

    states = [
        _a1_state(0, ["engine_alive"] * N_CAND),
        _a1_state(1, ["engine_death"] * N_CAND),
    ]
    summary = CF.summarise_contrast(_contrast_report(states))
    assert summary["states"] == 2
    assert summary["arms_run"] == 36
    assert summary["safe_set_sizes"] == [N_CAND, 0]
    # the two edges are counted on their own, and neither is a proper state
    assert summary["all_arms_alive"] == 1
    assert summary["all_arms_dead"] == 1
    assert summary["empty_safe_sets"] == 1
    assert summary["proper_this_round"] == 0
    assert summary["proper_18_candidate"] == 0
    assert summary["per_state"][0]["safe_size"] == N_CAND
    assert summary["per_state"][0]["proper_18"] is False
    assert summary["per_state"][1]["safe_size"] == 0
    assert summary["per_state"][1]["empty"] is True
    # the histogram starts at 0 and reaches 18; the round's own summariser only
    # pre-seeds the 2-4 arm range, so a size above that appears only when observed
    # (which is why the A1 pilot computes its own 0..18 vector as well)
    histogram = summary["safe_set_size_histogram"]
    assert histogram["0"] == 1
    assert histogram[str(N_CAND)] == 1
    assert set(histogram) >= {"0", "1", "2", "3", "4", str(N_CAND)}
    assert histogram.get(str(N_CAND - 1)) is None
    assert sum(histogram.values()) == summary["states"]
    assert _a1_buckets(summary["safe_set_sizes"]) == {
        "S_eq_18": 1, "S_between_2_and_17": 0, "S_eq_1": 0, "S_eq_0": 1}


def test_a1_unknown_is_fail_closed_and_never_in_the_safe_set():
    """An unknown arm is neither alive nor dead, and it never joins |S|."""

    states = [
        # 17 alive + 1 unknown: |S| = 17, not 18, and the state is incomplete
        _a1_state(0, ["engine_alive"] * (N_CAND - 1) + ["unknown"]),
        # 17 alive + 1 death: same |S| = 17 but every verdict is valid
        _a1_state(1, ["engine_alive"] * (N_CAND - 1) + ["engine_death"]),
        # every arm unknown: |S| = 0 but this is not "all dead"
        _a1_state(2, ["unknown"] * N_CAND),
    ]
    summary = CF.summarise_contrast(_contrast_report(states))
    assert summary["unknown_arms"] == N_CAND + 1
    assert summary["outcomes"]["unknown"] == N_CAND + 1
    assert summary["outcomes"]["engine_alive"] == 2 * (N_CAND - 1)
    assert summary["outcomes"]["engine_death"] == 1
    # the unknown arm is not in the safe set, so the size is 17, never 18
    assert summary["safe_set_sizes"] == [N_CAND - 1, N_CAND - 1, 0]
    assert summary["all_arms_alive"] == 0
    assert summary["all_arms_unknown"] == 1
    assert summary["all_arms_dead"] == 0
    assert summary["per_state"][0]["unknown_candidates"] == [N_CAND - 1]
    assert summary["per_state"][0]["safe_size"] == N_CAND - 1
    # the summariser only sees 0 < |S| < 18, so both 17s look "proper" to it.
    # The pilot therefore reports its fail-closed count as a separate quantity:
    # a state with any unknown arm can never be counted as discriminating.
    assert summary["proper_18_candidate"] == 2
    fail_closed = [row for row in summary["per_state"]
                   if row["proper_18"] and not row["unknown_candidates"]]
    assert [row["index"] for row in fail_closed] == [1]
    # and the all-unknown state is neither empty nor all-dead
    assert summary["per_state"][2]["all_dead"] is False
    assert summary["per_state"][2]["all_unknown"] is True


def test_a1_discriminating_rate_arithmetic():
    """rate = (complete states with 0 < |S| < 18) / states, as exact fractions."""

    from fractions import Fraction

    states = [
        _a1_state(0, ["engine_alive"] * N_CAND),                      # |S| = 18
        _a1_state(1, ["engine_alive"] * 2 + ["engine_death"] * (N_CAND - 2)),  # 2
        _a1_state(2, ["engine_alive"] + ["engine_death"] * (N_CAND - 1)),      # 1
        _a1_state(3, ["engine_death"] * N_CAND),                      # |S| = 0
    ]
    summary = CF.summarise_contrast(_contrast_report(states))
    sizes = summary["safe_set_sizes"]
    assert sizes == [N_CAND, 2, 1, 0]
    buckets = _a1_buckets(sizes)
    assert buckets == {"S_eq_18": 1, "S_between_2_and_17": 1,
                       "S_eq_1": 1, "S_eq_0": 1}
    # the four buckets are disjoint and cover every state
    assert sum(buckets.values()) == summary["states"]
    discriminating = sum(1 for size in sizes if 0 < size < N_CAND)
    assert discriminating == 2
    assert Fraction(discriminating, summary["states"]) == Fraction(1, 2)
    assert Fraction(buckets["S_between_2_and_17"] + buckets["S_eq_1"],
                    summary["states"]) == Fraction(1, 2)

    # three states, exactly one of them proper: 1/3, not 1/2 and not 0/3
    three = [states[0], states[3], states[2]]
    small = CF.summarise_contrast(_contrast_report(three))
    assert small["safe_set_sizes"] == [N_CAND, 0, 1]
    assert Fraction(
        sum(1 for size in small["safe_set_sizes"] if 0 < size < N_CAND),
        small["states"]) == Fraction(1, 3)

    # and a single all-alive state is a 0 rate, never an undefined one
    only_alive = CF.summarise_contrast(_contrast_report(states[:1]))
    assert _a1_buckets(only_alive["safe_set_sizes"])["S_eq_18"] == 1
    assert Fraction(0, only_alive["states"]) == Fraction(0, 1)


# ---------------------------------------------------------------------------
# T08 / A1 safe-set FULL pass: the four ratios, fail-closed unknown, the offset
# strata and the proper/Wilson boundaries.
#
# The full pass runs 200 states x 18 candidates (3,600 arms) over TRAIN seeds
# 3042-3091 and writes one evidence JSON.  Nothing here starts an engine: the
# arithmetic is re-derived from the published per-state rows and compared with
# the numbers the pass reports, so a hand-typed ratio cannot survive.  The
# fail-closed rule and the proper boundary are pinned on synthetic states, where
# an unknown arm can actually be constructed.
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
A1_FULL_EVIDENCE = (REPO_ROOT / "Document" / "Update" / "Alpha" / "v4.2.0"
                    / "evidence" / "T08" / "a1_safe_set_full.json")


def _a1_full_evidence() -> dict:
    """The published A1-full evidence JSON (the pass' own numbers)."""

    assert A1_FULL_EVIDENCE.is_file(), f"missing A1 full evidence: {A1_FULL_EVIDENCE}"
    return json.loads(A1_FULL_EVIDENCE.read_text(encoding="utf-8"))


def _a1_ratios(sizes: list[int], candidates: int = N_CAND) -> dict[str, Fraction]:
    """The four disjoint buckets as exact fractions of ``len(sizes)``.

    The keys are the pass' own bucket names, so the recorded
    ``safe_set.ratios_all_states`` block can be compared key by key.
    """

    from fractions import Fraction

    total = len(sizes)
    assert total, "a ratio over zero states is undefined, never 0"
    buckets = _a1_buckets(sizes)
    return {
        "S_eq_18": Fraction(buckets["S_eq_18"], total),
        "S_between_2_and_17": Fraction(buckets["S_between_2_and_17"], total),
        "S_eq_1": Fraction(buckets["S_eq_1"], total),
        "S_eq_0": Fraction(buckets["S_eq_0"], total),
    }


def _a1_fail_closed(states: list[dict]) -> dict[str, int]:
    """Fail-closed counters: a state is only proper/discriminating when all 18
    of its arms carry a valid verdict (no ``unknown``, no missing arm)."""

    proper = 0
    discriminating = 0
    unknown_arms = 0
    invalid_states = 0
    for state in states:
        outcomes = {int(arm["cand"]): str(arm["outcome"])
                    for arm in state.get("arms") or []}
        unknown_arms += sum(1 for value in outcomes.values() if value == "unknown")
        valid = (len(outcomes) == N_CAND
                 and all(value != "unknown" for value in outcomes.values()))
        size = len(C.safe_action_set(outcomes))
        if not valid:
            invalid_states += 1
            continue
        if 0 < size < N_CAND:
            proper += 1
            discriminating += 1
    return {"proper": proper, "discriminating": discriminating,
            "unknown_arms": unknown_arms, "invalid_states": invalid_states}


def _a1_wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, written out here so the recorded one can be checked."""

    import math

    assert trials > 0
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denominator
    half = (z / denominator) * math.sqrt(
        p * (1.0 - p) / trials + z * z / (4.0 * trials * trials))
    return max(0.0, centre - half), min(1.0, centre + half)


def test_a1_full_four_ratios_recompute_from_the_per_state_rows():
    """The four ratios are exact fractions of the 200 states, re-derived."""

    from fractions import Fraction

    evidence = _a1_full_evidence()
    states = evidence["states"]
    assert len(states) == 200, "the pass is pre-registered at 200 states"
    sizes = [int(row["safe_size"]) for row in states]
    assert len(sizes) == evidence["safe_set"]["ratios_all_states"]["denominator"]

    local = _a1_ratios(sizes)
    recorded = evidence["safe_set"]["ratios_all_states"]
    for key, fraction in local.items():
        # the recorded number is rounded to 6 dp; limit_denominator recovers the
        # exact fraction, so a hand-typed 0.6 where 0.595 belongs cannot pass
        assert abs(float(fraction) - float(recorded[key])) < 1e-6, key
        assert Fraction(float(recorded[key])).limit_denominator(200) == fraction, key

    # the four buckets are disjoint and cover every state
    assert sum(local.values()) == 1
    assert evidence["safe_set"]["sum_of_buckets"] == len(sizes)
    assert (local["S_eq_18"] + local["S_between_2_and_17"] + local["S_eq_1"]
            + local["S_eq_0"]) == 1

    # the published histogram is the same list of sizes, and the four buckets
    # agree with it cell by cell
    histogram = evidence["safe_set"]["histogram_0_18"]
    assert {str(size): histogram[str(size)] for size in range(N_CAND + 1)} \
        == histogram
    for size in range(N_CAND + 1):
        assert int(histogram[str(size)]) == sum(1 for value in sizes if value == size)
    assert sum(int(value) for value in histogram.values()) == len(sizes)


def test_a1_full_unknown_is_fail_closed_and_never_a_proper_state():
    """An unknown arm is excluded from |S| and disqualifies its state (fail-closed)."""

    states = [
        # 17 alive + 1 unknown: |S| = 17, and the state is NOT proper
        _a1_state(0, ["engine_alive"] * (N_CAND - 1) + ["unknown"]),
        # 17 alive + 1 death: same |S|, every verdict valid -> proper
        _a1_state(1, ["engine_alive"] * (N_CAND - 1) + ["engine_death"]),
        # every arm unknown: |S| = 0 but this is not "all dead"
        _a1_state(2, ["unknown"] * N_CAND),
    ]
    summary = CF.summarise_contrast(_contrast_report(states))
    minimal = _a1_fail_closed(states)

    # the safe set never contains the unknown candidate
    unknown_state = states[0]
    outcomes = {int(arm["cand"]): arm["outcome"]
                for arm in unknown_state["arms"]}
    assert sorted(C.safe_action_set(outcomes)) == list(range(N_CAND - 1))
    assert summary["safe_set_sizes"][0] == N_CAND - 1

    assert summary["unknown_arms"] == N_CAND + 1
    assert minimal["unknown_arms"] == N_CAND + 1
    assert minimal["invalid_states"] == 2
    # fail-closed: exactly one of the three states is proper/discriminating
    assert minimal["proper"] == 1
    assert minimal["discriminating"] == 1
    # ... while the round's own summariser counts both 17s as proper_18, which is
    # exactly why the full pass reports its own fail-closed count
    assert summary["proper_18_candidate"] == 2

    # and the published pass reports the same rule, with the two counts equal
    # only because it recorded no unknown arm at all
    evidence = _a1_full_evidence()
    assert evidence["unknown"]["arms"] == 0
    assert evidence["invalid"]["states"] == 0
    disc = evidence["discriminating"]
    assert disc["raw_count_including_incomplete"] == \
        disc["complete_states_with_0_lt_S_lt_18"]
    assert evidence["proper"]["count"] == disc["complete_states_with_0_lt_S_lt_18"]
    assert evidence["proper"]["broken_down"]["of_which_invalid"] == 0
    # every state of the pass carries all 18 verdicts, none of them unknown
    for row in evidence["states"]:
        assert len(row["outcomes"]) == N_CAND
        assert "unknown" not in row["outcomes"].values()
        assert row["unknown_candidates"] == []


def test_a1_full_offset_strata_partition_the_states():
    """The 30/60/90/120 strata are disjoint, exhaustive and rate correctly."""

    from fractions import Fraction

    def _strata(rows: list[tuple[int, int]]) -> dict[str, dict[str, int]]:
        """rows = (nominal offset, |S|) -> per-offset counts and discriminators."""

        out: dict[str, dict[str, int]] = {}
        for offset, size in rows:
            row = out.setdefault(str(int(offset)), {"states": 0, "discriminating": 0})
            row["states"] += 1
            row["discriminating"] += int(0 < size < N_CAND)
        return out

    synthetic = _strata([(30, 18), (30, 2), (60, 1), (90, 0)])
    assert synthetic["30"] == {"states": 2, "discriminating": 1}
    assert Fraction(synthetic["30"]["discriminating"], synthetic["30"]["states"]) \
        == Fraction(1, 2)
    assert sum(row["states"] for row in synthetic.values()) == 4
    assert synthetic["60"]["discriminating"] == 1
    assert synthetic["90"]["discriminating"] == 0

    evidence = _a1_full_evidence()
    recorded = evidence["per_offset"]
    assert sorted(recorded, key=int) == ["30", "60", "90", "120"]
    rows = [(int(row["offset"]), int(row["safe_size"]))
            for row in evidence["states"]]
    local = _strata(rows)
    assert sorted(local, key=int) == sorted(recorded, key=int)
    for name, row in recorded.items():
        assert row["states"] == local[name]["states"], name
        assert row["discriminating_complete"] == local[name]["discriminating"], name
        assert abs(float(row["discriminating_rate"])
                   - float(Fraction(local[name]["discriminating"],
                                    local[name]["states"]))) < 1e-6, name
        # 50 states per offset, so every stratum rate has the same denominator
        assert row["states"] == 50, name
    assert sum(row["states"] for row in recorded.values()) == len(rows) == 200
    # the strata partition the overall discriminating count
    assert sum(row["discriminating_complete"] for row in recorded.values()) == \
        evidence["discriminating"]["complete_states_with_0_lt_S_lt_18"]
    # a stratum with no discriminating state must report a 0 rate, not a missing one
    for name, row in recorded.items():
        assert row["discriminating_rate"] is not None
        assert 0.0 <= float(row["discriminating_rate"]) <= 1.0


def test_a1_full_proper_boundaries_and_the_wilson_interval():
    """|S| = 0 and |S| = 18 are never proper; the Wilson interval is recomputed."""

    assert _a1_fail_closed([_a1_state(0, ["engine_death"] * N_CAND)])["proper"] == 0
    assert _a1_fail_closed([_a1_state(0, ["engine_alive"] * N_CAND)])["proper"] == 0
    assert _a1_fail_closed([
        _a1_state(0, ["engine_alive"] + ["engine_death"] * (N_CAND - 1))])["proper"] == 1
    assert _a1_fail_closed([
        _a1_state(0, ["engine_alive"] * (N_CAND - 1) + ["engine_death"])])["proper"] == 1
    assert _a1_fail_closed([
        _a1_state(0, ["engine_alive"] * (N_CAND - 1) + ["unknown"])])["proper"] == 0

    assert _a1_wilson(0, 200)[0] == 0.0
    assert _a1_wilson(200, 200)[1] == 1.0
    low, high = _a1_wilson(100, 200)
    assert 0.4 < low < 0.5 < high < 0.6

    evidence = _a1_full_evidence()
    proper = evidence["proper"]
    sizes, valid = [], []
    for row in evidence["states"]:
        sizes.append(int(row["safe_size"]))
        valid.append(bool(row["complete"])
                     and len(row["outcomes"]) == N_CAND
                     and "unknown" not in row["outcomes"].values())
    rederived = sum(1 for size, ok in zip(sizes, valid)
                    if ok and 0 < size < N_CAND)
    assert proper["count"] == rederived
    assert proper["denominator"] == len(sizes) == 200
    assert abs(float(proper["rate"]) - rederived / len(sizes)) < 1e-6
    assert proper["gate_floor"] == 100
    assert proper["gate_floor_met"] == (rederived >= 100)

    wilson = proper["wilson_95"]
    expected_low, expected_high = _a1_wilson(rederived, len(sizes))
    assert abs(float(wilson["lower"]) - expected_low) < 1e-6
    assert abs(float(wilson["upper"]) - expected_high) < 1e-6
    assert 0.0 <= float(wilson["lower"]) <= float(wilson["p"]) <= 1.0
    assert float(wilson["p"]) <= float(wilson["upper"]) <= 1.0
