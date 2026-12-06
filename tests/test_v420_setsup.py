"""T08 / A1 set supervision: the loss, the filter, the split and the captures.

Engine-free by design: nothing here starts a game, reads a checkpoint or needs
the GPU.  The four things the task requires this file to prove are marked with
"REQUIRED" in the docstrings:

* ``L_set = -log Σ_{a∈S} π(a|s)`` is numerically right on a small tensor whose
  value is derived by hand (all-zero logits -> ``ln(18/|S|)``; a two-member set
  with a 20-nat logit gap -> ``20 + ln 8``);
* the ``|S| = 0``, ``|S| = 1`` and ``|S| = 18`` states are excluded, with the
  reason, and the filter cannot be talked into keeping one;
* the split is a **state-level** split that leaks no state (and, because it is
  ancestor-disjoint, no trajectory either);
* ``L_unsafe`` is a detached diagnostic: the gradient of the optimised loss is
  exactly ``∂L_set/∂z`` (not twice it, not a mix), and every diagnostic value is
  a plain Python float computed under ``torch.no_grad``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import setsup as SS

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
A1_EVIDENCE = REPO_ROOT / SS.A1_EVIDENCE
CONFIG = REPO_ROOT / "configs" / "v420" / "a1-setsup-train.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _logits(rows):
    return torch.tensor(rows, dtype=torch.float64)


def _mask(rows):
    out = torch.zeros(len(rows), SS.CANDIDATES, dtype=torch.bool)
    for index, members in enumerate(rows):
        for member in members:
            out[index, member] = True
    return out


def _record(*, index=0, seed=3042, frame=1000, safe_set=(2, 7, 11),
            outcomes=None):
    if outcomes is None:
        outcomes = {str(cand): ("engine_alive" if cand in safe_set
                                else "engine_death")
                    for cand in range(SS.CANDIDATES)}
    return {
        "index": index,
        "seed": seed,
        "decision_frame": frame,
        "ancestor": f"student:seed{seed}",
        "offset": 30,
        "stratum": "train_proximate_offset30",
        "expected_hash": "0123456789abcdef",
        "recorded_action": 0,
        "student_cand_at_state": 0,
        "student_argmax_matches_recorded": True,
        "safe_set": list(safe_set),
        "safe_size": len(safe_set),
        "outcomes": outcomes,
        "unknown_candidates": [],
        "prefix_hash_mismatches": 0,
        "complete": True,
    }


def _corpus_file(tmp_path, records, *, schema=SS.A1_SCHEMA, horizon=120):
    payload = {
        "schema": schema,
        "horizon_frames": horizon,
        "states_total": len(records),
        "states": records,
    }
    path = tmp_path / "a1.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _planes(rng):
    base = np.arange(SS.C.PLAY_SHAPE[0] * SS.C.PLAY_SHAPE[1], dtype=np.uint16)
    stack = np.stack([
        ((base + offset) % 256).astype(np.uint8).reshape(SS.C.PLAY_SHAPE)
        for offset in range(SS.C.FRAME_STACK)])
    hud = (np.arange(SS.C.HUD_SHAPE[0] * SS.C.HUD_SHAPE[1]) % 256).astype(
        np.uint8).reshape(SS.C.HUD_SHAPE)
    act_hist = np.stack([
        np.eye(SS.CANDIDATES, dtype=np.uint8)[int(value)]
        for value in np.linspace(0, SS.CANDIDATES - 1,
                                 SS.C.ACTION_HISTORY).round().astype(int)])
    return {"play": stack, "hud": hud, "act_hist": act_hist}


@pytest.fixture(scope="module")
def real_corpus():
    if not A1_EVIDENCE.is_file():
        pytest.skip(f"the read-only A1 evidence JSON is absent: {A1_EVIDENCE}")
    return SS.load_a1_corpus(A1_EVIDENCE)


# ---------------------------------------------------------------------------
# REQUIRED 1: L_set is numerically right on a small tensor
# ---------------------------------------------------------------------------
def test_l_set_matches_the_hand_computed_value():
    """REQUIRED: ``-log Σ_{a∈S} π`` on three rows whose values are hand-derived.

    row 0: all logits 0, ``|S| = 3``  ->  each π = 1/18, so L = ln(18/3) = ln 6
    row 1: all logits 0, ``|S| = 2``  ->  L = ln(18/2) = ln 9
    row 2: logits -10 on the two safe actions and +10 on the other 16
           ->  π(S) = 2e^-10 / (2e^-10 + 16e^10) ≈ (2/16) e^-20, so
               L = -ln((2/16) e^-20) = 20 + ln 8
    """

    logits = _logits([[0.0] * SS.CANDIDATES,
                      [0.0] * SS.CANDIDATES,
                      [-10.0 if cand in (4, 5) else 10.0
                       for cand in range(SS.CANDIDATES)]])
    mask = _mask([[2, 7, 11], [0, 17], [4, 5]])
    loss, diagnostics = SS.set_supervision_loss(logits, mask)
    expected = np.asarray([math.log(6.0), math.log(9.0), 20.0 + math.log(8.0)])
    per_row = -torch.logsumexp(
        torch.log_softmax(logits, dim=-1).masked_fill(~mask, float("-inf")),
        dim=-1).numpy()
    assert np.allclose(per_row, expected, atol=1e-9)
    assert float(loss) == pytest.approx(float(expected.mean()), abs=1e-9)
    assert diagnostics["sample_count"] == 3
    assert diagnostics["l_set_mean"] == pytest.approx(float(loss), abs=1e-12)


def test_l_set_is_zero_when_the_safe_set_carries_all_the_mass():
    logits = _logits([[12.0 if cand in (0, 9) else -12.0
                       for cand in range(SS.CANDIDATES)]])
    mask = _mask([[0, 9]])
    loss, diagnostics = SS.set_supervision_loss(logits, mask)
    assert float(loss) < 1e-9
    assert diagnostics["p_set_mean"] == pytest.approx(1.0, abs=1e-9)
    assert diagnostics["p_unsafe_mean"] == pytest.approx(0.0, abs=1e-9)


def test_the_batch_mean_is_the_mean_of_the_rows():
    logits = _logits([[0.0] * SS.CANDIDATES,
                      [1.0 if cand % 2 else -1.0 for cand in range(SS.CANDIDATES)]])
    mask = _mask([[0, 1], [2, 4, 6]])
    loss, _diagnostics = SS.set_supervision_loss(logits, mask)
    log_probs = torch.log_softmax(logits, dim=-1)
    rows = [-torch.logsumexp(log_probs[row][mask[row]], dim=-1)
            for row in range(2)]
    assert float(loss) == pytest.approx(float(torch.stack(rows).mean()), abs=1e-12)


def test_a_mask_outside_the_supervised_range_is_refused():
    logits = _logits([[0.0] * SS.CANDIDATES])
    for member_count in (0, 1, 18):
        members = list(range(member_count))
        with pytest.raises(SS.SetsupError):
            SS.set_supervision_loss(logits, _mask([members]))


def test_safe_mask_array_refuses_the_three_excluded_buckets():
    for members in ([], [5], list(range(SS.CANDIDATES))):
        with pytest.raises(SS.SetsupError):
            SS.safe_mask_array(members)
    good = SS.safe_mask_array([3, 11])
    assert good.dtype == np.bool_ and int(good.sum()) == 2
    assert good[3] and good[11] and not good[4]


# ---------------------------------------------------------------------------
# REQUIRED 2: |S| = 0 / 1 / 18 are excluded, with their reason
# ---------------------------------------------------------------------------
def test_the_three_excluded_buckets_are_excluded_and_counted(tmp_path):
    """REQUIRED: the filter keeps 2..17 and reports 0/1/18 with the reason."""

    records = [
        _record(index=0, seed=3042, frame=1000, safe_set=()),
        _record(index=1, seed=3043, frame=1000, safe_set=(5,)),
        _record(index=2, seed=3044, frame=1000, safe_set=(2, 7)),
        _record(index=3, seed=3045, frame=1000,
                safe_set=tuple(range(SS.CANDIDATES))),
        _record(index=4, seed=3046, frame=1000,
                safe_set=tuple(range(SS.SET_MAX))),
    ]
    corpus = SS.load_a1_corpus(_corpus_file(tmp_path, records))
    assert [state.safe_set for state in corpus.states] == [(2, 7),
                                                           tuple(range(17))]
    assert corpus.counts[SS.BUCKET_KEPT] == 2
    assert corpus.counts[SS.BUCKET_EMPTY] == 1
    assert corpus.counts[SS.BUCKET_SINGLETON] == 1
    assert corpus.counts[SS.BUCKET_UNCONSTRAINED] == 1
    assert corpus.counts[SS.BUCKET_INVALID] == 0
    for bucket in (SS.BUCKET_EMPTY, SS.BUCKET_SINGLETON, SS.BUCKET_UNCONSTRAINED):
        assert corpus.excluded[bucket], bucket
        assert corpus.excluded[bucket][0]["reason"] == SS.EXCLUSION_REASONS[bucket]
    assert corpus.as_json()["exclusion_reasons"][SS.BUCKET_UNCONSTRAINED] == (
        SS.EXCLUSION_REASONS[SS.BUCKET_UNCONSTRAINED])


def test_an_incomplete_record_is_invalid_not_a_survival(tmp_path):
    outcomes = {str(cand): "engine_death" for cand in range(SS.CANDIDATES)}
    outcomes["9"] = "engine_alive"
    outcomes["10"] = "unknown"
    record = _record(safe_set=(9,), outcomes=outcomes)
    assert SS.bucket_of(record) == SS.BUCKET_INVALID
    record = _record(safe_set=(9, 10), outcomes={
        **{str(cand): "engine_death" for cand in range(SS.CANDIDATES)},
        "9": "engine_alive", "10": "engine_alive"})
    assert SS.bucket_of(record) == SS.BUCKET_KEPT
    record["unknown_candidates"] = [10]
    assert SS.bucket_of(record) == SS.BUCKET_INVALID
    record["unknown_candidates"] = []
    record["prefix_hash_mismatches"] = 1
    assert SS.bucket_of(record) == SS.BUCKET_INVALID


def test_the_real_a1_evidence_yields_the_178_proper_states(real_corpus):
    assert real_corpus.states_total == 200
    assert len(real_corpus.states) == 178
    assert real_corpus.counts == {
        SS.BUCKET_KEPT: 178,
        SS.BUCKET_EMPTY: 11,
        SS.BUCKET_SINGLETON: 6,
        SS.BUCKET_UNCONSTRAINED: 5,
        SS.BUCKET_INVALID: 0,
    }
    sizes = [state.size for state in real_corpus.states]
    assert min(sizes) == SS.SET_MIN and max(sizes) == SS.SET_MAX
    assert sum(real_corpus.size_histogram.values()) == 178
    assert all(state.seed not in range(1000, 1100) for state in real_corpus.states)
    assert all(state.decision_frame % C.DECISION_FRAMES == 0
               for state in real_corpus.states)


def test_the_a1_evidence_sha256_is_the_one_the_config_pins(real_corpus):
    assert CONFIG.is_file()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert config["a1_corpus_sha256"] == real_corpus.sha256
    assert config["init_checkpoint_sha256"] == (
        "96cb219eac83391f42b18ea656b5a6c5ac81e97cd1fd8c1e2c0d404aee6b89ad")
    assert config["protocol"]["steps"] == 5000
    assert config["protocol"]["batch_size"] == 128
    assert config["protocol"]["lr"] == 1e-4
    assert config["protocol"]["weight_decay"] == 0.0
    assert config["protocol"]["grad_clip"] == 0.5
    assert config["protocol"]["seed"] == 0
    assert config["decision_rule"]["primary"] == (
        "diag mean frames >= 1636.8 AND s1n mean frames >= 3011.5")


def test_a_wrong_schema_or_a_dev_seed_is_refused(tmp_path):
    record = _record()
    with pytest.raises(SS.SetsupError):
        SS.load_a1_corpus(_corpus_file(tmp_path, [record], schema="other/1"))
    with pytest.raises(SS.SetsupError):
        SS.load_a1_corpus(_corpus_file(tmp_path, [_record(seed=1005)]))
    with pytest.raises(SS.SetsupError):
        SS.load_a1_corpus(_corpus_file(tmp_path, [record], horizon=60))


# ---------------------------------------------------------------------------
# REQUIRED 3: the split is state level and leaks nothing
# ---------------------------------------------------------------------------
def test_the_split_is_state_level_and_leaks_no_state(real_corpus):
    """REQUIRED: no state on both sides, no ancestor on both sides, full cover."""

    split = SS.split_states(real_corpus.states)
    train_keys = {state.key for state in split.train}
    holdout_keys = {state.key for state in split.holdout}
    assert not (train_keys & holdout_keys)
    assert len(train_keys) + len(holdout_keys) == 178
    assert not (set(split.train_ancestors) & set(split.holdout_ancestors))
    assert len(split.train) + len(split.holdout) == 178
    leakage = split.as_json()["leakage"]
    assert leakage["state_overlap_count"] == 0
    assert leakage["seed_overlap_count"] == 0
    assert leakage["covers_every_state_exactly_once"] is True
    # every state of one seed is on the same side (ancestor-disjoint by rule)
    side = {state.seed: "train" for state in split.train}
    side.update({state.seed: "holdout" for state in split.holdout})
    for state in real_corpus.states:
        assert side[state.seed] == (
            "holdout" if state.seed % 5 == 4 else "train")


def test_check_split_leakage_detects_a_hand_made_leak(real_corpus):
    states = list(real_corpus.states[:4])
    one = states[0]
    leakage = SS.check_split_leakage([one], [one])
    assert leakage["state_overlap_count"] == 1
    assert leakage["covers_every_state_exactly_once"] is False
    # same seed, different state: the state key differs, the ancestor does not
    same_seed = [state for state in real_corpus.states if state.seed == one.seed]
    if len(same_seed) >= 2:
        leakage = SS.check_split_leakage([same_seed[0]], [same_seed[1]])
        assert leakage["state_overlap_count"] == 0
        assert leakage["seed_overlap_count"] == 1


def test_a_one_sided_split_is_refused(real_corpus):
    with pytest.raises(SS.SetsupError):
        SS.split_states(real_corpus.states, holdout_modulus=1, holdout_remainder=0)
    with pytest.raises(SS.SetsupError):
        SS.split_states(real_corpus.states, holdout_modulus=5, holdout_remainder=5)
    with pytest.raises(SS.SetsupError):
        SS.split_states([], holdout_modulus=5, holdout_remainder=4)


# ---------------------------------------------------------------------------
# REQUIRED 4: L_unsafe never reaches the gradient
# ---------------------------------------------------------------------------
def test_the_gradient_is_exactly_d_l_set_d_z(real_corpus):
    """REQUIRED: autograd gives the closed form of ∂L_set/∂z, for the batch mean.

    ``L_set = -log P`` with ``P = Σ_{a∈S} p_a`` has
    ``∂L/∂z_a = p_a - p_a/P·1[a∈S]``, i.e. ``p`` minus the softmax *renormalised
    inside S*: the model is pushed toward the set and stays indifferent inside
    it (for ``|S| = 1`` this collapses to the ordinary ``p - onehot`` CE).
    If ``L_unsafe`` were added to the optimised loss the gradient would be
    scaled by two (``L_unsafe ≡ L_set`` algebraically); if it were blended in,
    it would be some other multiple.  The exact match therefore proves the
    optimiser sees ``L_set`` once and only once.
    """

    logits = torch.tensor(
        [[0.3, -1.2, 0.0, 1.7, -0.4, 0.9, 0.1, -0.8, 2.0, 0.5,
          1.1, -1.5, 0.2, 0.6, -0.9, 0.4, -0.3, 1.3],
         [1.0, 0.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.25, 0.75, -0.75,
          0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4]],
        dtype=torch.float64, requires_grad=True)
    mask = _mask([[2, 7, 11], [0, 1, 4, 9, 17]])
    loss, diagnostics = SS.set_supervision_loss(logits, mask)
    assert diagnostics["l_set_mean"] == pytest.approx(float(loss.detach()),
                                                     abs=1e-12)
    loss.backward()
    probabilities = torch.softmax(logits.detach(), dim=-1)
    p_set = (probabilities * mask.to(probabilities.dtype)).sum(dim=1,
                                                              keepdim=True)
    inside = torch.where(mask, probabilities / p_set,
                         torch.zeros_like(probabilities))
    analytic = (probabilities - inside) / logits.shape[0]
    assert torch.allclose(logits.grad, analytic, atol=1e-12)
    # the difference from a single-action CE is visible: on a member of a
    # multi-member set the gradient is not p - 1
    assert not torch.allclose(analytic, (probabilities
                                         - mask.to(probabilities.dtype))
                              / logits.shape[0], atol=1e-6)


def test_every_diagnostic_is_a_detached_plain_number():
    logits = torch.zeros(2, SS.CANDIDATES, dtype=torch.float64,
                         requires_grad=True)
    mask = _mask([[1, 2], [3, 4, 5]])
    loss, diagnostics = SS.set_supervision_loss(logits, mask)
    assert isinstance(loss, torch.Tensor) and loss.requires_grad
    for key, value in diagnostics.items():
        if key == "l_unsafe_is_a_diagnostic":
            assert value is True
            continue
        assert isinstance(value, (int, float)) and not isinstance(value, bool), key
        assert not hasattr(value, "grad_fn"), key
    # computed under no_grad: a second pass does not grow the graph
    assert diagnostics["l_unsafe_mean"] == pytest.approx(
        diagnostics["l_set_mean"], abs=1e-12)
    assert not hasattr(diagnostics["l_unsafe_mean"], "requires_grad")


def test_l_unsafe_reproduces_l_set_through_the_complement():
    """``1 - Σ_{a∉S} π = Σ_{a∈S} π`` up to float rounding, over the real masks."""

    rng = np.random.default_rng(0)
    logits = torch.tensor(rng.normal(size=(64, SS.CANDIDATES)),
                          dtype=torch.float64)
    members = [[0, 17], [3, 5, 7], list(range(2, 17)), [4, 11]]
    mask = _mask([members[index % len(members)] for index in range(64)])
    _loss, diagnostics = SS.set_supervision_loss(logits, mask)
    assert diagnostics["l_unsafe_mean"] == pytest.approx(
        diagnostics["l_set_mean"], abs=1e-9)
    assert diagnostics["p_set_mean"] + diagnostics["p_unsafe_mean"] == (
        pytest.approx(1.0, abs=1e-12))


# ---------------------------------------------------------------------------
# the captures
# ---------------------------------------------------------------------------
def test_a_capture_round_trips_the_three_planes(tmp_path, real_corpus):
    state = real_corpus.states[0]
    planes = _planes(np.random.default_rng(1))
    SS.save_capture(tmp_path / SS.capture_filename(state),
                    play=planes["play"], hud=planes["hud"],
                    act_hist=planes["act_hist"],
                    meta={"seed": state.seed,
                          "decision_frame": state.decision_frame,
                          "safe_set": list(state.safe_set),
                          "state_hash": state.expected_hash,
                          "student_cand": state.student_cand_at_state,
                          "a1_expected_hash": state.expected_hash})
    arrays, meta = SS.load_capture(tmp_path / SS.capture_filename(state))
    assert np.array_equal(arrays["play"], planes["play"])
    assert np.array_equal(arrays["hud"], planes["hud"])
    assert np.array_equal(arrays["act_hist"], planes["act_hist"])
    assert meta["seed"] == state.seed
    dataset = SS.build_dataset([state], tmp_path)
    assert len(dataset) == 1
    assert dataset.mask.sum(axis=1).tolist() == [state.size]
    assert dataset.captures["student_argmax_reproduced"] == 1


def test_a_capture_that_re_derives_another_action_is_refused(tmp_path,
                                                             real_corpus):
    state = real_corpus.states[0]
    planes = _planes(np.random.default_rng(2))
    wrong = ((state.student_cand_at_state or 0) + 1) % SS.CANDIDATES
    if wrong in state.safe_set:
        wrong = (wrong + 1) % SS.CANDIDATES
    SS.save_capture(tmp_path / SS.capture_filename(state),
                    play=planes["play"], hud=planes["hud"],
                    act_hist=planes["act_hist"],
                    meta={"seed": state.seed,
                          "decision_frame": state.decision_frame,
                          "safe_set": list(state.safe_set),
                          "student_cand": wrong,
                          "a1_expected_hash": state.expected_hash})
    with pytest.raises(SS.SetsupError):
        SS.build_dataset([state], tmp_path)


def test_a_missing_capture_is_refused(tmp_path, real_corpus):
    with pytest.raises(SS.SetsupError):
        SS.build_dataset([real_corpus.states[0]], tmp_path)


# ---------------------------------------------------------------------------
# the deterministic stream
# ---------------------------------------------------------------------------
def test_batch_indices_are_reproducible_and_cover_the_epoch():
    rows = SS.batch_indices(0, samples=138, batch_size=128, seed=0)
    again = SS.batch_indices(0, samples=138, batch_size=128, seed=0)
    assert np.array_equal(rows, again)
    assert rows.shape == (128,)
    assert SS.steps_per_epoch(138, 128) == 2
    tail = SS.batch_indices(1, samples=138, batch_size=128, seed=0)
    assert tail.shape == (10,)
    epoch = np.concatenate([rows, tail])
    assert sorted(epoch.tolist()) == list(range(138))
    other = SS.batch_indices(0, samples=138, batch_size=128, seed=1)
    assert not np.array_equal(rows, other)


# ---------------------------------------------------------------------------
# configuration plumbing
# ---------------------------------------------------------------------------
def _synthetic_config(tmp_path, corpus_path, checkpoint_path, digest):
    return {
        "schema": SS.SCHEMA_CONFIG,
        "root420": str(tmp_path),
        "v420_data": str(tmp_path / "v420_data"),
        "a1_corpus": str(corpus_path),
        "captures": str(tmp_path / "obs"),
        "init_checkpoint": str(checkpoint_path),
        "init_checkpoint_sha256": digest,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "protocol": {"seed": 0, "steps": 2, "batch_size": 4,
                     "device": "cpu", "curve_every": 1},
        "split": {"holdout_modulus": 5, "holdout_remainder": 4},
    }


def test_the_dry_run_describes_the_run_without_a_model(tmp_path):
    records = [_record(index=index, seed=seed, frame=1000,
                       safe_set=(2, 3))
               for index, seed in enumerate(range(3042, 3052))]
    corpus = _corpus_file(tmp_path, records)
    checkpoint = tmp_path / "a0.pt"
    checkpoint.write_bytes(b"not a real checkpoint, only a digest target")
    config = _synthetic_config(tmp_path, corpus, checkpoint,
                               SS.sha256_file(checkpoint))
    payload = SS.dry_run_payload(config)
    assert payload["mode"] == "dry-run"
    assert payload["corpus"]["proper_states_kept"] == 10
    assert payload["split"]["train_states"] == 8
    assert payload["split"]["holdout_states"] == 2
    assert payload["planned"]["main_loss"] == "-log sum_{a in S} pi(a|s)"
    assert payload["planned"]["diagnostic"] == (
        "-log (1 - sum_{a not in S} pi(a|s))")
    assert payload["split"]["leakage"]["state_overlap_count"] == 0


def test_the_init_checkpoint_digest_is_enforced(tmp_path):
    records = [_record(seed=seed) for seed in range(3042, 3052)]
    corpus = _corpus_file(tmp_path, records)
    checkpoint = tmp_path / "a0.pt"
    checkpoint.write_bytes(b"x")
    config = _synthetic_config(tmp_path, corpus, checkpoint, "0" * 64)
    with pytest.raises(SS.SetsupError):
        SS.build_context(config)


def test_the_protocol_defaults_are_the_t04_protocol():
    protocol = SS.resolve_protocol({})
    assert protocol.seed == 0
    assert protocol.steps == 5000
    assert protocol.batch_size == 128
    assert protocol.optimiser == "adam"
    assert protocol.lr == pytest.approx(1e-4)
    assert protocol.weight_decay == 0.0
    assert protocol.grad_clip == 0.5
    assert protocol.deterministic is True
    with pytest.raises(SS.SetsupError):
        SS.resolve_protocol({"optimiser": "adamw"})
    with pytest.raises(SS.SetsupError):
        SS.resolve_protocol({"device": "tpu"})
    with pytest.raises(SS.SetsupError):
        SS.resolve_protocol({"steps": 1_000_000})


def test_the_exported_surface_is_complete():
    for name in SS.__all__:
        assert hasattr(SS, name), name
    assert SS.SET_MIN == 2 and SS.SET_MAX == 17
    assert SS.N_ACTIONS == C.N_MOVE_FOCUS == 18
    assert set(SS.EXCLUSION_REASONS) == {
        SS.BUCKET_EMPTY, SS.BUCKET_SINGLETON, SS.BUCKET_UNCONSTRAINED}
    # the reasons must say *why*, not just name the bucket
    assert "no candidate survived" in SS.EXCLUSION_REASONS[SS.BUCKET_EMPTY]
    assert "has no structure" in SS.EXCLUSION_REASONS[SS.BUCKET_SINGLETON]
    assert "truncation" in SS.EXCLUSION_REASONS[SS.BUCKET_UNCONSTRAINED]


# ===========================================================================
# ROUND 2 APPEND ONLY: the set-loss FORM is the one factor
# (set_mass -> uniform_in_set, with hinge defined but not run).
# Everything below is new; nothing above this line was changed.
# ===========================================================================
UNIFORM_CONFIG = REPO_ROOT / "configs" / "v420" / "a1-setsup-uniform.json"


def test_the_three_loss_forms_match_their_hand_computed_values():
    """REQUIRED (round 2): all three forms on one exactly solvable tensor.

    logits: ``ln 2`` at candidates 0 and 1, ``0`` elsewhere, so
    ``Z = 16 + 2·2 = 20``, ``π(0) = π(1) = 0.1`` and ``π(a) = 0.05`` for the
    other 16.

    * row 0, ``S = {0, 1}``:
      ``set_mass``        = -ln 0.2                  = ln 5
      ``uniform_in_set``  = -(1/2)(ln 0.1 + ln 0.1)  = ln 10
      ``hinge`` (m = ln 2) = ln 2 - ln 0.2 + ln 0.8  = ln 8
    * row 1, ``S = {0, 2}``:
      ``set_mass``        = -ln 0.15
      ``uniform_in_set``  = -(1/2)(ln 0.1 + ln 0.05)
      ``hinge``           = ln 2 - ln 0.15 + ln 0.85
    * the batch mean is the mean of the two rows.
    """

    logits = _logits([[math.log(2.0), math.log(2.0)] + [0.0] * 16,
                      [math.log(2.0), math.log(2.0)] + [0.0] * 16])
    mask = _mask([[0, 1], [0, 2]])
    expected = {
        "set_mass": (math.log(5.0) - math.log(0.15)) / 2,
        "uniform_in_set": (math.log(10.0) - 0.5 * math.log(0.005)) / 2,
        "hinge": (math.log(8.0)
                  + (math.log(2.0) - math.log(0.15) + math.log(0.85))) / 2,
    }
    for mode in SS.LOSS_MODES:
        loss, diagnostics = SS.set_supervision_loss(logits, mask, mode=mode)
        assert float(loss) == pytest.approx(expected[mode], abs=1e-12), mode
        assert diagnostics["l_set_mean"] == pytest.approx(float(loss), abs=1e-12)
        assert diagnostics["sample_count"] == 2
        assert diagnostics["p_set_mean"] == pytest.approx(0.175, abs=1e-12)
    # the three forms are genuinely different numbers on the same rows
    values = [expected[mode] for mode in SS.LOSS_MODES]
    assert len({round(value, 12) for value in values}) == 3


def test_uniform_in_set_punishes_the_collapse_that_set_mass_ignores():
    """REQUIRED: the round-1 collapse is a property of the *form*.

    Two policies on the same 3-member set ``S = {0, 1, 2}``:

    * ``spread``: π is uniform over S (logits 0 on S, -30 off S);
    * ``collapsed``: π is ~1 on candidate 0 and ~0 on 1 and 2.

    Both put (numerically) all of the mass on S, so ``set_mass`` is 0 for both:
    that form cannot tell them apart, and its gradient at the collapsed point is
    ~0, so it cannot undo the collapse.  ``uniform_in_set`` is ln 3 for the
    spread policy and ~40 for the collapsed one, and its gradient at the
    collapsed point pushes probability back onto the starved members.
    """

    spread = _logits([[0.0, 0.0, 0.0] + [-30.0] * 15])
    collapsed = _logits([[30.0, -30.0, -30.0] + [-30.0] * 15])
    mask = _mask([[0, 1, 2]])
    spread_set, _ = SS.set_supervision_loss(spread, mask, mode="set_mass")
    collapsed_set, _ = SS.set_supervision_loss(collapsed, mask, mode="set_mass")
    spread_uniform, _ = SS.set_supervision_loss(spread, mask,
                                                mode="uniform_in_set")
    collapsed_uniform, _ = SS.set_supervision_loss(collapsed, mask,
                                                   mode="uniform_in_set")
    # set_mass: equal (0) under both, so it is blind to the collapse
    assert float(spread_set) < 1e-12
    assert float(collapsed_set) < 1e-12
    # uniform_in_set: the collapsed policy is worse, by a lot
    assert float(spread_uniform) == pytest.approx(math.log(3.0), abs=1e-9)
    assert float(collapsed_uniform) > float(spread_uniform) + 10.0

    # the gradient at the collapsed point: set_mass is flat, uniform_in_set is not.
    # dL/dz = p - onehot(S)/|S|, so the dominant member's logit is pushed DOWN
    # (positive gradient) and the starved members' logits are pushed UP.
    probe_collapsed = collapsed.clone().requires_grad_(True)
    loss, _ = SS.set_supervision_loss(probe_collapsed, mask, mode="set_mass")
    loss.backward()
    assert float(probe_collapsed.grad.abs().max()) < 1e-9
    probe_collapsed = collapsed.clone().requires_grad_(True)
    loss, _ = SS.set_supervision_loss(probe_collapsed, mask, mode="uniform_in_set")
    loss.backward()
    grad = probe_collapsed.grad
    assert float(grad[0, 0]) > 1e-3               # dominant member: logit goes down
    assert float(grad[0, 1]) < -1e-3              # starved members: logits go up
    assert float(grad[0, 2]) < -1e-3
    # ... and the analytic direction of uniform_in_set: dL/dz = p - onehot(S)/|S|
    probabilities = torch.softmax(collapsed, dim=-1)
    analytic = probabilities - mask.to(probabilities.dtype) / 3.0
    assert torch.allclose(grad, analytic, atol=1e-9)


def test_the_default_form_is_byte_identical_to_round_1():
    """REQUIRED: no ``mode`` argument means the round-1 arithmetic, bit for bit.

    The reference below is the round-1 implementation verbatim (the definition
    of ``-log Σ_{a∈S} π``, not a paraphrase).  The comparison is exact
    (``==``), not approximate: same operations on the same tensors must give the
    same float bits.
    """

    def round1_loss(logits, mask):
        log_probs = torch.log_softmax(logits, dim=-1)
        masked = log_probs.masked_fill(~mask, float("-inf"))
        log_p_set = torch.logsumexp(masked, dim=-1)
        per_state = -log_p_set
        return per_state.mean()

    rng = np.random.default_rng(7)
    logits = torch.tensor(rng.normal(scale=3.0, size=(32, SS.CANDIDATES)),
                          dtype=torch.float64)
    members = [[0, 17], [3, 5, 7], list(range(2, 17)), [4, 11, 12, 13]]
    mask = _mask([members[index % len(members)] for index in range(32)])
    default_loss, default_diagnostics = SS.set_supervision_loss(logits, mask)
    explicit_loss, explicit_diagnostics = SS.set_supervision_loss(
        logits, mask, mode="set_mass")
    assert float(default_loss) == float(round1_loss(logits, mask))
    assert float(default_loss) == float(explicit_loss)
    assert default_diagnostics == explicit_diagnostics
    assert set(default_diagnostics) == {
        "l_set_mean", "l_unsafe_mean", "p_set_mean", "p_unsafe_mean",
        "set_hit_rate", "sample_count", "l_unsafe_is_a_diagnostic"}
    assert float(default_loss) == pytest.approx(
        default_diagnostics["l_set_mean"], abs=1e-12)
    assert SS.DEFAULT_LOSS_MODE == "set_mass"
    assert SS.resolve_protocol({}).loss_mode == "set_mass"
    assert SS.resolve_protocol({}).as_json()["main_loss"] == (
        "-log sum_{a in S} pi(a|s)")


def test_the_hinge_margin_is_frozen_and_only_the_hinge_reads_it():
    """REQUIRED: ``m = ln 2`` unless the config pins one; it is validated and
    echoed in the protocol, and a margin on another form is refused."""

    assert SS.DEFAULT_HINGE_MARGIN == pytest.approx(math.log(2.0), abs=0.0)
    default = SS.resolve_protocol({}, loss_block={"mode": "hinge"})
    assert default.loss_margin == SS.DEFAULT_HINGE_MARGIN
    assert default.as_json()["hinge_margin"] == SS.DEFAULT_HINGE_MARGIN
    assert default.as_json()["main_loss"] == SS.LOSS_MODE_TEXT["hinge"]
    pinned = SS.resolve_protocol({}, loss_block={"mode": "hinge", "margin": 1.5})
    assert pinned.loss_margin == 1.5
    assert pinned.as_json()["hinge_margin"] == 1.5
    for bad in (0.0, -1.0, float("inf"), float("nan"), True, "0.7"):
        with pytest.raises(SS.SetsupError):
            SS.resolve_protocol({}, loss_block={"mode": "hinge", "margin": bad})
    with pytest.raises(SS.SetsupError):
        SS.resolve_protocol({}, loss_block={"mode": "set_mass", "margin": 0.7})
    with pytest.raises(SS.SetsupError):
        SS.resolve_protocol({}, loss_block={"mode": "uniform_none"})
    assert SS.resolve_protocol({}).as_json()["hinge_margin"] is None

    # the margin is what clips the loss at 0, and a satisfied row has no gradient
    satisfied_logits = _logits([[8.0, 8.0] + [-8.0] * 16])
    mask = _mask([[0, 1]])
    loss, diagnostics = SS.set_supervision_loss(satisfied_logits, mask,
                                                mode="hinge")
    assert float(loss) == 0.0
    assert diagnostics["hinge_margin"] == SS.DEFAULT_HINGE_MARGIN
    assert diagnostics["hinge_active_fraction"] == 0.0
    probe = satisfied_logits.clone().requires_grad_(True)
    loss, _ = SS.set_supervision_loss(probe, mask, mode="hinge")
    loss.backward()
    assert float(probe.grad.abs().max()) == 0.0

    # while active, the hinge gradient pulls mass from outside S into S
    active_logits = _logits([[0.0, 0.0] + [-1.0] * 16])
    probe = active_logits.clone().requires_grad_(True)
    loss, diagnostics = SS.set_supervision_loss(probe, mask, mode="hinge")
    assert float(loss.detach()) > 0.0
    assert diagnostics["hinge_active_fraction"] == 1.0
    loss.backward()
    probabilities = torch.softmax(active_logits, dim=-1)
    p_set = probabilities[mask].sum()
    inside = mask[0]
    analytic = torch.where(inside,
                           -probabilities / p_set,
                           probabilities / (1.0 - p_set))
    assert torch.allclose(probe.grad, analytic, atol=1e-12)
    assert float(probe.grad[0, 0]) < 0.0 and float(probe.grad[0, 5]) > 0.0


def test_the_uniform_config_changes_only_the_loss_form():
    """REQUIRED: the pre-registered config differs from round 1 in the loss only."""

    assert UNIFORM_CONFIG.is_file()
    round1 = json.loads(CONFIG.read_text(encoding="utf-8"))
    uniform = json.loads(UNIFORM_CONFIG.read_text(encoding="utf-8"))
    assert uniform["loss"]["mode"] == "uniform_in_set"
    assert uniform["loss"]["main"] == "L_set = " + SS.LOSS_MODE_TEXT["uniform_in_set"]
    assert uniform["loss"]["hinge_not_run"]["margin"] == (
        pytest.approx(SS.DEFAULT_HINGE_MARGIN))
    for key in ("root420", "py420", "engine420", "v420_data", "a1_corpus",
                "a1_corpus_sha256", "captures", "init_checkpoint",
                "init_checkpoint_sha256"):
        assert uniform[key] == round1[key], key
    for key in ("seed", "steps", "batch_size", "optimiser", "lr",
                "weight_decay", "grad_clip", "device", "deterministic",
                "curve_every", "eval_batch_size"):
        assert uniform["protocol"][key] == round1["protocol"][key], key
    for key in ("holdout_modulus", "holdout_remainder", "rule"):
        assert uniform["split"][key] == round1["split"][key]
    for key in ("seeds", "stage", "difficulty", "max_frames",
                "shoot_pulse_period", "obs_window", "device", "timeout"):
        assert uniform["evaluation"][key] == round1["evaluation"][key], key
    assert uniform["checkpoint_dir"] != round1["checkpoint_dir"]
    protocol = SS.resolve_protocol(uniform["protocol"], loss_block=uniform["loss"])
    assert protocol.loss_mode == "uniform_in_set"
    assert protocol.loss_margin == SS.DEFAULT_HINGE_MARGIN
    assert protocol.seed == 0 and protocol.steps == 5000
    assert protocol.batch_size == 128 and protocol.lr == pytest.approx(1e-4)
    assert protocol.weight_decay == 0.0 and protocol.grad_clip == 0.5
    assert protocol.deterministic is True
    # round 1's reference numbers are carried in the config, not re-derived
    assert uniform["round1_reference"]["holdout_set_hit"] == 0.55
    assert uniform["decision_rule"]["mechanism"].startswith(
        "holdout set-hit > 0.5389 + 0.10 = 0.6389")


# ---------------------------------------------------------------------------
# T08 corpus expansion (A1-E): one factor, no state overlap, D1-D6, 5 branches
#
# The block below is APPENDED for the corpus-expansion pass and changes nothing
# above it.  It pins the three things that pass must not get wrong:
#
#   1. the expansion training config differs from the round-2 config in the
#      corpus (plus the output paths and the description) and in nothing else:
#      same 32 top-level keys, and every number, threshold, seed and nested key
#      identical -- so a "scale" result cannot be a second-factor result;
#   2. the expansion corpus shares NO (seed, decision_frame) state with the
#      frozen 200-state corpus, so a scale effect cannot be a repeated-sample
#      effect (the trajectories are shared on purpose: spec section 5.2);
#   3. the D1-D6 arithmetic and the five-branch decision of
#      T08-corpus-expansion-spec.md section 4 are computed here, on the frozen
#      thresholds, so the report cannot invent its own pass/fail rule.
# ---------------------------------------------------------------------------
EXPAND_CONFIG = REPO_ROOT / "configs" / "v420" / "a1-setsup-expand.json"
EXPAND_GEN_CONFIG = REPO_ROOT / "configs" / "v420" / "a1-safe-set-expand.json"
EXPANSION_EVIDENCE = (REPO_ROOT / "Document" / "Update" / "Alpha" / "v4.2.0"
                      / "evidence" / "T08" / "corpus_expansion.json")
EXISTING_A1_CORPUS = (REPO_ROOT / ".tmp_v420_data" / "T08" / "full"
                      / "a1_safe_set_full.json")
EXPANDED_A1_CORPUS = (REPO_ROOT / ".tmp_v420_data" / "T08" / "expand"
                      / "a1_safe_set_expand.json")

#: keys the expansion config is allowed to differ in: where the corpus comes
#: from, where this round writes, what its one factor is, which reference it
#: quotes and which downstream criterion it is measured against.
EXPANSION_DIFFERING_KEYS = frozenset({
    "purpose",
    "a1_corpus", "a1_corpus_sha256", "a1_corpus_note",
    "captures", "captures_note",
    "data_dir", "data_dir_note",
    "checkpoint_dir",
    "one_factor",
    "round1_reference",
    "decision_rule",
    "limits",
})

#: prose leaves of the shared blocks: the numbers must be identical, the words
#: are allowed to describe this round instead of the previous one.
EXPANSION_PROSE_KEYS = frozenset({
    "protocol_note", "forbidden", "why_this_form", "why_not_run",
    "holdout_note", "diagnostic_note", "margin_note", "selector_note",
})

#: the frozen thresholds, verbatim from T08-corpus-expansion-spec.md section 4
#: (written 2026-11-14T15:00+08:00, before this pass produced any number)
D1_HOLDOUT_HIT = 0.6389          # uniform-random 0.5389 + 0.10, strict >
D2_HOLDOUT_HIT = 0.45            # round 2's value, strict >
D3_DISTINCT_LENGTHS = 3          # at least this many distinct DIAG lengths
D3_NE_SHARE = 0.5               # NE share must be strictly below this
D4_DIAG_FRAMES = 1139.9          # round 2's uniform_in_set DIAG mean, >=
D5_DIAG_FRAMES = 1650.4          # R0 BC prior on the new instrument, >=
D5_S1N_FRAMES = 2824.35          # R0 S1N on the new instrument, >=
D6_STAGE_CLEAR = 1               # at least one clear in the 40 dev episodes
ROUND2_HOLDOUT_HIT = 0.45
ROUND2_PROPER_STATES = 178


def _expansion_semantics(node):
    """The config with its prose removed (``exclude`` keeps its keys only)."""

    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key in EXPANSION_PROSE_KEYS:
                continue
            if key == "exclude" and isinstance(value, dict):
                out[key] = sorted(value)
                continue
            out[key] = _expansion_semantics(value)
        return out
    if isinstance(node, list):
        return [_expansion_semantics(item) for item in node]
    return node


def expansion_criteria(*, holdout_hit, diag_frames, diag_distinct_lengths,
                       ne_share, s1n_frames, stage_clear):
    """D1-D6 of the spec, computed (never asserted by hand).

    The comparisons are exactly the spec's: D1/D2 are strict ``>`` (a value equal
    to round 2's 0.450 is *not* an improvement), D3 needs ``>= 3`` lengths AND a
    NE share strictly below 50 %, D4/D5 are ``>=`` and D5 is an OR of the two
    rulers, D6 counts clears over the 40 episodes.
    """

    return {
        "D1": bool(holdout_hit > D1_HOLDOUT_HIT),
        "D2": bool(holdout_hit > D2_HOLDOUT_HIT),
        "D3": bool(diag_distinct_lengths >= D3_DISTINCT_LENGTHS
                   and ne_share < D3_NE_SHARE),
        "D4": bool(diag_frames >= D4_DIAG_FRAMES),
        "D5": bool(diag_frames >= D5_DIAG_FRAMES
                   or s1n_frames >= D5_S1N_FRAMES),
        "D6": bool(stage_clear >= D6_STAGE_CLEAR),
    }


def expansion_scale_branch(flags):
    """Which of the spec's branches 1-4 the (D1, D2, D5) triple selects.

    Branch 5 is not part of this ordering: a clear is an event reported next to
    the scale decision, not a fifth alternative to it (spec section 4.3).
    """

    if flags["D1"] and flags["D5"]:
        return "1"
    if flags["D1"]:
        return "2"
    if flags["D2"]:
        return "3"
    return "4"


def expansion_capability_branch(flags):
    """``"5"`` when a clear was reported, else ``None`` (never a fallback)."""

    return "5" if flags["D6"] else None


def two_point_extrapolation(*, states0, hit0, states1, hit1,
                            target=D1_HOLDOUT_HIT):
    """States needed for ``target`` from the measured (size, hit) pair.

    This is an EXTRAPOLATION of a straight line through two measured points, not
    a promise: it is the arithmetic the spec's branch 3 asks for.  A flat or
    falling slope has no finite answer and returns ``None``.
    """

    if states1 == states0:
        return {"slope": None, "required_states": None, "is_extrapolation": True}
    slope = (hit1 - hit0) / (states1 - states0)
    if slope <= 0.0:
        return {"slope": slope, "required_states": None,
                "is_extrapolation": True,
                "note": "the measured slope is not positive: no finite corpus "
                        "size reaches the target by this line"}
    return {
        "slope": slope,
        "required_states": states0 + (target - hit0) / slope,
        "is_extrapolation": True,
        "note": "straight line through two measured (corpus size, holdout hit) "
                "points; labelled an extrapolation, not a commitment",
    }


def test_the_expansion_config_changes_only_the_corpus():
    """REQUIRED: same key set, same numbers, corpus and output paths only."""

    assert EXPAND_CONFIG.is_file(), EXPAND_CONFIG
    assert EXPAND_GEN_CONFIG.is_file(), EXPAND_GEN_CONFIG
    round2 = json.loads(UNIFORM_CONFIG.read_text(encoding="utf-8"))
    expand = json.loads(EXPAND_CONFIG.read_text(encoding="utf-8"))
    assert set(expand) == set(round2), (
        sorted(set(expand) - set(round2)), sorted(set(round2) - set(expand)))
    assert len(expand) == 32
    for key in sorted(set(round2) - EXPANSION_DIFFERING_KEYS):
        assert _expansion_semantics(expand[key]) == _expansion_semantics(
            round2[key]), f"{key} changed outside the corpus block"
    # the experiment itself: the loss, the protocol, the split, the filter and
    # the evaluation instrument are the round-2 blocks, number for number
    for key in ("filter", "protocol", "loss", "split", "evaluation", "schema",
                "wp", "task", "version", "root420", "py420", "engine420",
                "v420_data", "init_checkpoint", "init_checkpoint_sha256",
                "init_checkpoint_note", "owner", "frozen_before_run",
                "local_config_note"):
        assert _expansion_semantics(expand[key]) == _expansion_semantics(
            round2[key]), key
    # ... and the corpus really did change
    assert expand["a1_corpus"] != round2["a1_corpus"]
    assert expand["captures"] != round2["captures"]
    assert expand["checkpoint_dir"] != round2["checkpoint_dir"]
    assert "expand" in expand["a1_corpus"] and "expand" in expand["captures"]
    protocol = SS.resolve_protocol(expand["protocol"], loss_block=expand["loss"])
    assert protocol.loss_mode == "uniform_in_set"
    assert protocol.seed == 0 and protocol.steps == 5000
    assert protocol.batch_size == 128 and protocol.lr == pytest.approx(1e-4)
    assert protocol.weight_decay == 0.0 and protocol.grad_clip == 0.5
    assert protocol.deterministic is True
    assert expand["split"]["holdout_modulus"] == 5
    assert expand["split"]["holdout_remainder"] == 4
    assert expand["filter"]["keep"] == round2["filter"]["keep"]


def test_the_expansion_generation_config_is_one_factor_and_non_overlapping():
    """REQUIRED: the generation config freezes the >=600 floor and no reused state."""

    gen = json.loads(EXPAND_GEN_CONFIG.read_text(encoding="utf-8"))
    assert gen["schema"] == "v420-a1-safe-set-full/1"
    assert gen["candidates"] == SS.CANDIDATES
    assert gen["horizon_frames"] == 120
    assert gen["student_checkpoint_sha256"] == (
        "96cb219eac83391f42b18ea656b5a6c5ac81e97cd1fd8c1e2c0d404aee6b89ad")
    offsets = gen["offsets"]
    assert len(offsets) == 15 and gen["states_per_seed"] == 15
    assert len(gen["seed_source"]["seeds"]) == 50
    assert gen["states_total"] == 50 * 15 == 750
    # every offset is a pre-death offset on the 6-frame grid inside the window
    # the pilot measured, and none of the frozen four (30/60/90/120) is reused
    assert all(36 <= value <= 138 and value % 6 == 0 for value in offsets)
    assert offsets == sorted(offsets) and len(set(offsets)) == len(offsets)
    assert not ({30, 60, 90, 120} & set(offsets))
    assert gen["decision_rule"]["proper_states_min"] == 600
    assert gen["previous_corpus"]["state_overlap_allowed"] == 0
    assert gen["no_reselection"].startswith("after states_frozen.json is written")
    assert gen["fallback"]["used"] is False
    assert gen["command_policy"]["workers"] == 3
    assert gen["command_policy"]["max_wall_s"] == 600


def test_the_expansion_criteria_are_the_frozen_spec_thresholds():
    """REQUIRED: the config's D1-D6 equal the spec's numbers, not new ones."""

    expand = json.loads(EXPAND_CONFIG.read_text(encoding="utf-8"))
    rule = expand["decision_rule"]
    assert rule["D1"]["threshold"] == D1_HOLDOUT_HIT == 0.6389
    assert rule["D2"]["threshold"] == D2_HOLDOUT_HIT == ROUND2_HOLDOUT_HIT == 0.45
    assert rule["D2"]["rule"].startswith("if D2 fails")
    assert rule["D3"]["distinct_lengths_min"] == D3_DISTINCT_LENGTHS == 3
    assert rule["D3"]["ne_share_max"] == D3_NE_SHARE == 0.5
    assert rule["D4"]["threshold"] == D4_DIAG_FRAMES == 1139.9
    assert rule["D5"]["diag_threshold"] == D5_DIAG_FRAMES == 1650.4
    assert rule["D5"]["s1n_threshold"] == D5_S1N_FRAMES == 2824.35
    assert rule["D6"]["threshold"] == D6_STAGE_CLEAR == 1
    assert set(rule["branches"]) == {"1", "2", "3", "4", "5"}
    assert rule["D1"]["threshold_origin"].startswith(
        "uniform random reference 0.5389")
    assert rule["frozen_at"].endswith("Z")
    assert expand["round1_reference"]["corpus_proper_states"] == ROUND2_PROPER_STATES


def test_d1_d6_arithmetic_uses_the_spec_inequalities():
    """REQUIRED: the strict/non-strict comparisons are the spec's, at the edge."""

    passing = expansion_criteria(
        holdout_hit=D1_HOLDOUT_HIT + 1e-9, diag_frames=D5_DIAG_FRAMES,
        diag_distinct_lengths=D3_DISTINCT_LENGTHS, ne_share=D3_NE_SHARE - 1e-9,
        s1n_frames=D5_S1N_FRAMES, stage_clear=D6_STAGE_CLEAR)
    assert passing == {"D1": True, "D2": True, "D3": True, "D4": True,
                       "D5": True, "D6": True}

    # exactly at a strict threshold is a FAIL for D1 and D2
    edge = expansion_criteria(
        holdout_hit=D1_HOLDOUT_HIT, diag_frames=D4_DIAG_FRAMES,
        diag_distinct_lengths=2, ne_share=D3_NE_SHARE,
        s1n_frames=0.0, stage_clear=0)
    assert edge == {"D1": False, "D2": True, "D3": False, "D4": True,
                    "D5": False, "D6": False}
    # D2's edge is round 2's value itself: 0.450 is not an improvement
    assert expansion_criteria(
        holdout_hit=ROUND2_HOLDOUT_HIT, diag_frames=0.0,
        diag_distinct_lengths=0, ne_share=1.0, s1n_frames=0.0,
        stage_clear=0)["D2"] is False
    assert expansion_criteria(
        holdout_hit=ROUND2_HOLDOUT_HIT + 1e-9, diag_frames=0.0,
        diag_distinct_lengths=0, ne_share=1.0, s1n_frames=0.0,
        stage_clear=0)["D2"] is True
    # D5 is an OR: either ruler alone is enough
    assert expansion_criteria(
        holdout_hit=0.0, diag_frames=D5_DIAG_FRAMES, diag_distinct_lengths=3,
        ne_share=0.0, s1n_frames=0.0, stage_clear=0)["D5"] is True
    assert expansion_criteria(
        holdout_hit=0.0, diag_frames=0.0, diag_distinct_lengths=3,
        ne_share=0.0, s1n_frames=D5_S1N_FRAMES, stage_clear=0)["D5"] is True
    # D3 needs both halves
    assert expansion_criteria(
        holdout_hit=0.0, diag_frames=0.0, diag_distinct_lengths=3,
        ne_share=D3_NE_SHARE, s1n_frames=0.0, stage_clear=0)["D3"] is False
    assert expansion_criteria(
        holdout_hit=0.0, diag_frames=0.0, diag_distinct_lengths=2,
        ne_share=0.1, s1n_frames=0.0, stage_clear=0)["D3"] is False


def test_d1_implies_d2_so_the_five_branches_are_total_and_disjoint():
    """REQUIRED: branch 3 vs 4 cannot both hold, and 1-4 cover every outcome."""

    # D1's threshold is above D2's, so a D1 pass is always a D2 pass
    assert D1_HOLDOUT_HIT > D2_HOLDOUT_HIT
    seen = {}
    for d1 in (False, True):
        for d2 in (False, True):
            for d5 in (False, True):
                flags = {"D1": d1, "D2": d2, "D5": d5}
                branch = expansion_scale_branch(flags)
                assert branch in {"1", "2", "3", "4"}
                seen[branch] = seen.get(branch, 0) + 1
                # the readable form of the spec's table
                if d1 and d5:
                    assert branch == "1"
                elif d1:
                    assert branch == "2"
                elif d2:
                    assert branch == "3"
                else:
                    assert branch == "4"
    assert set(seen) == {"1", "2", "3", "4"}
    # the impossible corner (D1 true, D2 false) must never be chosen by branch 3
    assert expansion_scale_branch({"D1": False, "D2": True, "D5": False}) == "3"
    assert expansion_scale_branch({"D1": False, "D2": False, "D5": True}) == "4"
    # branch 5 is an independent event, not a fifth alternative
    assert expansion_capability_branch({"D6": True}) == "5"
    assert expansion_capability_branch({"D6": False}) is None


def test_the_branch_three_slope_is_reported_as_an_extrapolation():
    """REQUIRED: two measured points -> the size a branch-3 report may quote."""

    result = two_point_extrapolation(states0=178, hit0=0.45,
                                     states1=640, hit1=0.55)
    assert result["is_extrapolation"] is True
    slope = (0.55 - 0.45) / (640 - 178)
    assert result["slope"] == pytest.approx(slope, rel=1e-12)
    assert result["required_states"] == pytest.approx(
        178 + (D1_HOLDOUT_HIT - 0.45) / slope, rel=1e-12)
    assert result["required_states"] > 640
    # a flat or falling hit means no finite corpus reaches the target
    for flat in (two_point_extrapolation(states0=178, hit0=0.45,
                                         states1=640, hit1=0.45),
                 two_point_extrapolation(states0=178, hit0=0.50,
                                         states1=640, hit1=0.45)):
        assert flat["required_states"] is None
        assert flat["slope"] <= 0.0
        assert flat["is_extrapolation"] is True
    assert two_point_extrapolation(states0=178, hit0=0.4, states1=178,
                                   hit1=0.6)["required_states"] is None


def _corpus_rows(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["states"]


def test_the_expansion_corpus_duplicates_no_frozen_state():
    """REQUIRED: zero state-level overlap; the trajectories are shared on purpose."""

    if not EXISTING_A1_CORPUS.is_file() or not EXPANDED_A1_CORPUS.is_file():
        pytest.skip("the frozen and/or expanded corpus JSON is absent")
    frozen_rows = _corpus_rows(EXISTING_A1_CORPUS)
    payload = json.loads(EXPANDED_A1_CORPUS.read_text(encoding="utf-8"))
    expanded_rows = payload["states"]
    # This file is a merge snapshot of a pass that is still writing states: the
    # planned states arrive one shard at a time and the merge that produced the
    # snapshot ran over a partial set (status != "pass").  An unfinished corpus
    # is not evidence of a defect, so wait for it, quoting the live numbers.
    # The moment the merge reports "pass" over every planned state the
    # assertions below run unchanged -- the >=600 floor included.
    planned = payload.get("states_total")
    if not planned:
        planned = json.loads(EXPAND_GEN_CONFIG.read_text(
            encoding="utf-8"))["states_total"]
    planned = int(planned)
    merged = payload.get("states_present")
    if merged is None:
        merged = sum(1 for row in expanded_rows
                     if row.get("safe_set") is not None)
    merged = int(merged)
    raw_dir = EXPANDED_A1_CORPUS.parent / "raw"
    raw_shards = (len(list(raw_dir.glob("state_*.json")))
                  if raw_dir.is_dir() else None)
    if payload.get("status") != "pass" or merged < planned:
        progress = f"{merged} of {planned} states merged"
        if raw_shards is not None:
            progress += f", {raw_shards} of {planned} raw shards written"
        pytest.skip(f"expansion corpus still being generated: {progress} "
                    f"(merge status={payload.get('status')!r})")
    frozen = [(int(row["seed"]), int(row["decision_frame"])) for row in frozen_rows]
    expanded = [(int(row["seed"]), int(row["decision_frame"]))
                for row in expanded_rows]
    assert len(frozen) == 200, len(frozen)
    assert len(set(expanded)) == len(expanded), "the expansion corpus repeats a state"
    overlap = sorted(set(frozen) & set(expanded))
    assert overlap == [], overlap
    assert len({seed for seed, _frame in frozen}
               & {seed for seed, _frame in expanded}) == 50
    # the corpus the trainer eats is the 2..17 bucket, and it must clear 600
    proper = [row for row in expanded_rows
              if row.get("complete") is not False
              and 2 <= len(row.get("safe_set") or []) <= 17]
    assert len(proper) >= 600, len(proper)
    # the corpus the training config points at is this file, pinned by sha256
    expand = json.loads(EXPAND_CONFIG.read_text(encoding="utf-8"))
    assert Path(expand["a1_corpus"]).resolve() == EXPANDED_A1_CORPUS.resolve()
    if expand["a1_corpus_sha256"]:
        import hashlib
        digest = hashlib.sha256(EXPANDED_A1_CORPUS.read_bytes()).hexdigest()
        assert digest == expand["a1_corpus_sha256"]


def test_the_recorded_expansion_evidence_agrees_with_the_frozen_criteria():
    """REQUIRED: the evidence JSON's D1-D6 flags are the ones this file computes."""

    if not EXPANSION_EVIDENCE.is_file():
        pytest.skip("the corpus-expansion evidence JSON is absent")
    evidence = json.loads(EXPANSION_EVIDENCE.read_text(encoding="utf-8"))
    measured = evidence["measured"]
    flags = expansion_criteria(
        holdout_hit=measured["holdout"]["set_hit"],
        diag_frames=measured["diag"]["frames_mean"],
        diag_distinct_lengths=measured["collapse_fingerprint"]["distinct_length_count"],
        ne_share=measured["collapse_fingerprint"]["ne_share_pooled"],
        s1n_frames=measured["s1n"]["frames_mean"],
        stage_clear=measured["stage_clear_total"])
    assert flags == evidence["criteria"]["D"], (
        flags, evidence["criteria"]["D"])
    assert evidence["branch"]["scale_branch"] == expansion_scale_branch(flags)
    assert evidence["branch"]["capability_branch"] == expansion_capability_branch(flags)
    assert evidence["not_r1"] is True
    assert evidence["limits"]["single_seed"] is True
    assert evidence["limits"]["n_episodes_per_ruler"] == 20
    assert evidence["limits"]["confidence_interval_reported"] is False

