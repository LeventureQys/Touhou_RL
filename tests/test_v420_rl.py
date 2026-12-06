"""T06 / WP420-05: pure-logic tests for the two-frame RL connection layer.

The seven invariants the plan asks for, on a fake engine and a fake model — no
display, no game data, no checkpoint:

1. ``death`` and ``game_over`` are different facts (and a first death does not end
   a training episode);
2. a frame cap is truncation and bootstraps, a game over is termination and does
   not;
3. γ and λ recompute from Δt/τ and the GAE is correct at literal hand-computed
   values;
4. the PPO ratio is exactly 1 at zero update (same parameters, same observation);
5. reward terms carry the declared units and signs, the progress signal is bounded
   and there is no survival constant;
6. ``unknown`` / an engine error is never recorded as a death;
7. the observation is ``obs-v420-2f``: four consecutive rendered frames, the
   current HUD, eight already-executed decisions and no future action.

``FakeBackend`` is the read-only v4.0.0 scripted stand-in: one dict per logic
frame with ``state`` patches, so an episode can be written as a short script
instead of a game.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from touhou_rl.v400.rl.env import FakeBackend
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import rl

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
F_DEATHS = 6
F_LIVES = 7
F_BOMBS = 8
F_SCORE = 4
F_STAGE = 1


def patch(*, deaths=None, lives=None, bombs=None, score=None, stage=None):
    """Raw u32 state patch from human numbers (mirrors FakeBackend.patch)."""

    return FakeBackend.patch(deaths=deaths, lives=lives, bombs=bombs, score=score,
                             stage=stage)


def reward_spec(**overrides):
    values = {
        "stage_clear_bonus": 1.0,
        "death_penalty": 0.25,
        "bomb_penalty": 0.1,
        "progress_total": 0.5,
        "progress_score_full": 1000.0,
        "survive_per_decision": 0.0,
    }
    values.update(overrides)
    return rl.RewardSpec(**values)


def make_env(script, *, max_frames=100, spec=None, **kwargs):
    backend = FakeBackend(script, start={"deaths": 0.0, "lives": 3.0, "bombs": 3.0,
                                         "score": 0.0, "stage": 0.0})
    env = rl.GameEnv2F(backend, max_frames=max_frames, spec=spec or reward_spec(),
                       **kwargs)
    env.open()
    return env


# ---------------------------------------------------------------------------
# 1. death vs game over
# ---------------------------------------------------------------------------
def test_first_death_does_not_end_the_training_episode():
    """A death with lives left is an event; the episode keeps going."""

    script = [
        {},
        {"state": patch(deaths=1.0, lives=2.0)},   # frame 2: first death
        {},
        {},
        {"state": patch(deaths=2.0, lives=1.0)},   # frame 5: second death
        {},
        {},
    ]
    env = make_env(script, max_frames=100)
    try:
        result = env.reset(3000)
        seen_death = False
        for _ in range(4):
            result = env.step(0)
            if result.info["died"]:
                seen_death = True
                assert result.info["events"] == ["first_death"]
            assert result.terminated is False, "a first death must not terminate"
            assert result.truncated is False
        assert seen_death is True
        assert env.first_death is not None
        assert result.info["end"] is None
    finally:
        env.close()


def test_game_over_terminates_and_is_not_a_first_death():
    """Lives exhausted is ``game_over`` — a different fact from the first death."""

    script = [
        {},
        {"state": patch(deaths=1.0, lives=2.0)},
        {},
        {"state": patch(deaths=2.0, lives=1.0)},
        {},
        {"state": patch(deaths=3.0, lives=0.0)},   # last life
        {},
    ]
    env = make_env(script, max_frames=100)
    try:
        env.reset(3000)
        ends = []
        rows_seen = []
        terminated = False
        for _ in range(6):
            result = env.step(0)
            ends.append(result.info["end"])
            rows_seen.append(list(result.info["events"]))
            terminated = terminated or result.terminated
            if result.terminated:
                break
        assert terminated is True
        assert ends[-1] == "game_over"
        assert ends.count("game_over") == 1
        assert env.end == "game_over"
        # the first death was reported as its own event earlier in the episode
        events = [event for row in rows_seen for event in row]
        assert events.count("first_death") == 2
        assert rows_seen[0] == ["first_death"]
    finally:
        env.close()


def test_stop_at_first_death_is_a_separate_ruler_not_the_training_semantics():
    """The audit's early-death class stops at the first death; it is opt-in."""

    script = [{}, {"state": patch(deaths=1.0, lives=2.0)}, {}, {}]
    env = make_env(script, max_frames=100, stop_at_first_death=True)
    try:
        env.reset(3000)
        result = env.step(0)
        assert result.terminated is True
        assert result.info["end"] == "first_death"
        assert result.info["end"] != "game_over"
    finally:
        env.close()


def test_unknown_end_is_never_a_death():
    """An engine exit that is not a game over is an error, not a death."""

    script = [{}, {"exit": True, "game_over": False}]
    env = make_env(script, max_frames=100)
    try:
        env.reset(3000)
        result = env.step(0)
        assert result.info["end"] == "error"
        assert result.truncated is True
        assert result.terminated is False
        assert result.info["died"] == 0
        assert env.first_death is None
    finally:
        env.close()


def test_classify_step_event_matches_the_frozen_contract():
    """This module does not own a second definition of "what ended"."""

    assert rl.classify_step_event(deaths_before=0.0, deaths_after=1.0,
                                 lives_remaining=2.0, stage_before=0,
                                 stage_after=0) == "first_death"
    assert rl.classify_step_event(deaths_before=2.0, deaths_after=3.0,
                                 lives_remaining=0.0, stage_before=0,
                                 stage_after=0) == "game_over"
    assert rl.classify_step_event(deaths_before=0.0, deaths_after=0.0,
                                 lives_remaining=2.0, stage_before=0,
                                 stage_after=1) == "stage_clear"
    assert rl.classify_step_event(deaths_before=0.0, deaths_after=0.0,
                                 lives_remaining=2.0, stage_before=0, stage_after=0,
                                 frame_cap_reached=True) == "cap"
    assert rl.classify_step_event(deaths_before=0.0, deaths_after=0.0,
                                 lives_remaining=2.0, stage_before=0, stage_after=0,
                                 error="engine_exit") == "error"
    with pytest.raises(C.ContractError):
        rl.classify_step_event(deaths_before=0.0, deaths_after=0.0,
                               lives_remaining=2.0, stage_before=0, stage_after=0)


# ---------------------------------------------------------------------------
# 2. truncation bootstrap vs termination
# ---------------------------------------------------------------------------
def test_frame_cap_is_truncation_and_termination_is_not_bootstrapped():
    """``truncated`` and ``terminated`` are separate flags on the tuple."""

    script = [{} for _ in range(20)]
    env = make_env(script, max_frames=4)
    try:
        env.reset(3000)
        first = env.step(0)
        second = env.step(0)
        assert first.truncated is False
        assert second.truncated is True
        assert second.terminated is False
        assert second.info["end"] == "cap"
    finally:
        env.close()


def test_gae_uses_the_truncation_bootstrap_and_not_on_game_over():
    gamma, lam = rl.GAMMA, rl.GAE_LAMBDA
    rewards = [1.0, 2.0]
    values = [0.5, 0.6]

    # truncated: the last delta carries +gamma*V(s_T)
    boot = [0.0, 0.9]
    ends = ["none", "truncated"]
    adv, ret = rl.gae_returns(rewards, values, ends, boot, tail_value=0.0)
    assert adv[1] == pytest.approx(2.0 + gamma * 0.9 - 0.6, abs=1e-12)
    assert ret[1] == pytest.approx(adv[1] + 0.6, abs=1e-12)
    assert adv[0] == pytest.approx(
        (1.0 + gamma * 0.6 - 0.5) + gamma * lam * adv[1], abs=1e-12)

    # terminated: the same last reward bootstraps nothing
    adv_t, _ = rl.gae_returns(rewards, values, ["none", "terminated"], [0.0, 0.9],
                             tail_value=0.0)
    assert adv_t[1] == pytest.approx(2.0 - 0.6, abs=1e-12)
    # and the two differ by exactly the bootstrapped value's contribution
    assert adv[1] - adv_t[1] == pytest.approx(gamma * 0.9, abs=1e-12)


def test_advantages_do_not_leak_across_a_segment_boundary():
    rewards = [0.0, 0.0, 5.0]
    values = [0.0, 0.0, 0.0]
    ends = ["terminated", "none", "none"]
    adv, _ = rl.gae_returns(rewards, values, ends, [0.0, 0.0, 0.0], tail_value=0.0)
    assert adv[0] == pytest.approx(0.0, abs=1e-12)
    assert adv[2] == pytest.approx(5.0, abs=1e-12)
    assert adv[1] == pytest.approx(rl.GAMMA * rl.GAE_LAMBDA * adv[2], abs=1e-12)


def test_gae_reference_agrees_with_the_implementation():
    rng = np.random.default_rng(7)
    rewards = rng.normal(size=40).tolist()
    values = rng.normal(size=40).tolist()
    ends = ["none"] * 40
    ends[12] = "terminated"
    ends[30] = "truncated"
    boot = [0.0] * 40
    boot[30] = 0.7
    adv, ret = rl.gae_returns(rewards, values, ends, boot, tail_value=0.25)
    ref_adv, ref_ret = rl.gae_reference(rewards, values, ends, boot, tail_value=0.25)
    assert np.max(np.abs(adv - ref_adv)) <= 1e-9
    assert np.max(np.abs(ret - ref_ret)) <= 1e-9


# ---------------------------------------------------------------------------
# 3. gamma / lambda
# ---------------------------------------------------------------------------
def test_gamma_is_exp_minus_delta_t_over_tau():
    report = rl.discount_report()
    assert rl.DECISION_FRAMES == 2
    assert rl.DELTA_T_SECONDS == pytest.approx(2.0 / 60.0, abs=1e-15)
    # the single authorised revision moved τ 30 s -> 200 s (DISCOUNT_REVISION.md); the
    # relation γ = exp(-Δt/τ) and the horizon identity are what this test owns, and
    # they are asserted at the revised τ *and* at the replaced one.
    assert rl.TAU_SECONDS == 200.0
    assert rl.TAU_SECONDS_LEGACY == 30.0
    assert rl.GAMMA == pytest.approx(math.exp(-(2.0 / 60.0) / rl.TAU_SECONDS), abs=1e-15)
    assert rl.GAMMA_LEGACY == pytest.approx(
        math.exp(-(2.0 / 60.0) / 30.0), abs=1e-15)
    assert report["gamma"] == pytest.approx(rl.GAMMA, abs=1e-15)
    assert report["gamma_recomputed"] is True
    assert rl.GAE_LAMBDA == 0.95
    assert report["effective_horizon_decisions"] == pytest.approx(1.0 / (1.0 - rl.GAMMA))
    assert rl.GAMMA == pytest.approx(0.9998333, abs=5e-6)
    assert report["effective_horizon_seconds"] == pytest.approx(200.0, abs=0.05)


def test_the_published_gamma_matches_the_config_files():
    for path in ("configs/v420/rl-engine-audit.json",
                 "configs/v420/rl-engine-pilot.json"):
        with open(path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        assert config["discount"]["gamma"] == pytest.approx(rl.GAMMA, abs=1e-15)
        assert config["discount"]["gae_lambda"] == rl.GAE_LAMBDA


# ---------------------------------------------------------------------------
# 4. reward terms, units and the bound
# ---------------------------------------------------------------------------
def test_reward_terms_have_the_declared_sign_and_unit():
    spec = reward_spec()
    accountant = rl.RewardAccountant(spec)
    total, terms = accountant.apply(score=0.0, bombs=3.0, deaths=0, cleared=False)
    assert total == pytest.approx(0.0)          # no survival constant at all
    assert terms["survive"] == 0.0
    assert terms["progress"] == 0.0

    total, terms = accountant.apply(score=500.0, bombs=3.0, deaths=0, cleared=False)
    assert terms["progress"] == pytest.approx(0.5 * 500.0 / 1000.0)
    assert total == pytest.approx(terms["progress"])

    total, terms = accountant.apply(score=500.0, bombs=2.0, deaths=1, cleared=False)
    assert terms["death"] == pytest.approx(-0.25)
    assert terms["bomb"] == pytest.approx(-0.1)

    total, terms = accountant.apply(score=500.0, bombs=2.0, deaths=0, cleared=True)
    assert terms["stage_clear"] == pytest.approx(1.0)
    assert total == pytest.approx(1.0)


def test_progress_reward_is_hard_bounded():
    spec = reward_spec()
    accountant = rl.RewardAccountant(spec)
    paid = 0.0
    for step in range(200):
        _total, terms = accountant.apply(score=float(step) * 100.0, bombs=3.0,
                                         deaths=0, cleared=False)
        paid += terms["progress"]
    assert paid <= spec.progress_total + 1e-12
    assert paid == pytest.approx(spec.progress_total)
    # a score that goes backwards never produces negative progress
    _total, terms = accountant.apply(score=0.0, bombs=3.0, deaths=0, cleared=False)
    assert terms["progress"] == 0.0


def test_a_zero_survival_constant_is_enforced_by_the_config_validator():
    with pytest.raises(rl.RlError, match="survive_per_decision"):
        rl.resolve_reward({
            "stage_clear_bonus": 1.0, "death_penalty": 0.25, "bomb_penalty": 0.1,
            "progress_total": 0.5, "progress_score_full": 1000.0,
            "survive_per_decision": 0.001,
        })
    with pytest.raises(rl.RlError, match="missing"):
        rl.resolve_reward({"stage_clear_bonus": 1.0})
    spec = rl.resolve_reward({
        "stage_clear_bonus": 1.0, "death_penalty": 0.25, "bomb_penalty": 0.1,
        "progress_total": 0.5, "progress_score_full": 1000.0,
        "survive_per_decision": 0.0,
    })
    assert spec.survive_per_decision == 0.0
    assert spec.max_non_clear_return() == pytest.approx(0.5)


def test_reward_ordering_requires_a_clear_above_everything_else():
    spec = reward_spec()

    def record(value, *, clear=False, decisions=10, frames=20):
        return {"decisions": decisions, "frames": frames,
                "end": "stage_clear" if clear else "cap",
                "discounted_return": value, "undiscounted_return": value,
                "reward_totals": {}, "stage_clear": clear, "deaths": 0.0,
                "score": 0.0}

    good = rl.reward_ordering({
        "clear": record(1.5, clear=True), "delay": record(0.01),
        "early_death": record(-0.2), "bomb_abuse": record(-0.3),
    }, spec)
    assert good["table_passed"] is True
    assert good["discounted_passed"] is True
    assert good["passed"] is True
    bad = rl.reward_ordering({
        "clear": record(1.5, clear=True), "delay": record(2.0),
        "early_death": record(-0.2), "bomb_abuse": record(-0.3),
    }, spec)
    assert bad["table_passed"] is False
    assert bad["passed"] is False
    assert bad["table_checks"]["clear_gt_delay_undiscounted"]["pass"] is False
    # a dying stall may legitimately score below an early death; that comparison is
    # reported but it is not a decisive table property
    stall_worse = rl.reward_ordering({
        "clear": record(1.5, clear=True), "delay": record(-0.7),
        "early_death": record(-0.2), "bomb_abuse": record(-0.3),
    }, spec)
    assert stall_worse["table_passed"] is True
    assert stall_worse["observed_checks"]["delay_gt_early_death_undiscounted"][
        "pass"] is False


def test_reward_ordering_separates_the_table_from_the_discount_horizon():
    """A right table and a too-short horizon must not share one verdict."""

    spec = reward_spec()

    def record(value, *, clear=False, decisions=10, discounted=None):
        return {"decisions": decisions, "frames": 2 * decisions,
                "end": "stage_clear" if clear else "cap",
                "discounted_return": value if discounted is None else discounted,
                "undiscounted_return": value,
                "reward_totals": {}, "stage_clear": clear, "deaths": 0.0,
                "score": 0.0}

    # a clear that arrives ~27 effective horizons late: its bonus discounts to ~0
    far = rl.reward_ordering({
        "clear": record(1.5, clear=True, decisions=100000, discounted=0.0006),
        "delay": record(0.0, decisions=2000),
        "early_death": record(-0.1, decisions=600),
        "bomb_abuse": record(-0.3, decisions=1000),
    }, spec)
    assert far["table_passed"] is True          # the coefficients are right
    assert far["discounted_passed"] is False    # but the horizon hides the clear
    assert far["discounted_checks"]["terminal_bonus_is_not_negligible"]["pass"] is False
    assert far["terminal_discount_weight_at_clear"] < 1e-6


# ---------------------------------------------------------------------------
# 5. bomb channel
# ---------------------------------------------------------------------------
def test_bomb_is_pinned_to_zero_unless_the_audit_overrides_it():
    script = [{} for _ in range(10)]
    env = make_env(script, max_frames=10)
    try:
        env.reset(3000)
        with pytest.raises(rl.RlError, match="bomb"):
            env.step(0, bomb=1)
        assert rl.BOMB_FIXED == 0
    finally:
        env.close()
    overridden = make_env([{} for _ in range(10)], max_frames=10,
                          allow_bomb_override=True)
    try:
        overridden.reset(3000)
        overridden.step(0, bomb=1)          # the audit's bomb-abuse class
    finally:
        overridden.close()


def test_the_release_frame_drops_shoot_and_bomb():
    """The stage-clear edge needs a released frame; nothing else may drop it."""

    spec = reward_spec()
    env = make_env([{} for _ in range(200)], max_frames=40, spec=spec,
                   shoot_pulse_period=4)
    try:
        env.reset(3000)
        for _ in range(4):
            env.step(0)
        masks = list(env.backend.masks)
        # decision 4 (0-based 3) is the release: its second frame has no SHOOT and
        # no BOMB, its first frame still does; every other frame keeps SHOOT.
        assert masks[-2] & 0x0001, "the held frame must still shoot"
        assert masks[-1] == 0, "the release frame drops SHOOT and BOMB"
        assert all(mask & 0x0001 for mask in masks[:-1])
        assert rl.release_due(3, 4) is True
        assert rl.release_due(2, 4) is False
        assert rl.release_due(3, 0) is False
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 6. observations: obs-v420-2f
# ---------------------------------------------------------------------------
def test_observation_is_four_frames_two_frame_history_and_no_future():
    script = [{} for _ in range(40)]
    env = make_env(script, max_frames=40)
    try:
        result = env.reset(3000)
        obs = result.obs
        assert obs["play"].shape == (C.FRAME_STACK, *C.PLAY_SHAPE)
        assert obs["hud"].shape == C.HUD_SHAPE
        assert obs["act_hist"].shape == (C.ACTION_HISTORY, C.N_MOVE_FOCUS)
        for plane in obs.values():
            assert plane.dtype == np.uint8
        # at the first decision no action has been executed: the window is padding
        assert obs["act_hist"].sum() == 0
        # the observation returned by a step is the *next* decision's, so the
        # action just applied is the newest history entry and the current one is
        # never in its own window
        result = env.step(5)
        history = result.obs["act_hist"]
        assert history[-1, 5] == 1
        assert history.mean() < 0.02
        result = env.step(7)
        history = result.obs["act_hist"]
        assert history[-2, 5] == 1
        assert history[-1, 7] == 1
        assert history[:, 7].sum() == 1      # only the newest row, never twice
    finally:
        env.close()


def test_history_rows_is_oldest_first_padded_and_one_hot():
    rows = rl.history_rows([3])
    assert rows.shape == (8, 18)
    assert rows[7, 3] == 1 and rows.sum() == 1
    rows = rl.history_rows(list(range(1, 11)))
    assert rows.sum() == 8
    assert rows[0, 3] == 1                  # (11 - 8) - 1 + 1 = 3, oldest kept
    assert rows[7, 10] == 1
    with pytest.raises(rl.RlError):
        rl.history_rows([18])


def test_pack_obs_refuses_a_wrong_shape():
    with pytest.raises(rl.RlError):
        rl.pack_obs(play=np.zeros((4, 64, 64), dtype=np.uint8),
                    hud=np.zeros(C.HUD_SHAPE, dtype=np.uint8), executed=[])
    with pytest.raises(rl.RlError):
        rl.pack_obs(play=np.zeros((C.FRAME_STACK, *C.PLAY_SHAPE), dtype=np.uint8),
                    hud=np.zeros((1, *C.HUD_SHAPE), dtype=np.uint8), executed=[])


# ---------------------------------------------------------------------------
# 7. PPO: ratio 1 at zero update, and the clip shape
# ---------------------------------------------------------------------------
def _tiny_policy(temperature=1.0):
    torch = pytest.importorskip("torch")
    from touhou_rl.v410.student.diagnostics import ProbeNet

    model = ProbeNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.move_head.weight[0, 0] = 1.0     # a deterministic preference
    critic = torch.nn.Linear(rl.PROBE_TRUNK, 1)
    with torch.no_grad():
        critic.weight.zero_()
        critic.bias.zero_()
    return rl.Policy2F(model, critic, device="cpu", temperature=temperature)


def _fake_obs(count=4):
    rng = np.random.default_rng(0)
    return [{"play": rng.integers(0, 255, (C.FRAME_STACK, *C.PLAY_SHAPE),
                                  dtype=np.uint8),
             "hud": rng.integers(0, 255, C.HUD_SHAPE, dtype=np.uint8),
             "act_hist": rl.history_rows([index % 18])}
            for index in range(count)]


def test_collect_rollout_continues_one_episode_across_rollouts():
    """A second rollout must not restart the engine (measured defect: 0 episodes)."""

    pytest.importorskip("torch")
    script = [{} for _ in range(40)]
    script[36] = {"state": patch(deaths=1.0, lives=0.0)}   # later than both rollouts
    env = make_env(script, max_frames=40)
    policy = _tiny_policy()
    try:
        first = rl.collect_rollout(policy, env, decisions=6, seeds=[3000],
                                   sample=False)
        assert first["episodes"] == []
        assert first["carry"]["result"].info["frames"] > 0
        resets_before = env.backend.reset_count
        second = rl.collect_rollout(policy, env, decisions=8, seeds=[3000],
                                    sample=False, resume=first["carry"])
        # the live episode continued: no extra RESET happened for the continuation
        assert env.backend.reset_count == resets_before
        assert second["carry"]["episode_decisions"] > first["carry"][
            "episode_decisions"]
        assert env.total_frames == first["frames"] + second["frames"]
    finally:
        env.close()


def test_collect_rollout_reports_an_episode_end_and_resets_for_the_next_one():
    pytest.importorskip("torch")
    script = [{} for _ in range(12)]
    script[2] = {"state": patch(deaths=1.0, lives=0.0)}     # game over quickly
    env = make_env(script, max_frames=200)
    policy = _tiny_policy()
    try:
        rollout = rl.collect_rollout(policy, env, decisions=6, seeds=[3000, 3001],
                                     sample=False)
        assert len(rollout["episodes"]) >= 1
        end = rollout["episodes"][0]
        assert end["end"] == "game_over"
        assert end["stage_clear"] is False
        assert end["deaths"] >= 1.0
        ends = [row.end for row in rollout["transitions"]]
        assert "terminated" in ends
        # the terminated transition bootstraps nothing
        for row in rollout["transitions"]:
            if row.end == "terminated":
                assert row.bootstrap == 0.0
    finally:
        env.close()


def test_ratio_is_one_at_zero_update_and_parameters_do_not_move():
    torch = pytest.importorskip("torch")
    policy = _tiny_policy()
    observations = _fake_obs()
    transitions = [
        rl.Transition(obs=obs, cand=index % 18, log_prob=0.0, value=0.0,
                      reward=0.0, entropy=0.0, end="none", bootstrap=0.0,
                      frames=2 * index, decision=index, episode=0)
        for index, obs in enumerate(observations)
    ]
    matrix = policy.log_prob_matrix(observations)
    for index, row in enumerate(transitions):
        row.log_prob = float(matrix[index, row.cand])
    rollout = {"transitions": transitions, "tail_value": 0.0, "tail_known": True}
    stats = rl.ppo_update(policy, rollout,
                          advantages=np.zeros(len(transitions)),
                          returns=np.zeros(len(transitions)),
                          epochs=2, minibatch=2, zero_update=True)
    assert stats["ratio_zero_update_ok"] is True
    assert stats["ratio_before_update"]["max_abs_ratio_minus_one"] <= rl.RATIO_TOLERANCE
    assert stats["actor_parameter_change"]["bitwise_identical"] is True
    assert stats["critic_parameter_change"]["bitwise_identical"] is True
    after = policy.log_prob_matrix(observations)
    assert np.array_equal(matrix, after)


def test_zero_update_ratio_would_see_a_parameter_that_moved():
    pytest.importorskip("torch")
    policy = _tiny_policy()
    observations = _fake_obs()
    before = policy.logits(observations)
    with policy.torch.no_grad():
        policy.model.move_head.bias[3] += 1.0
    after = policy.logits(observations)
    assert not np.array_equal(before, after)


def test_temperature_changes_exploration_but_not_argmax():
    pytest.importorskip("torch")
    cold = _tiny_policy(temperature=1.0)
    warm = _tiny_policy(temperature=4.0)
    observations = _fake_obs(6)
    assert np.array_equal(np.argmax(cold.logits(observations), axis=1),
                          np.argmax(warm.logits(observations), axis=1))
    cold_entropy = -np.exp(cold.log_prob_matrix(observations)) @ np.ones(18)
    warm_matrix = warm.log_prob_matrix(observations)
    warm_entropy = -(np.exp(warm_matrix) * warm_matrix).sum(axis=1)
    assert warm_entropy.min() >= cold_entropy.min()


def test_select_temperature_follows_the_frozen_rule():
    logits = np.zeros((3, 18), dtype=np.float64)
    logits[:, 0] = 60.0                      # thoroughly degenerate
    temperature, log = rl.select_temperature(
        logits, grid=(1.0, 2.0, 4.0, 32.0), min_entropy_nats=1.0,
        min_effective_actions=6.0)
    assert temperature == 32.0
    assert log["selected"] == 32.0
    assert log["argmax_invariant"] is True
    assert log["walk"][0]["satisfies_thresholds"] is False
    frozen_temperature, frozen_log = rl.select_temperature(
        logits, grid=(1.0, 2.0), min_entropy_nats=1.0, min_effective_actions=6.0,
        frozen=16.0)
    assert frozen_temperature == 16.0
    assert frozen_log["frozen_in_config"] is True


# ---------------------------------------------------------------------------
# 8. configuration guards
# ---------------------------------------------------------------------------
def test_gamma_drift_and_entropy_drift_are_refused():
    base = json.loads(open("configs/v420/rl-engine-pilot.json",
                           "r", encoding="utf-8").read())
    assert rl.load_rl_config(base)["ppo"]["entropy_coef"] == 0.001
    drifted = json.loads(json.dumps(base))
    drifted["ppo"]["entropy_coef"] = 0.01
    with pytest.raises(rl.RlError, match="entropy_coef"):
        rl.load_rl_config(drifted)
    drifted = json.loads(json.dumps(base))
    drifted["discount"]["delta_t_seconds"] = 4.0 / 60.0
    with pytest.raises(rl.RlError, match="delta_t_seconds"):
        rl.load_rl_config(drifted)
    drifted = json.loads(json.dumps(base))
    drifted["discount"]["gae_lambda"] = 0.99
    with pytest.raises(rl.RlError, match="tau/gamma/lambda"):
        rl.load_rl_config(drifted)


def test_dev_seeds_are_accepted_and_confirm_seeds_are_refused():
    base = json.loads(open("configs/v420/rl-engine-pilot.json",
                           "r", encoding="utf-8").read())
    base["rollout"]["train_seeds"] = [3000, 3001]
    assert rl.load_rl_config(base)["rollout"]["train_seeds"] == [3000, 3001]
    for bad in ([1000], [61000], [60000]):
        broken = json.loads(json.dumps(base))
        broken["rollout"]["train_seeds"] = bad
        with pytest.raises(C.ContractError):
            rl.load_rl_config(broken)


def test_the_pilot_refuses_an_unfrozen_temperature():
    config = json.loads(open("configs/v420/rl-engine-audit.json",
                             "r", encoding="utf-8").read())
    config["mode"] = "pilot"
    config["ppo"]["temperature"] = None
    resolved = rl.load_rl_config(config)
    assert resolved["ppo"]["temperature"] is None
    with pytest.raises(rl.RlError, match="temperature"):
        rl.require_frozen_temperature(resolved)
    resolved["ppo"]["temperature"] = 8.0
    assert rl.require_frozen_temperature(resolved) == 8.0


# ---------------------------------------------------------------------------
# 9. the single discount revision: τ is a rule output, and the floor is explicit
# ---------------------------------------------------------------------------
def test_the_discount_revision_is_one_tau_from_a_pre_registered_rule():
    """τ 30 s -> 200 s, chosen by the rule before any result exists."""

    table = rl.discount_candidate_table()
    assert [row["tau_seconds"] for row in table["candidates"]] == [
        200.0, 300.0, 400.0, 600.0]
    assert table["clear_decisions_measured"] == 6598
    floor = rl.DISCOUNT_FLOOR["gamma_T_clear_min"]
    admissible = [row for row in table["candidates"]
                  if row["gamma_T_at_clear"] >= floor]
    assert admissible, "at least one candidate must reach the floor"
    # "minimise the horizon extension" == "the smallest admissible τ"
    assert table["selected_tau_seconds"] == min(
        row["tau_seconds"] for row in admissible)
    assert table["selected_tau_seconds"] == 200.0
    assert rl.TAU_SECONDS == 200.0
    assert rl.select_tau_by_floor() == rl.TAU_SECONDS
    assert rl.TAU_SECONDS_LEGACY == table["rejected_initial_configuration"][
        "tau_seconds"]
    # γ is always recomputed from Δt/τ, never carried in from a config
    for row in table["candidates"]:
        assert row["gamma"] == pytest.approx(
            math.exp(-rl.DELTA_T_SECONDS / row["tau_seconds"]), abs=1e-15)
        assert row["effective_horizon_decisions"] == pytest.approx(
            1.0 / (1.0 - row["gamma"]))
        assert row["gamma_T_at_clear"] == pytest.approx(
            row["gamma"] ** rl.CLEAR_DECISIONS_MEASURED, abs=1e-15)
    assert table["no_lookahead"]
    # the rule survives a different clear length: a longer episode needs a longer τ
    longer = rl.discount_candidate_table(clear_decisions=13200)
    assert longer["selected_tau_seconds"] >= table["selected_tau_seconds"]


def test_the_revised_gamma_clears_the_published_visibility_floor():
    weight = rl.GAMMA ** rl.CLEAR_DECISIONS_MEASURED
    floor = rl.DISCOUNT_FLOOR["gamma_T_clear_min"]
    assert weight >= floor
    assert rl.discount_report()["gamma_T_at_clear"] == pytest.approx(weight, abs=1e-15)
    # the floor is *stricter* than the implicit criterion it replaces
    # (stage_clear_bonus·γ^T > death_penalty, i.e. γ^T > 0.25 on the audited table)
    spec = rl.resolve_reward(json.loads(
        open("configs/v420/rl-engine-audit.json", "r", encoding="utf-8").read())["reward"])
    assert floor > spec.death_penalty / spec.stage_clear_bonus
    # and the reward coefficients did not move to meet it
    assert spec.stage_clear_bonus == 1.0
    assert spec.death_penalty == 0.25
    assert spec.bomb_penalty == 0.1
    assert spec.progress_total == 0.5
    assert spec.survive_per_decision == 0.0


def test_the_visibility_floor_rejects_the_initial_tau_30():
    """The floor has to be able to say no; this is the case it must say no to."""

    legacy_weight = rl.GAMMA_LEGACY ** rl.CLEAR_DECISIONS_MEASURED
    assert legacy_weight == pytest.approx(6.548455766e-04, rel=1e-6)
    assert legacy_weight < rl.DISCOUNT_FLOOR["gamma_T_clear_min"] / 400.0
    # the recorded τ = 30 s discounted returns of the audit's four real classes
    clear = 0.006047153059588484
    early_death = -0.11624373735989617
    assert abs(clear) / abs(early_death) < rl.DISCOUNT_FLOOR[
        "clear_vs_early_death_discounted_ratio_min"]
    # the literal *signed* form would pass, which is exactly why the floor is stated
    # on magnitudes: it must reject a horizon that hides the terminal event
    assert clear >= 1.5 * early_death
    # a candidate list that omits the admissible τ cannot silently pick one
    degraded = rl.discount_candidate_table(candidates=(30.0,))
    assert degraded["selected_tau_seconds"] is None
    with pytest.raises(rl.RlError, match="no candidate"):
        rl.select_tau_by_floor(candidates=(30.0,))


def test_the_visibility_floor_is_decisive_on_the_discounted_verdict():
    spec = reward_spec()

    def record(*, undiscounted=1.5, discounted=0.0, clear=False, decisions=10):
        return {"decisions": decisions, "frames": 2 * decisions,
                "end": "stage_clear" if clear else "cap",
                "discounted_return": discounted, "undiscounted_return": undiscounted,
                "reward_totals": {}, "stage_clear": clear, "deaths": 0.0,
                "score": 0.0}

    classes = {
        "delay": record(undiscounted=-0.66, discounted=-0.66, decisions=752),
        "early_death": record(undiscounted=-0.25, discounted=-0.22, decisions=685),
        "bomb_abuse": record(undiscounted=-1.0, discounted=-1.0, decisions=1000),
    }
    ok = rl.reward_ordering({**classes, "clear": record(
        undiscounted=1.5, discounted=0.63, clear=True,
        decisions=rl.CLEAR_DECISIONS_MEASURED)}, spec)
    assert ok["discounted_checks"]["clear_terminal_visibility_floor"]["pass"] is True
    assert ok["discounted_checks"]["clear_vs_early_death_discounted_margin"][
        "pass"] is True
    assert ok["discounted_passed"] is True

    # the same table, a clear whose terminal event is 20,000 decisions away
    far = rl.reward_ordering({**classes, "clear": record(
        undiscounted=1.5, discounted=0.63, clear=True, decisions=20000)}, spec)
    assert far["discounted_checks"]["clear_terminal_visibility_floor"]["pass"] is False
    assert far["discounted_passed"] is False

    # ... or a clear that still wins, but by less than the magnitude floor
    thin = rl.reward_ordering({**classes, "clear": record(
        undiscounted=1.5, discounted=0.20, clear=True,
        decisions=rl.CLEAR_DECISIONS_MEASURED)}, spec)
    assert thin["discounted_checks"]["clear_terminal_visibility_floor"]["pass"] is True
    assert thin["discounted_checks"]["clear_vs_early_death_discounted_margin"][
        "pass"] is False
    assert thin["discounted_passed"] is False


def test_a_config_may_raise_the_floor_but_never_lower_it():
    assert rl.resolve_discount_floor({})["gamma_T_clear_min"] == 0.30
    raised = rl.resolve_discount_floor({
        "gamma_T_clear_min": 0.45,
        "clear_vs_early_death_discounted_ratio_min": 2.0})
    assert raised["gamma_T_clear_min"] == 0.45
    assert raised["clear_vs_early_death_discounted_ratio_min"] == 2.0
    for lowered in (
        {"gamma_T_clear_min": 0.29,
         "clear_vs_early_death_discounted_ratio_min": 1.5},
        {"gamma_T_clear_min": 0.30,
         "clear_vs_early_death_discounted_ratio_min": 1.49},
    ):
        with pytest.raises(rl.RlError, match="below"):
            rl.resolve_discount_floor(lowered)
    with pytest.raises(rl.RlError, match="required"):
        rl.resolve_discount_floor({"gamma_T_clear_min": 0.30})
    config = json.loads(open("configs/v420/rl-engine-audit.json",
                             "r", encoding="utf-8").read())
    config["discount_floor"]["gamma_T_clear_min"] = 0.1
    with pytest.raises(rl.RlError, match="below"):
        rl.load_rl_config(config)


# ---------------------------------------------------------------------------
# 10. data_dir is fail-closed: only an explicit private copy may start an engine
# ---------------------------------------------------------------------------
def test_the_engine_data_dir_is_fail_closed_on_legacy_trees():
    forbidden = (
        "/root/v400-data/game",
        "/root/v400-data/inst-1",
        "/mnt/d/WorkShop/Touhou_RL/.tmp_v400_d1",
        "/mnt/d/WorkShop/Touhou_RL/.tmp_v410_s1c",
        "Document/Update/Alpha/v4.0.0/evidence",
        "Document/Update/Alpha/v4.1.0/evidence",
        "Document/Update/Alpha/v4.2.0/evidence/T04/whatever",
    )
    for bad in forbidden:
        with pytest.raises(rl.RlError):
            rl.check_data_dir(bad)
        with pytest.raises(rl.RlError):
            rl.check_data_dir(bad.replace("/", "\\"))   # a Windows path is the same
    for empty in (None, "", "   "):
        with pytest.raises(rl.RlError):
            rl.check_data_dir(empty)
    private = rl.check_data_dir(
        "/mnt/d/WorkShop/Touhou_RL/.tmp_v420_data/T06/engine-data-gamesrc")
    assert private.endswith("engine-data-gamesrc")

    # the loader refuses it before anything can start an engine ...
    config = json.loads(open("configs/v420/rl-engine-audit.json",
                             "r", encoding="utf-8").read())
    config["data_dir"] = "/root/v400-data/game"
    with pytest.raises(rl.RlError, match="v400-data"):
        rl.load_rl_config(config)
    # ... and the argv the frozen evaluator is launched with is refused too, because
    # that is the path that actually wrote score.dat in the first T06 dev batch
    config = json.loads(open("configs/v420/rl-engine-audit.json",
                             "r", encoding="utf-8").read())
    config["data_dir"] = "/root/v400-data/game"
    with pytest.raises(rl.RlError, match="v400-data"):
        rl.dev_eval_invocation(config, checkpoint="/tmp/c.pt", seeds=[1000],
                               ruler="s1n", out="/tmp/o.json")
    # the shipped configs use the private copy, not the corpus
    for path in ("configs/v420/rl-engine-audit.json",
                 "configs/v420/rl-engine-pilot.json"):
        shipped = json.loads(open(path, "r", encoding="utf-8").read())
        assert "/root/v400-data" not in shipped["data_dir"]
        assert ".tmp_v420_data" in shipped["data_dir"]
        rl.check_data_dir(shipped["data_dir"])


# ---------------------------------------------------------------------------
# 11. resume= continuity: the defect that made episode 数 = 0
# ---------------------------------------------------------------------------
def test_resume_keeps_one_episode_running_so_resets_are_fewer_than_rollouts():
    pytest.importorskip("torch")
    script = [{} for _ in range(500)]
    script[300] = {"state": patch(deaths=3.0, lives=0.0)}    # game over at frame 301
    env = make_env(script, max_frames=400)
    policy = _tiny_policy()
    rollouts = 8
    try:
        carry = None
        episodes: list[dict] = []
        ends: list[str] = []
        frames: list[int] = []
        for _ in range(rollouts):
            rollout = rl.collect_rollout(policy, env, decisions=20,
                                         seeds=[3000, 3001], sample=False,
                                         resume=carry)
            carry = rollout["carry"]
            episodes.extend(rollout["episodes"])
            ends.extend(row.end for row in rollout["transitions"])
            frames.append(int(env.total_frames))
            # every rollout continues the live episode, never a finished one
            assert carry["result"] is not None
        # a per-rollout RESET would be exactly `rollouts`; continuity means fewer
        assert env.backend.reset_count < rollouts
        assert env.backend.reset_count <= 2
        # one decision covers two frames; the terminal decision advances one, so the
        # eight rollouts end one frame short of 40 x 8
        assert frames == sorted(frames)
        assert frames[-1] == 40 * rollouts - 1
        assert len(episodes) >= 1
        assert episodes[0]["end"] == "game_over"
        assert episodes[0]["stage_clear"] is False
        # a terminal reward really did enter the rollout (it was 0 in the first pilot)
        assert ends.count("terminated") >= 1
        assert carry["episode_decisions"] > 0
        # the episode record names the engine seed it was actually reset with: the
        # first 50k pilot recorded seed 0 for all 24 episodes because the rebuilt
        # StepResult no longer carried the seed by the time the episode ended
        assert episodes[0]["seed"] == 3000
        assert carry["seed"] in (3000, 3001)
        assert env.backend.seeds[0] == 3000
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 12. the KL anchor to A0 on the un-tempered (T=1) logits — T06's one revision
#     (evidence/T06/R2_COLLAPSE_DIAGNOSIS.md §4: deployment KL A0 -> R2 was 3.276
#     nat while every logged metric lived in the T=8 space)
# ---------------------------------------------------------------------------
def _anchor_config():
    return json.loads(open("configs/v420/rl-engine-pilot-kl.json",
                           "r", encoding="utf-8").read())


def _flatten_config(block, prefix=""):
    flat = {}
    for key, value in block.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_config(value, path))
        else:
            flat[path] = value
    return flat


def test_the_kl_anchor_matches_a_hand_computed_value():
    """KL(softmax(z_A0) ‖ softmax(z)) on raw logits, checked against arithmetic."""

    torch = pytest.importorskip("torch")
    anchor = torch.tensor([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
    policy = torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.5, 2.0]])
    terms = rl.kl_anchor_terms(policy, anchor).detach().numpy()

    # hand arithmetic for row 0, softmax([1, 0, -1]) = [0.66524096, 0.24472847,
    # 0.09003057] against the uniform [1/3, 1/3, 1/3]:
    #   0.66524096 * ln(1.99572287) + 0.24472847 * ln(0.73418541)
    # + 0.09003057 * ln(0.27009172)
    # = 0.4596840 - 0.0756186 - 0.1178485 = 0.2662169
    assert terms[0] == pytest.approx(0.2662167, abs=1e-6)
    # row 1 is the other direction: the anchor is uniform and the policy is
    # softmax([-1, 0.5, 2]) = [0.039129, 0.175309, 0.785562], so the same hand form
    #   (1/3)(ln(8.5244) + ln(1.9013) + ln(0.42434))
    # = (1/3)(2.14291 + 0.64245 - 0.85726) = 0.642699
    assert terms[1] == pytest.approx(0.642699, abs=1e-6)
    # a policy that agrees with its anchor contributes exactly zero
    assert rl.kl_anchor_matrix(anchor.numpy(), anchor.numpy()) == pytest.approx(
        [0.0, 0.0], abs=1e-12)

    # the same value from the independent float64 numpy path (the evidence path)
    numpy_terms = rl.kl_anchor_matrix(policy.numpy(), anchor.numpy())
    assert numpy_terms == pytest.approx(terms, abs=1e-6)

    # an explicit, self-contained reference written out here rather than reused
    def _softmax(array):
        shifted = array - array.max(axis=-1, keepdims=True)
        weights = np.exp(shifted)
        return weights / weights.sum(axis=-1, keepdims=True)

    p_anchor = _softmax(anchor.numpy().astype(np.float64))
    p_policy = _softmax(policy.numpy().astype(np.float64))
    expected = (p_anchor * (np.log(p_anchor) - np.log(p_policy))).sum(axis=1)
    assert numpy_terms == pytest.approx(expected, abs=1e-12)

    # the direction is A0 ‖ π, and it is not the reverse
    reverse = rl.kl_anchor_matrix(anchor.numpy(), policy.numpy())
    assert reverse[0] != pytest.approx(terms[0], abs=1e-3)

    # d mean(KL) / dz is (softmax(z) - softmax(z_A0)) / N; that is why beta pulls
    # the policy back towards A0 instead of merely penalising it
    z = policy.detach().clone().requires_grad_(True)
    rl.kl_anchor_terms(z, anchor).mean().backward()
    analytic = (torch.softmax(z, dim=-1) - torch.softmax(anchor, dim=-1)) / z.shape[0]
    assert torch.allclose(z.grad, analytic, atol=1e-6)


def test_the_kl_anchor_beta_may_only_be_raised():
    config = _anchor_config()
    resolved = rl.load_rl_config(config)["ppo"]["kl_anchor"]
    assert resolved["beta"] == 1.0
    assert resolved["beta_floor"] == rl.KL_ANCHOR_BETA_FROZEN == 1.0
    assert resolved["space"] == rl.KL_ANCHOR_SPACE == "T1"
    assert resolved["max_kl_nats"] == rl.KL_ANCHOR_MAX_KL_T1_NATS == 0.05

    # raising beta is the one legal direction
    raised = _anchor_config()
    raised["ppo"]["kl_anchor"]["beta"] = 2.0
    raised["ppo"]["kl_anchor"]["beta_floor"] = 2.0
    assert rl.load_rl_config(raised)["ppo"]["kl_anchor"]["beta"] == 2.0

    # every lower override is refused, at the value and just below it
    for smaller in (0.0, 0.5, 0.99, 0.999999999, -1.0):
        broken = _anchor_config()
        broken["ppo"]["kl_anchor"]["beta"] = smaller
        with pytest.raises(rl.RlError, match="only be raised"):
            rl.load_rl_config(broken)
    broken = _anchor_config()
    broken["ppo"]["kl_anchor"]["beta_floor"] = 0.5
    with pytest.raises(rl.RlError, match="floor"):
        rl.load_rl_config(broken)
    # beta may not undercut a floor that was itself raised
    broken = _anchor_config()
    broken["ppo"]["kl_anchor"]["beta_floor"] = 2.0
    with pytest.raises(rl.RlError, match="floor"):
        rl.load_rl_config(broken)

    # the fail-closed bound may be tightened but never loosened
    for looser in (0.06, 0.5, 3.276):
        broken = _anchor_config()
        broken["ppo"]["kl_anchor"]["max_kl_nats"] = looser
        with pytest.raises(rl.RlError, match="tightened"):
            rl.load_rl_config(broken)
    tighter = _anchor_config()
    tighter["ppo"]["kl_anchor"]["max_kl_nats"] = 0.01
    assert rl.load_rl_config(tighter)["ppo"]["kl_anchor"][
        "max_kl_nats"] == 0.01

    # the anchor may only be measured where the drift happened
    broken = _anchor_config()
    broken["ppo"]["kl_anchor"]["space"] = "T8"
    with pytest.raises(rl.RlError, match="T1"):
        rl.load_rl_config(broken)

    # no block means no anchor (the audited R0/R2 protocol), and a disabled block
    # resolves to None instead of silently contributing a zero-beta term
    assert rl.load_rl_config(json.loads(open(
        "configs/v420/rl-engine-pilot.json", "r", encoding="utf-8").read()))[
            "ppo"]["kl_anchor"] is None
    disabled = _anchor_config()
    disabled["ppo"]["kl_anchor"]["enabled"] = False
    assert rl.load_rl_config(disabled)["ppo"]["kl_anchor"] is None


def test_a_kl_over_the_threshold_fails_the_run_closed():
    # the bound is inclusive and has no tolerance band
    assert rl.kl_anchor_gate(0.0)["passed"] is True
    assert rl.kl_anchor_gate(0.049999)["passed"] is True
    assert rl.kl_anchor_gate(0.05)["passed"] is True
    for outside in (0.05 + 1e-9, 0.0500001, 0.281, 3.276):
        gate = rl.kl_anchor_gate(outside)
        assert gate["passed"] is False
        assert gate["status"] == "fail"
        assert gate["margin_nats"] < 0.0
    # a non-finite measurement is a failure, never a pass
    assert rl.kl_anchor_gate(float("nan"))["passed"] is False
    assert rl.kl_anchor_gate(float("inf"))["passed"] is False

    # a failed gate marks the payload failed and exits non-zero, and it keeps the
    # trained checkpoint on disk so the failure can still be diagnosed
    payload = {"status": "ok", "checkpoint_trained": {"checkpoint": "r2kl.pt"}}
    code = rl.apply_kl_anchor_gate(payload, rl.kl_anchor_gate(3.276))
    assert code == 3 and code != 0
    assert payload["status"] == "failed"
    assert payload["failure"]["observed_max_nats"] == pytest.approx(3.276)
    assert payload["kl_anchor"]["gate"]["passed"] is False
    assert payload["checkpoint_trained"]["checkpoint"] == "r2kl.pt"

    ok = {"status": "ok"}
    assert rl.apply_kl_anchor_gate(ok, rl.kl_anchor_gate(0.01)) == 0
    assert ok["status"] == "ok"
    assert ok["kl_anchor"]["gate"]["passed"] is True


def _reference_model_for(policy, offset=1.5, index=3):
    """A second model that is the policy's twin plus one logit bias."""

    from touhou_rl.v410.student.diagnostics import ProbeNet

    model = ProbeNet()
    model.load_state_dict(policy.model.state_dict())
    with policy.torch.no_grad():
        model.move_head.bias[index] += float(offset)
    return model


def test_the_kl_anchor_reference_cannot_enter_the_gradient():
    torch = pytest.importorskip("torch")
    policy = _tiny_policy()
    twin = _reference_model_for(policy)
    anchor = rl.FrozenReference(twin, device="cpu")
    observations = _fake_obs(4)

    # the guard is an identity check: an "anchor" that is the actor itself is refused
    with pytest.raises(rl.RlError, match="shares"):
        anchor.assert_disjoint(twin.parameters())
    assert anchor.assert_disjoint(policy.model.parameters())["disjoint"] is True

    tensors = policy._batch(observations)
    logits = policy.logits_and_values(tensors)[0]
    anchor_logits = torch.from_numpy(anchor.logits_of(tensors))
    terms = rl.kl_anchor_terms(logits, anchor_logits)
    assert float(terms.detach().abs().max()) > 0.01     # the two policies differ
    terms.mean().backward()

    # the gradient reaches the actor's parameters...
    actor_grads = [parameter.grad for parameter in policy.model.parameters()]
    assert any(grad is not None and float(grad.abs().sum()) > 0.0
               for grad in actor_grads)
    # ...and no parameter of the reference is trainable or carries a gradient
    assert anchor.audit()["requires_grad_true"] == 0
    assert anchor.audit()["trainable_parameters"] == 0
    for parameter in anchor.model.parameters():
        assert parameter.requires_grad is False
        assert parameter.grad is None
    assert anchor.audit()["unchanged"] is True


def test_the_anchored_update_reduces_the_kl_and_leaves_the_reference_untouched():
    torch = pytest.importorskip("torch")
    policy = _tiny_policy()
    reference = _reference_model_for(policy)
    anchor = rl.FrozenReference(reference, device="cpu")
    observations = _fake_obs(6)
    anchor_logits = anchor.logits(observations)
    before = rl.kl_anchor_report(policy.logits(observations), anchor_logits)
    assert before["space"] == "T1"
    assert before["max"] > 0.0
    fingerprint = anchor.state_fingerprint()

    transitions = [
        rl.Transition(obs=obs, cand=index % 18, log_prob=0.0, value=0.0,
                      reward=0.0, entropy=0.0, end="none", bootstrap=0.0,
                      frames=2 * index, decision=index, episode=0)
        for index, obs in enumerate(observations)
    ]
    rollout = {"transitions": transitions, "tail_value": 0.0, "tail_known": True}
    stats = rl.ppo_update(
        policy, rollout, advantages=np.zeros(len(transitions)),
        returns=np.zeros(len(transitions)), epochs=6, minibatch=2, actor_lr=0.5,
        entropy_coef=0.0, anchor_logits=anchor_logits, anchor_beta=1.0)
    after = rl.kl_anchor_report(policy.logits(observations), anchor_logits)
    assert after["mean"] < before["mean"]        # beta really is a spring to A0
    assert stats["anchored"] is True
    assert stats["kl_anchor_space"] == "T1"
    assert stats["kl_anchor_beta"] == 1.0
    assert stats["kl_anchor_at_T1"] >= 0.0
    # the reference did not move, bit for bit
    assert anchor.state_fingerprint() == fingerprint
    assert anchor.audit()["unchanged"] is True


def test_the_real_a0_loads_as_a_frozen_reference_or_is_refused():
    pytest.importorskip("torch")
    from pathlib import Path

    path = Path(".tmp_v420_data/T06/checkpoints/a0_seed0_step5000.pt")
    if not path.is_file():
        pytest.skip("the A0 checkpoint is not staged on this host")
    with pytest.raises(rl.RlError, match="sha256"):
        rl.FrozenReference.from_checkpoint(path, expected_sha256="0" * 64)
    anchor = rl.FrozenReference.from_checkpoint(
        path, expected_sha256="96cb219e…6b89ad")
    audit = anchor.audit()
    assert audit["requires_grad_true"] == 0
    assert audit["parameters"] == 731802
    assert audit["space"] == "T1"
    logits = anchor.logits(_fake_obs(3))
    assert logits.shape == (3, 18)
    assert np.isfinite(logits).all()
    assert anchor.state_fingerprint() == audit["fingerprint_after"]


def test_the_kl_revision_added_exactly_one_factor():
    """The new config is the frozen pilot config plus the anchor, and nothing else."""

    pilot_text = open("configs/v420/rl-engine-pilot.json", "r",
                      encoding="utf-8").read()
    pilot = json.loads(pilot_text)
    kl = _anchor_config()
    left = _flatten_config(pilot)
    right = _flatten_config(kl)

    # the existing config was not touched to make room for the revision
    assert "kl_anchor" not in pilot_text
    assert "kl_anchor" not in pilot["ppo"]

    added = set(right) - set(left)
    removed = set(left) - set(right)
    assert removed == set()
    # the only added factor is the anchor; the rest is bookkeeping that decides
    # where this arm writes (it must not overwrite the audited R2 artefacts)
    bookkeeping = {"note", "pilot.checkpoint_tag", "pilot.checkpoint_tag_note"}
    assert {path for path in added if not path.startswith("ppo.kl_anchor")} <= bookkeeping
    assert "ppo.kl_anchor.beta" in added
    changed = {path for path in set(left) & set(right) if left[path] != right[path]}
    assert changed <= {"note", "dev_eval.tag", "dev_eval.runs_dir",
                       "dev_eval.runs_dir_note"}

    # and every number the protocol is made of is identical, spelled out
    for key in ("ppo.clip", "ppo.grad_clip", "ppo.actor_lr", "ppo.critic_lr",
                "ppo.entropy_coef", "ppo.value_coef", "ppo.epochs", "ppo.minibatch",
                "ppo.advantage_normalisation", "ppo.critic_warmup_steps",
                "ppo.temperature", "ppo.temperature_grid",
                "rollout.decisions_per_update", "rollout.episode_max_frames",
                "rollout.shoot_pulse_period", "rollout.stage", "rollout.difficulty",
                "rollout.team", "rollout.train_seeds", "pilot.run_seed",
                "pilot.frame_budget", "pilot.max_updates", "reward.stage_clear_bonus",
                "reward.death_penalty", "reward.bomb_penalty", "reward.progress_total",
                "reward.progress_score_full", "reward.survive_per_decision",
                "discount.delta_t_seconds", "discount.tau_seconds", "discount.gamma",
                "discount.gae_lambda", "checkpoint", "checkpoint_source",
                "checkpoint_sha256", "data_dir", "engine420", "py420", "root420"):
        assert left[key] == right[key], f"the revision changed {key}"
    assert right["pilot.frame_budget"] == 50000
    assert right["ppo.temperature"] == 8.0
    assert right["ppo.actor_lr"] == 3e-05
    assert right["ppo.critic_lr"] == 3e-04
    assert right["ppo.clip"] == 0.2
    assert right["ppo.grad_clip"] == 0.5
    assert right["rollout.train_seeds"] == [3000, 3001, 3002, 3003, 3004]
    assert right["reward.survive_per_decision"] == 0.0



# ---------------------------------------------------------------------------
# 13. the r3 reward: survival becomes a bounded, per-decision term (T06 / R3)
#
# r2 could not see the first death at all: 24/24 episodes ended in game_over, so
# the death term was the same -0.75 in every one of them and the return ordering
# was decided by the progress term alone (corr(return, first death) = 0.3545 vs
# corr(return, total frames) = 0.7049).  These tests pin the three things that
# make r3 different: the r2 coefficients are untouched, the new survival terms are
# bounded by a recomputed assertion, and the new criterion is one the r2 table
# measurably fails.
# ---------------------------------------------------------------------------
R3_AUDIT = "configs/v420/rl-engine-r3-aloudit.json"
R3_PILOT = "configs/v420/rl-engine-r3-pilot.json"


def _r3_config(path=R3_PILOT):
    return json.loads(open(path, "r", encoding="utf-8").read())


def _r3_spec(path=R3_PILOT):
    block = _r3_config(path)
    return rl.resolve_reward(
        block["reward"],
        horizon_decisions=block["rollout"]["episode_max_frames"] / rl.DECISION_FRAMES)


def _r2_pilot_reward():
    return json.loads(open("configs/v420/rl-engine-pilot.json", "r",
                           encoding="utf-8").read())["reward"]


def test_the_r3_table_is_the_r2_table_plus_two_bounded_survival_terms():
    r2 = _r2_pilot_reward()
    for path in (R3_AUDIT, R3_PILOT):
        block = _r3_config(path)["reward"]
        # the version is the module's, and the config is the thing that declares it
        assert block["version"] == rl.REWARD_VERSION_R3 == "v420-reward-r3/1"
        # every r2 coefficient except the explicitly-zero survival constant is
        # byte-identical: r3 is not a re-tuning of r2
        for term in rl.REWARD_TERMS_R2:
            if term == "survive_per_decision":
                assert r2[term] == 0.0          # r2 had no survival term at all
                assert block[term] > 0.0        # r3 has a bounded one
                continue
            assert block[term] == r2[term], term
        # the only added factors are the two survival terms
        assert set(rl.REWARD_TERMS_R3) - set(rl.REWARD_TERMS_R2) == {
            "first_life_per_decision", "first_life_cap"}
        assert block["survive_per_decision"] > 0.0
        spec = _r3_spec(path)
        assert spec.version == block["version"]
        payload = spec.as_json()
        assert payload["version"] == block["version"]
        for term in spec.terms:
            assert payload[term] == pytest.approx(float(block[term])), term
            # every term carries its unit and its counting rule
            assert payload["units"][term]["unit"]
            assert payload["units"][term]["counted"]
        assert payload["units"]["first_life_per_decision"]["counted"].startswith(
            "per decision")
        # the primary positive event is still the first-face clear
        assert spec.stage_clear_bonus == max(spec.stage_clear_bonus,
                                             spec.first_life_cap,
                                             spec.progress_total)
    # an r2 config still resolves as r2 and is never silently upgraded
    r2_spec = rl.resolve_reward(r2)
    assert r2_spec.version == rl.REWARD_VERSION_R2
    assert r2_spec.survive_per_decision == 0.0
    assert "first_life_per_decision" not in r2_spec.terms
    assert r2_spec.max_non_clear_return() == pytest.approx(0.5)


def test_the_r3_survival_constant_obeys_its_declared_bound():
    spec = _r3_spec(R3_PILOT)
    bound = spec.survival_bound()
    # the declared assertion, recomputed from the coefficients
    assert bound["survive_total_at_horizon"] == pytest.approx(
        spec.survive_per_decision * spec.horizon_decisions)
    assert bound["bound"] == pytest.approx(
        rl.SURVIVE_BOUND_SHARE_OF_PROGRESS * spec.progress_total)
    assert bound["pass"] is True
    # the exact numbers the configs publish: 1.2e-05 * 9943.5 = 0.119322 <= 0.125
    assert bound["survive_total_at_horizon"] == pytest.approx(0.119322, abs=1e-9)
    assert bound["bound"] == pytest.approx(0.125, abs=1e-12)
    assert bound["margin"] == pytest.approx(0.005678, abs=1e-9)
    # all survival-shaped reward together is worth less than the progress budget
    assert bound["combined_survival_total"] == pytest.approx(0.369322, abs=1e-9)
    assert bound["combined_survival_total"] < spec.progress_total
    assert bound["combined_pass"] is True
    assert bound["survival_below_clear"] is True
    assert spec.max_non_clear_return() < spec.stage_clear_bonus + spec.progress_total
    # delta is derived from the measured clear length, not picked
    derived = spec.clear_derived_first_life()
    assert derived["pass"] is True
    assert derived["product"] == pytest.approx(spec.first_life_cap)
    assert spec.first_life_per_decision == pytest.approx(
        spec.first_life_cap / rl.CLEAR_DECISIONS_MEASURED)
    # and the validator refuses every table that would break the bound
    good = _r3_config(R3_PILOT)["reward"]
    for broken, match in (
            (dict(good, survive_per_decision=2.0e-05), "bound"),
            (dict(good, survive_per_decision=0.0), "survive_per_decision"),
            (dict(good, first_life_per_decision=1.0e-04), "derived"),
            (dict(good, first_life_cap=1.0), "jointly bounded"),
            # a cap at or above the clear bonus is refused on its own ground, once
            # the joint bound is wide enough to be satisfied
            (dict(good, progress_total=2.0, first_life_cap=1.0,
                  first_life_per_decision=1.0 / rl.CLEAR_DECISIONS_MEASURED),
             "reach the clear bonus"),
            (dict(good, version="v420-reward-r9/1"), "version")):
        with pytest.raises(rl.RlError, match=match):
            rl.resolve_reward(broken)


def test_the_r3_first_life_term_is_bounded_and_tracks_the_first_death():
    spec = _r3_spec(R3_PILOT)
    delta = spec.first_life_per_decision

    def play(first_death_at, decisions=40):
        accountant = rl.RewardAccountant(spec)
        for index in range(decisions):
            accountant.apply(score=0.0, bombs=0.0,
                             deaths=1 if index == first_death_at else 0,
                             cleared=False)
        return accountant

    early, late = play(5), play(20)
    # the term is a function of *when* the first death happened
    assert late.totals["first_life"] > early.totals["first_life"]
    assert early.totals["first_life"] == pytest.approx(delta * 6, rel=1e-12)
    assert late.totals["first_life"] == pytest.approx(delta * 21, rel=1e-12)
    # the bare survival constant is paid on every decision, alive or not
    assert early.totals["survive"] == pytest.approx(
        spec.survive_per_decision * 40, rel=1e-12)
    assert early.totals["survive"] > 0.0

    # the per-episode cap binds, and the accountant reports it
    import dataclasses

    capped = dataclasses.replace(spec, first_life_cap=delta * 3)
    accountant = rl.RewardAccountant(capped)
    for index in range(10):
        accountant.apply(score=0.0, bombs=0.0,
                         deaths=1 if index == 9 else 0, cleared=False)
    assert accountant.first_life_paid == pytest.approx(delta * 3, rel=1e-12)
    assert accountant.as_json()["first_life_cap_ok"] is True
    assert accountant.as_json()["first_death_decision"] == 9

    # and it reaches the real engine loop through the accountant
    script = [{} for _ in range(20)]
    script[3] = {"state": patch(deaths=1.0, lives=2.0)}   # first death in decision 1
    env = make_env(script, max_frames=20, spec=spec)
    try:
        env.reset(3000)
        for _ in range(5):
            env.step(0)
        totals = env.accountant.totals
        assert totals["first_life"] == pytest.approx(delta * 2, rel=1e-12)
        assert totals["death"] == pytest.approx(-spec.death_penalty)
    finally:
        env.close()


def test_the_new_criterion_passes_on_r3_and_is_failed_by_the_r2_numbers():
    spec = _r3_spec(R3_PILOT)
    # (1) the frozen real reference set: 24 real game_over episodes of the r2 50k
    from pathlib import Path

    path = Path(".tmp_v420_data/T06/pilot2.json")
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = [row for row in payload["episode_records"]
                   if row.get("end") == "game_over"]
        assert len(records) == 24
        good = rl.first_death_visibility(records, spec)
        bad = rl.first_death_visibility(records, spec.as_r2_control())
        assert good["passed"] is True
        assert bad["passed"] is False
        # the r2 control reproduces the diagnosis' own number, 0.3545
        assert bad["pearson_corr"] == pytest.approx(0.3545, abs=5e-4)
        assert good["pearson_corr"] >= rl.FIRST_DEATH_VISIBILITY_FLOOR[
            "pearson_corr_min"]
        assert bad["pearson_corr"] < rl.FIRST_DEATH_VISIBILITY_FLOOR[
            "pearson_corr_min"]
        # the death term really was constant across the set — the condition under
        # which r2 was blind
        assert good["checks"]["death_term_is_constant"]["pass"] is True
    # (2) the same arithmetic without the reference file, so the criterion is a
    # property of the table and not of one host's data
    synthetic = []
    for index in range(10):
        frame = 200.0 + 100.0 * index
        synthetic.append({
            "episode": index,
            "first_death_frame": frame,
            "decisions": frame / 2.0,
            "deaths": 1.0,
            # a progress term that is *inversely* related to the first death: this
            # is the r2 failure mode in miniature (progress is blind to survival)
            "reward_totals": {"progress": 0.001 - 1e-5 * index},
        })
    good = rl.first_death_visibility(synthetic, spec)
    bad = rl.first_death_visibility(synthetic, spec.as_r2_control())
    assert good["passed"] is True
    assert good["pearson_corr"] == pytest.approx(1.0, abs=1e-9)
    assert bad["passed"] is False
    assert bad["pearson_corr"] < 0.0
    # the floor may be raised by a config but never lowered
    with pytest.raises(rl.RlError, match="never lower"):
        rl.first_death_visibility(synthetic, spec, floor={"pearson_corr_min": 0.5})


def test_the_kl_bound_is_a_declared_criterion_revision_in_r3_not_a_relaxation():
    for path in (R3_AUDIT, R3_PILOT):
        anchor = _r3_config(path)["ppo"]["kl_anchor"]
        # beta and the T=1 measurement space are untouched
        assert anchor["beta"] == 1.0
        assert anchor["beta_floor"] == 1.0
        assert anchor["space"] == "T1"
        assert anchor["max_kl_nats"] == 0.05
        # the bound is demoted to a diagnostic, with the revision's numbers
        assert anchor["gate_mode"] == "diagnostic_only"
        numbers = anchor["criterion_revision"]["numbers"]
        assert numbers["p1"]["observed_max_nats"] == pytest.approx(
            0.8793413160101484)
        assert numbers["p1"]["threshold_nats"] == 0.05
        assert numbers["p1"]["verdict"] == "fail"
        assert numbers["p2"]["argmax_flip_rate"] == pytest.approx(
            0.05092592592592592)
        assert numbers["p2"]["argmax_flip_rate"] <= numbers["p2"][
            "argmax_flip_threshold"]
        # the final 20-seed adjudication: diag holds, s1n not run, P4 not authorised
        p3 = numbers["p3"]
        assert p3["diag_first_death"]["observed_frames_mean"] == pytest.approx(
            1512.1)
        assert p3["diag_first_death"]["n"] == 20
        assert p3["diag_first_death"]["verdict"] == "hold"
        assert p3["s1n"]["verdict"] == "not_run"
        assert p3["verdict"] == "incomplete"
        assert "not_authorized_premise_false" in numbers["adjudication"]
        assert "reward_ruler_mismatch" not in numbers["adjudication"]
        resolved = rl.resolve_kl_anchor(anchor)
        assert resolved["gate_mode"] == rl.KL_ANCHOR_GATE_DIAGNOSTIC
        assert resolved["beta"] == rl.KL_ANCHOR_BETA_FROZEN
    # a diagnostic posture without the revision's numbers is refused outright
    with pytest.raises(rl.RlError, match="criterion_revision"):
        rl.resolve_kl_anchor({"beta": 1.0, "gate_mode": "diagnostic_only"})
    with pytest.raises(rl.RlError, match="gate_mode"):
        rl.resolve_kl_anchor({"beta": 1.0, "gate_mode": "ignore_it"})
    # the verdict itself is unchanged, and it is still decisive by default
    gate = rl.kl_anchor_gate(0.8793413160101484)
    assert gate["passed"] is False
    payload = {"status": "ok"}
    assert rl.apply_kl_anchor_diagnostic(payload, gate,
                                         revision={"why": "x", "numbers": {}}) == 0
    assert payload["status"] == "ok"                       # the run is not failed
    assert payload["kl_anchor"]["gate"]["passed"] is False  # but it is recorded
    assert payload["kl_anchor"]["gate"]["decisive"] is False
    assert payload["criterion_revision"]["what"]
    strict = {"status": "ok"}
    assert rl.apply_kl_anchor_gate(strict, gate) != 0
    assert strict["status"] == "failed"


def test_the_new_audit_criterion_is_frozen_in_the_configs_and_in_the_module():
    for path in (R3_AUDIT, R3_PILOT):
        block = _r3_config(path)["audit"]["first_death_reference"]
        assert block["path"] == "T06/pilot2.json"
        assert len(block["sha256"]) == 64
        assert block["end"] == "game_over"
        for key, value in rl.FIRST_DEATH_VISIBILITY_FLOOR.items():
            if key in block["floor"]:
                assert block["floor"][key] == pytest.approx(float(value)), key
        criterion = _r3_config(path)["reward_criterion"]
        assert criterion["item"] == "reward_first_death_visibility"
        assert criterion["frozen_before_run"] is True
        assert criterion["r2_measured_on_the_same_instrument"]["verdict"] == "fail"
        assert criterion["r2_measured_on_the_same_instrument"][
            "pearson_corr"] == pytest.approx(0.3545, abs=5e-4)
        assert criterion["r3_precomputed"]["verdict"] == "pass"


# ---------------------------------------------------------------------------
# 14. the 200k budget tier: one variable, and the arithmetic of the conversion
#
# REWARD_R3.md 10.2 asks for exactly one thing before any 1M run: change the frame
# budget and nothing else.  These two tests make "nothing else" checkable instead of
# asserted -- the diff between the two configs is enumerated leaf by leaf -- and pin
# the budget -> decisions -> rollouts conversion against the 49 updates the 50k run
# actually produced.
# ---------------------------------------------------------------------------
R3_PILOT_200K = "configs/v420/rl-engine-r3-pilot200k.json"

#: Every leaf path the 200k tier is allowed to differ in: the one variable, the
#: output naming, the private data dir and the declaration block.  A reward
#: coefficient, a PPO value, the anchor, the discount, the rollout length or a
#: ruler setting that differs would be a second factor, and is refused below.
BUDGET_200K_ONE_VARIABLE = "pilot.frame_budget"
BUDGET_200K_NAMING_DIFFS = (
    "note",
    "data_dir",
    "data_dir_note",
    "pilot.checkpoint_tag",
    "pilot.checkpoint_tag_note",
    "dev_eval.checkpoint",
    "dev_eval.tag",
    "dev_eval.runs_dir",
    "dev_eval.runs_dir_note",
)
BUDGET_200K_DECLARATION = "budget_only"


def _leaf_paths(block, prefix=""):
    """Every scalar leaf of a JSON object, addressed as ``a.b.c`` (lists are leaves)."""

    leaves = {}
    for key, value in block.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            leaves.update(_leaf_paths(value, path))
        else:
            leaves[path] = value
    return leaves


def test_the_200k_config_changes_the_budget_and_nothing_else():
    fifty = _r3_config(R3_PILOT)
    two_hundred = _r3_config(R3_PILOT_200K)
    left = _leaf_paths(fifty)
    right = _leaf_paths(two_hundred)

    # nothing was deleted, and everything added is inside the declaration block
    assert sorted(set(left) - set(right)) == []
    added = sorted(set(right) - set(left))
    assert added, "the declaration block should be the only new leaves"
    assert all(path.startswith(BUDGET_200K_DECLARATION + ".")
               for path in added), added

    # the exact set of changed leaves: the one variable plus output naming
    changed = {path for path in set(left) & set(right) if left[path] != right[path]}
    assert changed == {BUDGET_200K_ONE_VARIABLE, *BUDGET_200K_NAMING_DIFFS}, sorted(changed)
    assert fifty["pilot"]["frame_budget"] == 50000
    assert two_hundred["pilot"]["frame_budget"] == 200000

    # every protocol subtree is byte-identical, named one by one so that a block
    # added later cannot slip through the leaf walk unnoticed
    for block in ("schema", "mode", "root420", "py420", "engine420", "v420_data",
                  "device", "checkpoint", "checkpoint_source", "checkpoint_sha256",
                  "checkpoint_note", "discount", "discount_floor", "reward",
                  "reward_criterion", "ppo", "rollout", "audit", "ruler"):
        assert fifty[block] == two_hundred[block], block
    for key in ("seeds", "rulers", "timeout"):
        assert fifty["dev_eval"][key] == two_hundred["dev_eval"][key], key

    # and the *resolved* protocol the trainer reads is identical as well
    resolved_fifty = rl.load_rl_config(fifty)
    resolved_two = rl.load_rl_config(two_hundred)
    for key in ("ppo", "rollout", "discount", "discount_floor", "audit", "device",
                "checkpoint", "difficulty_index"):
        assert resolved_fifty[key] == resolved_two[key], key
    assert resolved_fifty["reward"].as_json() == resolved_two["reward"].as_json()
    assert resolved_two["pilot"]["frame_budget"] == \
        4 * resolved_fifty["pilot"]["frame_budget"]

    # the output naming is a function of the changed variable and the arm tag, not
    # an independent edit: the dev checkpoint is the trainer's own naming rule
    for block in (fifty, two_hundred):
        pilot = block["pilot"]
        assert block["dev_eval"]["checkpoint"] == (
            f"T06/checkpoints/{pilot['checkpoint_tag']}_seed{pilot['run_seed']}_"
            f"{pilot['frame_budget']}f.pt")
    assert two_hundred["pilot"]["checkpoint_tag"] != fifty["pilot"]["checkpoint_tag"]
    assert two_hundred["dev_eval"]["tag"] != fifty["dev_eval"]["tag"]
    assert two_hundred["dev_eval"]["runs_dir"] != fifty["dev_eval"]["runs_dir"]
    assert rl.resolve_under(two_hundred, two_hundred["dev_eval"]["checkpoint"]) == (
        two_hundred["v420_data"] + "/" + two_hundred["dev_eval"]["checkpoint"])

    # the data dir is a private copy inside $V420_DATA, not a shared or legacy tree
    assert two_hundred["data_dir"] != fifty["data_dir"]
    assert two_hundred["data_dir"].startswith(two_hundred["v420_data"] + "/")
    assert rl.check_data_dir(two_hundred["data_dir"], role="test") == \
        two_hundred["data_dir"].replace("\\", "/")

    # the declaration says what the experiment is, and the prediction is frozen
    declaration = two_hundred[BUDGET_200K_DECLARATION]
    assert declaration["frozen_before_run"] is True
    assert declaration["the_one_changed_variable"]["key"] == \
        BUDGET_200K_ONE_VARIABLE
    assert declaration["the_one_changed_variable"]["from"] == 50000
    assert declaration["the_one_changed_variable"]["to"] == 200000
    assert "one variable" in declaration["declaration"]
    assert declaration["prediction"]["n"] == 20
    # the two thresholds are the R0 means, i.e. the same instrument as the 50k tier
    arms = declaration["reference_measurements"]["four_arms_diag_s1n"]
    assert declaration["prediction"]["diag_first_death_min_frames"] == \
        pytest.approx(arms["R0"][0])
    assert declaration["prediction"]["s1n_min_frames"] == \
        pytest.approx(arms["R0"][1])
    assert declaration["prediction"]["diag_first_death_min_frames"] == \
        pytest.approx(1636.8)
    assert declaration["prediction"]["s1n_min_frames"] == pytest.approx(3011.5)
    # the pre-registered reading of a fail, written before the run
    assert "NOT the main cause" in declaration["decision_rule"]["if_either_leg_fails"]
    assert declaration["decision_rule"]["if_both_legs_hold"]
    assert declaration["decision_rule"]["no_tuning"]


def test_the_200k_budget_converts_to_the_expected_steps_and_rollouts():
    fifty = _r3_config(R3_PILOT)
    two_hundred = _r3_config(R3_PILOT_200K)
    decisions_per_update = two_hundred["rollout"]["decisions_per_update"]
    assert decisions_per_update == fifty["rollout"]["decisions_per_update"] == 512
    assert rl.DECISION_FRAMES == 2                   # the two-frame beat

    frames_per_rollout = decisions_per_update * rl.DECISION_FRAMES
    assert frames_per_rollout == 1024

    def rollouts(frame_budget, extra_decisions=0):
        decisions = frame_budget // rl.DECISION_FRAMES + extra_decisions
        return math.ceil(decisions / decisions_per_update)

    # the formula reproduces the 50k run that was actually executed: 49 updates
    # (25,005 decisions were measured, i.e. 5 more than frames/2) and 49 is the
    # answer both with and without that per-run quirk
    assert rollouts(fifty["pilot"]["frame_budget"]) == 49
    assert rollouts(fifty["pilot"]["frame_budget"], 5) == 49
    assert 25005 / decisions_per_update > 48.0

    # and it converts the 200k budget: 100,000 decisions in 196 updates, which is
    # exactly four times the 50k run, and insensitive to the same quirk
    assert two_hundred["pilot"]["frame_budget"] // rl.DECISION_FRAMES == 100000
    assert rollouts(two_hundred["pilot"]["frame_budget"]) == 196
    assert rollouts(two_hundred["pilot"]["frame_budget"], 20) == 196
    assert rollouts(two_hundred["pilot"]["frame_budget"]) == \
        4 * rollouts(fifty["pilot"]["frame_budget"])
    # the nominal rollout length covers the budget almost exactly: 195.3 rollouts
    assert two_hundred["pilot"]["frame_budget"] / frames_per_rollout == \
        pytest.approx(195.3125, abs=1e-9)
    # the trainer stops when fewer than 8 decisions' worth of frames are left, so
    # the last rollout is a partial one and no seventh-of-a-rollout is dropped
    assert two_hundred["pilot"]["frame_budget"] % frames_per_rollout == 320
    assert two_hundred["pilot"]["frame_budget"] % frames_per_rollout >= \
        rl.DECISION_FRAMES * 8

    # the wall-clock arithmetic the config publishes, from the measured 50k rate
    measured_fps = 49.39
    assert two_hundred[BUDGET_200K_DECLARATION]["expected_cost"][
        "frames_per_second_reference"] == pytest.approx(measured_fps)
    assert two_hundred[BUDGET_200K_DECLARATION]["expected_cost"][
        "wall_seconds_arithmetic"] == pytest.approx(
            200000 / measured_fps, abs=0.1)
    assert round(200000 / measured_fps, 1) == 4049.4
    # four times the budget at the same rate is four times the wall clock
    assert (200000 / measured_fps) == pytest.approx(
        4 * (50000 / measured_fps), rel=1e-12)


# ---------------------------------------------------------------------------
# 15. the 1M budget tier: one variable, two pre-registered criteria, a three-point
#     budget curve
#
# The 1M tier asks one question -- does the 200k exercise convert into the first
# stage clear -- and it is allowed to move exactly one training value while it asks
# it.  These three tests make that checkable instead of asserted: the 200k -> 1M diff
# is enumerated leaf by leaf, the two criteria are pinned to their arithmetic (2053.0
# is 1866.2 x 1.10 to one decimal), and the 50k / 200k / 1M conversion is recomputed
# from the numbers the config itself freezes.  Nothing here reads the 1M run's result:
# the criteria are frozen *before* the data exists, which is the point.
# ---------------------------------------------------------------------------
R3_PILOT_1M = "configs/v420/rl-engine-r3-pilot1m.json"

#: The one training variable of this tier: 200,000 -> 1,000,000 game frames.
BUDGET_1M_ONE_VARIABLE = "pilot.frame_budget"

#: Every other leaf the 1M tier may differ in: the output naming and the private
#: cp -a data dir, i.e. the paths that name this arm's artefacts so that no 200k
#: artefact can be overwritten.  A reward coefficient, a PPO value, the KL anchor,
#: the discount, the rollout length, the temperature, the train seeds or a ruler
#: setting that differs would be a second factor and is refused below.
BUDGET_1M_NAMING_DIFFS = (
    "note",
    "data_dir",
    "data_dir_note",
    "pilot.checkpoint_tag",
    "pilot.checkpoint_tag_note",
    "dev_eval.checkpoint",
    "dev_eval.tag",
    "dev_eval.runs_dir",
    "dev_eval.runs_dir_note",
)
BUDGET_1M_DECLARATION = "budget_only"


def test_the_1m_config_changes_the_budget_and_nothing_else():
    two_hundred = _r3_config(R3_PILOT_200K)
    one_million = _r3_config(R3_PILOT_1M)
    left = _leaf_paths(two_hundred)
    right = _leaf_paths(one_million)

    # the declaration block is rewritten (its criteria are new), so it is excluded
    # from the "nothing was added or deleted" walk and named separately below
    prefix = BUDGET_1M_DECLARATION + "."
    left_protocol = {path: value for path, value in left.items()
                     if not path.startswith(prefix)}
    right_protocol = {path: value for path, value in right.items()
                      if not path.startswith(prefix)}
    assert sorted(left_protocol) == sorted(right_protocol), "a key appeared or vanished"

    # the exact set of changed leaves outside the declaration: the one variable plus
    # the output naming / private data dir
    changed = {path for path in left_protocol
               if left_protocol[path] != right_protocol[path]}
    assert changed == {BUDGET_1M_ONE_VARIABLE, *BUDGET_1M_NAMING_DIFFS}, sorted(changed)
    assert two_hundred["pilot"]["frame_budget"] == 200000
    assert one_million["pilot"]["frame_budget"] == 1000000

    # every protocol subtree is identical, named one by one so that a block added
    # later cannot slip through the leaf walk unnoticed
    for block in ("schema", "mode", "root420", "py420", "engine420", "v420_data",
                  "device", "checkpoint", "checkpoint_source", "checkpoint_sha256",
                  "checkpoint_note", "discount", "discount_floor", "reward",
                  "reward_criterion", "ppo", "rollout", "audit", "ruler"):
        assert two_hundred[block] == one_million[block], block
    for key in ("seeds", "rulers", "timeout"):
        assert two_hundred["dev_eval"][key] == one_million["dev_eval"][key], key
    assert two_hundred["pilot"]["run_seed"] == one_million["pilot"]["run_seed"]
    assert two_hundred["pilot"]["max_updates"] == one_million["pilot"]["max_updates"]

    # and the *resolved* protocol the trainer reads is identical as well
    resolved_two = rl.load_rl_config(two_hundred)
    resolved_one = rl.load_rl_config(one_million)
    for key in ("ppo", "rollout", "discount", "discount_floor", "audit", "device",
                "checkpoint", "difficulty_index"):
        assert resolved_two[key] == resolved_one[key], key
    assert resolved_two["reward"].as_json() == resolved_one["reward"].as_json()
    assert resolved_one["pilot"]["frame_budget"] == \
        5 * resolved_two["pilot"]["frame_budget"]
    # the KL anchor is the same anchor: same reference, same sha, same beta, same space
    anchor_two = resolved_two["ppo"]["kl_anchor"]
    anchor_one = resolved_one["ppo"]["kl_anchor"]
    for key in ("enabled", "beta", "beta_floor", "space", "max_kl_nats", "gate_mode",
                "reference", "reference_sha256"):
        assert anchor_one[key] == anchor_two[key], key

    # the output naming is a function of the arm tag and the budget, not an
    # independent edit: the dev checkpoint is the trainer's own naming rule
    for block in (two_hundred, one_million):
        pilot = block["pilot"]
        assert block["dev_eval"]["checkpoint"] == (
            f"T06/checkpoints/{pilot['checkpoint_tag']}_seed{pilot['run_seed']}_"
            f"{pilot['frame_budget']}f.pt")
    assert one_million["pilot"]["checkpoint_tag"] != \
        two_hundred["pilot"]["checkpoint_tag"]
    assert one_million["dev_eval"]["tag"] != two_hundred["dev_eval"]["tag"]
    assert one_million["dev_eval"]["runs_dir"] != two_hundred["dev_eval"]["runs_dir"]
    assert rl.resolve_under(one_million, one_million["dev_eval"]["checkpoint"]) == (
        one_million["v420_data"] + "/" + one_million["dev_eval"]["checkpoint"])

    # the data dir is a private copy inside $V420_DATA, not a shared or legacy tree,
    # and it is not the 200k tier's copy either
    assert one_million["data_dir"] != two_hundred["data_dir"]
    assert one_million["data_dir"].startswith(one_million["v420_data"] + "/")
    assert one_million["data_dir"].endswith("engine-data-r3b1m")
    assert rl.check_data_dir(one_million["data_dir"], role="test") == \
        one_million["data_dir"].replace("\\", "/")

    # the declaration says what this tier is and which variable it moves
    declaration = one_million[BUDGET_1M_DECLARATION]
    assert declaration["frozen_before_run"] is True
    assert declaration["the_one_changed_variable"]["key"] == BUDGET_1M_ONE_VARIABLE
    assert declaration["the_one_changed_variable"]["from"] == 200000
    assert declaration["the_one_changed_variable"]["to"] == 1000000
    assert declaration["the_one_changed_variable"]["multiplier"] == 5
    assert declaration["the_one_changed_variable"]["source_config"] == R3_PILOT_200K
    assert len(declaration["the_one_changed_variable"]["source_config_sha256"]) == 64
    assert "one training variable" in declaration["declaration"]
    # and one instance, watched in segments, never reset per segment
    assert declaration["execution_plan"]["instances"] == 1
    assert "resume=carry" in declaration["execution_plan"]["segments"]
    assert "10" in declaration["execution_plan"]["segments"]


def test_the_two_1m_criteria_are_frozen_and_pin_their_arithmetic():
    block = _r3_config(R3_PILOT_1M)[BUDGET_1M_DECLARATION]
    criteria = block["criteria"]
    assert criteria["frozen_before_the_run"] is True
    assert criteria["must_not_be_edited_after_this_file_is_written"] is True

    # -- criterion 1: the first death moves at least 10% past the 200k anchor ---
    first = criteria["criterion_1_diag_first_death"]
    assert first["threshold_frames"] == 2053.0
    assert first["anchor"]["frames"] == 1866.2
    exact = first["anchor"]["frames"] * 1.10
    assert exact == pytest.approx(2052.82, abs=1e-9)
    # 2052.82 written at one decimal: the frozen 2053.0 is the nearest frame, and the
    # 0.18-frame difference makes it 0.0088% *stricter*, never looser
    assert round(exact) == int(first["threshold_frames"]) == 2053
    assert first["threshold_frames"] - exact == pytest.approx(0.18, abs=1e-9)
    assert (first["threshold_frames"] - exact) / exact < 1e-3
    assert first["threshold_frames"] / first["anchor"]["frames"] == \
        pytest.approx(1.10, abs=1e-3)
    assert "2052.82" in first["arithmetic"]

    # -- criterion 1b: the same +10% question against the baseline on disk ------
    second = criteria["criterion_1b_diag_first_death_recomputed_anchor"]
    assert second["status"].startswith("SECONDARY")
    assert second["baseline_frames"] == pytest.approx(1575.2)
    assert second["baseline_frames"] * 1.10 == pytest.approx(
        second["threshold_frames"], abs=1e-9)
    assert second["threshold_frames"] == pytest.approx(1732.72, abs=1e-9)
    assert second["threshold_frames"] < first["threshold_frames"]
    # it is a second reading of the same question, never a substitute for criterion 1
    assert "never substituted" in second["status"]

    # -- criterion 2: at least one stage clear in the 40 dev episodes -----------
    clear = criteria["criterion_2_stage_clear"]
    assert clear["threshold_clears"] == 1
    assert "diag_first_death" in clear["metric"] and "s1n" in clear["metric"]
    assert "40" in clear["metric"]
    assert "stage_clear" in clear["verdict_rule"]
    strict = clear["strict_reading"]
    assert "AND" in strict["verdict_rule"]
    assert strict["verdict_rule"].count(">=1 clear") == 2
    assert "cannot choose after seeing the data" in strict["note"]

    # the sample is the same instrument as every earlier arm: 2 rulers x 20 seeds
    config = _r3_config(R3_PILOT_1M)
    assert config["dev_eval"]["seeds"] == list(range(1000, 1020))
    assert config["dev_eval"]["rulers"] == ["diag_first_death", "s1n"]
    assert len(config["dev_eval"]["seeds"]) * len(config["dev_eval"]["rulers"]) == 40
    assert rl.RULERS["diag_first_death"]["stop_on_death"] is True
    assert rl.RULERS["s1n"]["stop_on_death"] is False

    # the four-way verdict matrix was written before the numbers existed
    matrix = criteria["verdict_matrix"]
    for key in ("both_criteria_hold", "criterion_1_only", "criterion_2_only",
                "neither"):
        assert matrix[key], key
    assert "proxy" in matrix["criterion_1_only"]
    assert "qualitative" in matrix["criterion_2_only"]
    assert "budget path is excluded" in matrix["neither"]
    # both-criteria still refuses to call itself R1 or a confirm-split result
    assert "NOT R1" in matrix["both_criteria_hold"]
    assert "single seed" in matrix["both_criteria_hold"]

    # the reference measurements are the ones on disk, and the 1M arm is left open
    ref = block["reference_measurements"]["r3_200k"]
    assert ref["diag_first_death_mean_frames"] == pytest.approx(1575.2)
    assert ref["diag_n"] == 20
    assert ref["s1n_mean_frames"] == pytest.approx(2864.2)
    assert ref["s1n_n"] == 5
    assert ref["s1n_n"] < ref["diag_n"]          # the 200k s1n leg is incomplete
    payload = ref["training_payload"]
    assert payload["game_frames"] == 200000
    assert payload["episodes"] == 90
    assert payload["episode_ends"] == {"game_over": 90}
    assert payload["stage_clear_episodes"] == 0
    assert payload["deaths"] == 270
    assert payload["updates"] == 196
    assert payload["fps"] == pytest.approx(53.54)
    assert payload["wall_seconds"] == pytest.approx(3735.497)
    # the discrepancy the tier found is recorded, not smoothed over
    assert "1866.2" in ref["provenance"]
    assert "no payload on disk" in ref["provenance"]
    arms = block["reference_measurements"]["six_arms_diag_s1n"]
    assert arms["R3_200k"] == [ref["diag_first_death_mean_frames"],
                              ref["s1n_mean_frames"]]
    assert arms["R3_1M"] is None
    assert arms["R0_untrained_anchored"] == [1636.8, 3011.5]
    assert arms["R3_50k"] == [1589.2, 2891.6]
    r0 = block["reference_measurements"]["r0_untrained_anchored_A0"]
    assert arms["R0_untrained_anchored"] == [r0["diag_first_death_mean_frames"],
                                             r0["s1n_mean_frames"]]
    assert block["decision_rule"]["no_tuning"]
    assert block["decision_rule"]["if_only_criterion_1_holds"]
    assert block["decision_rule"]["if_only_criterion_2_holds"]


def test_the_three_point_budget_curve_arithmetic():
    fifty = _r3_config(R3_PILOT)
    two_hundred = _r3_config(R3_PILOT_200K)
    one_million = _r3_config(R3_PILOT_1M)
    block = one_million[BUDGET_1M_DECLARATION]
    curve = block["pre_registered_budget_curve"]
    assert curve["points_frames"] == [50000, 200000, 1000000]
    assert curve["reported_even_if_the_run_fails"] is True
    assert fifty["pilot"]["frame_budget"] == curve["points_frames"][0]
    assert two_hundred["pilot"]["frame_budget"] == curve["points_frames"][1]
    assert one_million["pilot"]["frame_budget"] == curve["points_frames"][2]

    # -- the budget -> decisions -> updates conversion at all three points ------
    decisions = [frames // rl.DECISION_FRAMES for frames in curve["points_frames"]]
    assert decisions == [25000, 100000, 500000]
    per_update = one_million["rollout"]["decisions_per_update"]
    assert per_update == fifty["rollout"]["decisions_per_update"] == 512
    rollouts = [math.ceil(count / per_update) for count in decisions]
    assert rollouts == [49, 196, 977]
    # the 50k and 200k counts are the ones the two real runs produced
    assert rollouts[0] == 49 and rollouts[1] == 196
    # x5 frames is *not* exactly x5 updates: the last rollout is a partial one, so
    # 977 < 5 x 196 = 980 and the ratio is 4.985, not 5
    assert 5 * rollouts[1] == 980
    assert rollouts[2] == 977
    assert rollouts[2] / rollouts[1] == pytest.approx(4.9847, abs=1e-4)
    frames_per_rollout = per_update * rl.DECISION_FRAMES
    assert frames_per_rollout == 1024
    assert 1000000 / frames_per_rollout == pytest.approx(976.5625, abs=1e-9)
    assert 1000000 % frames_per_rollout == 576
    assert 1000000 % frames_per_rollout >= rl.DECISION_FRAMES * 8

    # -- the two measured points, and the marginal gain per +100,000 frames -----
    ref = block["reference_measurements"]
    diag_50 = ref["r3_50k"]["diag_first_death_mean_frames"]
    diag_200 = ref["r3_200k"]["diag_first_death_mean_frames"]
    s1n_50 = ref["r3_50k"]["s1n_mean_frames"]
    s1n_200 = ref["r3_200k"]["s1n_mean_frames"]
    steps_thousands = [(200000 - 50000) / 100000, (1000000 - 200000) / 100000]
    assert steps_thousands == [1.5, 8.0]
    marginal_diag = (diag_200 - diag_50) / steps_thousands[0]
    marginal_s1n = (s1n_200 - s1n_50) / steps_thousands[0]
    assert marginal_diag == pytest.approx(-14.0 / 1.5, abs=1e-9)
    assert marginal_diag == pytest.approx(-9.333333, abs=1e-6)
    assert marginal_s1n == pytest.approx(-27.4 / 1.5, abs=1e-9)
    assert marginal_s1n == pytest.approx(-18.266667, abs=1e-6)
    # the 50k -> 200k segment is therefore flat-to-slightly-down on both rulers: a
    # x4 budget bought -0.88% (diag) and -0.95% (s1n, n=5), not a trend to extrapolate
    assert (diag_200 - diag_50) / diag_50 == pytest.approx(-0.00881, abs=5e-5)
    assert (s1n_200 - s1n_50) / s1n_50 == pytest.approx(-0.00943, abs=5e-5)
    # the 200k -> 1M segment cannot be filled in before the run: the config holds the
    # three points and leaves the third arm's value empty
    assert ref["six_arms_diag_s1n"]["R3_1M"] is None

    # -- the wall-clock arithmetic the config publishes -------------------------
    cost = block["expected_cost"]
    assert cost["frame_budget"] == 1000000
    assert cost["frames_per_second_reference"] == pytest.approx(53.54)
    assert cost["wall_seconds_arithmetic"] == pytest.approx(
        1000000 / 53.54, abs=0.1)
    assert cost["wall_seconds_arithmetic"] == pytest.approx(18677.6, abs=0.1)
    assert cost["wall_hours_arithmetic"] == pytest.approx(18677.6 / 3600, abs=1e-3)
    assert cost["wall_hours_arithmetic"] == pytest.approx(5.188, abs=1e-3)
    # the adjudication's own two figures are recorded next to the arithmetic, because
    # they imply a much slower rate than the measured one
    cross = cost["cross_check"]
    assert cross["idle_hours_quoted_by_the_adjudication"] == pytest.approx(14.0)
    assert cross["contended_hours_quoted_by_the_adjudication"] == pytest.approx(31.6)
    assert 1000000 / (14.0 * 3600) == pytest.approx(19.84, abs=0.01)
    assert 1000000 / (31.6 * 3600) == pytest.approx(8.79, abs=0.01)
    assert "not a schedule promise" in cost["note"] or \
        "not a result" in cost["note"]


# ---------------------------------------------------------------------------
# 16. T06 / N-a2: ppo.advantage_normalisation true -> false, one key, 50k fixed
#
# spec: Document/Update/Alpha/v4.2.0/experiments/T06-advantage-norm-spec.md 2.1(a)/3
#
# The diff against the frozen 50k config is enumerated leaf by leaf *and* rebuilt
# line by line from the two files, so "nothing else changed" is checkable instead
# of asserted; the pre-registered criteria are pinned to their arithmetic; and the
# switch itself is exercised on the real ppo_update path -- with the flag false the
# advantage vector reaches the policy loss un-scaled and un-centred, with it true
# it does not.  Nothing here reads the arm's result: the criteria are frozen
# *before* the run, which is the point.
# ---------------------------------------------------------------------------
ADVNORM_OFF = "configs/v420/rl-engine-advnorm-off.json"

#: The one semantic change of this arm.
ADVNORM_OFF_ONE_VARIABLE = "ppo.advantage_normalisation"

#: Every other leaf the arm is allowed to differ in: output naming, the private
#: cp -a data dir and the declaration.  A reward coefficient, a PPO value, the KL
#: anchor, the discount, the rollout length, the temperature, the frame budget or
#: a ruler setting that differs would be a second factor and is refused below.
ADVNORM_OFF_NAMING_DIFFS = (
    "note",
    "data_dir",
    "data_dir_note",
    "pilot.checkpoint_tag",
    "pilot.checkpoint_tag_note",
    "dev_eval.checkpoint",
    "dev_eval.tag",
    "dev_eval.runs_dir",
    "dev_eval.runs_dir_note",
)
ADVNORM_OFF_DECLARATION = "advantage_norm_only"

#: The raw lines that hold the changed leaves, addressed by their literal prefix.
#: They are the only lines that may differ once the declaration block is removed.
ADVNORM_OFF_LINE_PREFIXES = (
    '  "note": ',
    '  "data_dir": ',
    '  "data_dir_note": ',
    '    "advantage_normalisation": ',
    '    "checkpoint_tag": ',
    '    "checkpoint_tag_note": ',
    '    "checkpoint": ',
    '    "tag": ',
    '    "runs_dir": ',
    '    "runs_dir_note": ',
)


def _read_lines(path):
    return open(path, "r", encoding="utf-8").read().splitlines(keepends=True)


def _the_line(lines, prefix):
    hits = [line for line in lines if line.startswith(prefix)]
    assert len(hits) == 1, (prefix, len(hits))
    return hits[0]


def test_the_advnorm_off_config_flips_one_key_and_nothing_else():
    fifty = _r3_config(R3_PILOT)
    arm = _r3_config(ADVNORM_OFF)
    left = _leaf_paths(fifty)
    right = _leaf_paths(arm)

    # nothing was deleted, and everything added is inside the declaration block
    assert sorted(set(left) - set(right)) == []
    added = sorted(set(right) - set(left))
    assert added, "the declaration block should be the only new leaves"
    assert all(path.startswith(ADVNORM_OFF_DECLARATION + ".")
               for path in added), added

    # the exact set of changed leaves: the one variable plus output naming
    changed = {path for path in set(left) & set(right) if left[path] != right[path]}
    assert changed == {ADVNORM_OFF_ONE_VARIABLE, *ADVNORM_OFF_NAMING_DIFFS}, \
        sorted(changed)
    # the one semantic change, asserted with identity rather than equality
    assert fifty["ppo"]["advantage_normalisation"] is True
    assert arm["ppo"]["advantage_normalisation"] is False

    # every protocol subtree is byte-identical, named one by one so that a block
    # added later cannot slip through the leaf walk unnoticed
    for block in ("schema", "mode", "root420", "py420", "engine420", "v420_data",
                  "device", "checkpoint", "checkpoint_source", "checkpoint_sha256",
                  "checkpoint_note", "discount", "discount_floor", "reward",
                  "reward_criterion", "rollout", "audit", "ruler"):
        assert fifty[block] == arm[block], block
    for key in ("seeds", "rulers", "timeout"):
        assert fifty["dev_eval"][key] == arm["dev_eval"][key], key
    # the ppo block differs at exactly one leaf
    ppo_changed = {key for key in fifty["ppo"] if fifty["ppo"][key] != arm["ppo"][key]}
    assert ppo_changed == {"advantage_normalisation"}, sorted(ppo_changed)

    # and the *resolved* protocol the trainer reads differs at exactly that leaf
    resolved_fifty = rl.load_rl_config(fifty)
    resolved_arm = rl.load_rl_config(arm)
    resolved_changed = {key for key in resolved_fifty["ppo"]
                        if resolved_fifty["ppo"][key] != resolved_arm["ppo"][key]}
    assert resolved_changed == {"advantage_normalisation"}, sorted(resolved_changed)
    assert set(resolved_fifty["ppo"]) == set(resolved_arm["ppo"])
    for key in ("rollout", "discount", "discount_floor", "audit", "device",
                "checkpoint", "difficulty_index"):
        assert resolved_fifty[key] == resolved_arm[key], key
    assert resolved_fifty["reward"].as_json() == resolved_arm["reward"].as_json()
    # the budget is NOT part of this experiment: it stays at the 50k that ran
    assert resolved_fifty["pilot"]["frame_budget"] == \
        resolved_arm["pilot"]["frame_budget"] == 50000
    assert resolved_fifty["ppo"]["epochs"] == resolved_arm["ppo"]["epochs"] == 2
    assert resolved_fifty["ppo"]["minibatch"] == resolved_arm["ppo"]["minibatch"] == 128
    assert resolved_fifty["rollout"]["decisions_per_update"] == \
        resolved_arm["rollout"]["decisions_per_update"] == 512

    # the output naming is a function of the arm tag and the budget, not an
    # independent edit: the dev checkpoint is the trainer's own naming rule
    pilot = arm["pilot"]
    assert arm["dev_eval"]["checkpoint"] == (
        f"T06/checkpoints/{pilot['checkpoint_tag']}_seed{pilot['run_seed']}_"
        f"{pilot['frame_budget']}f.pt")
    assert arm["pilot"]["checkpoint_tag"] != fifty["pilot"]["checkpoint_tag"]
    assert arm["dev_eval"]["tag"] != fifty["dev_eval"]["tag"]
    assert arm["dev_eval"]["runs_dir"] != fifty["dev_eval"]["runs_dir"]
    assert rl.resolve_under(arm, arm["dev_eval"]["checkpoint"]) == (
        arm["v420_data"] + "/" + arm["dev_eval"]["checkpoint"])

    # the data dir is a private copy inside $V420_DATA, not a shared or legacy tree
    assert arm["data_dir"] != fifty["data_dir"]
    assert arm["data_dir"].startswith(arm["v420_data"] + "/")
    assert rl.check_data_dir(arm["data_dir"], role="test") == \
        arm["data_dir"].replace("\\", "/")

    # the declaration says what the experiment is, and the criteria are frozen
    declaration = arm[ADVNORM_OFF_DECLARATION]
    assert declaration["frozen_before_run"] is True
    assert declaration["the_one_changed_variable"]["key"] == \
        ADVNORM_OFF_ONE_VARIABLE
    assert declaration["the_one_changed_variable"]["from"] is True
    assert declaration["the_one_changed_variable"]["to"] is False
    assert declaration["the_one_changed_variable"]["source_config"] == R3_PILOT
    assert declaration["the_one_changed_variable"]["source_config_sha256"] == \
        "83f16c8a34090ae2994e51835624fb2e9252adc9e668a4b653ac0ba4d1f0673c"
    assert "exactly one value" in declaration["declaration"]
    assert declaration["criteria"]["frozen_before_the_run"] is True
    assert declaration["criteria"]["must_not_be_edited_after_this_file_is_written"] \
        is True
    assert "N-a2" in declaration["spec"]
    # the two things this arm must never be reported as
    assert "NOT R1" in declaration["must_not_claim"]["not_r1"]
    assert "run_seed 0 only" in declaration["must_not_claim"]["single_seed"]
    assert declaration["must_not_claim"]["n_20_no_interval"]


def test_the_advnorm_off_config_is_the_frozen_file_plus_exactly_those_lines():
    """Rebuild the frozen 50k config from the arm's own bytes, line by line."""

    frozen = _read_lines(R3_PILOT)
    arm = _read_lines(ADVNORM_OFF)

    # locate the appended declaration block: it is the last top-level object
    starts = [index for index, line in enumerate(arm)
              if line.startswith(f'  "{ADVNORM_OFF_DECLARATION}": {{')]
    assert len(starts) == 1, starts
    start = starts[0]
    assert arm[start - 1].rstrip("\n") == "  },"
    closers = [index for index, line in enumerate(arm) if line.rstrip("\n") == "  }"]
    assert closers, "the declaration block must be closed at depth 1"
    end = closers[-1]
    assert start < end
    assert end == len(arm) - 2
    assert arm[end + 1].rstrip("\n") == "}"

    # delete the block, restore the dev_eval close, revert the changed leaves
    rebuilt = arm[:start - 1] + ["  }\n"] + arm[end + 1:]
    for prefix in ADVNORM_OFF_LINE_PREFIXES:
        hits = [index for index, line in enumerate(rebuilt)
                if line.startswith(prefix)]
        assert len(hits) == 1, (prefix, len(hits))
        rebuilt[hits[0]] = _the_line(frozen, prefix)

    # the reconstruction is byte-identical to the frozen file
    assert rebuilt == frozen
    # and the only line-count difference is the inserted block
    assert len(arm) - len(frozen) == end - start + 1
    # the ten reverted lines are exactly the ten changed leaves, i.e. no reverted
    # line was silently identical to the frozen one
    for prefix in ADVNORM_OFF_LINE_PREFIXES:
        assert _the_line(arm, prefix) != _the_line(frozen, prefix), prefix


def _wilson(k, n, z=1.959963984540054):
    p = k / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return centre - half, centre + half


def test_the_advnorm_off_criteria_pin_their_arithmetic():
    fifty = _r3_config(R3_PILOT)
    arm = _r3_config(ADVNORM_OFF)
    block = arm[ADVNORM_OFF_DECLARATION]
    criteria = block["criteria"]
    one = criteria["criterion_1_two_legs"]

    # -- criterion 1: the R0 line, on the same n=20 dev allocation ---------------
    assert one["conjunction"] is True
    assert one["diag_first_death_min_frames"] == pytest.approx(1636.8)
    assert one["s1n_min_frames"] == pytest.approx(3011.5)
    assert one["diag_first_death_min_frames"] == pytest.approx(
        one["anchors"]["diag_first_death"]["frames"])
    assert one["s1n_min_frames"] == pytest.approx(one["anchors"]["s1n"]["frames"])
    assert arm["dev_eval"]["seeds"] == list(range(1000, 1020))
    assert len(arm["dev_eval"]["seeds"]) == 20

    refs = block["reference_measurements"]
    arms = refs["six_arms_diag_s1n"]
    assert arms["R0_untrained_anchored"] == [1636.8, 3011.5]
    assert arms["R0_untrained_anchored"][0] == pytest.approx(
        one["diag_first_death_min_frames"])
    assert arms["R0_untrained_anchored"][1] == pytest.approx(one["s1n_min_frames"])
    assert refs["r0_untrained_anchored_A0"]["diag_first_death_mean_frames"] == \
        pytest.approx(1636.8)
    assert refs["r0_untrained_anchored_A0"]["s1n_mean_frames"] == pytest.approx(3011.5)

    # the fixed five-arm comparison this arm is stated against
    assert arms["R2_no_anchor"] == [889.35, 1906.4]
    assert arms["R2_plus_KL"] == [1512.1, 2626.0]
    assert arms["r3_50k"] == [1589.2, 2891.6]
    assert arms["r3_200k"] == [1575.2, 2808.6]
    assert refs["r3_50k"]["checkpoint_sha256"] == \
        "83f1ac4436c7c0bcb3e03296b24dad915eecffa4a57f3e301f68927e4a4b4685"
    assert refs["r3_50k"]["updates"] == 49
    assert refs["r3_50k"]["episodes"] == 22

    # -- the arithmetic of the gap and of the instrument's resolution ------------
    arithmetic = one["arithmetic"]
    diag_50 = arms["r3_50k"][0]
    s1n_50 = arms["r3_50k"][1]
    gap_diag = one["diag_first_death_min_frames"] - diag_50
    gap_s1n = one["s1n_min_frames"] - s1n_50
    assert gap_diag == pytest.approx(47.6, abs=1e-9)
    assert gap_s1n == pytest.approx(119.9, abs=1e-9)
    assert arithmetic["gap_to_r3_50k_diag_frames"] == pytest.approx(gap_diag)
    assert arithmetic["gap_to_r3_50k_s1n_frames"] == pytest.approx(gap_s1n)
    # standard errors from the measured 20-episode spreads
    se_diag = arithmetic["r3_50k_sd_diag_frames"] / math.sqrt(20)
    se_s1n = arithmetic["r3_50k_sd_s1n_frames"] / math.sqrt(20)
    assert se_diag == pytest.approx(72.05, abs=5e-3)
    assert se_s1n == pytest.approx(150.98, abs=5e-3)
    assert arithmetic["standard_error_diag_frames"] == pytest.approx(se_diag, abs=5e-3)
    assert arithmetic["standard_error_s1n_frames"] == pytest.approx(se_s1n, abs=5e-3)
    # and the distance the criterion's line sits from r3@50k, in those units
    assert gap_diag / se_diag == pytest.approx(0.66, abs=5e-3)
    assert gap_s1n / se_s1n == pytest.approx(0.79, abs=5e-3)
    assert arithmetic["distance_in_standard_errors"]["diag"] == \
        pytest.approx(gap_diag / se_diag, abs=5e-3)
    assert arithmetic["distance_in_standard_errors"]["s1n"] == \
        pytest.approx(gap_s1n / se_s1n, abs=5e-3)
    assert "indistinguishable from noise" in arithmetic["resolution_disclosure"]

    # -- criterion 2: 40 episodes, one clear, and both Wilson readings frozen ----
    two = criteria["criterion_2_stage_clear"]
    assert two["threshold_clears"] == 1
    assert len(arm["dev_eval"]["rulers"]) == 2
    assert 2 * len(arm["dev_eval"]["seeds"]) == 40
    assert two["strict_reading"]["verdict_rule"]
    bounds = two["binomial_bounds"]
    low0, high0 = _wilson(0, 40)
    low1, high1 = _wilson(1, 40)
    assert high0 == pytest.approx(bounds["zero_of_40_wilson_95_upper"], abs=2e-4)
    assert bounds["zero_of_40_wilson_95_upper"] == pytest.approx(0.087624, abs=2e-4)
    assert low1 == pytest.approx(bounds["one_of_40_wilson_95_interval"][0], abs=2e-4)
    assert high1 == pytest.approx(bounds["one_of_40_wilson_95_interval"][1], abs=2e-4)
    assert low1 < 0.35 and high1 < 0.35      # this arm can never be G420-4 evidence
    assert "100 episodes" in bounds["note"]

    # -- the four verdict rules are frozen, and R1 is still not R1 --------------
    matrix = criteria["verdict_matrix"]
    assert set(matrix) == {"R1", "R2", "R3", "R4"}
    for key in ("R1", "R2", "R3", "R4"):
        assert matrix[key]
    assert "NOT R1" in matrix["R1"]
    assert "single seed" in matrix["R1"]

    # -- P-N2 / the fail-closed traceback band, recomputed leaf by leaf ---------
    ppo = arm["ppo"]
    assert ppo["epochs"] == 2 and ppo["minibatch"] == 128
    assert arm["rollout"]["decisions_per_update"] == 512
    minibatches = ppo["epochs"] * (arm["rollout"]["decisions_per_update"]
                                   // ppo["minibatch"])
    assert minibatches == 8
    step = minibatches * ppo["actor_lr"]
    assert step == pytest.approx(2.4e-4, rel=1e-12)
    assert ppo["actor_lr"] == 3e-05
    measured_low = step * 0.9916
    measured_high = step * 1.0013
    assert (measured_low, measured_high) == (
        pytest.approx(2.37984e-04, rel=1e-6), pytest.approx(2.40312e-04, rel=1e-6))
    band = block["fail_closed_traceback"]["band"]
    assert band["centre"] == pytest.approx(2.38e-4, rel=1e-12)
    assert band["tolerance_relative"] == pytest.approx(0.05)
    assert band["lower"] == pytest.approx(2.38e-4 * 0.95, rel=1e-9)
    assert band["upper"] == pytest.approx(2.38e-4 * 1.05, rel=1e-9)
    assert band["lower"] == pytest.approx(2.261e-4, rel=1e-6)
    assert band["upper"] == pytest.approx(2.499e-4, rel=1e-6)
    # the frozen +/-5% band covers the whole 8 x lr band the four arms measured
    assert band["lower"] <= measured_low and measured_high <= band["upper"]
    four = block["directional_predictions"]["P-N2_step_size"][
        "four_arm_measurements"]
    for name, value in four.items():
        assert band["lower"] <= value <= band["upper"], name
        assert measured_low * 0.999 <= value <= measured_high * 1.001, name
    assert "retroactively classified as a learning-rate-type revision" in \
        block["fail_closed_traceback"]["clause"]

    # -- the budget stays 50,000 and the reason is arithmetic -------------------
    assert arm["pilot"]["frame_budget"] == fifty["pilot"]["frame_budget"] == 50000
    assert block["budget"]["frame_budget"] == 50000
    assert block["budget"]["must_not_lengthen"] is True
    assert block["budget"]["updates_expected"] == 49
    marginal_diag = (arms["r3_200k"][0] - arms["r3_50k"][0]) / 15.0
    marginal_s1n = (arms["r3_200k"][1] - arms["r3_50k"][1]) / 15.0
    assert marginal_diag == pytest.approx(-0.933333, abs=1e-5)
    assert marginal_s1n == pytest.approx(-5.533333, abs=1e-5)
    assert marginal_diag < 0.0 and marginal_s1n < 0.0

    # -- the wall-clock arithmetic the config publishes, from the measured rate --
    cost = block["expected_cost"]
    assert cost["frames_per_second_reference"] == pytest.approx(49.39)
    assert cost["train_wall_seconds_arithmetic"] == pytest.approx(
        50000 / 49.39, abs=0.1)
    assert cost["dev_subtotal_seconds"] == pytest.approx(
        cost["dev_diag_four_batches_seconds"]
        + cost["dev_s1n_four_batches_seconds"], abs=1e-9)
    assert cost["dev_subtotal_seconds"] == pytest.approx(1657.1, abs=1e-9)
    assert cost["total_seconds"] == pytest.approx(
        cost["train_wall_seconds_arithmetic"]
        + cost["dev_diag_four_batches_seconds"]
        + cost["dev_s1n_four_batches_seconds"], abs=0.1)
    assert cost["total_seconds"] == pytest.approx(2669.5, abs=0.1)
    # s1n is about twice diag, so the two legs are not interchangeable
    assert cost["dev_s1n_four_batches_seconds"] / \
        cost["dev_diag_four_batches_seconds"] == pytest.approx(1.918, abs=5e-3)

    # -- the mechanism readings the arm quotes, against epsilon + delta ---------
    mech = refs["mechanism_readings_r3_audit_slot"]
    reward = arm["reward"]
    epsilon_plus_delta = reward["survive_per_decision"] + \
        reward["first_life_per_decision"]
    assert mech["epsilon_plus_delta"] == pytest.approx(epsilon_plus_delta, rel=1e-9)
    assert mech["advantage_min"] == pytest.approx(epsilon_plus_delta, rel=1e-9)
    assert mech["max_over_min"] == pytest.approx(
        mech["advantage_max"] / mech["advantage_min"], abs=1e-5)
    assert mech["max_over_min"] == pytest.approx(19.936842, abs=1e-5)
    assert abs(mech["max_over_min"] - mech["gae_horizon"]) / mech["gae_horizon"] < \
        1e-5
    assert mech["mean_over_sd"] == pytest.approx(
        mech["advantage_mean"] / mech["advantage_sd"], abs=1e-3)
    assert mech["inverse_sd"] == pytest.approx(1.0 / mech["advantage_sd"], rel=1e-4)
    assert mech["mean_over_sd"] > 5.0        # dropping the mean is the dominant half
    # the quartile reading is a diagnostic, never a criterion
    quartiles = refs["training_quartile_first_death_change"]
    assert quartiles["r2_50k_percent"] == pytest.approx(-29.29)
    assert quartiles["r3_50k_percent"] == pytest.approx(-7.86)
    assert quartiles["r3_200k_percent"] == pytest.approx(-1.94)
    assert "never a criterion" in quartiles["note"]


def test_advantage_normalisation_false_leaves_the_advantage_untouched():
    """The switch, exercised on the real ``ppo_update`` path.

    With ``zero_update=True`` no optimiser step is taken, so the recomputed ratio is
    1 on every minibatch and the policy loss is -- exactly -- a read-out of the
    advantage tensor the optimiser *would* have seen: ``-mean(adv_t)``.  That makes
    the two branches of ``rl.py:2171-2174`` observable instead of asserted.
    """

    import inspect

    pytest.importorskip("torch")
    # the module default is *on*: the arm can only be off because a config says so
    assert rl.ADVANTAGE_NORMALISATION is True
    assert inspect.signature(rl.ppo_update).parameters[
        "normalise_advantages"].default is True
    assert rl.load_rl_config(_r3_config(R3_PILOT))["ppo"][
        "advantage_normalisation"] is True
    assert rl.load_rl_config(_r3_config(ADVNORM_OFF))["ppo"][
        "advantage_normalisation"] is False

    policy = _tiny_policy()
    observations = _fake_obs(4)
    transitions = [
        rl.Transition(obs=obs, cand=index % 18, log_prob=0.0, value=0.0,
                      reward=0.0, entropy=0.0, end="none", bootstrap=0.0,
                      frames=2 * index, decision=index, episode=0)
        for index, obs in enumerate(observations)
    ]
    matrix = policy.log_prob_matrix(observations)
    for index, row in enumerate(transitions):
        row.log_prob = float(matrix[index, row.cand])
    rollout = {"transitions": transitions, "tail_value": 0.0, "tail_known": True}

    advantages = np.array([-2.0, 0.0, 2.0, 6.0])      # mean 1.5, sd 2.828427
    mean = float(advantages.mean())

    def run(values, normalise):
        return rl.ppo_update(policy, rollout, advantages=values,
                             returns=np.zeros(len(values)), epochs=1,
                             minibatch=128, zero_update=True,
                             normalise_advantages=normalise)

    off = run(advantages, False)
    on = run(advantages, True)
    assert off["ratio_zero_update_ok"] is True
    # false: the tensor is used as GAE produced it, so the loss is -mean(A)
    assert off["policy_loss"] == pytest.approx(-mean, rel=1e-4)
    # true: the same tensor is centred, so the same read-out is 0
    assert on["policy_loss"] == pytest.approx(0.0, abs=1e-3)
    assert abs(off["policy_loss"] - on["policy_loss"]) > 0.5

    # false: nothing was normalised away, so the loss scales with the advantage
    doubled = run(2.0 * advantages, False)
    assert doubled["policy_loss"] == pytest.approx(2.0 * off["policy_loss"], rel=1e-4)
    # true: the whitening really fired -- an affine shift or a positive rescale of
    # the advantage leaves the loss unchanged
    assert run(advantages + 1000.0, True)["policy_loss"] == pytest.approx(
        on["policy_loss"], abs=1e-3)
    assert run(2.0 * advantages, True)["policy_loss"] == pytest.approx(
        on["policy_loss"], abs=1e-3)
    assert run(0.01 * advantages, True)["policy_loss"] == pytest.approx(
        on["policy_loss"], abs=1e-3)
    # and the tensor the whitening builds is the arithmetic one: feeding it in with
    # the flag false reproduces the flag-true loss, which is what "inert" means
    sd = float(advantages.std())                       # ddof = 0, unbiased=False
    normalised = (advantages - mean) / (sd + 1e-8)
    assert normalised.mean() == pytest.approx(0.0, abs=1e-12)
    assert run(normalised, False)["policy_loss"] == pytest.approx(
        on["policy_loss"], abs=1e-3)
    # ... and the offset half is a constant shift, so it cannot change the ranking
    assert list(np.argsort(normalised)) == list(np.argsort(advantages))


# ---------------------------------------------------------------------------
# T06 / WP420-05 fourth tier (r4): the r3 table plus ONE bounded power term
# ---------------------------------------------------------------------------
#: The new tier's configs (created by this tier) and the r3 originals it copies.
R4_PILOT = "configs/v420/rl-engine-r4-pilot.json"
R4_AUDIT = "configs/v420/rl-engine-r4-aloudit.json"
R4_CONTROL = ".tmp_v420_r4/r3-control-pilot.json"
R4_VERSION = "v420-reward-r4/1"
#: Hand-computed constants of the r4 power bound (see REWARD_R4.md 1.3).
#: Power is an INVENTORY quantity: the bound carries no T_max factor (the r3
#: survival constant is per-decision and its own bound does).  The first r4 attempt
#: used the horizon form, gave 9e-08 and a 1.152e-05 per-episode ceiling, and is
#: VOID: a term four orders of magnitude below every other term cannot move a
#: policy, so it cannot test one.
R4_POWER_GAIN = 3.906e-04
R4_POWER_MAX = 128.0
R4_T_MAX = 19887.0 / 2.0
R4_BOUND = 0.25 * 0.5
R4_ADMISSIBLE = R4_BOUND / R4_POWER_MAX
R4_VOID_POWER_GAIN = 9e-08


def _r4_spec(**overrides):
    values = {
        "stage_clear_bonus": 1.0,
        "death_penalty": 0.25,
        "bomb_penalty": 0.1,
        "progress_total": 0.5,
        "progress_score_full": 2631430.0,
        "survive_per_decision": 1.2e-05,
        "first_life_per_decision": 3.7890269778720825e-05,
        "first_life_cap": 0.25,
        "power_gain": R4_POWER_GAIN,
        "power_max": R4_POWER_MAX,
        "version": R4_VERSION,
    }
    values.update(overrides)
    return rl.RewardSpec(**values)


def _reward_block(**overrides):
    block = {
        "version": R4_VERSION,
        "stage_clear_bonus": 1.0,
        "death_penalty": 0.25,
        "bomb_penalty": 0.1,
        "progress_total": 0.5,
        "progress_score_full": 2631430.0,
        "survive_per_decision": 1.2e-05,
        "first_life_per_decision": 3.7890269778720825e-05,
        "first_life_cap": 0.25,
        "power_gain": R4_POWER_GAIN,
        "power_max": R4_POWER_MAX,
    }
    block.update(overrides)
    return block


def test_the_r4_table_is_the_r3_table_plus_one_bounded_power_term():
    """The seven r3 coefficients stay byte-identical; only power_gain arrives."""

    r3 = _r3_spec()
    r4 = _r4_spec()
    #: Every r3 coefficient, by exact float identity - not ``approx``.
    for term in ("stage_clear_bonus", "death_penalty", "bomb_penalty",
                 "progress_total", "progress_score_full",
                 "survive_per_decision", "first_life_per_decision",
                 "first_life_cap"):
        assert getattr(r4, term) == getattr(r3, term), term
    assert rl.REWARD_TERMS_R4 == rl.REWARD_TERMS_R3 + ("power_gain", "power_max")
    assert set(rl.REWARD_TERMS_R4) - set(rl.REWARD_TERMS_R3) == {"power_gain",
                                                                 "power_max"}
    assert r4.terms == rl.REWARD_TERMS_R4
    assert r4.has_power is True and r3.has_power is False
    assert rl.REWARD_VERSION_R4 == R4_VERSION
    assert R4_VERSION in rl.REWARD_VERSIONS
    #: The power scale is the engine's, and the source is cited in the module.
    assert rl.POWER_MAX_TH08 == R4_POWER_MAX == 128.0
    for term in rl.REWARD_TERMS_R4:
        assert rl.REWARD_UNITS[term]["unit"]
        assert rl.REWARD_UNITS[term]["counted"]
    source = _r4_spec().power_bound()["power_max_source"]
    for citation in ("Gui.cpp", "ItemManager.cpp", "128"):
        assert citation in source
    #: The configs agree with the module, and every r3 coefficient in them is the
    #: r3 file's own number.
    r3_file = json.loads(open(R3_PILOT, "r", encoding="utf-8").read())
    for path in (R4_PILOT, R4_AUDIT):
        config = json.loads(open(path, "r", encoding="utf-8").read())
        assert config["reward"]["version"] == R4_VERSION
        assert config["reward"]["power_gain"] == R4_POWER_GAIN
        assert config["reward"]["power_max"] == R4_POWER_MAX
        for term in ("stage_clear_bonus", "death_penalty", "bomb_penalty",
                     "progress_total", "progress_score_full",
                     "survive_per_decision", "first_life_per_decision",
                     "first_life_cap"):
            assert config["reward"][term] == r3_file["reward"][term], term
    control = rl.load_rl_config(json.loads(open(R4_CONTROL, "r",
                                               encoding="utf-8").read()))
    assert control["reward"].version == rl.REWARD_VERSION_R3
    assert control["reward"].has_power is False
    assert control["reward"].power_gain == 0.0


def test_the_r4_power_bound_obeys_and_enforces_its_declared_assertion():
    """``power_gain x power_max <= 0.25 x progress_total``, fail-closed."""

    spec = _r4_spec()
    bound = spec.power_bound()
    assert bound["assertion"] == (
        "power_gain * power_max <= 0.25 * progress_total")
    #: The arithmetic, recomputed literally.
    product = R4_POWER_GAIN * R4_POWER_MAX
    assert product == pytest.approx(0.0499968, rel=0, abs=1e-15)
    assert bound["max_episode_power_reward"] == pytest.approx(product, rel=0,
                                                             abs=1e-15)
    assert bound["bound"] == pytest.approx(R4_BOUND, rel=0, abs=0)
    assert bound["margin"] == pytest.approx(R4_BOUND - product, rel=0, abs=1e-15)
    assert bound["pass"] is True
    assert product <= R4_BOUND
    #: The coefficient is 0.05/128 by construction, so the term's whole-episode
    #: maximum is 10% of progress_total and 1/5 of one death penalty: big enough to
    #: move a policy, far below the task objective.
    assert R4_ADMISSIBLE == pytest.approx(0.0009765625, rel=0, abs=0)
    assert R4_POWER_GAIN <= R4_ADMISSIBLE
    assert R4_POWER_GAIN == pytest.approx(0.05 / 128.0, rel=2e-4)
    assert product / 0.5 == pytest.approx(0.0999936, rel=0, abs=1e-15)
    assert product / 0.25 == pytest.approx(0.1999872, rel=0, abs=1e-15)
    assert spec.power_reward_cap() == pytest.approx(product, rel=0, abs=1e-15)
    #: No T_max factor: the horizon is reported but must not enter the product.
    assert "t_max_decisions_not_used" in bound
    assert "reward_at_horizon" not in bound
    assert bound["t_max_decisions_not_used"] == pytest.approx(R4_T_MAX, rel=0,
                                                            abs=0)
    #: The voided coefficient is 4,340x smaller at the episode level.
    void_product = R4_VOID_POWER_GAIN * R4_POWER_MAX
    assert void_product == pytest.approx(1.152e-05, rel=1e-12)
    assert product / void_product == pytest.approx(4340.0, rel=1e-9)
    #: The r3 terms are untouched by it, and the non-clearing bound still sits
    #: below one clear.
    r3 = _r3_spec()
    assert spec.survival_bound() == r3.survival_bound()
    assert spec.max_non_clear_return() == pytest.approx(
        r3.max_non_clear_return() + product, rel=0, abs=1e-15)
    assert spec.max_non_clear_return() == pytest.approx(0.8720028, rel=0,
                                                        abs=1e-9)
    assert spec.max_non_clear_return() < spec.stage_clear_bonus + spec.progress_total
    # -- fail-closed: every way of breaking the assertion is refused -----------
    assert rl.resolve_reward(_reward_block()).power_gain == R4_POWER_GAIN
    #: The guard is one-directional.  A *wider* scale is a stricter bound, so
    #: raising power_max alone makes the same coefficient violate the assertion
    #: (refused); it is legal only with a correspondingly smaller coefficient.
    #: Lowering power_max would weaken the bound and is refused outright.
    with pytest.raises(rl.RlError):
        rl.resolve_reward(_reward_block(power_max=512.0))
    assert rl.resolve_reward(_reward_block(power_max=512.0,
                                          power_gain=2.4e-04)).power_max == 512.0
    broken = [
        {"power_gain": 1.0e-03},              # 1.28e-01 > 0.125
        {"power_gain": R4_ADMISSIBLE * 1.0001},
        {"power_gain": 0.0},                  # r4 without a power term is r3
        {"power_gain": -3.906e-04},           # a magnitude may not be negative
        {"power_max": 64.0},                  # a narrower scale weakens the bound
        {"power_max": 0.0},
        {"power_gain": float("nan")},
        {"power_gain": R4_VOID_POWER_GAIN},   # the voided coefficient still loads
    ]
    for override in broken:
        if override == {"power_gain": R4_VOID_POWER_GAIN}:
            #: The voided value is *not* refused by the bound any more (the corrected
            #: bound accepts it, 1.152e-05 <= 0.125) - it is simply far too small to
            #: test anything, which is why that run was voided rather than kept.
            assert rl.resolve_reward(_reward_block(**override)).power_gain == \
                R4_VOID_POWER_GAIN
            continue
        with pytest.raises(rl.RlError):
            rl.resolve_reward(_reward_block(**override))
    with pytest.raises(rl.RlError):
        rl.resolve_reward({key: value for key, value in _reward_block().items()
                           if key != "power_gain"})
    with pytest.raises(rl.RlError):
        rl.resolve_reward({key: value for key, value in _reward_block().items()
                           if key != "power_max"})


def test_power_gain_pays_only_the_positive_increments():
    """A hand-computed sequence: gains pay, a loss pays nothing, totals are exact."""

    spec = _r4_spec()
    accountant = rl.RewardAccountant(spec)
    accountant.reset(prev_score=0.0, prev_bombs=0.0)
    sequence = [0.0, 10.0, 12.0, 5.0, 5.0, 20.0]
    paid = []
    for power in sequence:
        _reward, terms = accountant.apply(score=0.0, bombs=0.0, deaths=0,
                                          cleared=False, power=power)
        paid.append(terms["power"])
    #: baseline 0 -> 10 is +10; 10 -> 12 is +2; 12 -> 5 is a LOSS of 7; 5 -> 5 is
    #: flat; 5 -> 20 is +15.  Positive total = 27, and only that is paid.
    assert paid[0] == 0.0
    assert paid[1] == pytest.approx(10 * R4_POWER_GAIN, rel=1e-15)
    assert paid[2] == pytest.approx(2 * R4_POWER_GAIN, rel=1e-15)
    assert paid[3] == 0.0
    assert paid[4] == 0.0
    assert paid[5] == pytest.approx(15 * R4_POWER_GAIN, rel=1e-15)
    assert accountant.power_gained == pytest.approx(27.0, rel=0, abs=0)
    assert accountant.power_lost == pytest.approx(7.0, rel=0, abs=0)
    assert accountant.power_paid == pytest.approx(27 * R4_POWER_GAIN, rel=1e-15)
    assert accountant.totals["power"] == pytest.approx(27 * R4_POWER_GAIN,
                                                      rel=1e-15)
    #: Ranking is by the positive side only: the same gains with a bigger loss pay
    #: exactly the same (a penalty would change this).
    other = rl.RewardAccountant(spec)
    other.reset(prev_score=0.0, prev_bombs=0.0)
    for power in [0.0, 10.0, 12.0, 20.0, 3.0]:
        other.apply(score=0.0, bombs=0.0, deaths=0, cleared=False, power=power)
    #: gains 10 + 2 + 8 = 20 and a final loss of 17: the paid total is the same 20
    #: units as an arm that ended at 20 and never fell.
    assert other.power_gained == pytest.approx(20.0, rel=0, abs=0)
    assert other.power_lost == pytest.approx(17.0, rel=0, abs=0)
    assert other.power_paid == pytest.approx(20 * R4_POWER_GAIN, rel=1e-15)
    plain = rl.RewardAccountant(spec)
    plain.reset(prev_score=0.0, prev_bombs=0.0)
    for power in [0.0, 10.0, 12.0, 20.0]:
        plain.apply(score=0.0, bombs=0.0, deaths=0, cleared=False, power=power)
    assert plain.power_paid == pytest.approx(other.power_paid, rel=1e-15)
    #: ... and no other term moved: score/bombs/deaths were all constant.
    assert accountant.totals["progress"] == 0.0
    assert accountant.totals["death"] == 0.0
    assert accountant.totals["bomb"] == 0.0
    assert accountant.totals["stage_clear"] == 0.0
    # -- and this is the arithmetic a real GameEnv2F step performs ------------
    from touhou_rl.v400.labels.state import f32_bits

    F_POWER = 9          # labels/state.py: f9 = FloatBits(globals.playerPower)
    script = [
        {},
        {"state": {F_POWER: f32_bits(12.0)}},
        {},
        {"state": {F_POWER: f32_bits(4.0)}},   # a death took the power away
        {"state": {F_POWER: f32_bits(6.0)}},
    ]
    env = make_env(script, max_frames=100, spec=_r4_spec())
    try:
        env.reset(3000)
        rewards = []
        for _ in range(4):
            rewards.append(env.step(0).info["reward_terms"]["power"])
        assert env.accountant.power_gained == pytest.approx(14.0, rel=0, abs=0)
        assert env.accountant.power_lost == pytest.approx(8.0, rel=0, abs=0)
        assert sum(rewards) == pytest.approx(14 * R4_POWER_GAIN, rel=1e-12)
        assert env.info()["power"] == pytest.approx(6.0, rel=0, abs=0)
        assert env.info()["power_gained"] == pytest.approx(14.0, rel=0, abs=0)
    finally:
        env.close()


def test_the_r3_path_pays_nothing_for_power_and_is_unchanged():
    """Fed the same power readings, an r3 table produces the r3 return exactly."""

    r3 = _r3_spec()
    assert r3.has_power is False and r3.power_gain == 0.0
    with_power = rl.RewardAccountant(r3)
    with_power.reset(prev_score=0.0, prev_bombs=0.0)
    without = rl.RewardAccountant(r3)
    without.reset(prev_score=0.0, prev_bombs=0.0)
    readings = [(0.0, 0), (100.0, 0), (250.0, 0), (250.0, 1), (400.0, 1)]
    for (score, deaths), power in zip(readings, [0.0, 10.0, 12.0, 5.0, 20.0]):
        first = with_power.apply(score=score, bombs=0.0, deaths=deaths,
                                 cleared=False, power=power)
        second = without.apply(score=score, bombs=0.0, deaths=deaths,
                               cleared=False)
        assert first[0] == second[0], "an r3 table must ignore power"
        assert first[1] == second[1]
        assert "power" not in first[1]
    assert with_power.totals == without.totals
    assert with_power.as_json()["undiscounted_return"] == \
        without.as_json()["undiscounted_return"]
    #: The diagnostic still records what power did - that is what P1 needs from the
    #: r3 control arm - but it is not paid.
    diagnostic = with_power.as_json()["power"]
    assert diagnostic["paid"] == 0.0
    assert diagnostic["in_the_reward_table"] is False
    assert diagnostic["gained"] == pytest.approx(27.0, rel=0, abs=0)
    #: And an r4 table refuses a missing power reading instead of paying zero.
    with pytest.raises(rl.RlError):
        rl.RewardAccountant(_r4_spec()).apply(score=0.0, bombs=0.0, deaths=0,
                                              cleared=False, power=None)


def test_the_observation_readability_probe_arithmetic():
    """A planted signal is read perfectly; a constant plane cannot be read."""

    n = 60
    powers = np.repeat(np.arange(0, 20, dtype=np.float64), 3)
    samples = []
    for index, power in enumerate(powers):
        hud = np.zeros((56, 160), dtype=np.uint8)
        #: Plant power in ONE pixel (scaled x4 so 20 levels stay above 1 DN).
        hud[5, 7] = int(round(power * 4.0))
        play = np.full((4, 112, 96), index % 7, dtype=np.uint8)
        band = np.zeros((22, 160), dtype=np.uint8)
        band[3, 9] = int(round(power * 8.0))
        samples.append({"power": float(power), "hud": hud, "play": play,
                        "power_band": band})
    report = rl.power_observability(samples)
    assert report["samples"] == n
    assert report["distinct_power_levels"] == 20
    hud = report["probes"]["hud"]
    assert hud["r2_test_best"] == pytest.approx(1.0, abs=1e-9)
    assert hud["r2_test_mean"] == pytest.approx(1.0, abs=1e-9)
    assert hud["mae_test_mean"] == pytest.approx(0.0, abs=1e-9)
    assert hud["readable"] is True
    #: The plane that carries nothing is not readable, and its best single pixel
    #: is inside the null distribution rather than above it.
    play = report["probes"]["play"]
    assert play["r2_test_best"] is not None
    assert play["r2_test_best"] < rl.POWER_READABILITY_R2_FLOOR
    assert play["readable"] is False
    #: The positive control can read it, so a failure is about the plane, not the
    #: probe.
    assert report["probes"]["power_band"]["readable"] is True
    #: One policy plane readable and one not is still "cannot read power".
    assert report["policy_can_read_power"] is False
    assert "not readable" in report["verdict"]
    assert rl.POWER_READABILITY_R2_FLOOR == 0.5
    # -- the delta region: where does one unit of power change the screen? -----
    def frame():
        return np.zeros((480, 640, 4), dtype=np.uint8)

    outside = [{"episode": 0, "power": float(step), "full": frame()}
               for step in range(4)]
    for index, sample in enumerate(outside):
        sample["full"][136:152, 488:560, 1] = 40 + 10 * index
    region = rl.power_delta_region(outside)
    assert region["pairs"] == 3
    assert region["region"]["rows"] == [136, 151]
    assert region["region"]["cols"] == [488, 559]
    assert region["crops"]["pixels_inside_play_crop"] == 0
    assert region["crops"]["pixels_inside_hud_crop"] == 0
    assert region["crops"]["region_inside_observation"] == 0.0
    assert region["observable_in_observation"] is False
    #: If the change is inside the playfield crop the same analysis sees it.
    inside = [{"episode": 0, "power": float(step), "full": frame()}
              for step in range(4)]
    for index, sample in enumerate(inside):
        sample["full"][100:110, 100:110, 1] = 40 + 10 * index
    found = rl.power_delta_region(inside)
    assert found["crops"]["pixels_inside_play_crop"] == 100
    assert found["crops"]["region_inside_observation"] == 1.0
    assert found["observable_in_observation"] is True
    #: Pairs from different episodes are never subtracted from each other.
    crossed = [{"episode": 0, "power": 0.0, "full": frame()},
               {"episode": 1, "power": 9.0, "full": frame()}]
    assert rl.power_delta_region(crossed)["pairs"] == 0


def test_the_r4_criteria_and_readability_floor_are_frozen_in_both_configs():
    """P1/P2/P3 and the R2 floor were written down before the 50k run."""

    pilot = json.loads(open(R4_PILOT, "r", encoding="utf-8").read())
    audit = json.loads(open(R4_AUDIT, "r", encoding="utf-8").read())
    for config in (pilot, audit):
        criteria = config["power_criteria"]
        assert criteria["frozen_before_run"] is True
        assert criteria["p1_behaviour"]["alpha"] == 0.05
        assert criteria["p2_survival"]["threshold"] == 1589.2
        assert criteria["p3_capability"]["threshold"] == 1
        assert sorted(criteria["branches"]) == ["1", "2", "3", "4"]
        assert "readability" in criteria["decisive_limit"]
        readability = config["power_readability"]
        assert readability["frozen_before_run"] is True
        assert readability["floor_r2"] == rl.POWER_READABILITY_R2_FLOOR
        assert readability["samples_required"] >= 50
        assert "hud (1,56,160)" in readability["planes"]
        assert "play (4,112,96)" in readability["planes"]
    assert pilot["power_criteria"] == audit["power_criteria"]
    assert pilot["power_readability"] == audit["power_readability"]


def test_the_readability_controls_read_the_clock_not_power():
    """The time baseline, the shifted-series null and the paired delta control."""

    # -- 1. a pure clock: power is a ramp in time, the pixels are noise ---------
    n = 80
    generator = np.random.default_rng(11)
    samples = []
    for index in range(n):
        hud = generator.integers(0, 4, size=(56, 160), dtype=np.uint8)
        play = generator.integers(0, 4, size=(4, 112, 96), dtype=np.uint8)
        samples.append({"power": float(index), "decision": index, "episode": 0,
                        "hud": hud, "play": play})
    baseline = rl.power_time_baseline(samples)
    #: The clock explains the labels almost perfectly, so a pixel probe that scores
    #: well on this data has learned nothing about power.
    assert baseline["r2_test_best"] > 0.98
    assert baseline["corr_power_vs_decision"] == pytest.approx(1.0, abs=1e-9)
    null = rl.power_shift_null(samples, source="hud", permutations=4)
    assert null["real_r2_test_best"] is not None
    assert null["beats_shift_null"] is False
    #: ... and a real signal does beat the same shift null.
    planted = []
    for index in range(n):
        hud = np.zeros((56, 160), dtype=np.uint8)
        hud[9, 21] = index * 3
        planted.append({"power": float(index), "decision": index, "episode": 0,
                        "hud": hud, "play": np.zeros((4, 112, 96), dtype=np.uint8)})
    asserted = rl.power_shift_null(planted, source="hud", permutations=4)
    assert asserted["real_r2_test_best"] == pytest.approx(1.0, abs=1e-9)
    assert asserted["beats_shift_null"] is True

    # -- 2. the paired delta control: the background moves in EVERY pair --------
    #: Frame i: a scrolling field (100 + 40*i) plus a power bar of `column` px at
    #: rows 136-151, columns 488+.  The bar grows only on the target pair, so the
    #: control arm (delta power = 0) has exactly the same background movement.
    sequence = [(3.0, 3, 100), (4.0, 4, 140), (4.0, 4, 180), (4.0, 4, 220)]
    built = []
    for power, column, background in sequence:
        frame = np.zeros((480, 640), dtype=np.uint8)
        frame[16:464, 32:416] = background
        frame[136:152, 488:488 + column] = 200
        built.append({"episode": 0, "power": power, "full": frame})
    region = rl.power_delta_region(built, threshold=0.5, control=True)
    assert region["pairs"] == 1
    assert region["control"]["pairs"] == 2
    attributed = region["attributed"]
    #: The bar lives at rows 136-151, columns 488-616 - outside BOTH crops.
    assert attributed["region"]["rows"] == [136, 151]
    #: The bar's right edge moves by exactly one column: 488+3 -> 488+4.
    assert attributed["region"]["cols"] == [491, 491]
    assert attributed["pixels_inside_play_crop"] == 0
    assert attributed["pixels_inside_hud_crop"] == 0
    assert region["power_attributable_observable"] is False
    #: The raw (uncontrolled) analysis sees the background move everywhere, which is
    #: exactly why the control arm exists.
    assert region["observable_in_observation"] is True
    assert region["crops"]["region_inside_observation"] > 0.5
    # -- and if the same bar were inside the playfield crop it would be seen -----
    inside = []
    for power, column, _background in sequence:
        frame = np.zeros((480, 640), dtype=np.uint8)
        frame[16:464, 32:416] = 60
        frame[100:110, 100:100 + 10 * column] = 200
        inside.append({"episode": 0, "power": power, "full": frame})
    seen = rl.power_delta_region(inside, threshold=0.5, control=True)
    assert seen["power_attributable_observable"] is True
    assert seen["attributed"]["pixels_inside_play_crop"] > 0
