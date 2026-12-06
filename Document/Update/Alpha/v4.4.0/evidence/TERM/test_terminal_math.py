#!/usr/bin/env python3
"""v4.4.0 TERM-001 — offline self-check of the terminal reward (§2), no engine.

Every assertion is a closed-form or hand-computed comparison; nothing here is a
statistical claim.  40+ checks, each recorded, exit code 0 iff all pass.

    /root/v400-venv/bin/python .tmp_v440_term/test_terminal_math.py \
        [--out .tmp_v440_term/terminal_math_selfcheck.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import types

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
CHECKS: list[dict] = []


def check(name: str, ok: bool, detail: object = None) -> None:
    CHECKS.append({"name": name, "passed": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}"
          + ("" if ok else f"   detail={detail!r}"))


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= tol


def load_runner():
    spec = importlib.util.spec_from_file_location("v432_fork_arm_term", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["v432_fork_arm_term"] = module
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO / ".tmp_v440_term"
                                             / "terminal_math_selfcheck.json"))
    args = parser.parse_args(argv)
    R = load_runner()
    G, DEC = R.GAMMA, R.DEFAULT_DECISIONS

    # ---- 0: constants ----------------------------------------------------
    check("learners_are_frozen_repair_terminal", R.LEARNERS == ("frozen", "repair",
                                                                "terminal"),
          R.LEARNERS)
    check("gamma_is_0.99", G == 0.99, G)
    check("ema_span_is_200", R.TERM_EMA_SPAN == 200, R.TERM_EMA_SPAN)
    check("ema_alpha_is_2_over_201", close(R.TERM_EMA_ALPHA, 2.0 / 201.0), 
          R.TERM_EMA_ALPHA)
    check("ema_init_is_0.5", R.TERM_EMA_INIT == 0.5, R.TERM_EMA_INIT)
    check("degenerate_std_is_1e-8", R.TERM_DEGENERATE_STD == 1e-8,
          R.TERM_DEGENERATE_STD)

    # ---- 1: the reward vector (§2) ---------------------------------------
    success_legacy = [1.0] * DEC
    term_ok = R.terminal_rewards(success_legacy, DEC)
    check("success_detected_full_segment", term_ok["success"] is True,
          term_ok["success"])
    check("success_rewards_all_zero_except_last",
          term_ok["rewards"][:DEC - 1] == [0.0] * (DEC - 1)
          and term_ok["rewards"][-1] == 1.0,
          {"len": len(term_ok["rewards"]), "last": term_ok["rewards"][-1],
           "sum": sum(term_ok["rewards"])})
    check("success_reward_sum_is_1", sum(term_ok["rewards"]) == 1.0,
          sum(term_ok["rewards"]))

    death_legacy = [1.0] * 75 + [0.0]
    term_bad = R.terminal_rewards(death_legacy, DEC)
    check("death_detected", term_bad["success"] is False, term_bad["success"])
    check("death_rewards_all_zero", set(term_bad["rewards"]) == {0.0},
          sorted(set(term_bad["rewards"])))
    check("death_reward_len_is_decisions_executed",
          len(term_bad["rewards"]) == 76, len(term_bad["rewards"]))

    last_decision_death = [1.0] * (DEC - 1) + [0.0]
    term_last = R.terminal_rewards(last_decision_death, DEC)
    check("death_on_the_last_decision_is_a_failure", term_last["success"] is False,
          {"len": len(term_last["rewards"]), "last": term_last["rewards"][-1]})

    for bad in ([], [1.0] * (DEC + 1)):
        try:
            R.terminal_rewards(bad, DEC)
            check(f"rejects_len_{len(bad)}", False, "no raise")
        except R.ForkError as exc:
            check(f"rejects_len_{len(bad)}", True, str(exc)[:60])

    # ---- 2: returns-to-go (§2: G_t = gamma^(T-t) or 0) --------------------
    g_ok = R.returns_to_go(term_ok["rewards"])
    closed = [G ** (DEC - 1 - t) for t in range(DEC)]
    worst = max(abs(a - b) for a, b in zip(g_ok, closed))
    check("success_G_matches_gamma_closed_form", worst < 1e-12, worst)
    check("success_G0_is_gamma_pow_299", close(g_ok[0], G ** (DEC - 1), 1e-15),
          {"g0": g_ok[0], "gamma^299": G ** (DEC - 1)})
    check("success_G_last_is_1", close(g_ok[-1], 1.0), g_ok[-1])
    check("success_G_is_not_constant", max(g_ok) - min(g_ok) > 0.9,
          {"min": min(g_ok), "max": max(g_ok)})
    g_bad = R.returns_to_go(term_bad["rewards"])
    check("failure_G_is_all_zero", set(g_bad) == {0.0}, sorted(set(g_bad)))

    # ---- 3: per-episode standardisation (§2) ------------------------------
    norm_ok = R.normalise_returns(g_ok)
    check("success_std_positive", float(norm_ok["std"]) > 1e-3, norm_ok["std"])
    check("success_std_ge_degenerate_threshold",
          not float(norm_ok["std"]) < R.TERM_DEGENERATE_STD, norm_ok["std"])
    check("success_std_is_unbiased", norm_ok["std_unbiased"] is True,
          norm_ok["std_unbiased"])
    n = DEC
    mean_ok = sum(closed) / n
    var_ok = sum((x - mean_ok) ** 2 for x in closed) / (n - 1)
    check("success_std_matches_numpy_ddof1", close(norm_ok["std"], math.sqrt(var_ok),
                                                  1e-12),
          {"impl": norm_ok["std"], "hand": math.sqrt(var_ok)})
    check("success_normed_mean_is_zero",
          abs(sum(norm_ok["normed"]) / n) < 1e-9, sum(norm_ok["normed"]) / n)
    for t in (0, 1, DEC // 2, DEC - 1):
        hand = (g_ok[t] - mean_ok) / (float(norm_ok["std"]) + 1e-8)
        check(f"success_normed_t{t}_matches_formula", close(norm_ok["normed"][t],
                                                            hand, 1e-12),
              {"impl": norm_ok["normed"][t], "hand": hand})
    norm_bad = R.normalise_returns(g_bad)
    check("failure_std_is_zero", float(norm_bad["std"]) == 0.0, norm_bad["std"])
    check("failure_triggers_degenerate_rule",
          float(norm_bad["std"]) < R.TERM_DEGENERATE_STD, norm_bad["std"])
    check("failure_per_episode_normed_is_all_zero", set(norm_bad["normed"]) == {0.0},
          sorted(set(norm_bad["normed"])))

    # ---- 4: §2's sliding baseline ----------------------------------------
    for b in (0.0, 0.005, 0.05, 0.5, 0.99):
        got = R.normalise_returns_ema(g_bad, b)
        denom = b * (1.0 - b) + 1e-8
        hand = [(x - b) / denom for x in g_bad]
        check(f"ema_norm_b{b}_matches_formula",
              all(close(a, h, 1e-15) for a, h in zip(got["normed"], hand)),
              {"denominator": got["denominator"], "hand_denominator": denom})
    got = R.normalise_returns_ema([0.0, 0.0], 0.05)
    check("ema_norm_failure_advantage_is_about_minus_1",
          all(close(x, -0.05 / (0.05 * 0.95 + 1e-8), 1e-12) for x in got["normed"]),
          got["normed"][:2])
    got = R.normalise_returns_ema(g_ok, 0.5)
    check("ema_norm_success_advantage_matches_formula",
          close(got["normed"][-1], (1.0 - 0.5) / (0.5 * 0.5 + 1e-8), 1e-12),
          got["normed"][-1])
    check("ema_norm_zero_b_gives_zero_advantage",
          R.normalise_returns_ema(g_bad, 0.0)["normed"] == [0.0] * len(g_bad),
          R.normalise_returns_ema(g_bad, 0.0)["normed"][:2])

    b = R.TERM_EMA_INIT
    for k in range(1, 6):
        b = R.ema_baseline(b, False)
        check(f"ema_after_{k}_failures_is_0.5*(1-alpha)^{k}",
              close(b, 0.5 * (1.0 - R.TERM_EMA_ALPHA) ** k, 1e-15),
              {"impl": b, "hand": 0.5 * (1.0 - R.TERM_EMA_ALPHA) ** k})
    b = R.TERM_EMA_INIT
    for _ in range(3):
        b = R.ema_baseline(b, True)
    check("ema_all_successes_rises", b > R.TERM_EMA_INIT, b)
    check("ema_success_stays_below_1", b < 1.0, b)

    # ---- 5: learner_config (§2 self-description) -------------------------
    cfg = R.learner_config("terminal") or {}
    check("terminal_config_present", bool(cfg), list(cfg)[:6])
    check("terminal_config_gamma", cfg.get("gamma") == 0.99, cfg.get("gamma"))
    check("terminal_config_beta", cfg.get("entropy_beta") == 0.01,
          cfg.get("entropy_beta"))
    check("terminal_config_optimizer",
          cfg.get("optimizer") == {"name": "Adam", "lr": 3e-3, "clip_grad_norm": 1.0},
          cfg.get("optimizer"))
    check("terminal_config_no_ema_reward_baseline",
          cfg.get("ema_baseline") is None, cfg.get("ema_baseline"))
    check("terminal_config_ema_alpha_recorded",
          close(cfg.get("ema_alpha"), 2.0 / 201.0), cfg.get("ema_alpha"))
    check("frozen_config_is_none", R.learner_config("frozen") is None,
          R.learner_config("frozen"))
    repair_cfg = R.learner_config("repair") or {}
    check("repair_config_unchanged_reward_1_per_decision",
          "r_t = 1 for every decision" in str(repair_cfg.get("reward")),
          repair_cfg.get("reward"))

    # ---- 6: dispatch + one real torch update per learner ------------------
    import torch
    train_ns = types.SimpleNamespace(mode="train", learner="terminal",
                                     policy_seed=0, load_policy="", lr=R.LR,
                                     eval_only=False, deterministic_constant=None,
                                     sweep_constants=False)
    names = {}
    for learner in R.LEARNERS:
        ns = types.SimpleNamespace(**{**vars(train_ns), "learner": learner})
        arm = R.make_arm(ns)
        names[learner] = arm["learn"].__name__ if arm["learn"] else None
        check(f"dispatch_{learner}_selects_its_own_update",
              names[learner] == f"learn_{learner}", names[learner])
        check(f"dispatch_{learner}_config_matches",
              (arm["learner_config"] is None) == (learner == "frozen"),
              arm["learner_config"] is not None)

    # terminal: a failed episode must use the sliding baseline, a success the
    # episode's own std — both with a *real* backward pass through the policy's
    # parameters (the log-probs must stay connected to the graph, otherwise
    # `opt.step()` would move nothing and the check would be vacuous).
    def synthetic_episode(arm, n, seed):
        gen = torch.Generator().manual_seed(seed)
        feats = torch.randn(n, int(arm["feature_dim"]), generator=gen)
        dist = torch.distributions.Categorical(logits=arm["policy"](feats))
        acts = torch.zeros(n, dtype=torch.long)
        return list(dist.log_prob(acts)), list(dist.entropy())

    arm = R.make_arm(train_ns)
    policy, opt, stats = arm["policy"], arm["optimizer"], arm["stats"]
    term = arm["terminal_stats"]
    w0 = [p.detach().clone() for p in policy.parameters()]
    fail_logps, fail_ent = synthetic_episode(arm, 76, 1)
    arm["entropies"].extend(fail_ent)
    arm["learn"](fail_logps, 75.0, DEC, 0, [1.0] * 75 + [0.0])
    w1 = [p.detach().clone() for p in policy.parameters()]
    check("terminal_failure_counted", term["failures"] == 1, term["failures"])
    check("terminal_failure_used_ema", term["degenerate_episodes"] == 1,
          term["degenerate_episodes"])
    check("terminal_failure_normalisation_recorded",
          stats.get("normalisation_last") == "ema_baseline",
          stats.get("normalisation_last"))
    check("terminal_failure_weights_moved",
          any(not torch.equal(a, b) for a, b in zip(w0, w1)), "weights changed")
    b_used = stats.get("b_last")
    check("terminal_failure_b_is_the_init", b_used == R.TERM_EMA_INIT, b_used)
    hand_adv = (0.0 - R.TERM_EMA_INIT) / (R.TERM_EMA_INIT * (1 - R.TERM_EMA_INIT)
                                         + 1e-8)
    check("terminal_failure_gnorm_is_constant_hand_value",
          close(term["gnorm_abs_max"], abs(hand_adv), 1e-9),
          {"impl": term["gnorm_abs_max"], "hand": abs(hand_adv)})
    hand_loss = -(sum(float(x.detach()) for x in fail_logps) / 76 * hand_adv) \
        - 0.01 * (sum(float(x.detach()) for x in fail_ent) / 76)
    check("terminal_failure_loss_matches_hand_formula",
          close(stats["loss_last"], hand_loss, 1e-6),
          {"impl": stats["loss_last"], "hand": hand_loss})

    w1 = [p.detach().clone() for p in policy.parameters()]
    ok_logps, ok_ent = synthetic_episode(arm, DEC, 2)
    arm["entropies"].extend(ok_ent)
    arm["learn"](ok_logps, 300.0, DEC, 1, [1.0] * DEC)
    w2 = [p.detach().clone() for p in policy.parameters()]
    check("terminal_success_counted", term["successes"] == 1, term["successes"])
    check("terminal_success_not_degenerate", term["degenerate_episodes"] == 1,
          term["degenerate_episodes"])
    check("terminal_success_normalisation_recorded",
          stats.get("normalisation_last") == "episode_std",
          stats.get("normalisation_last"))
    check("terminal_success_b_not_used", stats.get("b_last") is None,
          stats.get("b_last"))
    check("terminal_success_weights_moved",
          any(not torch.equal(a, b) for a, b in zip(w1, w2)), "weights changed")
    check("terminal_success_std_matches_returnsofgo",
          close(stats["g_std_last"], float(R.normalise_returns(g_ok)["std"]), 1e-12),
          stats["g_std_last"])
    hand_g = R.returns_to_go(term_ok["rewards"])
    hand_norm = R.normalise_returns(hand_g)
    hand_loss_ok = -(
        sum(float(l) * float(nv) for l, nv in zip(ok_logps, hand_norm["normed"]))
        / DEC) - 0.01 * (sum(float(x.detach()) for x in ok_ent) / DEC)
    check("terminal_success_loss_matches_hand_formula",
          close(stats["loss_last"], hand_loss_ok, 1e-6),
          {"impl": stats["loss_last"], "hand": hand_loss_ok})
    check("terminal_ema_moved_up_after_success",
          term["ema_b_last"] > R.TERM_EMA_INIT, term["ema_b_last"])
    check("terminal_successes_plus_failures", 
          term["successes"] + term["failures"] == 2,
          [term["successes"], term["failures"]])
    check("terminal_degenerate_fraction_recorded",
          close(term["degenerate_fraction"], 0.5, 1e-9),
          term["degenerate_fraction"])

    # the two invariance guards: frozen never touches the terminal counters, and
    # the frozen update still reproduces v4.3.2's arithmetic for a 1-episode case
    nsf = types.SimpleNamespace(**{**vars(train_ns), "learner": "frozen"})
    armf = R.make_arm(nsf)
    check("frozen_has_no_terminal_stats", "terminal" not in armf["stats"],
          list(armf["stats"]))
    fl, fe = synthetic_episode(armf, 76, 3)
    wf0 = [p.detach().clone() for p in armf["policy"].parameters()]
    armf["learn"](fl, 75.0, DEC, 0, [1.0] * 75 + [0.0])
    wf1 = [p.detach().clone() for p in armf["policy"].parameters()]
    check("frozen_weights_moved",
          any(not torch.equal(a, b) for a, b in zip(wf0, wf1)), "weights changed")
    check("frozen_baseline_is_initialised_to_first_return",
          close(armf["stats"]["baseline_last"], 75.0), armf["stats"]["baseline_last"])
    hand_frozen = -(sum(float(x.detach()) for x in fl) / 76 * ((75.0 - 0.0) / DEC))
    check("frozen_loss_matches_v432_formula",
          close(armf["stats"]["loss_last"], hand_frozen, 1e-6),
          {"impl": armf["stats"]["loss_last"], "hand": hand_frozen})

    payload = {
        "schema": "v440-term-math-selfcheck/1",
        "runner": str(RUNNER),
        "note": "offline: pure functions + synthetic torch updates; no engine, no "
                "episode data, no statistics",
        "checks_total": len(CHECKS),
        "checks_passed": sum(1 for c in CHECKS if c["passed"]),
        "checks_failed": [c for c in CHECKS if not c["passed"]],
        "dispatch": names,
        "checks": CHECKS,
        "closed_form_values": {
            "gamma": G, "decisions": DEC,
            "g0_success": G ** (DEC - 1),
            "g_last_success": 1.0,
            "success_std": float(R.normalise_returns(g_ok)["std"]),
            "success_mean": float(R.normalise_returns(g_ok)["mean"]),
            "ema_alpha": R.TERM_EMA_ALPHA,
        },
        "verdict": ("PASS" if all(c["passed"] for c in CHECKS) else "FAIL"),
    }
    path = pathlib.Path(args.out)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"\n{payload['checks_passed']}/{payload['checks_total']} checks passed "
          f"-> {payload['verdict']}")
    print(f"-> {path}")
    return 0 if payload["verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
