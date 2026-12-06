#!/usr/bin/env python3
"""v5.6.0 CURR-001 offline arithmetic self-check — **no engine**, no statistics.

Exercises the runner's own ``curr_rewards`` / ``returns_to_go`` /
``normalise_returns`` / ``normalise_returns_ema`` / ``ema_baseline`` over the whole
0–600 ``walked`` range and the fail-closed guards, and writes
``.tmp_v560_curr/selfcheck_curr.json``.

    /root/v400-venv/bin/python .tmp_v560_curr/selfcheck_curr.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v560_curr"
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"
GAMMA = 0.99
EPS = 1e-8


def load_runner():
    spec = importlib.util.spec_from_file_location("v432_fork_arm", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def episode_rewards(walked: int, cap: int) -> list[float]:
    """`run_episode`'s list: 1.0 per survived decision, 0.0 on the death decision."""

    return [1.0] * walked if walked == cap else [1.0] * walked + [0.0]


def main() -> int:
    m = load_runner()
    marks = tuple(int(x) for x in m.CURR_MARKS)
    cap = 600
    checks: list[dict] = []

    def check(name: str, ok: bool, **detail) -> None:
        checks.append({"name": name, "passed": bool(ok), **detail})

    check("marks_are_75_150_300_600", marks == (75, 150, 300, 600), marks=list(marks))
    check("mark_count_is_4", len(marks) == 4, marks=list(marks))
    check("min_decisions_is_600", m.CURR_MIN_DECISIONS == 600,
          value=int(m.CURR_MIN_DECISIONS))
    check("gamma_is_0.99", float(m.GAMMA) == 0.99, value=float(m.GAMMA))
    check("sparse_threshold_is_0.50", float(m.CURR_SPARSE_THRESHOLD) == 0.50,
          value=float(m.CURR_SPARSE_THRESHOLD))
    check("entropy_beta_is_0.01", float(m.ENTROPY_BETA) == 0.01,
          value=float(m.ENTROPY_BETA))
    check("adam_lr_is_3e-3", float(m.LR) == 3e-3, value=float(m.LR))
    check("clip_is_1.0", float(m.CLIP) == 1.0, value=float(m.CLIP))

    # ---- 1. reward vector, whole 0..600 range -------------------------------
    bad_shape, bad_pay, bad_crossed, bad_sum = [], [], [], []
    for walked in range(0, cap + 1):
        rewards = episode_rewards(walked, cap)
        term = m.curr_rewards(rewards, cap)
        want_len = cap if walked == cap else walked + 1
        if len(term["rewards"]) != want_len or len(rewards) != want_len:
            bad_shape.append(walked)
        want_crossed = [mark for mark in marks if walked >= mark]
        if list(term["crossed"]) != want_crossed:
            bad_crossed.append(walked)
        paid = [(index, round(float(value), 12))
                for index, value in enumerate(term["rewards"]) if value != 0.0]
        want_paid = [(mark - 1, float(m.CURR_REWARD)) for mark in want_crossed]
        if paid != want_paid:
            bad_pay.append({"walked": walked, "paid": paid, "want": want_paid})
        if round(float(sum(term["rewards"])), 12) != float(len(want_crossed)) * \
                float(m.CURR_REWARD):
            bad_sum.append(walked)
    check("reward_vector_lengths_0_600", not bad_shape, offenders=bad_shape[:5])
    check("crossed_set_is_first_reach_0_600", not bad_crossed,
          offenders=bad_crossed[:5])
    check("paid_indices_are_mark_minus_1", not bad_pay, offenders=bad_pay[:5])
    check("reward_sum_is_number_of_marks", not bad_sum, offenders=bad_sum[:5])
    check("at_most_four_payments", all(
        len(m.curr_rewards(episode_rewards(w, cap), cap)["crossed"]) <= 4
        for w in range(cap + 1)))

    # ---- 2. G_t closed form -------------------------------------------------
    bad_g = []
    for walked in (0, 1, 74, 75, 76, 149, 150, 151, 299, 300, 301, 599, 600):
        term = m.curr_rewards(episode_rewards(walked, cap), cap)
        g = m.returns_to_go(term["rewards"], GAMMA)
        paid = [index for index, value in enumerate(term["rewards"]) if value]
        want = [sum(float(m.CURR_REWARD) * GAMMA ** (k - t) for k in paid if k >= t)
                for t in range(len(term["rewards"]))]
        if len(g) != len(want) or any(abs(a - b) > 1e-12 for a, b in zip(g, want)):
            bad_g.append(walked)
    check("g_closed_form_gamma_0.99", not bad_g, offenders=bad_g)

    # ---- 3. std(G) is 0 exactly when no mark was crossed --------------------
    bad_std = []
    for walked in range(0, cap + 1):
        term = m.curr_rewards(episode_rewards(walked, cap), cap)
        g = m.returns_to_go(term["rewards"], GAMMA)
        norm = m.normalise_returns(g)
        degenerate = bool(float(norm["std"]) < EPS)
        want_degenerate = walked < marks[0]          # walked < 75
        if degenerate != want_degenerate:
            bad_std.append({"walked": walked, "std": float(norm["std"]),
                            "degenerate": degenerate, "want": want_degenerate})
    check("std_zero_iff_walked_lt_75", not bad_std, offenders=bad_std[:5])

    # ---- 4. degenerate fallback formula ------------------------------------
    bad_ema = []
    for b in (0.0, 0.25, 0.5, 0.75, 1.0 - 1e-9):
        g = [0.0, 0.0, 0.0]
        normed = m.normalise_returns_ema(g, b)
        want = [(0.0 - b) / (b * (1.0 - b) + EPS) for _ in g]
        if any(abs(a - w) > 1e-12 for a, w in zip(normed["normed"], want)):
            bad_ema.append(b)
    check("degenerate_fallback_formula", not bad_ema, offenders=bad_ema)

    # ---- 5. EMA arithmetic (span 200) --------------------------------------
    alpha = float(m.CURR_EMA_ALPHA)
    check("ema_alpha_is_2_over_201", abs(alpha - 2.0 / 201.0) < 1e-15, value=alpha)
    b = float(m.CURR_EMA_INIT)
    for _ in range(10):
        b = m.ema_baseline(b, True, alpha=alpha)
    want_b = (1.0 - alpha) ** 10 * float(m.CURR_EMA_INIT) + sum(
        alpha * (1.0 - alpha) ** k for k in range(10))
    check("ema_recursion", abs(b - want_b) < 1e-15, got=b, want=want_b)

    # ---- 6. fail-closed guards ---------------------------------------------
    def raises(fn) -> bool:
        try:
            fn()
        except m.ForkError:
            return True
        except Exception:                                            # noqa: BLE001
            return False
        return False

    check("guard_empty_episode", raises(lambda: m.curr_rewards([], cap)))
    check("guard_over_budget",
          raises(lambda: m.curr_rewards([1.0] * 601, cap)))
    check("guard_budget_below_600",
          raises(lambda: m.curr_rewards([1.0] * 300, 300)))
    check("death_shape_is_accepted_not_raised",
          raises(lambda: m.curr_rewards([1.0] * 599 + [0.0], 600)) is False)
    check("guard_shape_inconsistent",
          raises(lambda: m.curr_rewards([1.0] * 400 + [0.0, 0.0], 600)))

    # ---- 7. the five learners are all present, default untouched ------------
    check("learners_include_the_four_old_and_curr",
          set(m.LEARNERS) == {"frozen", "repair", "terminal", "thresh", "curr"},
          learners=list(m.LEARNERS))
    source = RUNNER.read_text(encoding="utf-8")
    check("parser_default_learner_still_frozen",
          'parser.add_argument("--learner", default="frozen"' in source,
          needle='parser.add_argument("--learner", default="frozen"')
    cfg = m.learner_config("curr") or {}
    check("learner_config_marks", cfg.get("reward_marks") == [75, 150, 300, 600],
          value=cfg.get("reward_marks"))
    check("learner_config_sparse_50", cfg.get("sparse_threshold") == 0.5,
          value=cfg.get("sparse_threshold"))
    check("learner_config_prereg_path",
          str(cfg.get("prereg", "")).endswith(
              "v5.6.0/PREREGISTRATION_CURR_001.md §1"), value=cfg.get("prereg"))
    for old in ("frozen", "repair", "terminal", "thresh"):
        old_cfg = m.learner_config(old)
        check(f"learner_config_{old}_unchanged_shape",
              old_cfg is None or isinstance(old_cfg, dict),
              keys=sorted(old_cfg) if isinstance(old_cfg, dict) else None)

    failed = [c for c in checks if not c["passed"]]
    payload = {
        "schema": "v560-curr-selfcheck/1",
        "what": "offline arithmetic checks of the --learner curr reward, its "
                "returns-to-go, its declared degeneracy and its fail-closed "
                "guards. No engine, no data, no statistics.",
        "runner": str(RUNNER),
        "checks": checks, "total": len(checks), "passed": len(checks) - len(failed),
        "failed": len(failed), "failures": failed,
        "verdict": "PASS" if not failed else "FAIL",
    }
    out = WORK / "selfcheck_curr.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    for c in checks:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['name']}")
    print(f"{payload['passed']}/{payload['total']} passed, {payload['failed']} failed "
          f"-> {payload['verdict']}  ({out})")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
