#!/usr/bin/env python3
"""v5.5.0 THRESH-001 — offline self-check of `--learner thresh`'s arithmetic.

No engine, no data dir, no JSONL: it imports the runner's own functions
(`thresh_rewards`, `returns_to_go`, `normalise_returns`,
`normalise_returns_ema`) and asserts §1's reward/return/normalisation on the
hand-computable cases.  The point is to prove the update's arithmetic *before*
spending engine time, and to pin the exact meaning of `std(G) < 1e-8`.

    /root/v400-venv/bin/python .tmp_v550_th/selfcheck_thresh.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
OUT = REPO / ".tmp_v550_th" / "selfcheck_thresh.json"
GAMMA = 0.99
CAP = 600


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def died(walked: int) -> list[float]:
    """`run_episode`'s reward list for a child that died on decision `walked`."""

    return [1.0] * walked + [0.0]


def survived(cap: int = CAP) -> list[float]:
    return [1.0] * cap


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    m = load("v432_fork_arm", REPO / "tools" / "rl" / "v432_fork_arm.py")
    checks: list[dict] = []

    def check(name: str, ok: bool, detail) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # ---- 1. the reward vector is §1's, case by case ----------------------
    cases = [
        # (label, rewards, expected crossed marks, expected len)
        ("died_at_0", died(0), [], 1),
        ("died_at_99", died(99), [], 100),
        ("died_at_299", died(299), [], 300),
        ("died_at_300_first_mark_reached", died(300), [300], 301),
        ("died_at_599_both_slots_but_only_300", died(599), [300], 600),
        ("full_600_both_marks", survived(600), [300, 600], 600),
    ]
    for label, rewards, expect_crossed, expect_len in cases:
        got = m.thresh_rewards(rewards, CAP)
        check(f"reward.{label}.crossed", got["crossed"] == expect_crossed,
              {"crossed": got["crossed"], "expected": expect_crossed})
        check(f"reward.{label}.len", len(got["rewards"]) == expect_len,
              {"len": len(got["rewards"]), "expected": expect_len})
        # every entry is 0 except the one/two paid marks at index mark-1
        paid = [i for i, v in enumerate(got["rewards"]) if v != 0.0]
        check(f"reward.{label}.paid_indices",
              paid == [mark - 1 for mark in expect_crossed],
              {"paid_indices": paid})
        check(f"reward.{label}.all_ones_are_1",
              all(v == 1.0 for v in got["rewards"] if v != 0.0), None)
        # walked == sum(rewards) == decisions_executed
        check(f"reward.{label}.walked",
              got["walked"] == sum(1 for v in rewards if v == 1.0),
              {"walked": got["walked"], "len_rewards": len(rewards)})

    # ---- 2. G_t is §1's recursion, closed form --------------------------
    g_full = m.returns_to_go(m.thresh_rewards(survived(600), CAP)["rewards"])
    for t in (0, 1, 299, 300, 598, 599):
        want = GAMMA ** (299 - t) + GAMMA ** (599 - t) if t <= 299 else (
            GAMMA ** (599 - t) if t <= 599 else 0.0)
        check(f"g.full.t{t}", close(g_full[t], want),
              {"got": g_full[t], "want": want})
    g_300 = m.returns_to_go(m.thresh_rewards(died(300), CAP)["rewards"])
    check("g.died300.t0", close(g_300[0], GAMMA ** 299),
          {"got": g_300[0], "want": GAMMA ** 299})
    check("g.died300.t299", close(g_300[299], 1.0), {"got": g_300[299]})
    check("g.died300.t300", close(g_300[300], 0.0), {"got": g_300[300]})
    g_599 = m.returns_to_go(m.thresh_rewards(died(599), CAP)["rewards"])
    check("g.died599.t599", close(g_599[599], 0.0),
          {"got": g_599[599], "note": "index 599 pays nothing when the child died "
                                     "there: only the 300 mark was ever reached"})

    # ---- 3. std(G) is exactly 0 iff no threshold was crossed ------------
    zero_std_walked, nonzero_std_walked = [], []
    for walked in range(0, CAP + 1):
        rewards = survived(CAP) if walked == CAP else died(walked)
        g = m.returns_to_go(m.thresh_rewards(rewards, CAP)["rewards"])
        norm = m.normalise_returns(g)
        (zero_std_walked if float(norm["std"]) < 1e-8 else nonzero_std_walked).append(
            walked)
    check("std.zero_iff_walked_lt_300",
          zero_std_walked == list(range(0, 300)),
          {"n_zero": len(zero_std_walked), "first": zero_std_walked[:3],
           "last": zero_std_walked[-3:] if zero_std_walked else None})
    check("std.nonzero_iff_walked_ge_300",
          nonzero_std_walked == list(range(300, CAP + 1)),
          {"n_nonzero": len(nonzero_std_walked),
           "first": nonzero_std_walked[:3],
           "last": nonzero_std_walked[-3:] if nonzero_std_walked else None})

    # ---- 4. the degenerate fallback is §1's formula ---------------------
    g0 = m.returns_to_go(m.thresh_rewards(died(100), CAP)["rewards"])
    for b in (0.5, 0.01, 0.98, 0.0, 1.0):
        got = m.normalise_returns_ema(g0, b)["normed"]
        denom = b * (1.0 - b) + 1e-8
        want = [(0.0 - b) / denom] * len(g0)
        check(f"ema.b{b}.formula", all(close(a, w, 1e-9)
                                       for a, w in zip(got, want)),
              {"got0": got[0], "want0": want[0], "denominator": denom})
    # b = 1.0 makes the denominator 1e-8: a 0/1-valued G then gives -1e8, which is
    # why §1 reuses the same eps rather than b(1-b) alone.
    check("ema.b1.is_finite",
          all(math.isfinite(x) for x in m.normalise_returns_ema(g0, 1.0)["normed"]),
          {"gnorm_abs": abs(m.normalise_returns_ema(g0, 1.0)["normed"][0])})

    # ---- 5. fail-closed guards -----------------------------------------
    for bad_cap in (300, 599, 0):
        try:
            m.thresh_rewards(survived(bad_cap) if bad_cap else [0.0], bad_cap)
            check(f"guard.decisions{bad_cap}", False, "no error raised")
        except m.ForkError as exc:
            check(f"guard.decisions{bad_cap}", True, str(exc)[:160])
    try:
        m.thresh_rewards([], CAP)
        check("guard.empty", False, "no error raised")
    except m.ForkError as exc:
        check("guard.empty", True, str(exc)[:160])
    try:
        # a list that ends in 1.0 but is shorter than the cap: it claims a survivor
        # that did not walk the full budget — not a shape `run_episode` can emit.
        m.thresh_rewards([1.0] * 10, CAP)
        check("guard.shape", False, "no error raised")
    except m.ForkError as exc:
        check("guard.shape", True, str(exc)[:200])
    try:
        # more walked decisions than the cap allows
        m.thresh_rewards([1.0] * (CAP + 1), CAP)
        check("guard.over_cap", False, "no error raised")
    except m.ForkError as exc:
        check("guard.over_cap", True, str(exc)[:200])

    # ---- 6. learner wiring ---------------------------------------------
    check("learners.tuple", m.LEARNERS == ("frozen", "repair", "terminal", "thresh"),
          {"LEARNERS": list(m.LEARNERS)})
    cfg = m.learner_config("thresh")
    check("config.thresh_present", cfg is not None, None)
    check("config.marks", cfg["reward_marks"] == [300, 600],
          {"marks": cfg["reward_marks"]})
    check("config.no_ema_reward_baseline", cfg["ema_baseline"] is None, None)
    check("config.entropy_beta", cfg["entropy_beta"] == 0.01,
          {"beta": cfg["entropy_beta"]})
    check("config.optimizer",
          cfg["optimizer"] == {"name": "Adam", "lr": 0.003, "clip_grad_norm": 1.0},
          cfg["optimizer"])
    check("config.gamma", cfg["gamma"] == 0.99, {"gamma": cfg["gamma"]})
    check("config.frozen_unchanged", m.learner_config("frozen") is None, None)
    check("config.repair_unchanged",
          m.learner_config("repair")["prereg"].endswith("REPAIR_001.md §2"),
          m.learner_config("repair")["prereg"])
    check("config.terminal_unchanged",
          m.learner_config("terminal")["prereg"].endswith("TERM_001.md §2"),
          m.learner_config("terminal")["prereg"])

    failed = [row for row in checks if not row["ok"]]
    payload = {"schema": "v550-thresh-selfcheck/1",
               "module": str(REPO / "tools" / "rl" / "v432_fork_arm.py"),
               "checks": checks, "n_checks": len(checks),
               "n_passed": len(checks) - len(failed), "n_failed": len(failed),
               "failed": failed,
               "verdict": "PASS" if not failed else "FAIL"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"{payload['n_passed']}/{payload['n_checks']} checks passed "
          f"({payload['n_failed']} failed) -> {payload['verdict']}  {OUT}")
    for row in failed:
        print(f"  FAIL {row['check']}: {row['detail']}")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
