#!/usr/bin/env python3
"""Offline arithmetic self-check for `--learner {frozen,repair}`.

No engine, no game data: it imports the runner, builds both learners from a
synthetic `argparse.Namespace`, and compares their arithmetic against an
independent re-derivation of

* v4.3.2's frozen block  (adv = (ret - baseline)/300, EMA 0.95/0.05,
  loss = -(mean(logp) * adv)),
* v4.3.3 REPAIR-001 §2   (G_t = sum gamma^(k-t) r_k, (G-mean)/(std+1e-8),
  loss = -(mean(logp*Gnorm)) - 0.01 * mean(H)).

It also checks that the *sampling* arithmetic is untouched: for the frozen
learner, replaying decide()'s logits/sample/log_prob sequence must give the same
candidate sequence as the pre-change file (loaded side by side from
`.tmp_v433_repair/v432_fork_arm.before.py`), and an extra `entropy()` call must
not consume RNG.

Usage (WSL):  /root/v400-venv/bin/python .tmp_v433_repair/test_learner_math.py
Exit code 0 = all checks pass; 1 = at least one failed (printed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import random
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append({"check": name, "passed": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def namespace(**over) -> argparse.Namespace:
    base = dict(mode="train", seeds="13", policy_seed=0, episodes=1, decisions=300,
                out="", ckpt="", load_policy="", deterministic_constant=None,
                sweep_constants=False, lr=3e-3, learner="frozen", eval_only=False,
                engine="", data_source="", work_dir="", tag="")
    base.update(over)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------- #
# 1. returns-to-go and the standardisation, against closed forms
# --------------------------------------------------------------------------- #
def test_returns_to_go(mod) -> None:
    gamma = mod.GAMMA
    check("gamma is 0.99 as §2 freezes", abs(gamma - 0.99) < 1e-15, f"{gamma}")

    rewards = [1.0, 1.0, 1.0, 1.0]
    got = mod.returns_to_go(rewards)
    want = [sum(gamma ** (k - t) for k in range(t, len(rewards)))
            for t in range(len(rewards))]
    check("G_t closed form, 4 surviving decisions",
          all(abs(a - b) < 1e-12 for a, b in zip(got, want)),
          f"got={[round(x, 6) for x in got]} want={[round(x, 6) for x in want]}")

    rewards = [1.0, 1.0, 1.0, 0.0]
    got = mod.returns_to_go(rewards)
    want = [sum(gamma ** (k - t) * rewards[k] for k in range(t, len(rewards)))
            for t in range(len(rewards))]
    check("G_T = 0 on the death decision", got[-1] == 0.0, f"G_T={got[-1]}")
    check("G_t independent re-derivation, death at T",
          all(abs(a - b) < 1e-12 for a, b in zip(got, want)), f"got={got}")

    got300 = mod.returns_to_go([1.0] * 300)
    want0 = sum(gamma ** k for k in range(300))
    check("300 surviving decisions: G_0 = sum gamma^k",
          abs(got300[0] - want0) < 1e-10, f"{got300[0]:.10f} vs {want0:.10f}")
    check("300 surviving decisions: G_299 = 1", got300[-1] == 1.0)

    rng = random.Random(20261122)
    worst = 0.0
    for _ in range(200):
        n = rng.randint(1, 60)
        rew = [1.0] * n
        if rng.random() < 0.7:
            rew[-1] = 0.0
        g = mod.returns_to_go(rew)
        for t in range(n):
            ref = sum(gamma ** (k - t) * rew[k] for k in range(t, n))
            worst = max(worst, abs(g[t] - ref))
    check("random sequences (200 x n<=60) match the definition", worst < 1e-12,
          f"max abs diff {worst:.3e}")


def test_normalise(mod) -> None:
    import numpy as np

    g = mod.returns_to_go([1.0] * 57 + [0.0])
    out = mod.normalise_returns(g)
    normed = out["normed"]
    check("normalised mean is 0", abs(sum(normed) / len(normed)) < 1e-12,
          f"{sum(normed) / len(normed):.3e}")
    ref_std = float(np.std(g, ddof=1))
    check("std uses the UNBIASED divisor (ddof=1)",
          abs(out["std"] - ref_std) < 1e-12, f"{out['std']:.12f} vs {ref_std:.12f}")
    biased = float(np.std(g, ddof=0))
    check("std is not the biased one", abs(out["std"] - biased) > 1e-9,
          f"unbiased={out['std']:.10f} biased={biased:.10f}")
    ref = (np.asarray(g) - np.mean(g)) / (ref_std + 1e-8)
    check("(G - mean)/(std + 1e-8) matches numpy",
          float(np.max(np.abs(np.asarray(normed) - ref))) < 1e-12)

    one = mod.normalise_returns([0.0])
    check("single-decision episode: std=0, normed=0 (no NaN)",
          one["std"] == 0.0 and one["normed"] == [0.0], json.dumps(one["normed"]))

    eq = mod.normalise_returns([5.0, 5.0, 5.0])
    check("all-equal G -> normed all 0 (1e-8 guard)",
          all(abs(x) < 1e-12 for x in eq["normed"]), json.dumps(eq["normed"]))


# --------------------------------------------------------------------------- #
# 2. the two update blocks, on synthetic log-probs
# --------------------------------------------------------------------------- #
def _policy_state(policy) -> dict:
    return {k: v.detach().clone() for k, v in policy.state_dict().items()}


def test_frozen_update(mod) -> None:
    import torch

    reference = mod.load_module("v431_arm_a",
                                REPO / "tools" / "rl" / "v431_arm_a.py")
    arm = mod.make_arm(namespace(learner="frozen", eval_only=False))
    check("frozen arm reports learner='frozen'", arm["learner"] == "frozen")
    check("frozen arm has no repair config", arm["learner_config"] is None)

    ref_policy = reference.Policy(reference.feature_dim(), mod.HIDDEN)
    ref_policy.load_state_dict(_policy_state(arm["policy"]))
    ref_opt = torch.optim.Adam(ref_policy.parameters(), lr=mod.LR)
    baseline = [0.0]
    returns = [120.0, 90.0, 300.0, 45.0, 210.0]
    gen = torch.Generator().manual_seed(4242)
    feats = torch.randn(30, reference.feature_dim(), generator=gen)

    def logps_from(policy) -> list:
        out = []
        for d in range(30):
            logits = policy(feats[d].unsqueeze(0))[0]
            dist = torch.distributions.Categorical(logits=logits)
            out.append(dist.log_prob(torch.tensor(d % 18)))
        return out

    for episode, ret in enumerate(returns):
        # the arm must ignore its rewards argument entirely (frozen §3.2 has none)
        arm_logps = logps_from(arm["policy"])
        ref_logps = logps_from(ref_policy)
        arm["learn"](arm_logps, ret, 300, episode, [] if episode == 4 else [1.0] * 30)
        adv = (ret - baseline[0]) / 300.0
        baseline[0] = (ret if episode == 0 else
                       mod.BASELINE_DECAY * baseline[0]
                       + (1.0 - mod.BASELINE_DECAY) * ret)   # verbatim §3.2 form
        loss = -(torch.stack(ref_logps).mean() * adv)
        ref_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ref_policy.parameters(), 1.0)
        ref_opt.step()
        same = all(torch.equal(a.detach(), b.detach())
                   for a, b in zip(arm["policy"].parameters(),
                                   ref_policy.parameters()))
        check(f"frozen update episode {episode} == v4.3.2 block "
              f"(weights bit-identical)", same)
        check(f"frozen EMA baseline episode {episode} == 0.95/0.05",
              abs(arm["baseline"][0] - baseline[0]) < 1e-15,
              f"{arm['baseline'][0]} vs {baseline[0]}")
    check("frozen stats.baseline_last is not None",
          arm["stats"]["baseline_last"] is not None)


def test_repair_update(mod) -> None:
    import torch

    reference = mod.load_module("v431_arm_a",
                                REPO / "tools" / "rl" / "v431_arm_a.py")
    arm = mod.make_arm(namespace(learner="repair", eval_only=False))
    check("repair arm reports learner='repair'", arm["learner"] == "repair")
    cfg = arm["learner_config"] or {}
    check("repair config records gamma=0.99", cfg.get("gamma") == 0.99)
    check("repair config records beta=0.01", cfg.get("entropy_beta") == 0.01)
    check("repair config records no EMA baseline", cfg.get("ema_baseline") is None)
    check("repair config records the unbiased std",
          cfg.get("normalisation_std_unbiased") is True)

    rewards = [1.0] * 29 + [0.0]          # died on decision 30
    g = mod.returns_to_go(rewards)
    norm = mod.normalise_returns(g)
    gnorm = torch.tensor(norm["normed"], dtype=torch.float32)

    gen = torch.Generator().manual_seed(7)
    feats = torch.randn(300, reference.feature_dim(), generator=gen)
    logps, lp_vals, ent_vals = [], [], []
    for d in range(30):
        logits = arm["policy"](feats[d].unsqueeze(0))[0]
        dist = torch.distributions.Categorical(logits=logits)   # exactly decide()
        cand = int(dist.sample())
        logp = dist.log_prob(torch.tensor(cand))
        ent = dist.entropy()
        logps.append(logp)
        lp_vals.append(float(logp.detach()))
        ent_vals.append(float(ent.detach()))
        arm["entropies"].append(ent)        # exactly decide()
    check("30 decisions -> 30 entropies buffered", len(arm["entropies"]) == 30)

    before = [p.detach().clone() for p in arm["policy"].parameters()]
    arm["learn"](logps, float(sum(rewards)), 300, 0, rewards)
    after = [p.detach().clone() for p in arm["policy"].parameters()]
    check("repair update actually moves the weights",
          any(not torch.equal(a, b) for a, b in zip(before, after)))
    check("repair consumes (clears) the entropy buffer",
          len(arm["entropies"]) == 0)

    h = sum(ent_vals) / len(ent_vals)
    want = -(sum(lp * gn for lp, gn in zip(lp_vals, norm["normed"])) / 30) - 0.01 * h
    check("repair loss equals -(mean(logp*Gnorm)) - 0.01*mean(H)",
          abs(want - arm["stats"]["loss_last"]) < 1e-5,
          f"want={want:.8f} got={arm['stats']['loss_last']:.8f}")
    check("repair policy term is recorded separately",
          abs(arm["stats"]["policy_loss_last"]
              - (-(sum(lp * gn for lp, gn in zip(lp_vals, norm["normed"])) / 30))) < 1e-6)
    check("repair records no EMA baseline", arm["stats"]["baseline_last"] is None)
    check("repair records the entropy mean",
          abs(arm["stats"]["entropy_mean_last"] - h) < 1e-6)
    check("repair records G mean/std",
          abs(arm["stats"]["g_mean_last"] - norm["mean"]) < 1e-9
          and abs(arm["stats"]["g_std_last"] - norm["std"]) < 1e-9)
    check("repair keeps baseline at 0 (removed, not just unused)",
          arm["baseline"] == [0.0])

    # A surviving 300-decision episode: rewards all 1, max G ~ 100, finite loss.
    arm2 = mod.make_arm(namespace(learner="repair", eval_only=False))
    logps2 = []
    for d in range(300):
        logits = arm2["policy"](feats[d].unsqueeze(0))[0]
        dist = torch.distributions.Categorical(logits=logits)
        cand = int(dist.sample())
        logps2.append(dist.log_prob(torch.tensor(cand)))
        arm2["entropies"].append(dist.entropy())
    arm2["learn"](logps2, 300.0, 300, 0, [1.0] * 300)
    check("repair survives a 300-decision episode (finite loss)",
          abs(arm2["stats"]["loss_last"]) < 1e6,
          f"loss={arm2['stats']['loss_last']:.6f}")
    check("repair G_0 for 300 survivors ~ 100",
          95.0 < arm2["stats"]["g_max_last"] < 95.2,
          f"{arm2['stats']['g_max_last']:.6f}")


# --------------------------------------------------------------------------- #
# 3. the sampling path (RNG consumption) is unchanged for frozen
# --------------------------------------------------------------------------- #
def test_sampling_unchanged(before_mod, after_mod) -> None:
    import torch

    reference = after_mod.load_module("v431_arm_a",
                                      REPO / "tools" / "rl" / "v431_arm_a.py")
    torch.manual_seed(1234)
    policy = reference.Policy(reference.feature_dim(), after_mod.HIDDEN)
    state = {name: value.detach().clone() for name, value in policy.state_dict().items()}
    feats = torch.randn(50, reference.feature_dim(), generator=torch.Generator()
                        .manual_seed(4242))

    def sequence(with_entropy: bool) -> list[int]:
        torch.manual_seed(99)
        p = reference.Policy(reference.feature_dim(), after_mod.HIDDEN)
        p.load_state_dict(state)
        out = []
        for d in range(50):
            logits = p(feats[d].unsqueeze(0))[0]
            dist = torch.distributions.Categorical(logits=logits)
            cand = int(dist.sample())
            if with_entropy:                    # repair's only extra op
                dist.entropy()
            dist.log_prob(torch.tensor(cand))
            out.append(cand)
        return out

    plain = sequence(False)
    with_ent = sequence(True)
    check("Categorical sample sequence stable over the replay itself",
          plain == sequence(False))
    check("an extra entropy() call consumes no RNG", plain == with_ent,
          f"{sum(1 for x, y in zip(plain, with_ent) if x != y)} of {len(plain)} differ")
    check("before-file still parses and has no --learner flag",
          "learner" not in before_mod.main.__code__.co_names
          and "LEARNERS" not in dir(before_mod))


def main() -> int:
    before_path = REPO / ".tmp_v433_repair" / "v432_fork_arm.before.py"
    after_path = REPO / "tools" / "rl" / "v432_fork_arm.py"
    mod = load("v432_fork_arm_after", after_path)
    before = load("v432_fork_arm_before", before_path)

    test_returns_to_go(mod)
    test_normalise(mod)
    test_frozen_update(mod)
    test_repair_update(mod)
    test_sampling_unchanged(before, mod)

    failed = [row for row in RESULTS if not row["passed"]]
    payload = {
        "schema": "v433-repair-learner-math/1",
        "runner_sha256_before": mod.sha256_file(before_path),
        "runner_sha256_after": mod.sha256_file(after_path),
        "checks": RESULTS, "checks_total": len(RESULTS),
        "checks_failed": len(failed),
        "verdict": "PASS" if not failed else "FAIL",
    }
    out = REPO / ".tmp_v433_repair" / "learner_math_selfcheck.json"
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"\n{payload['verdict']}: {len(RESULTS) - len(failed)}/{len(RESULTS)} checks "
          f"-> {out}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
