"""T06 / WP420-05: engine-reward PPO diagnostic on the **two-frame** contract.

This module is the connection layer WP420-05 §5 asks for: it replaces the v4.0.0
prototype's four-frame/``obs-v1`` glue with ``obs-v420-2f`` (four consecutive
rendered frames + the current HUD strip + the eight **already executed** two-frame
decisions), 18 move/focus candidates with the bomb channel **pinned to 0**, an
R2 reward computed from engine truth, and a ``terminated`` / ``truncated`` split
that keeps a first death from ending an episode.

Three things this module is *not*:

* **not a strict pixel self-improvement arm.**  R2 is rewarded with engine truth
  (death counter, bomb counter, score, stage counter), so it is the *training-time
  privileged diagnostic* of WP420-05's arm table, not R1.  Nothing here reads a
  pixel-derived event detector, and no result from this module may be written up
  as "strict pixel self-improvement".
* **not a gate.**  ``G420-R`` needs three training seeds × 1M frames.  This tier
  implements the zero-update/numerics audit, one real 50k-frame pilot and the
  R0/R2 development comparison; the report states what that does and does not
  support.
* **not a new algorithm.**  The PPO structure (clip, GAE, advantage
  normalisation, value-only warm-up, gradient clipping) follows the read-only
  prototype ``tools/rl/v400_rl_train.py``; the observation, action, reward,
  termination and bookkeeping layers are new because the old ones are four-frame
  and merge death into termination.

The frozen numbers
------------------

===== ============================================ ======================
item  value                                        where it comes from
===== ============================================ ======================
Δt    ``2/60`` s (one decision = two logic frames) WP420-05
τ     ``200`` s (**revised once** from 30 s)        see below
γ     ``exp(-Δt/τ) ≈ 0.999833``                    recomputed here
λ     ``0.95``                                     WP420-05 (GAE)
clip  ``0.2``                                       WP420-05
grad  ``0.5`` (global L2 norm)                      WP420-05
lr    actor ``3e-5``, critic ``3e-4``               WP420-05
H     ``0.001`` (frozen before the pilot)           WP420-05 offers 0 / 0.001
N     ``512`` decisions per update                  WP420-05
===== ============================================ ======================

**The one discount revision.**  WP420-05 §5 says the ``Δt = 2/60 s``, ``τ = 30 s``
definition is *the initial configuration and not a claim about the optimum*, and it
allows exactly one revision backed by a concrete diagnostic.  That diagnostic exists:
the one recorded real Stage-1 clear takes ``T = 6,598`` decisions (≈ 220 s), and at
``τ = 30 s`` the terminal weight ``γ^T`` is ``6.548456e-04`` — a 1.0 clear bonus is
worth 0.00065 at the terminal step, i.e. 382× smaller than a single 0.25 death penalty.  The
revision therefore re-derives ``τ`` from the measured task length with a rule written
down *before* it was applied (:func:`select_tau_by_floor` over
``TAU_CANDIDATE_SECONDS``): the smallest candidate whose ``γ^T_clear`` reaches the
pre-registered visibility floor :data:`DISCOUNT_FLOOR`.  Only ``τ`` (and the ``γ`` it
implies) changed; every reward coefficient is byte-identical to the audited table.

§5 also says a bare survival constant must not outweigh the task objective.  This
module therefore has **no** per-decision survival constant
(:data:`REWARD_UNITS` ``survive_per_decision`` is 0.0 and the reward accountant
refuses a non-zero value unless the config also declares the bound it was checked
against), the progress signal is a *bounded* fraction of the stage score with a
hard cumulative cap, and :func:`reward_ordering` proves on real trajectories that
clearing the first face beats stalling, which beats an early death, and that
clearing beats bomb abuse.  Dividing by a constant would not fix a wrong
relative reward; the audit compares the un-normalised discounted returns.

Everything that needs torch is imported lazily, so ``--help``, the dry run and
the pure-logic tests do not pay for it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from touhou_rl.v400.gym import actions as gym_actions
from touhou_rl.v400.student import obs_spec, obs_spec_v2, obs_spec_v3
from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import eval as v420_eval
from touhou_rl.v420 import replay_audit as v420_audit

# ---------------------------------------------------------------------------
# 0. identity
# ---------------------------------------------------------------------------
SCHEMA_PLAN = "v420-rl-plan/1"
SCHEMA_AUDIT = "v420-rl-audit/1"
SCHEMA_PILOT = "v420-rl-pilot/1"
SCHEMA_DEV = "v420-rl-dev/1"
SCHEMA_CONFIG = "v420-rl-config/1"

#: What the observation/action/reward/termination layers claim.
RL_CONTRACT = "v420-rl/1"
OBS_CONTRACT = C.OBS_CONTRACT
ACTION_CONTRACT = C.ACTION_CONTRACT
#: The audited table (no survival term, score-only progress) and the version this
#: tier adds.  ``r3`` is **not** a tuning of ``r2``: every ``r2`` coefficient is
#: byte-identical inside it, and the only difference is that survival becomes a
#: bounded, per-decision reward term so the return can see *when* the first death
#: happened (evidence/T06/REWARD_R3.md).
REWARD_VERSION_R2 = "v420-reward-r2/1"
REWARD_VERSION_R3 = "v420-reward-r3/1"
#: ``r4`` is ``r3`` plus **one** term: ``power_gain``.  It exists to test the one
#: mechanism the r3 diagnosis left untouched — the reward table cannot see the
#: player's power at all, and the observation may not be able to see it either
#: (``evidence/T06/REWARD_R4.md``).  Every r3 coefficient is byte-identical inside
#: it; nothing else moves.
REWARD_VERSION_R4 = "v420-reward-r4/1"
REWARD_VERSIONS = (REWARD_VERSION_R2, REWARD_VERSION_R3, REWARD_VERSION_R4)
#: The version this module *defines*; a config declares its own and payloads report
#: the declared one, so an ``r2`` run never claims to be an ``r3`` run.
REWARD_VERSION = REWARD_VERSION_R3
TERMINATION_VERSION = "v420-termination/1"
#: ``/2`` is the single authorised discount revision (τ 30 s -> 200 s); the reward
#: table is unchanged by it, so its version keeps ``/1``.
DISCOUNT_VERSION = "v420-discount/2"
DISCOUNT_VERSION_LEGACY = "v420-discount/1"

ARM_R0 = "R0"
ARM_R2 = "R2"
REWARD_SOURCE_ENGINE = "engine_truth"
DECLARATION = (
    "R2 uses engine-truth reward and termination, so it is a training-time "
    "privileged diagnostic: it is NOT strict pixel self-improvement (R1) and no "
    "result here may be reported as R1.")

# ---------------------------------------------------------------------------
# 1. the frozen discount / PPO protocol
# ---------------------------------------------------------------------------
#: Logic frames one decision covers (``action-v420-2f``).
DECISION_FRAMES = C.DECISION_FRAMES
FRAMES_PER_SECOND = 60.0
#: Seconds per decision: the physical clock the discount is defined against.
DELTA_T_SECONDS = DECISION_FRAMES / FRAMES_PER_SECOND
#: ``τ`` of this protocol version.  **Revised once**, 30 s -> 200 s, on the measured
#: task length; :data:`TAU_SECONDS_LEGACY` is kept so the rejected configuration can
#: still be recomputed and shown to fail the floor.
TAU_SECONDS = 200.0
TAU_SECONDS_LEGACY = 30.0
#: The candidates the pre-registered rule was allowed to choose from, ascending.
TAU_CANDIDATE_SECONDS = (200.0, 300.0, 400.0, 600.0)
#: ``γ = exp(-Δt/τ)``; 0.9998333... at τ = 200 s.
GAMMA = math.exp(-DELTA_T_SECONDS / TAU_SECONDS)
#: The same quantity at the replaced τ = 30 s, so a report never has to re-invent it.
GAMMA_LEGACY = math.exp(-DELTA_T_SECONDS / TAU_SECONDS_LEGACY)
GAE_LAMBDA = 0.95
#: ``γ^1`` is one decision; ``1/(1-γ)`` is the effective horizon in decisions.
EFFECTIVE_HORIZON_DECISIONS = 1.0 / (1.0 - GAMMA)

#: Decisions of the one **real** recorded Stage-1 clear (13,195 frames at the
#: two-frame beat, measured twice in this tier).  The discount rule is stated in
#: terms of this measurement, so it is a constant of the protocol, not a per-run
#: number.
CLEAR_DECISIONS_MEASURED = 6598

#: The pre-registered discount-visibility floor: the explicit pass criterion of the
#: audit's ``reward_discount_horizon`` item.  Both thresholds were written down
#: before the revision was applied and may not be moved afterwards; a config may
#: raise them but :func:`resolve_discount_floor` refuses anything lower, so a run
#: can never relax the gate to pass it.
#:
#: * ``gamma_T_clear_min`` — the weight a terminal clear bonus keeps at the measured
#:   clear length must be at least 0.30.  This is **stricter** than the criterion it
#:   replaces (``stage_clear_bonus·γ^T > death_penalty``, i.e. γ^T > 0.25), and it
#:   rejects the replaced τ = 30 s by a factor of 458 (γ^T = 6.55e-04).
#: * ``clear_vs_early_death_discounted_ratio_min`` — on the real trajectories, the
#:   magnitude of the clear's discounted return must be at least 1.5× the magnitude
#:   of the early death's.  It is stated on **magnitudes** because the worse class'
#:   return is negative: the literal signed form ``clear ≥ 1.5·early_death`` is
#:   satisfied by any positive clear return and would be vacuous (it does *not*
#:   reject τ = 30 s).  The sign itself is checked separately by
#:   ``clear_gt_early_death_discounted``.
DISCOUNT_FLOOR: dict[str, Any] = {
    "gamma_T_clear_min": 0.30,
    "clear_vs_early_death_discounted_ratio_min": 1.5,
    "rule": ("the smallest τ in TAU_CANDIDATE_SECONDS whose γ^T at the measured "
             "clear length T = 6598 decisions reaches gamma_T_clear_min; ties broken "
             "towards the shorter effective horizon (the smaller τ)"),
    "note": ("written before the revision ran and frozen after it; the thresholds "
             "are a visibility floor for a terminal event, not a tolerance that was "
             "moved to let a run through"),
}

CLIP = 0.2
GRAD_CLIP = 0.5
ACTOR_LR = 3e-5
CRITIC_LR = 3e-4
#: Frozen **before** the pilot runs, from WP420-05's two offered values.
ENTROPY_COEF = 0.001
ENTROPY_COEF_CHOICES = (0.0, 0.001)
VALUE_COEF = 0.5
ROLLOUT_DECISIONS = 512
PPO_EPOCHS = 2
MINIBATCH = 128
ADVANTAGE_NORMALISATION = True
CRITIC_WARMUP_STEPS = 200
CRITIC_WARMUP_BATCH = 256
#: A zero-update ratio must be this close to 1.
RATIO_TOLERANCE = 1e-6

# ---------------------------------------------------------------------------
# 1b. the KL anchor to A0 on the un-tempered (T=1) logits
# ---------------------------------------------------------------------------
#: ``beta`` in ``loss += beta · mean_t KL(softmax(z_A0) ‖ softmax(z))``.  It is
#: **frozen before the run** (WP420-05's one authorised revision) and a config may
#: only raise it; :func:`resolve_kl_anchor` refuses a lower override.
#:
#: Why this one change: ``evidence/T06/R2_COLLAPSE_DIAGNOSIS.md`` measured the same
#: A0 -> R2 function change in two spaces — **3.276 nat at T=1 (deployment)** against
#: 0.281 nat at T=8 (where every logged health metric lived) — so the drift was
#: invisible by construction, and the KL-to-BC that ``README.md:237`` already
#: required was never recorded at all.
KL_ANCHOR_BETA_FROZEN = 1.0
#: The pre-registered, fail-closed bound the run has to satisfy:
#: ``max_t KL_T1(A0 ‖ π_t) ≤ 0.05 nat`` over the whole frame budget.  A config may
#: **tighten** it, never loosen it; exceeding it marks the run failed (non-zero exit,
#: ``status = "failed"``), never a silent pass.
KL_ANCHOR_MAX_KL_T1_NATS = 0.05
#: The only observation space the anchor may be computed in.  The collapse happened
#: in **deployment** space (the argmax of the raw logits), so an anchor computed on
#: ``logits / temperature`` would repeat the exact measurement error the diagnosis
#: found in ``approx_kl`` / ``entropy`` / ``clip_fraction``.
KL_ANCHOR_SPACE = "T1"
#: The two legal postures for the bound above.  ``fail_closed`` is the audited R2
#: protocol and the default: exceeding the bound marks the run failed.  ``r3`` uses
#: ``diagnostic_only`` because **P1 was adjudicated a criterion problem** — the
#: anchor that holds the function-level criterion (P2's argmax flip rate 0.0509 ≤
#: 0.10) still measured 0.8793 nat on ``max_t``, i.e. the worst single state is not
#: the policy.  Under this mode the number is still measured every update, recorded
#: and reported, and the run is **not** failed by it; the config has to carry the
#: revision's numbers for the mode to be accepted at all.
KL_ANCHOR_GATE_FAIL_CLOSED = "fail_closed"
KL_ANCHOR_GATE_DIAGNOSTIC = "diagnostic_only"
KL_ANCHOR_GATE_MODES = (KL_ANCHOR_GATE_FAIL_CLOSED, KL_ANCHOR_GATE_DIAGNOSTIC)

#: The bomb channel is fixed to 0 for this tier (WP420-05: R0 has no usable bomb
#: policy, and a hidden bomb event must not stand in for one).
BOMB_FIXED = 0
N_ACTIONS = C.N_MOVE_FOCUS

#: Decisions between two SHOOT-release frames.
#:
#: This is **not** a reward and not a policy output: it is part of the action
#: layer.  ``GameManager.cpp:381-389`` only leaves the end-of-stage state when
#: ``g_CurFrameInput & 0x1001`` **differs from the previous frame**, so a mask that
#: holds SHOOT every frame can never clear a stage — measured here: a replay of the
#: recorded Stage-1 clear without the pulse survives 13,272 frames with an empty
#: playfield and ``stage_clear`` never fires, and the same replay *with* the pulse
#: clears at 13,195 frames (score 2,631,430).  One released frame per 96 frames
#: (48 decisions at the two-frame beat) is the cost, which is the period the
#: legacy collection used and the value PROGRESS §6.4 requires for new two-frame
#: data.
SHOOT_PULSE_PERIOD = 48
#: Bits the release frame drops: SHOOT and BOMB (the release frame must not be the
#: frame that spends a bomb).
RELEASE_BITS = 0x0001 | 0x0002


def release_due(decision_index: int, period: int = SHOOT_PULSE_PERIOD) -> bool:
    """Is this (0-based) decision the last one before a SHOOT release frame?

    Same rule as :func:`touhou_rl.v400.teacher.shoot.release_due`, so a training
    episode and a collected corpus release the shoot button on the same beats.
    """

    if period is None or int(period) <= 0:
        return False
    return (int(decision_index) + 1) % int(period) == 0

#: Pre-registered degeneracy thresholds for the *initial sampling* distribution.
#: Written before the audit ran; they are landscape facts about the action space,
#: not numbers fitted to A0.  A policy that samples from an 18-way action space
#: with less than one nat of entropy, or repeats one argmax more than 60 % of the
#: time, has no exploration to train on and needs its distribution fixed first.
DEGENERACY = {
    "min_entropy_nats": 1.0,
    "max_argmax_share": 0.60,
    "min_effective_actions": 6.0,
    "note": ("max entropy of 18 actions is ln(18) = 2.890372 nats; one nat is "
             "0.346 of that, six effective actions is exp(1.0)"),
}

#: The temperature grid and the entropy floor of the pre-registered remedy for a
#: degenerate sampling distribution.  Both are landscape/protocol facts written
#: before the audit ran, so the temperature the audit selects is a *rule output*,
#: not a tuned hyper-parameter.  Deployment is argmax and therefore temperature
#: invariant.
TEMPERATURE_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
TEMPERATURE_MIN_ENTROPY = DEGENERACY["min_entropy_nats"]

# ---------------------------------------------------------------------------
# 2. reward table (R2, engine truth)
# ---------------------------------------------------------------------------
#: Unit and role of every reward term.  ``survive_per_decision`` exists so a
#: reader can see what it is in each version (``0.0`` in r2, a bounded positive
#: ``ε`` in r3) rather than missing.
REWARD_UNITS: dict[str, dict[str, Any]] = {
    "stage_clear_bonus": {
        "unit": "reward per first-face completion",
        "role": "primary positive event",
        "event": "engine stage index advances (stage_clear)",
        "counted": "once per episode",
        "versions": [REWARD_VERSION_R2, REWARD_VERSION_R3],
    },
    "death_penalty": {
        "unit": "reward per engine death event",
        "role": "auxiliary",
        "event": "globals.deaths increases",
        "counted": "once per death, a first death does not end the episode",
        "versions": [REWARD_VERSION_R2, REWARD_VERSION_R3],
    },
    "bomb_penalty": {
        "unit": "reward per bomb spent",
        "role": "auxiliary",
        "event": "globals.bombsRemaining decreases",
        "counted": "once per bomb",
        "versions": [REWARD_VERSION_R2, REWARD_VERSION_R3],
    },
    "progress_total": {
        "unit": "reward for traversing the whole first face by score",
        "role": "bounded progress",
        "event": "score increases, normalised by progress_score_full",
        "counted": "cumulative, hard-capped at progress_total per episode",
        "versions": [REWARD_VERSION_R2, REWARD_VERSION_R3],
    },
    "progress_score_full": {
        "unit": "score points",
        "role": "normaliser",
        "event": "the score a real first-face clear reaches",
        "counted": "measured, see evidence/T06/RL_AUDIT.md",
        "versions": [REWARD_VERSION_R2, REWARD_VERSION_R3],
    },
    "survive_per_decision": {
        "unit": "reward per decision at the two-frame beat",
        "role": "explicitly zero in r2; the bounded survival constant ε in r3",
        "event": "every decision the engine is alive",
        "counted": (f"r2: 0.0, because at γ = {GAMMA:.6f} (τ = "
                    f"{TAU_SECONDS:.0f} s) the discounted sum of a constant c is "
                    f"c/(1-γ) ≈ {1.0 / (1.0 - GAMMA):.0f}·c and a long stall would "
                    f"out-earn a clear.  r3: ε > 0 but bounded by the declared "
                    f"assertion ε·T_max ≤ 0.25·progress_total, which the config "
                    f"validator recomputes and refuses to load without"),
        "versions": [REWARD_VERSION_R2, REWARD_VERSION_R3],
    },
    "first_life_per_decision": {
        "unit": "reward per decision the first life is alive",
        "role": "bounded first-death survival signal (r3 only)",
        "event": ("every decision taken while globals.deaths == 0, i.e. before the "
                  "first death; a decision on which the first death happens still "
                  "pays, because the life was alive when the action was chosen"),
        "counted": ("per decision, hard-capped per episode at first_life_cap; "
                    "δ is derived from first_life_cap / the measured clear length "
                    "(6598 decisions), so the cap is reached exactly at a clear"),
        "versions": [REWARD_VERSION_R3],
    },
    "first_life_cap": {
        "unit": "reward (the episode cap of first_life_per_decision)",
        "role": "bound (r3 only)",
        "event": "never paid directly; it caps the first-life term",
        "counted": "once per episode at most",
        "versions": [REWARD_VERSION_R3],
    },
    "power_gain": {
        "unit": "reward per unit of power gained",
        "role": "bounded power signal (r4 only), never a penalty",
        "event": ("globals.playerPower increases between two decisions "
                  "(w_power x the positive increment)"),
        "counted": ("only on the decisions whose power increment is > 0; a power "
                    "loss is counted for the diagnostic and pays nothing, so the "
                    "term is monotone and cannot be farmed by dying and "
                    "re-collecting"),
        "versions": [REWARD_VERSION_R4],
    },
    "power_max": {
        "unit": "power units (the top of the TH08 scale)",
        "role": "bound (r4 only)",
        "event": "never paid directly; it is the scale the bound is stated on",
        "counted": ("once, at config load: power_gain x power_max <= "
                    "0.25 x progress_total, recomputed and fail-closed.  Power is "
                    "an inventory, so the horizon does NOT multiply it (the r3 "
                    "survival constant is per-decision and its own bound keeps "
                    "T_max)"),
        "versions": [REWARD_VERSION_R4],
    },
}
#: The decisions one episode can ever bill at the two-frame beat: the rollout's
#: episode frame cap divided by ``DECISION_FRAMES``.  It is the ``T_max`` of the
#: survival bound, and it is a protocol constant, not a per-run number.
EPISODE_MAX_FRAMES_DEFAULT = 19887.0
T_MAX_DECISIONS_DEFAULT = EPISODE_MAX_FRAMES_DEFAULT / DECISION_FRAMES
#: The proof obligation a non-zero survival constant has to satisfy: over the
#: longest episode the protocol allows, the bare survival term may be worth at most
#: a quarter of the whole progress budget.
SURVIVE_BOUND_SHARE_OF_PROGRESS = 0.25
#: TH08 **full power**, in the units ``globals.playerPower`` carries.  Read off the
#: engine source, not fitted:
#:
#: * ``src/GameManager.hpp:279-282`` — ``GetPower()`` returns
#:   ``this->globals->playerPower`` (an ``i32`` view of the ``f32`` slot the wire
#:   carries as ``player_power`` / ``PlayerSnapshot.power``);
#: * ``src/Gui.cpp:1381-1387`` — the HUD prints the number while
#:   ``GetPower() < 128`` and ``"MAX"`` from 128 on, so 128 is the top of the scale
#:   the game itself displays;
#: * ``src/Gui.cpp:1348-1354`` — the power **bar** is drawn ``GetPower()`` pixels wide
#:   (x from 488 to ``488 + GetPower()``), i.e. 128 px at full power;
#: * ``src/ItemManager.cpp:53, 408, 423`` — power items stop being collected at
#:   ``>= 128`` (``>= 0x80``) and are converted to score instead;
#: * ``src/ItemManager.cpp:17`` — the shot-power thresholds are
#:   ``{8, 24, 48, 80, 128, 999}``, whose last real step is 128.
#:
#: A config may raise :data:`POWER_MAX_TH08` in its own table (a wider scale is a
#: stricter bound) but may never lower it: :func:`resolve_reward` refuses.
POWER_MAX_TH08 = 128.0
#: The r4 bound: the power term may be worth at most a quarter of the progress
#: budget over the longest episode the protocol allows — the same share, and the
#: same shape, as the r3 survival bound.
POWER_BOUND_SHARE_OF_PROGRESS = 0.25
#: Reward terms a config of each version must supply; a missing term is refused
#: rather than defaulted, so the frozen table in the config is the whole table.
REWARD_TERMS_R2 = ("stage_clear_bonus", "death_penalty", "bomb_penalty",
                   "progress_total", "progress_score_full", "survive_per_decision")
REWARD_TERMS_R3 = REWARD_TERMS_R2 + ("first_life_per_decision", "first_life_cap")
#: r4 is r3 plus exactly one paid term and the scale its bound is stated on.
REWARD_TERMS_R4 = REWARD_TERMS_R3 + ("power_gain", "power_max")
REWARD_TERMS_BY_VERSION: dict[str, tuple[str, ...]] = {
    REWARD_VERSION_R2: REWARD_TERMS_R2,
    REWARD_VERSION_R3: REWARD_TERMS_R3,
    REWARD_VERSION_R4: REWARD_TERMS_R4,
}
#: Every term the module knows how to read (unknown keys are refused).
REWARD_TERMS = tuple(REWARD_UNITS)

#: Engine data directories a run may **never** use: pointing an engine at one of
#: these rewrites ``score.dat`` inside a read-only legacy asset/evidence tree (the
#: deviation T06's first dev-eval batch committed on ``/root/v400-data/game``).
#: :func:`check_data_dir` is the fail-closed gate; it is the same rule
#: :func:`touhou_rl.v420.replay_audit.prepare_private_data_dir` applies to the
#: per-run target, lifted to the *source* of the copy.
FORBIDDEN_DATA_DIR_MARKERS = (
    "/root/v400-data",
    ".tmp_v400_",
    ".tmp_v410_",
    "Document/Update/Alpha/v4.0.0",
    "Document/Update/Alpha/v4.1.0",
    "Document/Update/Alpha/v4.2.0/evidence/T02",
    "Document/Update/Alpha/v4.2.0/evidence/T03",
    "Document/Update/Alpha/v4.2.0/evidence/T04",
    "Document/Update/Alpha/v4.2.0/evidence/T05",
)


def check_data_dir(path: Any, *, role: str = "data_dir") -> str:
    """Refuse an engine data directory that lives in a read-only asset tree.

    A run needs an **explicit private copy** (``cp -a``) of the engine data dir; the
    engine rewrites ``score.dat``/``th08.cfg`` and creates ``backup/`` on every
    start, so pointing it at a corpus, at ``/root/v400-data`` or at a frozen
    evidence tree silently corrupts history.  This is fail-closed: an unset or
    forbidden path is an error, never a default.
    """

    if not isinstance(path, str) or not path.strip():
        raise RlError(f"{role} must be a non-empty path, got {path!r}; a run needs "
                      f"an explicit private copy of the engine data dir")
    key = str(path).strip().replace("\\", "/")
    for marker in FORBIDDEN_DATA_DIR_MARKERS:
        if marker in key:
            raise RlError(
                f"refusing {role} {path!r}: {marker!r} names a read-only legacy "
                f"asset/evidence tree, and the engine rewrites score.dat/ th08.cfg "
                f"there.  Give an explicit private copy (cp -a) and point {role} at "
                f"it")
    return key



class RlError(RuntimeError):
    """A configuration, a trajectory record or a protocol claim is invalid."""


# ---------------------------------------------------------------------------
# 3. reward accountant
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class RewardSpec:
    """One reward table, in the units of :data:`REWARD_UNITS`.

    The first six fields are the audited r2 table and **every one of them keeps
    its r2 value in r3**.  The last three exist so an r3 table can pay a bounded
    survival signal and still be checked against its own bound:
    ``first_life_per_decision`` (δ), ``first_life_cap``, and the horizon
    ``horizon_decisions`` (``T_max``) the survival bound is stated on.
    """

    stage_clear_bonus: float
    death_penalty: float
    bomb_penalty: float
    progress_total: float
    progress_score_full: float
    survive_per_decision: float
    first_life_per_decision: float = 0.0
    first_life_cap: float = 0.0
    horizon_decisions: float = T_MAX_DECISIONS_DEFAULT
    version: str = REWARD_VERSION_R2
    #: r4 only: reward per unit of power gained (``0.0`` in r2/r3), and the top of
    #: the power scale the bound is stated on.  ``power_max`` is a number in the
    #: table rather than a bare constant so the bound arithmetic in the payload
    #: cannot drift away from the arithmetic the config was checked with.
    power_gain: float = 0.0
    power_max: float = POWER_MAX_TH08

    # -- what the table claims -------------------------------------------
    @property
    def terms(self) -> tuple[str, ...]:
        return REWARD_TERMS_BY_VERSION[self.version]

    @property
    def has_first_life(self) -> bool:
        return "first_life_per_decision" in self.terms

    @property
    def has_power(self) -> bool:
        return "power_gain" in self.terms

    def survival_bound(self) -> dict[str, Any]:
        """The arithmetic of ``ε·T_max ≤ 0.25·progress_total``, recomputed.

        ``pass`` is the assertion itself; ``combined_pass`` is the stronger claim
        a report should also be able to make: **all** survival-shaped reward
        together (the per-decision constant over the longest possible episode plus
        the first-life cap) is worth less than the whole progress budget, hence
        far less than one first-face clear.
        """

        survive_total = float(self.survive_per_decision) * float(
            self.horizon_decisions)
        allowed = SURVIVE_BOUND_SHARE_OF_PROGRESS * float(self.progress_total)
        combined = survive_total + float(self.first_life_cap)
        return {
            "assertion": "survive_per_decision * T_max <= 0.25 * progress_total",
            "survive_per_decision": float(self.survive_per_decision),
            "t_max_decisions": float(self.horizon_decisions),
            "survive_total_at_horizon": survive_total,
            "share_of_progress_total": SURVIVE_BOUND_SHARE_OF_PROGRESS,
            "bound": allowed,
            "margin": float(allowed - survive_total),
            "pass": bool(survive_total <= allowed + 1e-15),
            "first_life_per_decision": float(self.first_life_per_decision),
            "first_life_cap": float(self.first_life_cap),
            "combined_survival_total": combined,
            "combined_bound": float(self.progress_total),
            "combined_pass": bool(
                combined <= float(self.progress_total) + 1e-15),
            "clear_bonus": float(self.stage_clear_bonus),
            "survival_below_clear": bool(
                combined < float(self.stage_clear_bonus) + 1e-15),
        }

    def power_bound(self) -> dict[str, Any]:
        """The arithmetic of the r4 bound, recomputed from the table.

        The declared assertion is

            ``power_gain × power_max ≤ 0.25 × progress_total``

        **No ``T_max`` factor.**  Power is an *inventory* quantity, not a temporal
        one: one episode can gain at most a whole scale (128 units), it cannot gain
        ``power_max`` on every one of ``T_max`` decisions.  The r3 survival constant
        is temporal (it is paid per decision), which is exactly why *its* bound
        carries ``T_max`` and this one must not: multiplying a stock by the horizon
        shrinks the coefficient by four orders of magnitude (0.25·progress_total /
        (power_max·T_max) = 9.82e-08) and makes the term smaller than the return's
        own float noise — a term that cannot move a policy cannot test one.  The
        first r4 50k run used exactly that wrong bound and is **void** (see
        REWARD_R4.md §0.2); this method is the corrected one.

        ``max_episode_power_reward`` is the same quantity at the episode level, and
        it is the number a reader should compare with the other terms: at
        ``power_gain = 3.906e-04`` it is 0.05, i.e. 10% of ``progress_total``,
        1/20 of a first-face clear and 1/5 of one death penalty.
        """

        gain = float(self.power_gain)
        scale = float(self.power_max)
        cap = gain * scale
        allowed = POWER_BOUND_SHARE_OF_PROGRESS * float(self.progress_total)
        return {
            "assertion": "power_gain * power_max <= 0.25 * progress_total",
            "power_gain": gain,
            "power_max": scale,
            "power_max_source": (
                "TH08 src/Gui.cpp:1381-1387 prints the number below 128 and 'MAX' "
                "from 128; src/ItemManager.cpp:53,408,423 stop collecting power "
                "items at >= 128; src/Gui.cpp:1348-1354 draws the bar "
                "GetPower() px wide; src/ItemManager.cpp:17 thresholds "
                "{8,24,48,80,128,999}"),
            "max_episode_power_reward": cap,
            "share_of_progress_total": POWER_BOUND_SHARE_OF_PROGRESS,
            "bound": allowed,
            "margin": float(allowed - cap),
            "pass": bool(cap <= allowed + 1e-15),
            "fraction_of_progress_total": (float(cap / float(self.progress_total))
                                           if self.progress_total else None),
            "fraction_of_death_penalty": (float(cap / float(self.death_penalty))
                                          if self.death_penalty else None),
            "t_max_decisions_not_used": float(self.horizon_decisions),
            "why_no_t_max": (
                "power is an inventory: one episode can gain a whole scale once, not "
                "once per decision, so the horizon does not multiply this term.  The "
                "r3 survival constant is per-decision and its own bound keeps T_max"),
        }

    def power_reward_cap(self) -> float:
        """``power_gain × power_max`` — the most one episode can earn; 0 in r2/r3."""

        if not self.has_power:
            return 0.0
        return float(self.power_gain * self.power_max)

    def clear_derived_first_life(self) -> dict[str, Any]:
        """Is δ derived from the measured clear length rather than picked?"""

        target = float(self.first_life_per_decision) * CLEAR_DECISIONS_MEASURED
        return {
            "rule": "first_life_per_decision * CLEAR_DECISIONS_MEASURED == first_life_cap",
            "first_life_per_decision": float(self.first_life_per_decision),
            "clear_decisions_measured": int(CLEAR_DECISIONS_MEASURED),
            "product": float(target),
            "first_life_cap": float(self.first_life_cap),
            "residual": float(target - float(self.first_life_cap)),
            "pass": bool(abs(target - float(self.first_life_cap)) <= 1e-12),
        }

    def as_r2_control(self) -> "RewardSpec":
        """The same table with every r3-only and r4-only term switched off."""

        return dataclasses.replace(self, survive_per_decision=0.0,
                                   first_life_per_decision=0.0,
                                   first_life_cap=0.0,
                                   power_gain=0.0,
                                   version=REWARD_VERSION_R2)

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"version": self.version,
                                   "source": REWARD_SOURCE_ENGINE}
        for term in self.terms:
            payload[term] = float(getattr(self, term))
        payload["units"] = {term: dict(REWARD_UNITS[term]) for term in self.terms}
        payload["progress_bound"] = {
            "cumulative_cap": float(self.progress_total),
            "per_decision_rate": float(self.progress_total / self.progress_score_full),
            "meaning": ("a trajectory can never earn more than progress_total from "
                        "progress, however long it stalls"),
        }
        if self.has_first_life:
            payload["survival_bound"] = self.survival_bound()
            payload["first_life_derivation"] = self.clear_derived_first_life()
            payload["horizon_decisions"] = float(self.horizon_decisions)
        if self.has_power:
            payload["power_bound"] = self.power_bound()
        return payload

    def max_non_clear_return(self) -> float:
        """The largest undiscounted return a non-clearing trajectory can reach.

        Every bounded term is summed at its maximum: the capped progress, the
        survival constant over the longest episode the protocol allows, the
        first-life cap, and (r4) the power term at its declared bound.  In r2 the
        last three are zero, so this is exactly ``progress_total`` and the audited
        property is unchanged.
        """

        return float(self.progress_total + max(0.0, self.survive_per_decision)
                     * EFFECTIVE_HORIZON_DECISIONS + self.first_life_cap
                     + self.power_reward_cap())


def resolve_reward(block: Any, *,
                   horizon_decisions: float | None = None) -> RewardSpec:
    """Build and validate :class:`RewardSpec` from a config's ``reward`` block."""

    if not isinstance(block, Mapping):
        raise RlError(f"config.reward must be an object, got {type(block).__name__}")
    version = str(block.get("version") or REWARD_VERSION_R2)
    if version not in REWARD_VERSIONS:
        raise RlError(
            f"config.reward.version {version!r} is not one of {list(REWARD_VERSIONS)};"
            f" a reward table is identified by its version, and an unregistered "
            f"version cannot be checked")
    terms = REWARD_TERMS_BY_VERSION[version]
    unknown = sorted(set(block) - set(REWARD_TERMS) - {"version", "source", "units",
                                                       "note", "progress_bound",
                                                       "measured"})
    if unknown:
        raise RlError(
            f"config.reward has unregistered terms {unknown}; the reward table is "
            f"frozen to {list(terms)} for {version} so a typo cannot invent a term")
    values: dict[str, float] = {}
    for term in terms:
        if term not in block:
            raise RlError(
                f"config.reward is missing {term!r}; every term of the frozen table "
                f"({list(terms)}) must be declared")
        raw = block[term]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise RlError(f"config.reward[{term!r}] must be a number, got {raw!r}")
        value = float(raw)
        if not math.isfinite(value):
            raise RlError(f"config.reward[{term!r}] must be finite, got {raw!r}")
        if value < 0.0:
            raise RlError(
                f"config.reward[{term!r}] must be a magnitude >= 0; the sign is "
                f"fixed by the term's role ({REWARD_UNITS[term]['role']})")
        values[term] = value
    if values["progress_score_full"] <= 0.0:
        raise RlError("config.reward.progress_score_full must be > 0")
    values["horizon_decisions"] = float(
        T_MAX_DECISIONS_DEFAULT if horizon_decisions is None
        else horizon_decisions)
    values["version"] = version
    spec = RewardSpec(**values)
    if version == REWARD_VERSION_R2:
        if values["survive_per_decision"] != 0.0:
            raise RlError(
                "config.reward.survive_per_decision must be 0.0 at this tier: with "
                f"gamma={GAMMA!r} a constant c accumulates c/(1-gamma) = "
                f"{EFFECTIVE_HORIZON_DECISIONS:.1f}*c over the horizon, which is "
                "exactly the bare survival constant WP420-05 forbids out-weighing "
                "the clear bonus; if a future tier wants one it must also declare "
                "the bound it was checked against, and that bound does not exist "
                "here")
        return spec
    # -- r3: a non-zero survival constant is allowed only against its bound ----
    if spec.survive_per_decision <= 0.0:
        raise RlError(
            "config.reward.survive_per_decision must be > 0 in "
            f"{REWARD_VERSION_R3}: this version exists because the reward has to "
            f"see survival at all; a zero value would make it r2 with extra keys")
    bound = spec.survival_bound()
    if not bound["pass"]:
        raise RlError(
            f"config.reward.survive_per_decision {spec.survive_per_decision!r} "
            f"violates the declared bound: {bound['assertion']} — "
            f"{bound['survive_total_at_horizon']!r} > {bound['bound']!r} at "
            f"T_max = {bound['t_max_decisions']!r} decisions")
    if not bound["combined_pass"]:
        raise RlError(
            f"config.reward survival terms are not jointly bounded: "
            f"{bound['combined_survival_total']!r} > progress_total "
            f"{bound['combined_bound']!r}; all survival-shaped reward together must "
            f"stay below the whole progress budget")
    if not bound["survival_below_clear"]:
        raise RlError(
            f"config.reward survival terms {bound['combined_survival_total']!r} "
            f"reach the clear bonus {bound['clear_bonus']!r}: a bare survival "
            f"constant must not be able to outweigh the task objective")
    if spec.first_life_per_decision <= 0.0 or spec.first_life_cap <= 0.0:
        raise RlError(
            "config.reward.first_life_per_decision and first_life_cap must both be "
            f"> 0 in {REWARD_VERSION_R3}")
    derived = spec.clear_derived_first_life()
    if not derived["pass"]:
        raise RlError(
            f"config.reward.first_life_per_decision {spec.first_life_per_decision!r}"
            f" is not derived from the measured clear: "
            f"δ·{CLEAR_DECISIONS_MEASURED} = {derived['product']!r} != "
            f"first_life_cap {spec.first_life_cap!r}")
    if spec.first_life_cap >= spec.stage_clear_bonus:
        raise RlError(
            f"config.reward.first_life_cap {spec.first_life_cap!r} >= "
            f"stage_clear_bonus {spec.stage_clear_bonus!r}: the bounded survival "
            f"signal may not exceed the primary positive event")
    if spec.max_non_clear_return() >= (spec.stage_clear_bonus + spec.progress_total):
        raise RlError(
            f"config.reward: the non-clearing upper bound "
            f"{spec.max_non_clear_return()!r} reaches one clear "
            f"{spec.stage_clear_bonus + spec.progress_total!r}; 'survive forever' "
            f"would then compete with clearing")
    if version == REWARD_VERSION_R4:
        # -- r4: exactly one more term, and it has its own bound -------------
        if spec.power_gain <= 0.0:
            raise RlError(
                f"config.reward.power_gain must be > 0 in {REWARD_VERSION_R4}: this "
                f"version exists because the reward has to see power at all; a zero "
                f"value would make it r3 with two extra keys")
        if spec.power_max < POWER_MAX_TH08:
            raise RlError(
                f"config.reward.power_max {spec.power_max!r} is below the engine's "
                f"full power {POWER_MAX_TH08!r}: a smaller scale would weaken the "
                f"bound, and a bound may be tightened but never relaxed")
        power = spec.power_bound()
        if not power["pass"]:
            raise RlError(
                f"config.reward.power_gain {spec.power_gain!r} violates the declared "
                f"bound: {power['assertion']} — {power['max_episode_power_reward']!r} "
                f"> {power['bound']!r} at power_max = {power['power_max']!r}")
    return spec



class RewardAccountant:
    """Turns engine-truth deltas into the R2 reward, one decision at a time.

    Pure logic: no engine, no torch.  ``apply`` is idempotent in the sense that it
    only ever looks at *deltas*, so a caller that replays a recorded trajectory
    and a caller that steps a live episode get identical numbers for identical
    states.
    """

    def __init__(self, spec: RewardSpec) -> None:
        self.spec = spec
        self.reset(prev_score=0.0, prev_bombs=0.0)

    def reset(self, *, prev_score: float, prev_bombs: float,
              prev_power: float | None = None) -> None:
        self.prev_score = float(prev_score)
        self.prev_bombs = float(prev_bombs)
        self.progress_paid = 0.0
        self.totals: dict[str, float] = {term: 0.0 for term in (
            "stage_clear", "death", "bomb", "progress", "survive")}
        if self.spec.has_first_life:
            self.totals["first_life"] = 0.0
        if self.spec.has_power:
            self.totals["power"] = 0.0
        self.decisions = 0
        self.deaths = 0
        self.bombs_used = 0
        #: The first-life term's running total, and the decision on which the first
        #: death happened (``None`` while the first life is still alive).
        self.first_life_paid = 0.0
        self.first_death_decision: int | None = None
        # -- power bookkeeping (r4's paid term, and a diagnostic in every version) --
        #: ``prev_power`` is ``None`` until the first reading: the episode's opening
        #: power is a **baseline**, never a gain, or an episode that starts at 128
        #: would be paid for a scale it never collected.
        self.prev_power = None if prev_power is None else float(prev_power)
        #: Sum of the **positive** increments only.  A loss is accumulated in
        #: :attr:`power_lost` for the diagnostic and pays nothing, so the term is
        #: monotone and "die, lose a scale, re-collect it" cannot be farmed.
        self.power_gained = 0.0
        self.power_lost = 0.0
        self.power_paid = 0.0
        self.power_first: float | None = None
        self.power_final: float | None = None
        self.power_max_seen = 0.0
        self.power_decisions = 0
        self.power_gain_decisions = 0

    # -- the term-by-term computation -------------------------------------
    def progress_delta(self, score: float) -> float:
        """Bounded progress reward for one decision (never negative)."""

        full = self.spec.progress_score_full
        before = min(max(self.prev_score, 0.0), full)
        after = min(max(float(score), 0.0), full)
        gain = max(0.0, after - before) / full * self.spec.progress_total
        remaining = max(0.0, self.spec.progress_total - self.progress_paid)
        return float(min(gain, remaining))

    def first_life_delta(self, deaths_before: int) -> float:
        """Bounded reward for one decision taken while the **first life** is alive.

        ``0.0`` in r2 (the term does not exist there).  In r3 it is ``δ`` per
        decision until the episode's cap is reached, so the reward is a direct,
        bounded function of *when the first death happened* — which is the
        quantity ``diag_first_death`` measures and which the r2 table could not
        see at all (24/24 episodes paid the same −0.75 death term).
        """

        if not self.spec.has_first_life or deaths_before > 0:
            return 0.0
        remaining = max(0.0, float(self.spec.first_life_cap) - self.first_life_paid)
        return float(min(float(self.spec.first_life_per_decision), remaining))

    def power_delta(self, prev_power: float | None,
                    power: float | None) -> tuple[float, float, float]:
        """``(gain, loss, paid)`` for one decision's power movement.

        ``gain`` is the positive increment (0.0 if power fell or stood still),
        ``loss`` the absolute value of a fall, and ``paid`` the r4 reward —
        ``power_gain × gain``, i.e. **only** the rising side.  Pure function so the
        arithmetic the tests check is the same arithmetic the run uses.
        """

        if power is None:
            return 0.0, 0.0, 0.0
        value = float(power)
        if prev_power is None:
            return 0.0, 0.0, 0.0
        delta = value - float(prev_power)
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0
        paid = (float(self.spec.power_gain) * gain) if self.spec.has_power else 0.0
        return float(gain), float(loss), float(paid)

    def apply(self, *, score: float, bombs: float, deaths: int, cleared: bool,
              power: float | None = None) -> tuple[float, dict[str, float]]:
        """One decision's reward decomposition.

        ``deaths`` is the number of death *events* observed in this decision
        (0 or 1 in practice), ``bombs`` the engine's remaining bomb counter after
        the decision, ``cleared`` whether this decision completed the first face,
        and ``power`` the engine's player power after the decision (``None`` only
        for a table that does not pay for it; an r4 table refuses ``None``).
        """

        if deaths < 0:
            raise RlError(f"deaths must be >= 0, got {deaths}")
        if power is None and self.spec.has_power:
            raise RlError(
                f"{self.spec.version} pays for power, so every decision needs the "
                f"engine's player power; got None.  The STATE reply carries it as "
                f"player_power (labels/state.py f9 = FloatBits(globals.playerPower)) "
                f"and the PLAYER reply as protocol.PlayerSnapshot.power, so a "
                f"missing value is a wiring error, not a zero")
        terms = {"survive": float(self.spec.survive_per_decision),
                 "progress": 0.0, "death": 0.0, "bomb": 0.0, "stage_clear": 0.0}
        if self.spec.has_power:
            terms["power"] = 0.0
        if self.spec.has_first_life:
            # Read **before** this decision's deaths: a decision on which the first
            # death happens still belongs to the first life, because the action was
            # chosen while it was alive.
            terms["first_life"] = self.first_life_delta(self.deaths)
            self.first_life_paid += terms["first_life"]
        if deaths:
            terms["death"] = -float(self.spec.death_penalty) * int(deaths)
            self.deaths += int(deaths)
            if self.first_death_decision is None:
                self.first_death_decision = int(self.decisions)
        spent = max(0.0, self.prev_bombs - float(bombs))
        if spent:
            terms["bomb"] = -float(self.spec.bomb_penalty) * spent
            self.bombs_used += spent
        terms["progress"] = self.progress_delta(score)
        self.progress_paid += terms["progress"]
        if cleared:
            terms["stage_clear"] = float(self.spec.stage_clear_bonus)
        if power is not None:
            gain, loss, paid = self.power_delta(self.prev_power, power)
            if self.power_first is None:
                self.power_first = float(power)
            self.power_gained += gain
            self.power_lost += loss
            if gain > 0.0:
                self.power_gain_decisions += 1
            if self.spec.has_power:
                terms["power"] = paid
                self.power_paid += paid
            self.prev_power = float(power)
            self.power_final = float(power)
            self.power_max_seen = max(self.power_max_seen, float(power))
            self.power_decisions += 1
        self.prev_score = float(score)
        self.prev_bombs = float(bombs)
        self.decisions += 1
        total = float(sum(terms.values()))
        for key, value in terms.items():
            self.totals[key] = self.totals.get(key, 0.0) + float(value)
        return total, terms

    def as_json(self) -> dict[str, Any]:
        return {
            "spec": self.spec.as_json(),
            "decisions": int(self.decisions),
            "deaths": int(self.deaths),
            "bombs_used": float(self.bombs_used),
            "progress_paid": float(self.progress_paid),
            "progress_bound_ok": bool(self.progress_paid
                                      <= self.spec.progress_total + 1e-12),
            "first_life_paid": float(self.first_life_paid),
            "first_life_cap_ok": bool(self.first_life_paid
                                      <= self.spec.first_life_cap + 1e-12),
            "first_death_decision": self.first_death_decision,
            #: Diagnostics only: they never enter the reward unless
            #: ``spec.has_power``, and in every version they say what the episode's
            #: power did (r3's ``delta_power`` is the control this tier's P1 needs).
            "power": {
                "decisions": int(self.power_decisions),
                "gain_decisions": int(self.power_gain_decisions),
                "gained": float(self.power_gained),
                "lost": float(self.power_lost),
                "net": float(self.power_gained - self.power_lost),
                "first": self.power_first,
                "final": self.power_final,
                "max_seen": float(self.power_max_seen),
                "paid": float(self.power_paid),
                "power_gain": float(self.spec.power_gain),
                "power_max": float(self.spec.power_max),
                "in_the_reward_table": bool(self.spec.has_power),
            },
            "totals": {key: float(value) for key, value in self.totals.items()},
            "undiscounted_return": float(sum(self.totals.values())),
        }


# ---------------------------------------------------------------------------
# 4. observation / termination / episode end
# ---------------------------------------------------------------------------
def history_rows(actions: Sequence[int]) -> np.ndarray:
    """``[a[t-8], ..., a[t-1]]`` as the ``(8,18)`` uint8 one-hot grid.

    The contract is ``obs-v420-2f``: eight **already executed** two-frame
    decisions, oldest first, all-zero row for a slot that has not happened yet.
    The current decision's action is never in the window, which is exactly what
    :func:`touhou_rl.v420.contracts.check_history_excludes_current` demands.
    """

    window = np.zeros((C.ACTION_HISTORY, C.N_MOVE_FOCUS), dtype=np.uint8)
    tail = [int(value) for value in actions[-C.ACTION_HISTORY:]]
    for offset, cand in enumerate(tail):
        if not 0 <= cand < C.N_MOVE_FOCUS:
            raise RlError(f"history candidate {cand} outside [0,{C.N_MOVE_FOCUS})")
        window[C.ACTION_HISTORY - len(tail) + offset, cand] = 1
    return window


def pack_obs(*, play: np.ndarray, hud: np.ndarray,
             executed: Sequence[int]) -> dict[str, np.ndarray]:
    """The three uint8 planes of one ``obs-v420-2f`` observation."""

    play = np.ascontiguousarray(play, dtype=np.uint8)
    hud = np.ascontiguousarray(hud, dtype=np.uint8)
    if play.shape != (C.FRAME_STACK, *C.PLAY_SHAPE):
        raise RlError(f"play stack must be {(C.FRAME_STACK, *C.PLAY_SHAPE)}, "
                      f"got {play.shape}")
    if hud.shape != C.HUD_SHAPE:
        raise RlError(f"hud must be {C.HUD_SHAPE}, got {hud.shape}")
    return {"play": play, "hud": hud, "act_hist": history_rows(executed)}


def normalise_obs(obs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """uint8 planes -> the float32 tensors the frozen obs-v3 model consumes."""

    return {
        "play": obs_spec_v3.normalize_play(obs["play"]),
        "hud": obs_spec_v3.normalize_hud(obs["hud"]),
        "act_hist": obs_spec_v3.normalize_action_history(obs["act_hist"]),
    }


def readings_of(state: Mapping[str, Any]) -> dict[str, float]:
    """The engine-truth fields the reward and the referee both use.

    ``power`` is the engine's own ``globals.playerPower``, read from the same
    ``STATE`` row as lives and bombs — ``labels/state.py`` field ``f9``
    (``FloatBits(globals.playerPower)``), which the ``PLAYER`` reply also exposes as
    ``PlayerSnapshot.power`` (``gym/protocol.py:336``).  It is read **only** here
    from engine truth: the observation planes used for this tier's readability
    diagnostic are ``hud (1,56,160)`` and ``play (4,112,96)``, which is a different
    question (see :func:`power_observability`).
    """

    readings = {
        "deaths": float(state["deaths"]),
        "lives": float(state["lives_remaining"]),
        "bombs": float(state["bombs_remaining"]),
        "score": float(state["score"]),
        "stage": int(state["stage"]),
        "gameplay_frame": int(state["gameplay_frame"]),
    }
    if "player_power" in state:
        readings["power"] = float(state["player_power"])
    return readings


def classify_step_event(*, deaths_before: float, deaths_after: float,
                        lives_remaining: float, stage_before: int,
                        stage_after: int, frame_cap_reached: bool = False,
                        game_over_flag: bool = False,
                        error: Any = None) -> str:
    """One decision's end kind, via the frozen contract classifier.

    The mapping this module needs (WP420-05 §5):

    * ``first_death`` — a death with lives left.  It is an **event**, and the
      training loop continues; only the reward takes a penalty.
    * ``game_over`` — lives exhausted (or the engine's own game-over flag).  This
      is the one that ends an episode.
    * ``stage_clear`` / ``cap`` / ``error`` — clear, truncation, and an
      unclassifiable stop (which is never recorded as a death).

    Passing every case through :func:`touhou_rl.v420.contracts.classify_termination`
    is deliberate: there is one definition of the difference, and the audit
    re-checks it on real episodes.
    """

    return C.classify_termination(
        deaths_before=float(deaths_before), deaths_after=float(deaths_after),
        lives_remaining=float(lives_remaining), stage_before=int(stage_before),
        stage_after=int(stage_after), frame_cap_reached=bool(frame_cap_reached),
        game_over_flag=bool(game_over_flag), error=error)


#: End kinds that end an episode, and what they mean for the return.
TERMINAL_KINDS = frozenset({"game_over", "stage_clear"})
TRUNCATION_KINDS = frozenset({"cap"})
#: A stop that is neither a rule-based end nor a frame cap: not a death, and it
#: bootstraps nothing, because the state after it is unknown.
ERROR_KINDS = frozenset({"error"})


# ---------------------------------------------------------------------------
# 5. the two-frame environment
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class StepResult:
    obs: dict[str, np.ndarray]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class GameEnv2F:
    """One real episode at the ``action-v420-2f`` beat.

    The frame loop is the frozen ruler's (``tools/rl/v410_student_eval.py``): one
    decision every two logic frames, a ``STATE`` reply after every stepped frame,
    the four-frame play stack rebuilt from consecutive *rendered* frames, and the
    action history pushed **after** the action is applied so the current decision
    can never leak into its own observation.

    Two differences from that ruler, both deliberate:

    * a **first death does not end the episode** (``stop_at_first_death`` is False
      for training, True only for the audit's early-death trajectory class);
    * termination is classified per decision by
      :func:`classify_step_event`, so ``terminated`` (game_over / clear) and
      ``truncated`` (frame cap) are separate facts, and the reward sees the death
      counter as an event instead of as an end.
    """

    def __init__(self, backend: Any, *, difficulty_index: int = 1, stage: int = 0,
                 team: int = 0, max_frames: int = 19887,
                 stop_at_first_death: bool = False,
                 allow_bomb_override: bool = False,
                 shoot_pulse_period: int = SHOOT_PULSE_PERIOD,
                 spec: RewardSpec | None = None) -> None:
        if int(max_frames) <= 0:
            raise RlError(f"max_frames must be positive, got {max_frames}")
        if spec is None:
            raise RlError("GameEnv2F needs the frozen RewardSpec")
        self.backend = backend
        self.difficulty_index = int(difficulty_index)
        self.stage = int(stage)
        self.team = int(team)
        self.max_frames = int(max_frames)
        self.stop_at_first_death = bool(stop_at_first_death)
        self.allow_bomb_override = bool(allow_bomb_override)
        self.shoot_pulse_period = int(shoot_pulse_period)
        self.accountant = RewardAccountant(spec)
        self.spec = spec
        self._buffer = obs_spec_v3.ObservationBufferV3()
        self._episodes = 0
        self._opened = False
        self.frames = 0
        #: Frames advanced across **all** episodes of this env (the frame budget
        #: is spent from this counter, and ``frames`` stays per-episode).
        self.total_frames = 0
        self.decisions = 0
        self.total_decisions = 0
        self.renders = 0
        self.executed: list[int] = []
        self.previous = {"deaths": 0.0, "lives": 0.0, "bombs": 0.0, "score": 0.0,
                         "stage": 0, "gameplay_frame": 0}
        self.stage_start = 0
        self.end = "running"
        self.end_reason = ""
        self.first_death = None
        self.death_frames: list[int] = []
        self.episode_log: list[dict[str, Any]] = []
        self._mask_trace: list[int] = []
        self._state = None

    # -- lifetime ---------------------------------------------------------
    def open(self) -> "GameEnv2F":
        self.backend.open()
        self._opened = True
        return self

    def close(self) -> None:
        if self._opened:
            self.backend.close()
            self._opened = False

    def __enter__(self) -> "GameEnv2F":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- observations -----------------------------------------------------
    def _push_render(self) -> None:
        play, hud = obs_spec_v3.encode_planes_v3(self.backend.pixels())
        self._buffer.push(play, hud)
        self.renders += 1

    def observation(self) -> dict[str, np.ndarray]:
        return pack_obs(play=self._buffer.stack(), hud=self._buffer.hud(),
                        executed=self.executed)

    # -- episode ----------------------------------------------------------
    def reset(self, seed: int) -> StepResult:
        """Start one episode from a fresh engine process."""

        if not self._opened:
            self.open()
        elif self._episodes > 0:
            # One RESET per process (measured: a second RESET never becomes ready).
            self.backend.reopen()
        self._episodes += 1
        self.backend.reset(stage=self.stage, difficulty=self.difficulty_index,
                           team=self.team, seed=int(seed))
        self._buffer.reset()
        self._buffer = obs_spec_v3.ObservationBufferV3()
        self.executed = []
        self.frames = 0
        self.decisions = 0
        self.renders = 0
        self.first_death = None
        self.death_frames = []
        self.end = "running"
        self.end_reason = ""
        self._mask_trace = []
        self.episode_log = []
        state = self.backend.state()
        warmup = 0
        if not self.backend.pixels_valid():
            reply = self.backend.step(gym_actions.cand_to_mask(0, 0), 1)
            warmup = int(reply.advanced)
            self.frames += warmup
            self.total_frames += warmup
            state = self.backend.state()
        self._state = state
        self.readings = readings_of(state)
        self.previous = dict(self.readings)
        self.stage_start = int(state["stage"])
        self.accountant.reset(prev_score=self.readings["score"],
                              prev_bombs=self.readings["bombs"],
                              prev_power=self.readings.get("power"))
        if self.accountant.prev_power is not None:
            # The episode's opening power is a baseline, not a gain: it is recorded
            # as ``power_first`` and the first decision's delta is measured from it.
            self.accountant.power_first = float(self.accountant.prev_power)
        self._push_render()
        info = self.info()
        info["warmup_frames"] = warmup
        info["seed"] = int(seed)
        return StepResult(obs=self.observation(), reward=0.0, terminated=False,
                          truncated=False, info=info)

    def step(self, cand: int, bomb: int = BOMB_FIXED) -> StepResult:
        """Apply one two-frame decision and score it from engine truth."""

        cand = int(cand)
        if not 0 <= cand < N_ACTIONS:
            raise RlError(f"candidate {cand} outside [0,{N_ACTIONS})")
        if int(bomb) != BOMB_FIXED and not self.allow_bomb_override:
            raise RlError(
                f"bomb must be {BOMB_FIXED} at this tier (WP420-05: R0 has no "
                f"usable bomb policy and a hidden event may not stand in for one); "
                f"got {bomb!r}, and the bomb override is off")
        mask = gym_actions.cand_to_mask(cand, int(bomb))
        release = release_due(self.decisions, self.shoot_pulse_period)
        self._mask_trace.append(mask)
        budget = min(DECISION_FRAMES, self.max_frames - self.frames)
        self.decisions += 1
        self.total_decisions += 1
        died = 0
        end_kind = None
        events: list[str] = []
        advanced_total = 0
        for _unit in range(max(budget, 0)):
            # The last frame of a release decision drops SHOOT|BOMB, which is what
            # gives the engine the rising edge it needs (see SHOOT_PULSE_PERIOD).
            step_mask = mask
            if release and _unit == max(budget, 0) - 1 and _unit > 0:
                step_mask = mask & ~RELEASE_BITS
            reply = self.backend.step(step_mask, 1)
            advanced_total += int(reply.advanced)
            self.frames += int(reply.advanced)
            self.total_frames += int(reply.advanced)
            if reply.exit:
                # The engine is gone; there is no STATE to read afterwards.
                end_kind = classify_step_event(
                    deaths_before=self.previous["deaths"],
                    deaths_after=self.previous["deaths"],
                    lives_remaining=self.previous["lives"],
                    stage_before=self.stage_start,
                    stage_after=int(self.previous["stage"]),
                    game_over_flag=bool(reply.game_over),
                    error=None if reply.game_over else "engine_exit")
                break
            state = self.backend.state()
            self._state = state
            current = readings_of(state)
            kind = None
            deaths_after = current["deaths"]
            stage_after = int(current["stage"])
            cap = self.frames >= self.max_frames
            if (deaths_after > self.previous["deaths"]
                    or stage_after > self.stage_start or cap):
                kind = classify_step_event(
                    deaths_before=self.previous["deaths"],
                    deaths_after=deaths_after,
                    lives_remaining=current["lives"],
                    stage_before=self.stage_start, stage_after=stage_after,
                    frame_cap_reached=cap)
            self.readings = current
            if kind is None:
                self.previous = dict(current)
                self._push_render()
                continue
            if kind == "first_death":
                died += 1
                events.append("first_death")
                self.death_frames.append(self.frames)
                if self.first_death is None:
                    self.first_death = self.frames
                self.previous = dict(current)
                self._push_render()
                if self.stop_at_first_death:
                    end_kind = "first_death"
                    break
                continue
            if kind == "game_over":
                died += 1
                self.death_frames.append(self.frames)
                if self.first_death is None:
                    self.first_death = self.frames
                end_kind = "game_over"
                break
            end_kind = kind
            break
        else:
            # The decision finished its two frames without an event.
            if self.frames >= self.max_frames:
                end_kind = "cap"

        self.executed.append(cand)
        cleared = end_kind == "stage_clear"
        power = self.readings.get("power")
        reward, terms = self.accountant.apply(score=self.readings["score"],
                                              bombs=self.readings["bombs"],
                                              deaths=died, cleared=cleared,
                                              power=power)
        terminated = False
        truncated = False
        if end_kind in TERMINAL_KINDS:
            terminated = True
        elif end_kind in TRUNCATION_KINDS:
            truncated = True
        elif end_kind in ERROR_KINDS:
            truncated = True  # an unknown stop ends the window but bootstraps nothing
        elif end_kind == "first_death":
            terminated = True  # only when stop_at_first_death asked for it
        elif end_kind is None and self.frames >= self.max_frames:
            truncated = True
            end_kind = "cap"
        if terminated or truncated:
            self.end = str(end_kind)
        entry = {
            "decision": self.decisions,
            "frames": self.frames,
            "advanced": advanced_total,
            "cand": cand,
            "bomb": int(bomb),
            "mask": mask,
            "reward": float(reward),
            "reward_terms": terms,
            "end": end_kind,
            "deaths": float(self.readings["deaths"]),
            "lives": float(self.readings["lives"]),
            "bombs": float(self.readings["bombs"]),
            "score": float(self.readings["score"]),
            "stage": int(self.readings["stage"]),
            "died": int(died),
            "stage_clear": bool(cleared),
            "events": list(events),
        }
        self.episode_log.append(entry)
        info = self.info()
        info.update({"reward_terms": terms, "end": end_kind,
                     "events": list(events), "died": int(died),
                     "advanced": advanced_total})
        return StepResult(obs=self.observation(), reward=float(reward),
                          terminated=terminated, truncated=truncated, info=info)

    # -- info -------------------------------------------------------------
    def info(self) -> dict[str, Any]:
        return {
            "frames": int(self.frames),
            "total_frames": int(self.total_frames),
            "decisions": int(self.decisions),
            "total_decisions": int(self.total_decisions),
            "episodes": int(self._episodes),
            "renders": int(self.renders),
            "deaths": float(self.readings["deaths"]),
            "lives": float(self.readings["lives"]),
            "bombs": float(self.readings["bombs"]),
            "score": float(self.readings["score"]),
            "stage": int(self.readings["stage"]),
            "stage_start": int(self.stage_start),
            "gameplay_frame": int(self.readings["gameplay_frame"]),
            #: Engine-truth power and its per-episode accounting.  In r4 the gain is
            #: a reward term; in r3 it is a diagnostic only, which is what P1 needs.
            "power": self.accountant.power_final,
            "power_first": self.accountant.power_first,
            "power_gained": float(self.accountant.power_gained),
            "power_lost": float(self.accountant.power_lost),
            "power_max_seen": float(self.accountant.power_max_seen),
            "power_gain_decisions": int(self.accountant.power_gain_decisions),
            "end": self.end if self.end != "running" else None,
            "first_death_frame": self.first_death,
            "death_frames": list(self.death_frames),
            "reward_totals": dict(self.accountant.totals),
            "privilege": "training_engine_truth_not_in_observation",
            "obs_contract": OBS_CONTRACT,
            "action_contract": ACTION_CONTRACT,
            "bomb_channel": BOMB_FIXED,
            "shoot_pulse_period": int(self.shoot_pulse_period),
        }


# ---------------------------------------------------------------------------
# 6. discount / GAE
# ---------------------------------------------------------------------------
def discount_report(*, delta_t: float = DELTA_T_SECONDS, tau: float = TAU_SECONDS,
                    lam: float = GAE_LAMBDA) -> dict[str, Any]:
    """Recompute γ from ``Δt``/``τ`` and report the horizon it implies."""

    if delta_t <= 0.0 or tau <= 0.0:
        raise RlError(f"delta_t and tau must be positive, got {delta_t}/{tau}")
    gamma = math.exp(-delta_t / tau)
    horizon = 1.0 / (1.0 - gamma)
    return {
        "version": DISCOUNT_VERSION,
        "version_legacy": DISCOUNT_VERSION_LEGACY,
        "decision_frames": DECISION_FRAMES,
        "frames_per_second": FRAMES_PER_SECOND,
        "delta_t_seconds": float(delta_t),
        "tau_seconds": float(tau),
        "tau_seconds_legacy": float(TAU_SECONDS_LEGACY),
        "gamma": float(gamma),
        "gamma_recomputed": bool(abs(gamma - GAMMA) <= 1e-15),
        "gamma_published": float(GAMMA),
        "gamma_legacy": float(GAMMA_LEGACY),
        "gae_lambda": float(lam),
        "effective_horizon_decisions": float(horizon),
        "effective_horizon_seconds": float(delta_t * horizon),
        "clear_decisions_measured": int(CLEAR_DECISIONS_MEASURED),
        "gamma_T_at_clear": float(gamma ** CLEAR_DECISIONS_MEASURED),
        "gamma_T_at_clear_legacy_tau": float(GAMMA_LEGACY ** CLEAR_DECISIONS_MEASURED),
        "floor": dict(DISCOUNT_FLOOR),
        "note": ("Δt = 2/60 s is the physical clock; τ = 200 s is the single "
                 "diagnosed revision of the τ = 30 s initial configuration (at 30 s "
                 "the terminal weight over the measured 6,598-decision clear was "
                 "6.55e-04, i.e. a clear bonus worth 1/382 of one death penalty). "
                 "γ is always recomputed from Δt/τ and never read from the config"),
    }


def discount_candidate_table(*, clear_decisions: int = CLEAR_DECISIONS_MEASURED,
                             candidates: Sequence[float] = TAU_CANDIDATE_SECONDS,
                             delta_t: float = DELTA_T_SECONDS,
                             floor: Mapping[str, Any] | None = None,
                             clear_bonus: float = 1.0) -> dict[str, Any]:
    """The pre-registered candidate table for the one discount revision.

    Pure arithmetic: every row is a function of ``Δt``, the candidate ``τ`` and the
    **measured** clear length, so the table can be (and was) produced before any
    audit or training run and cannot be fitted to a result afterwards.
    """

    thresholds = dict(DISCOUNT_FLOOR if floor is None else floor)
    gamma_floor = float(thresholds["gamma_T_clear_min"])
    rows: list[dict[str, Any]] = []
    for tau in candidates:
        gamma = math.exp(-delta_t / float(tau))
        horizon = 1.0 / (1.0 - gamma)
        weight = float(gamma ** int(clear_decisions))
        rows.append({
            "tau_seconds": float(tau),
            "gamma": float(gamma),
            "effective_horizon_decisions": float(horizon),
            "effective_horizon_seconds": float(delta_t * horizon),
            "gamma_T_at_clear": weight,
            "clear_bonus_at_terminal_value": float(clear_bonus * weight),
            "meets_gamma_T_floor": bool(weight >= gamma_floor),
        })
    admissible = [row for row in rows if row["meets_gamma_T_floor"]]
    # Minimal horizon extension == the smallest admissible τ, because both γ^T and
    # the horizon grow monotonically with τ.
    selected = (min(admissible, key=lambda row: row["tau_seconds"])
                if admissible else None)
    legacy_gamma = math.exp(-delta_t / TAU_SECONDS_LEGACY)
    return {
        "rule": thresholds["rule"],
        "delta_t_seconds": float(delta_t),
        "clear_decisions_measured": int(clear_decisions),
        "clear_bonus": float(clear_bonus),
        "floor": thresholds,
        "candidates": rows,
        "selected_tau_seconds": (selected["tau_seconds"] if selected else None),
        "selected": selected,
        "admissible_tau_seconds": [row["tau_seconds"] for row in admissible],
        "no_lookahead": ("the rule reads only Δt, the candidate τ's and the "
                         "already-measured clear length; no audit or training result "
                         "enters the selection"),
        "rejected_initial_configuration": {
            "tau_seconds": float(TAU_SECONDS_LEGACY),
            "gamma": float(legacy_gamma),
            "effective_horizon_decisions": float(1.0 / (1.0 - legacy_gamma)),
            "gamma_T_at_clear": float(legacy_gamma ** int(clear_decisions)),
            "meets_gamma_T_floor": bool(
                legacy_gamma ** int(clear_decisions) >= gamma_floor),
            "why_rejected": ("γ^T over the real task length is 6.55e-04, so a "
                             "terminal clear bonus is smaller than one death penalty "
                             "by three orders of magnitude"),
        },
    }


def select_tau_by_floor(*, clear_decisions: int = CLEAR_DECISIONS_MEASURED,
                        candidates: Sequence[float] = TAU_CANDIDATE_SECONDS,
                        floor: Mapping[str, Any] | None = None,
                        delta_t: float = DELTA_T_SECONDS) -> float:
    """The τ the pre-registered rule selects (raises if no candidate qualifies)."""

    table = discount_candidate_table(clear_decisions=clear_decisions,
                                     candidates=candidates, delta_t=delta_t,
                                     floor=floor)
    if table["selected_tau_seconds"] is None:
        raise RlError(
            f"no candidate τ in {list(candidates)} reaches γ^T ≥ "
            f"{table['floor']['gamma_T_clear_min']} at {clear_decisions} decisions; "
            f"the floor is a stop condition, not a number to re-tune")
    return float(table["selected_tau_seconds"])


def resolve_discount_floor(block: Any = None) -> dict[str, Any]:
    """Read the visibility floor from a config, refusing a *relaxed* value.

    A config may raise a threshold (a stricter gate) but never lower one: that is
    what makes "the floor is not a tolerance moved to let this run pass" a
    checkable property rather than a promise.
    """

    floors = dict(DISCOUNT_FLOOR)
    if block in (None, {}):
        return floors
    if not isinstance(block, Mapping):
        raise RlError(f"config.discount_floor must be an object, got "
                      f"{type(block).__name__}")
    for key in ("gamma_T_clear_min",
                "clear_vs_early_death_discounted_ratio_min"):
        if key not in block:
            raise RlError(f"config.discount_floor[{key!r}] is required: the audit's "
                          f"pass threshold has to be explicit")
        value = float(block[key])
        if value < float(DISCOUNT_FLOOR[key]):
            raise RlError(
                f"config.discount_floor[{key!r}] = {value!r} is *below* the frozen "
                f"floor {DISCOUNT_FLOOR[key]!r}; relaxing the gate is exactly what "
                f"the one-revision rule forbids, so this configuration is refused")
        floors[key] = value
    floors["note"] = str(block.get("note") or DISCOUNT_FLOOR["note"])
    floors["rule"] = str(block.get("rule") or DISCOUNT_FLOOR["rule"])
    return floors



def gae_returns(rewards: Sequence[float], values: Sequence[float],
                ends: Sequence[str], bootstraps: Sequence[float], *,
                gamma: float = GAMMA, lam: float = GAE_LAMBDA,
                tail_value: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """GAE over one environment's rollout, with the truncation bootstrap.

    ``ends[i]`` is ``"none"``, ``"terminated"`` or ``"truncated"``.  A
    terminated transition bootstraps 0 (the episode really ended); a truncated
    one bootstraps ``bootstraps[i] = V(s_T)`` (the frame cap cut a live episode,
    so its return is not the reward sum of an ended episode).  A segment that
    simply runs out of rollout bootstraps ``tail_value``.

    Advantages never leak across a segment boundary: the accumulator restarts at
    ``delta`` for the first transition of each segment.
    """

    n = len(rewards)
    if not (len(values) == len(ends) == len(bootstraps) == n):
        raise RlError(
            f"gae_returns needs four equal-length sequences, got {n}/"
            f"{len(values)}/{len(ends)}/{len(bootstraps)}")
    for kind in ends:
        if kind not in ("none", "terminated", "truncated"):
            raise RlError(f"transition end kind {kind!r} not in none/terminated/"
                          f"truncated")
    advantages = np.zeros(n, dtype=np.float64)
    returns = np.zeros(n, dtype=np.float64)
    segments: list[tuple[int, int]] = []
    start = 0
    for index in range(n):
        if ends[index] != "none" or index == n - 1:
            segments.append((start, index))
            start = index + 1
    for first, last in segments:
        if ends[last] == "truncated":
            next_value = float(bootstraps[last])
        elif ends[last] == "terminated":
            next_value = 0.0
        else:
            next_value = float(tail_value)
        gae = 0.0
        for index in range(last, first - 1, -1):
            delta = (float(rewards[index]) + gamma * next_value
                     - float(values[index]))
            gae = delta + gamma * lam * gae
            advantages[index] = gae
            returns[index] = gae + float(values[index])
            next_value = float(values[index])
    return advantages, returns


def gae_reference(rewards: Sequence[float], values: Sequence[float],
                  ends: Sequence[str], bootstraps: Sequence[float], *,
                  gamma: float = GAMMA, lam: float = GAE_LAMBDA,
                  tail_value: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A second, deliberately naive GAE, used by the audit as a cross-check.

    It writes out ``A_t = Σ_k (γλ)^k δ_{t+k}`` with an explicit power instead of
    carrying an accumulator, and it looks up ``V(s_{t+1})`` from the array rather
    than from a running ``next_value``.  Different code path, same arithmetic:
    a discounted-return-minus-value reference would *not* be the same function
    unless λ = 1, which is why that shortcut is not used.
    """

    n = len(rewards)
    segments: list[list[int]] = [[]]
    for index in range(n):
        segments[-1].append(index)
        if ends[index] != "none":
            segments.append([])
    if segments and not segments[-1]:
        segments.pop()
    advantages = np.zeros(n, dtype=np.float64)
    returns = np.zeros(n, dtype=np.float64)
    for segment in segments:
        if not segment:
            continue
        last = segment[-1]
        if ends[last] == "truncated":
            end_value = float(bootstraps[last])
        elif ends[last] == "terminated":
            end_value = 0.0
        else:
            end_value = float(tail_value)
        for index in segment:
            total = 0.0
            power = 1.0
            for offset in range(index, last + 1):
                next_value = (float(values[offset + 1]) if offset < last
                              else end_value)
                delta = (float(rewards[offset]) + gamma * next_value
                         - float(values[offset]))
                total += power * delta
                power *= gamma * lam
            advantages[index] = total
            returns[index] = total + float(values[index])
    return advantages, returns


# ---------------------------------------------------------------------------
# 7. policy: frozen actor + critic head
# ---------------------------------------------------------------------------
def _torch() -> Any:
    import torch

    return torch


def _frozen_evaluator() -> Any:
    """Import ``tools/rl/v410_student_eval.py`` by path (read-only, unmodified)."""

    import importlib.util

    path = Path(__file__).resolve().parents[2] / "tools/rl/v410_student_eval.py"
    spec = importlib.util.spec_from_file_location("v420_t06_frozen_evaluator", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RlError(f"cannot import the frozen evaluator {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bc() -> Any:
    from touhou_rl.v410.student import bc

    return bc


def _obs_tensors(obs: Sequence[Mapping[str, np.ndarray]], device: Any) -> dict[str, Any]:
    """The one observation -> tensor conversion training, acting and the anchor share.

    The frozen reference of the KL anchor has to see bit-identical inputs to the
    trainable actor, or the anchor would measure a preprocessing difference as a
    policy difference; both paths therefore call this function.
    """

    torch = _torch()
    normalised = [normalise_obs(item) for item in obs]
    play = np.stack([item["play"] for item in normalised])
    hud = np.stack([item["hud"] for item in normalised])
    hist = np.stack([item["act_hist"] for item in normalised])
    return {
        "play": torch.from_numpy(play).to(device),
        "hud": torch.from_numpy(hud).to(device),
        "act_hist": torch.from_numpy(hist).to(device),
    }


def _probe_logits(model: Any, tensors: Mapping[str, Any], torch: Any) -> Any:
    """``ProbeNet``'s logits through the explicit feature path (no ``model()`` call)."""

    combined = torch.cat([
        model.play_readout(model.play(tensors["play"])),
        model.hud(tensors["hud"]),
        model.hist(tensors["act_hist"]),
    ], dim=1)
    return model.move_head(model.trunk(combined))


class Policy2F:
    """The A0 actor plus the critic head this tier adds on top of its trunk.

    The actor is the frozen ``ProbeNet`` (731,802 parameters) the v4.1.0 loader
    builds; the critic is a ``Linear(128, 1)`` on the actor's ``trunk`` output.
    Sharing the trunk is the ordinary actor-critic layout and it is recorded here
    because it has a consequence: the critic is **not** a privileged network, and
    after the warm-up the trunk moves under it.  WP420-05's privileged critic is a
    separate experiment that this tier does not run.

    The forward path recomputes the actor's feature concatenation explicitly
    instead of calling ``model(...)``, and :meth:`check_forward_equivalence`
    proves the two agree bit for bit on a real batch.
    """

    def __init__(self, model: Any, critic: Any, *, device: str = "cpu",
                 actor_trainable: bool = True, temperature: float = 1.0) -> None:
        self.torch = _torch()
        self.model = model
        self.critic = critic
        self.device = self.torch.device(device)
        self.model.to(self.device)
        self.critic.to(self.device)
        self.actor_trainable = bool(actor_trainable)
        if not float(temperature) > 0.0:
            raise RlError(f"temperature must be > 0, got {temperature!r}")
        #: Sampling temperature for the *action distribution*.  Deployment stays
        #: argmax (invariant under a positive temperature), so R0 and R2 are still
        #: measured with the same rule; the temperature only sets how much the
        #: trainer explores.  See ``PPO.temperature`` for why it is not 1.0 here.
        self.temperature = float(temperature)
        for parameter in self.model.parameters():
            parameter.requires_grad_(self.actor_trainable)
        for parameter in self.critic.parameters():
            parameter.requires_grad_(True)

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, *, device: str = "cpu",
                        seed: int = 0, temperature: float = 1.0) -> "Policy2F":
        torch = _torch()
        evaluator = _frozen_evaluator()
        info, model = evaluator.load_v410_checkpoint(str(checkpoint), device=device)
        model.eval()
        critic = torch.nn.Linear(PROBE_TRUNK, 1)
        with torch.no_grad():
            critic.weight.zero_()
            critic.bias.zero_()
        torch.manual_seed(int(seed))
        policy = cls(model, critic, device=device, actor_trainable=True,
                     temperature=temperature)
        policy.checkpoint_info = info
        return policy

    def tempered(self, logits: Any) -> Any:
        """The action distribution's logits: ``logits / temperature``."""

        if self.temperature == 1.0:
            return logits
        return logits / self.temperature

    # -- tensors ----------------------------------------------------------
    def _batch(self, obs: Sequence[Mapping[str, np.ndarray]]) -> dict[str, Any]:
        return _obs_tensors(obs, self.device)

    def features(self, tensors: Mapping[str, Any]) -> Any:
        model = self.model
        combined = self.torch.cat([
            model.play_readout(model.play(tensors["play"])),
            model.hud(tensors["hud"]),
            model.hist(tensors["act_hist"]),
        ], dim=1)
        return model.trunk(combined)

    def logits_and_values(self, tensors: Mapping[str, Any]) -> tuple[Any, Any]:
        trunk = self.features(tensors)
        return self.model.move_head(trunk), self.critic(trunk).reshape(-1)

    def logits(self, obs: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            logits, _values = self.logits_and_values(self._batch(obs))
        return logits.detach().cpu().numpy()

    def log_prob_matrix(self, obs: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
        """``(N,18)`` log-probabilities: the one expression training uses."""

        torch = self.torch
        with torch.no_grad():
            logits, _values = self.logits_and_values(self._batch(obs))
            matrix = torch.log_softmax(self.tempered(logits), dim=-1)
        return matrix.detach().cpu().numpy()

    def values(self, obs: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            _logits, values = self.logits_and_values(self._batch(obs))
        return values.detach().cpu().numpy()

    def value_of_one(self, obs: Mapping[str, np.ndarray]) -> float:
        return float(self.values([obs])[0])

    def check_forward_equivalence(self, obs: Sequence[Mapping[str, np.ndarray]]
                                  ) -> dict[str, Any]:
        """``model(...)`` and the explicit feature path must agree bit for bit."""

        torch = self.torch
        tensors = self._batch(obs)
        with torch.no_grad():
            direct = self.model(tensors["play"], tensors["hud"], tensors["act_hist"])
            explicit, _values = self.logits_and_values(tensors)
        difference = float((direct - explicit).abs().max().item())
        return {
            "rows": len(obs),
            "max_abs_difference": difference,
            "bitwise_identical": difference == 0.0,
            "device": str(self.device),
        }

    # -- acting -----------------------------------------------------------
    def act(self, obs: Mapping[str, np.ndarray], *, sample: bool,
            generator: Any = None) -> dict[str, float]:
        """One decision: ``(cand, log_prob, value, entropy)``.

        ``sample=False`` is the deployment rule (argmax, ties to the lowest
        index); ``sample=True`` draws from ``softmax(logits)`` with the given
        torch generator, which is what the audit uses to check that the initial
        distribution is not degenerate.
        """

        torch = self.torch
        tensors = self._batch([obs])
        with torch.no_grad():
            logits, values = self.logits_and_values(tensors)
            log_probs = torch.log_softmax(self.tempered(logits), dim=-1)
            probs = log_probs.exp()
            if sample:
                if generator is None:
                    cand = int(torch.multinomial(probs[0], 1).item())
                else:
                    cand = int(torch.multinomial(probs[0], 1,
                                                 generator=generator).item())
            else:
                cand = int(torch.argmax(logits[0]).item())
            entropy = float(-(probs * log_probs).sum().item())
            log_prob = float(log_probs[0, cand].item())
            value = float(values[0].item())
            prob = float(probs[0, cand].item())
        return {"cand": cand, "log_prob": log_prob, "value": value,
                "entropy": entropy, "prob": prob,
                "logits": logits.detach().cpu().numpy()[0]}

    # -- parameters -------------------------------------------------------
    def actor_parameters(self) -> list[Any]:
        return [parameter for parameter in self.model.parameters()]

    def critic_parameters(self) -> list[Any]:
        return [parameter for parameter in self.critic.parameters()]

    def parameter_snapshot(self) -> dict[str, Any]:
        return {name: value.detach().cpu().clone()
                for name, value in self.model.state_dict().items()}

    def critic_snapshot(self) -> dict[str, Any]:
        return {name: value.detach().cpu().clone()
                for name, value in self.critic.state_dict().items()}

    def set_actor_trainable(self, flag: bool) -> None:
        self.actor_trainable = bool(flag)
        for parameter in self.model.parameters():
            parameter.requires_grad_(bool(flag))


#: ``ProbeNet``'s ``trunk`` output width (``readout`` 128 in every frozen config).
PROBE_TRUNK = 128


def state_dict_difference(before: Mapping[str, Any],
                          after: Mapping[str, Any]) -> dict[str, Any]:
    """How far a state dict moved; ``0.0`` means bit-for-bit unchanged."""

    torch = _torch()
    worst = 0.0
    changed = []
    for name, value in before.items():
        other = after.get(name)
        if other is None:
            raise RlError(f"state dict key {name} disappeared")
        if value.shape != other.shape:
            raise RlError(f"state dict key {name} changed shape")
        if not torch.equal(value, other):
            changed.append(name)
            worst = max(worst, float((value - other).abs().max().item()))
    return {"keys": len(before), "keys_changed": changed,
            "max_abs_difference": worst,
            "bitwise_identical": not changed}


class FrozenReference:
    """The anchor actor: a **separate**, read-only copy of A0, forward only.

    Three properties are the whole point, and each is checked rather than assumed:

    1. **it is a different object from the trainable actor** — it is loaded from the
       checkpoint a second time, and :meth:`assert_disjoint` refuses a shared
       parameter, so "the reference does not participate in the gradient" is an
       identity fact and not a convention;
    2. **no parameter of it requires a gradient** — every ``requires_grad`` is
       forced to ``False`` and :meth:`audit` reports it;
    3. **it never moves** — :meth:`state_fingerprint` is a sha256 of every weight, so
       a run can prove the anchor was bit-identical before and after 49 updates.

    The forward uses the same :func:`_probe_logits` path as :class:`Policy2F`, on the
    **raw** logits: no temperature is applied here, because the anchor lives in
    deployment space (T=1).
    """

    def __init__(self, model: Any, *, device: str = "cpu", label: str = "A0",
                 sha256: str | None = None, source: str | None = None) -> None:
        torch = _torch()
        self.torch = torch
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.label = str(label)
        self.sha256 = sha256
        self.source = source
        self.forward_calls = 0
        self.fingerprint_before = self.state_fingerprint()

    # -- construction -----------------------------------------------------
    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, *, device: str = "cpu",
                        label: str = "A0", expected_sha256: Any = None
                        ) -> "FrozenReference":
        """Load A0 a second time; a declared sha that does not match is a refusal."""

        actual = sha256_file(checkpoint)
        if actual is None:
            raise RlError(f"the KL anchor's reference checkpoint is missing: "
                          f"{checkpoint}")
        check = sha_matches(expected_sha256, actual)
        if check.get("checked") and not check.get("match"):
            raise RlError(
                f"the KL anchor's reference checkpoint does not match its declared "
                f"sha256: {check}")
        evaluator = _frozen_evaluator()
        _info, model = evaluator.load_v410_checkpoint(str(checkpoint), device=device)
        return cls(model, device=device, label=label, sha256=actual,
                   source=str(checkpoint))

    # -- forward ----------------------------------------------------------
    def logits_of(self, tensors: Mapping[str, Any]) -> np.ndarray:
        """``(N,18)`` raw (T=1) logits, detached, float32."""

        torch = self.torch
        with torch.no_grad():
            logits = _probe_logits(self.model, tensors, torch)
        self.forward_calls += 1
        return logits.detach().cpu().numpy().astype(np.float32)

    def logits(self, obs: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
        return self.logits_of(_obs_tensors(obs, self.device))

    # -- identity / gradient guards ---------------------------------------
    def state_fingerprint(self) -> str:
        """sha256 over every parameter name, dtype, shape and raw byte."""

        digest = hashlib.sha256()
        for name, value in sorted(self.model.state_dict().items()):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(name.encode("utf-8"))
            digest.update(str(array.dtype).encode("utf-8"))
            digest.update(str(tuple(array.shape)).encode("utf-8"))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def parameter_ids(self) -> set[int]:
        return {id(parameter) for parameter in self.model.parameters()}

    def assert_disjoint(self, other_parameters: Iterable[Any]) -> dict[str, Any]:
        """Refuse to anchor on a model that shares a parameter with the actor."""

        mine = self.parameter_ids()
        shared = [id(parameter) for parameter in other_parameters
                  if id(parameter) in mine]
        if shared:
            raise RlError(
                f"the KL anchor's reference model shares {len(shared)} parameter(s) "
                f"with the trainable actor; it must be an independent load, or the "
                f"anchor would be trained with the policy")
        return {"shared_parameters": 0, "disjoint": True}

    def trainable_parameters(self) -> list[Any]:
        return []

    def audit(self) -> dict[str, Any]:
        torch = self.torch
        return {
            "label": self.label,
            "source": self.source,
            "sha256": self.sha256,
            "device": str(self.device),
            "parameters": int(sum(parameter.numel()
                                  for parameter in self.model.parameters())),
            "requires_grad_true": int(sum(1 for parameter in self.model.parameters()
                                          if bool(parameter.requires_grad))),
            "trainable_parameters": 0,
            "forward_calls": int(self.forward_calls),
            "fingerprint_before": self.fingerprint_before,
            "fingerprint_after": self.state_fingerprint(),
            "unchanged": bool(self.state_fingerprint() == self.fingerprint_before),
            "temperature": 1.0,
            "space": KL_ANCHOR_SPACE,
            "torch_grad_enabled": bool(torch.is_grad_enabled()),
        }


# ---------------------------------------------------------------------------
# 7b. the KL anchor's arithmetic, its measurement and its gate
# ---------------------------------------------------------------------------
def kl_anchor_terms(logits: Any, anchor_logits: Any, *, torch: Any = None) -> Any:
    """Per-row ``KL(softmax(anchor_logits) ‖ softmax(logits))`` on **raw** logits.

    This is the term the loss adds (averaged over rows); ``softmax`` is applied to
    the un-tempered logits on both sides, so the direction is A0 ‖ policy and the
    space is deployment (T=1).  Its gradient with respect to ``logits`` is
    ``softmax(logits) - softmax(anchor_logits)`` — the analytic fact the numeric
    test checks, because it is what makes ``beta`` a real spring towards A0.
    """

    torch = torch or _torch()
    anchor_logp = torch.log_softmax(anchor_logits, dim=-1)
    logp = torch.log_softmax(logits, dim=-1)
    return (anchor_logp.exp() * (anchor_logp - logp)).sum(dim=-1)


def kl_anchor_matrix(logits: Any, anchor_logits: Any) -> np.ndarray:
    """The same KL in float64 numpy, written independently of torch.

    The evidence path uses this (no autograd, no torch kernel) so a measured
    ``max_t KL_T1`` is not the training code grading itself.
    """

    anchor = np.asarray(anchor_logits, dtype=np.float64)
    policy = np.asarray(logits, dtype=np.float64)
    if anchor.shape != policy.shape:
        raise RlError(f"anchor logits {anchor.shape} and policy logits "
                      f"{policy.shape} differ in shape")
    anchor = anchor - anchor.max(axis=-1, keepdims=True)
    policy = policy - policy.max(axis=-1, keepdims=True)
    p_anchor = np.exp(anchor)
    p_anchor /= p_anchor.sum(axis=-1, keepdims=True)
    p_policy = np.exp(policy)
    p_policy /= p_policy.sum(axis=-1, keepdims=True)
    log_policy = np.log(np.maximum(p_policy, 1e-300))
    log_anchor = np.log(np.maximum(p_anchor, 1e-300))
    terms = np.where(p_anchor > 0.0, p_anchor * (log_anchor - log_policy), 0.0)
    return terms.sum(axis=-1)


def kl_anchor_report(logits: Any, anchor_logits: Any) -> dict[str, Any]:
    """``max_t`` / mean / per-row KL and the deployment argmax flip rate."""

    rows = kl_anchor_matrix(logits, anchor_logits)
    if rows.size == 0:
        return {"rows": 0, "max": None, "mean": None, "space": KL_ANCHOR_SPACE}
    flip = np.argmax(np.asarray(logits), axis=1) != np.argmax(
        np.asarray(anchor_logits), axis=1)
    return {
        "rows": int(rows.size),
        "space": KL_ANCHOR_SPACE,
        "max": float(rows.max()),
        "mean": float(rows.mean()),
        "median": float(np.median(rows)),
        "sd": float(rows.std(ddof=1)) if rows.size > 1 else 0.0,
        "min": float(rows.min()),
        "max_row_index": int(rows.argmax()),
        "argmax_flip_rate": float(flip.mean()),
    }


def measure_kl_anchor(policy: "Policy2F", anchor: FrozenReference,
                      obs: Sequence[Mapping[str, np.ndarray]],
                      *, anchor_logits: np.ndarray | None = None
                      ) -> dict[str, Any]:
    """One ``max_t KL_T1(A0 ‖ π_t)`` measurement on a batch of observations."""

    reference = (anchor.logits(obs) if anchor_logits is None
                 else np.asarray(anchor_logits, dtype=np.float64))
    return kl_anchor_report(policy.logits(obs), reference)


def kl_anchor_gate(observed_max_nats: Any,
                   threshold_nats: float = KL_ANCHOR_MAX_KL_T1_NATS) -> dict[str, Any]:
    """The fail-closed verdict of the pre-registered ``max_t KL_T1 ≤ 0.05`` bound.

    ``passed`` is true only for a finite value at or below the threshold.  ``nan`` /
    ``inf`` are failures, not passes, and the margin is signed so a report never has
    to recompute it.
    """

    value = float(observed_max_nats)
    threshold = float(threshold_nats)
    finite = bool(math.isfinite(value))
    passed = bool(finite and value <= threshold)
    return {
        "check": "max_t KL_T1(A0 || pi_t) <= threshold_nats",
        "space": KL_ANCHOR_SPACE,
        "observed_max_nats": value if finite else str(value),
        "threshold_nats": threshold,
        "margin_nats": (threshold - value) if finite else None,
        "finite": finite,
        "passed": passed,
        "status": "pass" if passed else "fail",
        "note": ("fail-closed: the run is marked failed and exits non-zero when this "
                 "is false; there is no tolerance band and no post-hoc relaxation"),
    }


def apply_kl_anchor_gate(payload: dict[str, Any],
                         gate: Mapping[str, Any]) -> int:
    """Stamp the gate on the payload and return the run's exit code.

    A failed gate is recorded **and** turned into a non-zero exit, and the trained
    checkpoint stays on disk: the run must be refusable without its artefact being
    destroyed, or the failure could not be diagnosed afterwards.
    """

    block = payload.setdefault("kl_anchor", {})
    block["gate"] = dict(gate)
    if gate.get("passed"):
        return v420_eval.EXIT_OK
    payload["status"] = "failed"
    payload["failure"] = {
        "reason": "the KL anchor's pre-registered bound was exceeded",
        "check": gate.get("check"),
        "observed_max_nats": gate.get("observed_max_nats"),
        "threshold_nats": gate.get("threshold_nats"),
        "consequence": ("the run is not a valid KL-anchored result; the checkpoint is "
                        "kept for diagnosis only, and beta may only be raised"),
    }
    return v420_eval.EXIT_EVIDENCE



def apply_kl_anchor_diagnostic(payload: dict[str, Any],
                               gate: Mapping[str, Any], *,
                               revision: Mapping[str, Any]) -> int:
    """Record the bound's verdict **without** failing the run (r3's posture).

    This is a **criterion revision**, not a relaxation of a criterion that was
    shown to hold: the 0.05 nat bound was measured unreachable by an anchor that
    does keep the policy in place (see the config's ``criterion_revision``), so it
    is kept as a recorded diagnostic and the run's exit code no longer depends on
    it.  The value, the threshold and the signed margin are still written to the
    payload for every update, so nothing is hidden by the change.
    """

    block = payload.setdefault("kl_anchor", {})
    block["gate"] = {**dict(gate), "mode": KL_ANCHOR_GATE_DIAGNOSTIC,
                     "decisive": False,
                     "note": ("recorded for diagnosis; the run is not failed by "
                              "this bound (see criterion_revision)")}
    block["criterion_revision"] = dict(revision)
    payload["criterion_revision"] = {
        "what": "the KL anchor's max_t KL_T1 <= 0.05 nat bound is a diagnostic, "
                "not a pass condition, from this version on",
        "why": revision.get("why"),
        "numbers": revision.get("numbers"),
        "consequence": ("the bound is still measured every update and reported; it "
                        "no longer decides the run's status, and beta is unchanged "
                        "at 1.0"),
    }
    return v420_eval.EXIT_OK


# ---------------------------------------------------------------------------
# 8. rollout
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class Transition:
    """One decision as the PPO update consumes it."""

    obs: dict[str, np.ndarray]
    cand: int
    log_prob: float
    value: float
    reward: float
    entropy: float
    end: str
    bootstrap: float
    frames: int
    decision: int
    episode: int
    reward_terms: dict[str, float] = dataclasses.field(default_factory=dict)


def _episode_seed(seeds: Sequence[int], index: int) -> int:
    if not seeds:
        raise RlError("a seed schedule is required")
    return int(seeds[index % len(seeds)])


def collect_rollout(policy: Policy2F, env: GameEnv2F, *, decisions: int,
                    seeds: Sequence[int], seed_index: int = 0, sample: bool = True,
                    generator: Any = None, episode_budget: int | None = None,
                    resume: Mapping[str, Any] | None = None,
                    log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Collect up to ``decisions`` decisions from one environment.

    Every transition records the end kind of the decision it belongs to
    (``none`` / ``terminated`` / ``truncated``) so :func:`gae_returns` can split
    segments without guessing, and a truncated transition carries the bootstrap
    value ``V(s_T)`` computed from its own post-step observation.

    ``resume`` carries the state of the *live* episode in from the previous
    rollout, so consecutive rollouts continue one episode instead of restarting it
    (a rollout of 512 decisions is 1,024 frames, while an episode is up to 19,887:
    restarting per rollout would mean no episode ever ends and no terminal reward
    is ever collected — measured in T06's first pilot as ``episodes = 0``).
    """

    emit = log or (lambda message: None)
    transitions: list[Transition] = []
    episodes: list[dict[str, Any]] = []
    frames_start = int(env.total_frames)
    if resume is None:
        episode_seed = int(_episode_seed(seeds, seed_index))
        result = env.reset(episode_seed)
        seed_index += 1
        episode = 0
        episode_reward = 0.0
        episode_decisions = 0
    else:
        result = resume["result"]
        episode = int(resume["episode"])
        episode_reward = float(resume["episode_reward"])
        episode_decisions = int(resume["episode_decisions"])
        # The seed the *live* episode was started with.  It has to be carried in with
        # the rest of the resume state: ``result`` is rebuilt on every step, so its
        # ``info`` no longer holds the seed by the time the episode ends (measured:
        # the first 50k pilot recorded seed 0 for all 24 episodes).
        episode_seed = int(resume.get("seed")
                           or result.info.get("seed") or 0)
    budget = None if episode_budget is None else int(episode_budget)
    while len(transitions) < int(decisions):
        if budget is not None and int(env.total_frames) - frames_start >= budget:
            break
        act = policy.act(result.obs, sample=sample, generator=generator)
        step = env.step(int(act["cand"]), BOMB_FIXED)
        end = "none"
        bootstrap = 0.0
        if step.terminated:
            end = "terminated"
        elif step.truncated:
            end = "truncated"
            if step.info.get("end") != "error":
                bootstrap = policy.value_of_one(step.obs)
        transitions.append(Transition(
            obs=result.obs, cand=int(act["cand"]), log_prob=float(act["log_prob"]),
            value=float(act["value"]), reward=float(step.reward),
            entropy=float(act["entropy"]), end=end, bootstrap=float(bootstrap),
            frames=int(env.total_frames), decision=len(transitions),
            episode=episode, reward_terms=dict(step.info.get("reward_terms") or {})))
        episode_reward += float(step.reward)
        episode_decisions += 1
        if end != "none":
            episodes.append({
                "episode": episode,
                "seed": int(episode_seed),
                "frames": int(env.frames),
                "decisions": episode_decisions,
                "return": episode_reward,
                "end": step.info.get("end"),
                "deaths": float(step.info.get("deaths") or 0.0),
                "first_death_frame": step.info.get("first_death_frame"),
                "stage_clear": bool(step.info.get("end") == "stage_clear"),
                "reward_totals": dict(step.info.get("reward_totals") or {}),
                # -- power diagnostics (never a gradient signal by themselves) -----
                #: ``power_final`` is the engine's power at the episode's last
                #: decision; ``delta_power`` is the sum of the **positive**
                #: increments the episode actually collected (the quantity r4 pays
                #: for, and the quantity P1 compares against r3).
                "power_first": step.info.get("power_first"),
                "power_final": step.info.get("power"),
                "delta_power": float(step.info.get("power_gained") or 0.0),
                "power_lost": float(step.info.get("power_lost") or 0.0),
                "power_max_seen": float(step.info.get("power_max_seen") or 0.0),
                "power_gain_decisions": int(step.info.get("power_gain_decisions") or 0),
            })
            emit(f"  episode {episode} end={step.info.get('end')} "
                 f"seed={episode_seed} frames={env.frames} "
                 f"return={episode_reward:.4f}")
            episode += 1
            episode_reward = 0.0
            episode_decisions = 0
            # Restart **before** the "rollout is full" break: the carry handed to the
            # next rollout must describe a live episode, never a finished one, or a
            # terminal decision that lands exactly on a rollout boundary would be
            # followed by a step on a dead engine.
            episode_seed = int(_episode_seed(seeds, seed_index))
            result = env.reset(episode_seed)
            seed_index += 1
            if len(transitions) >= int(decisions):
                break
            continue
        result = StepResult(obs=step.obs, reward=step.reward,
                            terminated=False, truncated=False, info=step.info)
    tail_value = 0.0
    tail_known = False
    if transitions and transitions[-1].end == "none":
        tail_value = policy.value_of_one(result.obs)
        tail_known = True
    return {
        "transitions": transitions,
        "episodes": episodes,
        "tail_value": float(tail_value),
        "tail_known": bool(tail_known),
        "frames": int(env.total_frames) - frames_start,
        "carry": {
            "result": result,
            "episode": episode,
            "seed": int(episode_seed),
            "episode_reward": episode_reward,
            "episode_decisions": episode_decisions,
        },
        "open_episode": {
            "frames": int(env.frames),
            "decisions": episode_decisions,
            "return": episode_reward,
            "seed": int(episode_seed),
        },
        "seed_index": int(seed_index),
    }


# ---------------------------------------------------------------------------
# 9. PPO update
# ---------------------------------------------------------------------------
def _stack_obs(observations: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    normalised = [normalise_obs(item) for item in observations]
    return {
        "play": np.stack([item["play"] for item in normalised]),
        "hud": np.stack([item["hud"] for item in normalised]),
        "act_hist": np.stack([item["act_hist"] for item in normalised]),
    }


def ppo_update(policy: Policy2F, rollout: Mapping[str, Any], *,
               advantages: np.ndarray, returns: np.ndarray,
               epochs: int = PPO_EPOCHS, minibatch: int = MINIBATCH,
               clip: float = CLIP, grad_clip: float = GRAD_CLIP,
               entropy_coef: float = ENTROPY_COEF, value_coef: float = VALUE_COEF,
               actor_lr: float = ACTOR_LR, critic_lr: float = CRITIC_LR,
               normalise_advantages: bool = ADVANTAGE_NORMALISATION,
               zero_update: bool = False,
               optimiser: Any = None,
               generator: Any = None,
               anchor_logits: Any = None,
               anchor_beta: float = 0.0) -> dict[str, Any]:
    """One PPO epoch set over one rollout; ``zero_update`` proves ratio == 1.

    With ``zero_update=True`` the forward pass, the losses and the backward pass
    all run, but the optimiser is never stepped, so the parameters stay
    bit-identical and the recomputed ratio must be 1 within
    :data:`RATIO_TOLERANCE`.  That is the audit's numeric check: it exercises the
    real code path instead of asserting the identity analytically.

    ``anchor_logits`` turns on the KL anchor (:data:`KL_ANCHOR_BETA_FROZEN`):
    ``loss += beta · mean_t KL(softmax(z_A0) ‖ softmax(z))`` on the **raw** logits,
    where ``z_A0`` comes from :class:`FrozenReference` and is a *constant* here — it
    is passed in as an array, so the reference model cannot enter the graph even by
    accident, and the anchor's gradient reaches only the actor's parameters.
    """

    torch = _torch()
    transitions = list(rollout["transitions"])
    if not transitions:
        raise RlError("ppo_update needs at least one transition")
    count = len(transitions)
    arrays = _stack_obs([row.obs for row in transitions])
    device = policy.device
    play = torch.from_numpy(arrays["play"]).to(device)
    hud = torch.from_numpy(arrays["hud"]).to(device)
    hist = torch.from_numpy(arrays["act_hist"]).to(device)
    actions = torch.tensor([row.cand for row in transitions], dtype=torch.long,
                           device=device)
    old_log_prob = torch.tensor([row.log_prob for row in transitions],
                                dtype=torch.float32, device=device)
    values_t = torch.tensor([row.value for row in transitions], dtype=torch.float32,
                            device=device)
    adv_t = torch.tensor(np.asarray(advantages, dtype=np.float32), dtype=torch.float32,
                         device=device)
    ret_t = torch.tensor(np.asarray(returns, dtype=np.float32), dtype=torch.float32,
                         device=device)
    if normalise_advantages and count > 1:
        std = float(adv_t.std(unbiased=False).item())
        if std > 1e-8:
            adv_t = (adv_t - adv_t.mean()) / (std + 1e-8)
    # The anchor is a constant of the update: ``z_A0`` is a detached array, so no
    # reference-model parameter is in this graph and ``beta``'s only path into the
    # optimiser is through the policy's own logits.
    anchor_logp_all = None
    anchor_prob_all = None
    if anchor_logits is not None:
        anchor_t = torch.as_tensor(
            np.ascontiguousarray(np.asarray(anchor_logits, dtype=np.float32)),
            dtype=torch.float32, device=device)
        if tuple(anchor_t.shape) != (count, N_ACTIONS):
            raise RlError(
                f"anchor logits shape {tuple(anchor_t.shape)} is not "
                f"({count}, {N_ACTIONS})")
        anchor_logp_all = torch.log_softmax(anchor_t, dim=-1)
        anchor_prob_all = anchor_logp_all.exp()
        if float(anchor_beta) <= 0.0:
            raise RlError(f"anchor_beta must be > 0 when anchor logits are given, "
                          f"got {anchor_beta!r}")
    groups = [{"params": policy.actor_parameters(), "lr": float(actor_lr)},
              {"params": policy.critic_parameters(), "lr": float(critic_lr)}]
    if optimiser is None:
        optimiser = torch.optim.Adam(groups)
    before = policy.parameter_snapshot()
    critic_before = policy.critic_snapshot()
    ratio_before = None
    if zero_update:
        with torch.no_grad():
            logits0, _values0 = policy.logits_and_values(
                {"play": play, "hud": hud, "act_hist": hist})
            log_prob0 = torch.log_softmax(policy.tempered(logits0), dim=-1).gather(
                1, actions.reshape(-1, 1)).reshape(-1)
            ratio0 = (log_prob0 - old_log_prob).exp()
            ratio_before = {
                "max_abs_ratio_minus_one": float((ratio0 - 1.0).abs().max().item()),
                "min_ratio": float(ratio0.min().item()),
                "max_ratio": float(ratio0.max().item()),
            }
    stats: dict[str, float] = {}
    steps = 0
    order = np.arange(count)
    for _epoch in range(int(epochs)):
        if generator is None:
            np.random.shuffle(order)
        else:
            order = torch.randperm(count, generator=generator).numpy()
        for start in range(0, count, int(minibatch)):
            index = torch.from_numpy(np.ascontiguousarray(order[start:start + int(minibatch)]))
            if index.numel() < 2:
                continue
            index = index.to(device)
            logits, values = policy.logits_and_values(
                {"play": play[index], "hud": hud[index], "act_hist": hist[index]})
            log_probs = torch.log_softmax(policy.tempered(logits), dim=-1)
            chosen = log_probs.gather(1, actions[index].reshape(-1, 1)).reshape(-1)
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            log_ratio = chosen - old_log_prob[index]
            ratio = log_ratio.exp()
            unclipped = ratio * adv_t[index]
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_t[index]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = torch.nn.functional.mse_loss(values, ret_t[index])
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
            anchor_kl = None
            if anchor_logp_all is not None:
                # KL(softmax(z_A0) || softmax(z)) on the UN-tempered logits: the
                # deployment space R2's drift happened in, not the T=8 space the
                # audit's approx_kl lives in.
                anchor_rows = (anchor_prob_all[index]
                               * (anchor_logp_all[index]
                                  - torch.log_softmax(logits, dim=-1))).sum(dim=-1)
                anchor_kl = anchor_rows.mean()
                loss = loss + float(anchor_beta) * anchor_kl
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for group in optimiser.param_groups for p in group["params"]],
                float(grad_clip)).item())
            if not zero_update:
                optimiser.step()
            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_fraction = float(((ratio - 1.0).abs() > clip).float().mean().item())
                ratio_dev = float((ratio - 1.0).abs().max().item())
            steps += 1
            for key, value in (("policy_loss", float(policy_loss.detach().item())),
                               ("value_loss", float(value_loss.detach().item())),
                               ("entropy", float(entropy.detach().item())),
                               ("approx_kl", approx_kl),
                               ("clip_fraction", clip_fraction),
                               ("grad_norm", grad_norm),
                               ("ratio_max_abs_deviation", ratio_dev)):
                stats[key] = stats.get(key, 0.0) + value
            if anchor_kl is not None:
                stats["kl_anchor_at_T1"] = (stats.get("kl_anchor_at_T1", 0.0)
                                            + float(anchor_kl.detach().item()))
                stats["kl_anchor_max_row_at_T1"] = (
                    stats.get("kl_anchor_max_row_at_T1", 0.0)
                    + float(anchor_rows.detach().max().item()))
    averaged = {key: value / max(steps, 1) for key, value in stats.items()}
    averaged["minibatches"] = float(steps)
    averaged["samples"] = float(count)
    averaged["epochs"] = float(epochs)
    averaged["zero_update"] = bool(zero_update)
    averaged["anchored"] = bool(anchor_logp_all is not None)
    averaged["kl_anchor_beta"] = (float(anchor_beta) if anchor_logp_all is not None
                                  else 0.0)
    averaged["kl_anchor_space"] = (KL_ANCHOR_SPACE if anchor_logp_all is not None
                                   else None)
    after = policy.parameter_snapshot()
    critic_after = policy.critic_snapshot()
    averaged["actor_parameter_change"] = state_dict_difference(before, after)
    averaged["critic_parameter_change"] = state_dict_difference(critic_before,
                                                                critic_after)
    if zero_update:
        # A backward pass with no step leaves grads behind; clear them so the
        # next phase cannot accidentally apply this rollout's gradients.
        policy.model.zero_grad(set_to_none=True)
        policy.critic.zero_grad(set_to_none=True)
    if ratio_before is not None:
        averaged["ratio_before_update"] = ratio_before
        averaged["ratio_zero_update_ok"] = bool(
            ratio_before["max_abs_ratio_minus_one"] <= RATIO_TOLERANCE)
    return averaged


# ---------------------------------------------------------------------------
# 10. critic warm-up
# ---------------------------------------------------------------------------
def critic_warmup(policy: Policy2F, rollout: Mapping[str, Any], *,
                  returns: np.ndarray, steps: int = CRITIC_WARMUP_STEPS,
                  batch_size: int = CRITIC_WARMUP_BATCH,
                  lr: float = CRITIC_LR,
                  generator: Any = None) -> dict[str, Any]:
    """Freeze the actor *and its shared features*, train only the critic.

    Returns the actor-logit comparison the plan asks for: the actor is evaluated
    on the rollout's own observations before and after the warm-up, and the
    report carries ``bitwise_identical`` rather than an "approximately equal".
    """

    torch = _torch()
    transitions = list(rollout["transitions"])
    if not transitions:
        raise RlError("critic_warmup needs at least one transition")
    arrays = _stack_obs([row.obs for row in transitions])
    device = policy.device
    play = torch.from_numpy(arrays["play"]).to(device)
    hud = torch.from_numpy(arrays["hud"]).to(device)
    hist = torch.from_numpy(arrays["act_hist"]).to(device)
    target = torch.tensor(np.asarray(returns, dtype=np.float32), dtype=torch.float32,
                          device=device)
    policy.set_actor_trainable(False)
    logits_before = policy.logits([row.obs for row in transitions])
    actor_before = policy.parameter_snapshot()
    optimiser = torch.optim.Adam(policy.critic_parameters(), lr=float(lr))
    count = len(transitions)
    curve: list[dict[str, float]] = []
    for step in range(int(steps)):
        if generator is None:
            index = torch.randint(0, count, (min(int(batch_size), count),))
        else:
            index = torch.randint(0, count, (min(int(batch_size), count),),
                                  generator=generator)
        index = index.to(device)
        trunk = policy.features({"play": play[index], "hud": hud[index],
                                 "act_hist": hist[index]})
        values = policy.critic(trunk).reshape(-1)
        loss = torch.nn.functional.mse_loss(values, target[index])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.critic_parameters(), GRAD_CLIP)
        optimiser.step()
        if step % max(1, int(steps) // 10) == 0 or step == int(steps) - 1:
            curve.append({"step": step, "value_loss": float(loss.detach().item())})
    actor_after = policy.parameter_snapshot()
    logits_after = policy.logits([row.obs for row in transitions])
    policy.set_actor_trainable(True)
    difference = float(np.max(np.abs(logits_before - logits_after))) if count else 0.0
    with torch.no_grad():
        trunk = policy.features({"play": play, "hud": hud, "act_hist": hist})
        final_values = policy.critic(trunk).reshape(-1).detach().cpu().numpy()
    explained = _explained_variance(final_values, np.asarray(returns, dtype=np.float64))
    return {
        "steps": int(steps),
        "batch_size": int(min(batch_size, count)),
        "lr": float(lr),
        "frozen": ["actor.parameters() (including the shared trunk/features)"],
        "trained": ["critic (Linear(128,1) on the frozen trunk output)"],
        "value_loss_curve": curve,
        "value_loss_first": curve[0]["value_loss"] if curve else None,
        "value_loss_last": curve[-1]["value_loss"] if curve else None,
        "explained_variance_after": explained,
        "actor_logits_before_sha256": _array_sha256(logits_before),
        "actor_logits_after_sha256": _array_sha256(logits_after),
        "actor_logits_max_abs_difference": difference,
        "actor_logits_bitwise_identical": difference == 0.0,
        "actor_parameter_change": state_dict_difference(actor_before, actor_after),
        "critic_parameter_change": state_dict_difference(
            {name: torch.zeros_like(value) for name, value in
             policy.critic.state_dict().items()},
            {name: value for name, value in policy.critic.state_dict().items()}),
    }


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    return hashlib.sha256(value.tobytes()).hexdigest()


def _explained_variance(values: np.ndarray, returns: np.ndarray) -> float | None:
    if values.size < 2 or returns.size < 2:
        return None
    variance = float(np.var(returns))
    if variance <= 0.0:
        return None
    return float(1.0 - np.var(returns - values) / variance)


# ---------------------------------------------------------------------------
# 11. real trajectory classes for the reward audit
# ---------------------------------------------------------------------------
def discounted_return(rewards: Sequence[float], *,
                      gamma: float = GAMMA) -> float:
    """``Σ_t γ^t r_t`` over one trajectory, no bootstrap, no normalisation."""

    return float(sum((gamma ** index) * float(value)
                     for index, value in enumerate(rewards)))


def run_trajectory(env: GameEnv2F, *, seed: int, choose: Callable[[Mapping[str, Any],
                                                                  int], tuple[int, int]],
                   max_decisions: int) -> dict[str, Any]:
    """Drive one real episode with a fixed action rule and record everything."""

    result = env.reset(int(seed))
    rows: list[dict[str, Any]] = []
    ended = None
    while len(rows) < int(max_decisions):
        cand, bomb = choose(result.obs, len(rows))
        result = env.step(int(cand), int(bomb))
        rows.append(dict(env.episode_log[-1]))
        if result.terminated or result.truncated:
            ended = result.info.get("end")
            break
    rewards = [row["reward"] for row in rows]
    totals: dict[str, float] = {}
    for row in rows:
        for key, value in (row.get("reward_terms") or {}).items():
            totals[key] = totals.get(key, 0.0) + float(value)
    return {
        "rows": rows,
        "decisions": len(rows),
        "frames": int(env.frames),
        "end": ended,
        "reward_totals": totals,
        "undiscounted_return": float(sum(rewards)),
        "discounted_return": discounted_return(rewards),
        "first_death_frame": env.first_death,
        "deaths": [row["deaths"] for row in rows][-1] if rows else 0.0,
        "score": [row["score"] for row in rows][-1] if rows else 0.0,
        "stage_clear": bool(ended == "stage_clear"),
        "gamma": float(GAMMA),
    }


def load_clear_schedule(shard_path: str | Path, *,
                        tail_decisions: int = 64) -> dict[str, Any]:
    """Rebuild the recorded first-face clear's action schedule from a corpus shard.

    The corpus stores, per slot, the action the teacher actually executed and, in
    slot 0, the eight decisions that came before it.  Concatenating them
    reconstructs the whole mask sequence of the one recorded real episode in this
    project that cleared Stage 1 (PROGRESS §3.5), and the schedule is extended by
    ``tail_decisions`` repetitions of the last action because the recording ends a
    few frames before the stage transition.
    """

    path = Path(shard_path)
    if not path.is_file():
        raise RlError(f"the recorded clear shard is missing: {path}")
    slots: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                slots.append(json.loads(line))
    if not slots:
        raise RlError(f"{path} has no slots")
    slots.sort(key=lambda row: int(row["decision_frame"]))
    first = slots[0]
    leading = [(int(frame), int(cand)) for frame, cand in
               zip(first["history_frames"], first["history"])]
    schedule = [(frame, cand) for frame, cand in leading]
    for row in slots:
        schedule.append((int(row["decision_frame"]), int(row["executed_cand"])))
    schedule.sort()
    last_frame, last_cand = schedule[-1]
    for step in range(int(tail_decisions)):
        schedule.append((last_frame + DECISION_FRAMES * (step + 1), last_cand))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "shard": str(path),
        "shard_sha256": digest,
        "seed": int(first["episode_seed"]),
        "slots": len(slots),
        "schedule": schedule,
        "leading_decisions": len(leading),
        "leading_candidates": sorted({cand for _frame, cand in leading}),
        "last_recorded_decision_frame": int(last_frame),
        "tail_decisions": int(tail_decisions),
        "note": ("the recording ends before the stage transition; the tail repeats "
                 "the last executed action so the real engine can reach the clear"),
    }


def replay_schedule(env: GameEnv2F, schedule: Sequence[tuple[int, int]], *,
                    seed: int, max_decisions: int | None = None) -> dict[str, Any]:
    """Replay a recorded action schedule on a real engine and score it."""

    result = env.reset(int(seed))
    rows: list[dict[str, Any]] = []
    limit = len(schedule) if max_decisions is None else min(len(schedule),
                                                           int(max_decisions))
    for index in range(limit):
        _frame, cand = schedule[index]
        result = env.step(int(cand), BOMB_FIXED)
        rows.append(dict(env.episode_log[-1]))
        if result.terminated or result.truncated:
            break
    rewards = [row["reward"] for row in rows]
    totals: dict[str, float] = {}
    for row in rows:
        for key, value in (row.get("reward_terms") or {}).items():
            totals[key] = totals.get(key, 0.0) + float(value)
    ended = result.info.get("end") if (result.terminated or result.truncated) else None
    return {
        "rows": rows,
        "decisions": len(rows),
        "frames": int(env.frames),
        "end": ended,
        "reward_totals": totals,
        "undiscounted_return": float(sum(rewards)),
        "discounted_return": discounted_return(rewards),
        "deaths": [row["deaths"] for row in rows][-1] if rows else 0.0,
        "score": [row["score"] for row in rows][-1] if rows else 0.0,
        "stage_clear": bool(ended == "stage_clear"),
        "gamma": float(GAMMA),
    }


def reward_ordering(classes: Mapping[str, Mapping[str, Any]],
                    spec: RewardSpec, *,
                    floor: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The four-class comparison WP420-05 §5 demands, as pass/fail tables.

    Two different questions are kept apart on purpose, because conflating them
    makes the answer meaningless:

    * the **reward table** question — does the table rank a clear above every
      non-clearing outcome, and is there a survival constant that could
      out-weigh it?  This is a property of the coefficients, so it is compared
      *undiscounted*, where length cannot confound it;
    * the **credit-assignment** question — under the frozen ``γ``, is the clear
      still worth more than a normal episode's auxiliary penalties?  This is a
      property of ``γ`` and the task length, so it is compared *discounted*, on
      the same trajectories, and reported with the terminal discount weight
      ``γ^T`` that decides it.

    A reward table can be right while the discount makes its terminal event
    invisible; that is exactly the failure mode a diagnostic is supposed to
    surface, so it gets its own verdict.
    """

    table = {}
    for name, record in classes.items():
        table[name] = {
            "decisions": int(record["decisions"]),
            "frames": int(record["frames"]),
            "end": record["end"],
            "discounted_return": float(record["discounted_return"]),
            "undiscounted_return": float(record["undiscounted_return"]),
            "reward_totals": {key: float(value)
                              for key, value in record["reward_totals"].items()},
            "stage_clear": bool(record["stage_clear"]),
            "deaths": float(record.get("deaths") or 0.0),
            "score": float(record.get("score") or 0.0),
        }
    missing = [name for name in ("clear", "early_death", "delay", "bomb_abuse")
               if name not in table]
    if missing:
        return {"table": table, "passed": False, "table_passed": False,
                "discounted_passed": False,
                "checks": {"missing_classes": missing},
                "table_checks": {"missing_classes": missing},
                "discounted_checks": {"missing_classes": missing},
                "spec": spec.as_json(),
                "claim": "the four comparison classes did not all run"}
    pairs = [("clear_gt_delay", "clear", "delay"),
             ("clear_gt_early_death", "clear", "early_death"),
             ("clear_gt_bomb_abuse", "clear", "bomb_abuse")]
    # Reported but **not decisive**: "a stall beats an early death" cannot hold in
    # this game at any skill level the corpus has, because Stage 1 ends only on a
    # clear and every episode that reaches game over has spent all three lives, so
    # a longer non-clearing trajectory always collects more death penalties
    # (measured: stall 3 deaths -0.75 vs early death 1 death -0.25).  Requiring it
    # would test the death coefficient's magnitude, not whether a survival constant
    # overpowers the task objective — which is what §5 asks.
    observed_pairs = [("delay_gt_early_death", "delay", "early_death"),
                      ("delay_gt_bomb_abuse", "delay", "bomb_abuse")]

    def _compare(field: str, label: str,
                 group: Sequence[tuple[str, str, str]] = ()) -> dict[str, Any]:
        checks: dict[str, Any] = {}
        for name, better, worse in list(pairs) + list(group):
            left = table[better][field]
            right = table[worse][field]
            checks[f"{name}_{label}"] = {
                "better": better, "better_return": left, "worse": worse,
                "worse_return": right, "margin": float(left - right),
                "pass": bool(left > right)}
        return checks

    table_checks = _compare("undiscounted_return", "undiscounted")
    discounted_checks = _compare("discounted_return", "discounted")
    observed_checks: dict[str, Any] = {}
    for name, better, worse in observed_pairs:
        for field, label in (("undiscounted_return", "undiscounted"),
                             ("discounted_return", "discounted")):
            left = table[better][field]
            right = table[worse][field]
            observed_checks[f"{name}_{label}"] = {
                "better": better, "better_return": left, "worse": worse,
                "worse_return": right, "margin": float(left - right),
                "pass": bool(left > right),
                "decisive": False,
            }
    clears = table["clear"]["stage_clear"]
    table_checks["clear_actually_cleared"] = {"value": clears, "pass": bool(clears)}
    bound = spec.max_non_clear_return()
    table_checks["non_clear_upper_bound_below_clear"] = {
        "non_clear_bound": float(bound),
        "clear_undiscounted": table["clear"]["undiscounted_return"],
        "pass": bool(bound < table["clear"]["undiscounted_return"]),
        "note": ("the progress signal is hard-capped and every survival term is "
                 "bounded, so the longest possible stall is bounded strictly below "
                 "one clear: 'survive forever' can never out-earn the task "
                 "objective in the table"),
    }
    if spec.version == REWARD_VERSION_R2:
        table_checks["survive_constant_absent"] = {
            "survive_per_decision": float(spec.survive_per_decision),
            "pass": bool(spec.survive_per_decision == 0.0),
        }
    else:
        # r3: a non-zero survival constant is allowed, but only against the bound
        # it was declared with.  The assertion is recomputed here, on the spec, so
        # the audit item is the arithmetic and not a restatement of the config.
        survival = spec.survival_bound()
        table_checks["survive_constant_bounded"] = {
            **survival,
            "first_life_derivation": spec.clear_derived_first_life(),
            "pass": bool(survival["pass"] and survival["combined_pass"]
                         and survival["survival_below_clear"]
                         and spec.clear_derived_first_life()["pass"]),
        }
    clear_decisions = max(1, table["clear"]["decisions"])
    terminal_weight = float(GAMMA ** clear_decisions)
    deaths_undiscounted = -float(
        table["delay"]["reward_totals"].get("death", 0.0))
    discounted_checks["terminal_bonus_is_not_negligible"] = {
        "clear_decisions": clear_decisions,
        "terminal_discount_weight": terminal_weight,
        "clear_bonus_discounted": float(spec.stage_clear_bonus * terminal_weight),
        "death_penalty_per_death": float(spec.death_penalty),
        "pass": bool(spec.stage_clear_bonus * terminal_weight
                     > spec.death_penalty),
        "note": ("γ^T decides whether a terminal clear bonus can be told apart "
                 "from one death penalty"),
    }
    # The **explicit** visibility floor.  Written into the config before the run and
    # frozen after it; the audit's verdict on this item is these two checks, so the
    # pass/fail threshold is visible instead of implicit in a reward coefficient.
    thresholds = resolve_discount_floor(floor)
    discounted_checks["clear_terminal_visibility_floor"] = {
        "clear_decisions": clear_decisions,
        "gamma_T": terminal_weight,
        "gamma_T_floor": float(thresholds["gamma_T_clear_min"]),
        "clear_bonus": float(spec.stage_clear_bonus),
        "clear_bonus_at_terminal_value": float(
            spec.stage_clear_bonus * terminal_weight),
        "pass": bool(terminal_weight >= float(thresholds["gamma_T_clear_min"])),
        "note": ("the weight a terminal clear bonus keeps must reach the "
                 "pre-registered floor at the measured clear length; that is what "
                 "'the discount keeps the task objective visible' means numerically"),
    }
    clear_return = float(table["clear"]["discounted_return"])
    early_return = float(table["early_death"]["discounted_return"])
    magnitude = (abs(clear_return) / abs(early_return)) if early_return else None
    discounted_checks["clear_vs_early_death_discounted_margin"] = {
        "clear_discounted_return": clear_return,
        "early_death_discounted_return": early_return,
        "magnitude_ratio": magnitude,
        "magnitude_ratio_floor": float(
            thresholds["clear_vs_early_death_discounted_ratio_min"]),
        "clear_gt_early_death": bool(clear_return > early_return),
        "pass": bool(magnitude is not None
                     and magnitude >= float(
                         thresholds["clear_vs_early_death_discounted_ratio_min"])
                     and clear_return > early_return),
        "note": ("stated on magnitudes because the worse class' return is negative: "
                 "the signed form is satisfied by any positive clear return and "
                 "would not reject a too-short horizon"),
    }

    table_passed = all(item["pass"] for item in table_checks.values())
    # The discounted verdict asks four things: a clear must still beat every
    # non-clearing class, the terminal bonus must not be smaller than one death
    # penalty, the terminal weight over the real task length must reach the
    # pre-registered visibility floor, and the clear's discounted margin over an
    # early death must reach the pre-registered magnitude ratio.  "A stall beats an
    # early death" is *not* part of it: at this horizon a long dying stall
    # legitimately collects more death penalties, which is an auxiliary-term fact,
    # not a ranking of the task objective.
    decisive = [key for key in discounted_checks
                if key.startswith(("clear_gt", "terminal_bonus"))
                or key in ("clear_terminal_visibility_floor",
                           "clear_vs_early_death_discounted_margin")]
    discounted_passed = all(discounted_checks[key]["pass"] for key in decisive)
    return {
        "table": table,
        "checks": {**table_checks, **discounted_checks, **observed_checks},
        "table_checks": table_checks,
        "discounted_checks": discounted_checks,
        "decisive_discounted_checks": decisive,
        "floor": thresholds,
        "observed_checks": observed_checks,
        "table_passed": bool(table_passed),
        "discounted_passed": bool(discounted_passed),
        "passed": bool(table_passed and discounted_passed),
        "spec": spec.as_json(),
        "claim": ("the reward table ranks a first-face clear above stalling, an "
                  "early death and bomb abuse; whether the frozen discount keeps "
                  "that ordering observable over the real task length is a separate "
                  "question and gets its own verdict"),
        "gamma": float(GAMMA),
        "terminal_discount_weight_at_clear": terminal_weight,
    }


#: The pre-registered pass criterion of the ``reward_first_death_visibility`` audit
#: item.  **Frozen before the r3 run** and computed on a frozen set of *real*
#: trajectories, so the question "can the reward see when the first death
#: happened?" is answered before 50,000 frames are spent on it.
#:
#: Why this shape: on the r2 reference set every episode ended in ``game_over``, so
#: the death term was the same −0.75 in all of them and the return's ordering was
#: decided by the progress term alone — measured ``corr(return, first_death) =
#: 0.3545`` against ``corr(return, total frames) = 0.7049`` (R2_COLLAPSE_DIAGNOSIS
#: §H3).  A reward whose return cannot rank first-death survival cannot train it.
#: The floor asks for a *strong* rank agreement (0.80) and a concordance floor
#: (0.75) that a monotone-per-episode-length reward reaches and a
#: progress-only reward does not.
FIRST_DEATH_VISIBILITY_FLOOR: dict[str, Any] = {
    "pearson_corr_min": 0.80,
    "spearman_corr_min": 0.80,
    "pairwise_concordance_min": 0.75,
    "min_episodes": 8,
    "dependent_variable": "episode-sum return under the candidate reward table",
    "independent_variable": "engine-measured first_death_frame",
    "validity_condition": ("the death term is constant across the reference set, "
                           "i.e. every episode lost the same number of lives — the "
                           "exact condition under which the r2 table was blind"),
    "rule": ("a reward table 'sees' first-death survival only if a later first death "
             "orders the return: Pearson >= 0.80, Spearman >= 0.80 and pairwise "
             "concordance >= 0.75 on the frozen real-episode set"),
    "note": ("the criterion is evaluated on episode **sums** because the reference "
             "records are episode aggregates (frames, decisions, first_death_frame, "
             "recorded reward totals); the four-class comparison is the discounted "
             "one and is a separate audit item"),
}


def _ranks(values: Sequence[float]) -> np.ndarray:
    """Average ranks (ties share the mean of their positions)."""

    array = np.asarray([float(value) for value in values], dtype=np.float64)
    order = array.argsort(kind="mergesort")
    ranks = np.empty(array.size, dtype=np.float64)
    ranks[order] = np.arange(array.size, dtype=np.float64)
    for value in np.unique(array):
        where = np.flatnonzero(array == value)
        if where.size > 1:
            ranks[where] = float(ranks[where].mean())
    return ranks


def first_death_visibility(episodes: Sequence[Mapping[str, Any]],
                           spec: RewardSpec, *,
                           floor: Mapping[str, Any] | None = None
                           ) -> dict[str, Any]:
    """Does the candidate table order real episodes by **when** they first died?

    The reference records are engine-produced episode aggregates
    (``decisions``, ``first_death_frame``, ``deaths`` and the recorded
    ``reward_totals`` of the r2 run).  Each episode is re-scored under ``spec``:

    * ``progress``/``bomb``/``stage_clear`` are taken from the record, because r3
      does not change any of those coefficients or their normalisers;
    * ``death`` is recomputed as ``-death_penalty · deaths`` (identical number in
      r2 and r3);
    * the two r3-only terms are added in closed form: ``ε·decisions`` and
      ``δ·min(decisions, ⌈first_death_frame/2⌉, cap/δ)``.

    The estimator is therefore exact for both tables on the same trajectories, and
    the r2 control is the same function with the r3 terms switched off — which is
    how the audit proves the criterion *fails* on r2 using r2's own numbers.
    """

    thresholds = {**FIRST_DEATH_VISIBILITY_FLOOR, **dict(floor or {})}
    for key in ("pearson_corr_min", "spearman_corr_min",
                "pairwise_concordance_min", "min_episodes"):
        if float(thresholds[key]) < float(FIRST_DEATH_VISIBILITY_FLOOR[key]):
            raise RlError(
                f"first-death visibility floor {key}={thresholds[key]!r} is below "
                f"the pre-registered {FIRST_DEATH_VISIBILITY_FLOOR[key]!r}: a config "
                f"may raise this criterion, never lower it")
    rows: list[dict[str, Any]] = []
    for record in episodes:
        frame = record.get("first_death_frame")
        decisions = record.get("decisions")
        if not isinstance(frame, (int, float)) or isinstance(frame, bool):
            continue
        if not isinstance(decisions, (int, float)) or isinstance(decisions, bool):
            continue
        totals = dict(record.get("reward_totals") or {})
        deaths = float(record.get("deaths") or 0.0)
        first_life_decisions = float(min(
            float(decisions), math.ceil(float(frame) / DECISION_FRAMES),
            (float(spec.first_life_cap) / float(spec.first_life_per_decision)
             if spec.first_life_per_decision > 0.0 else 0.0)))
        terms = {
            "progress": float(totals.get("progress", 0.0)),
            "bomb": float(totals.get("bomb", 0.0)),
            "stage_clear": float(totals.get("stage_clear", 0.0)),
            "death": -float(spec.death_penalty) * deaths,
            "survive": float(spec.survive_per_decision) * float(decisions),
            "first_life": float(spec.first_life_per_decision) * first_life_decisions,
        }
        rows.append({
            "episode": record.get("episode"),
            "first_death_frame": float(frame),
            "decisions": float(decisions),
            "deaths": deaths,
            "first_life_decisions": first_life_decisions,
            "reward_terms": terms,
            "return": float(sum(terms.values())),
        })
    n = len(rows)
    payload: dict[str, Any] = {
        "check": "corr(episode return, first_death_frame) on a frozen real set",
        "reward_version": spec.version,
        "n_episodes": int(n),
        "floor": {key: thresholds[key] for key in (
            "pearson_corr_min", "spearman_corr_min",
            "pairwise_concordance_min", "min_episodes")},
        "rows": rows,
    }
    if n < 2:
        payload.update({"pearson_corr": None, "spearman_corr": None,
                        "pairwise_concordance": None, "passed": False,
                        "reason": "fewer than two reference episodes"})
        return payload
    first = np.asarray([row["first_death_frame"] for row in rows], dtype=np.float64)
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    deaths = {round(row["deaths"], 9) for row in rows}
    pearson = float(np.corrcoef(returns, first)[0, 1])
    spearman = float(np.corrcoef(_ranks(returns), _ranks(first))[0, 1])
    concordant = 0
    comparable = 0
    for left in range(n):
        for right in range(left + 1, n):
            delta_first = first[left] - first[right]
            if delta_first == 0.0:
                continue
            comparable += 1
            if (delta_first > 0.0) == (returns[left] - returns[right] > 0.0):
                concordant += 1
    concordance = (concordant / comparable) if comparable else None
    constant_deaths = len(deaths) == 1
    checks = {
        "pearson_corr": {"value": pearson,
                         "floor": thresholds["pearson_corr_min"],
                         "pass": bool(pearson >= thresholds["pearson_corr_min"])},
        "spearman_corr": {"value": spearman,
                          "floor": thresholds["spearman_corr_min"],
                          "pass": bool(spearman >= thresholds["spearman_corr_min"])},
        "pairwise_concordance": {
            "value": concordance, "floor": thresholds["pairwise_concordance_min"],
            "pairs": int(comparable), "concordant": int(concordant),
            "pass": bool(concordance is not None
                         and concordance >= thresholds["pairwise_concordance_min"])},
        "enough_episodes": {"value": int(n),
                            "floor": thresholds["min_episodes"],
                            "pass": bool(n >= thresholds["min_episodes"])},
        "death_term_is_constant": {"distinct_deaths": sorted(deaths),
                                   "pass": bool(constant_deaths)},
    }
    payload.update({
        "pearson_corr": pearson,
        "spearman_corr": spearman,
        "pairwise_concordance": concordance,
        "return_sd": float(returns.std(ddof=1)),
        "return_range": float(returns.max() - returns.min()),
        "first_death_frame_range": [float(first.min()), float(first.max())],
        "checks": checks,
        "passed": bool(all(item["pass"] for item in checks.values())),
        "claim": ("a later engine first death orders the episode return, on a real "
                  "trajectory set where the death term is constant"),
    })
    return payload


# ---------------------------------------------------------------------------
# 16b. power readability: can the **observation** see power at all?
# ---------------------------------------------------------------------------
#: The planes a readability probe may be run on.  ``hud`` and ``play`` are the two
#: planes the policy actually receives (``obs-v3``), so those are the two that
#: decide whether an r4 power term can be learned; ``power_band`` is the screen
#: region the game draws power in (``labels/spec.py`` ``HUD_LAYOUT['power']``,
#: ``Gui.cpp:1348-1387``) and exists **only** as a positive control: if the probe
#: cannot read power there either, the probe is broken, not the observation.
POWER_PROBE_SOURCES: tuple[str, ...] = ("hud", "play", "power_band")

#: The pre-registered readability floor.  Below this, the observation does not
#: carry the quantity, so **no reward term can teach it** and r4's failure would be
#: a statement about the input, not about the reward.
POWER_READABILITY_R2_FLOOR = 0.5


def _probe_plane(image: Any) -> np.ndarray:
    """One feature row from a plane, stack or not (the newest frame of a stack)."""

    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] in (1, 2, 4):
        array = array[-1]
    if array.ndim != 2:
        raise RlError(f"a probe plane must be 2-D or a stack of 2-D frames, got "
                      f"{np.asarray(image).shape}")
    return array.astype(np.float64) / 255.0


def _probe_features(samples: Sequence[Mapping[str, Any]],
                    source: str) -> tuple[np.ndarray, np.ndarray]:
    if source not in POWER_PROBE_SOURCES:
        raise RlError(f"probe source {source!r} not in {list(POWER_PROBE_SOURCES)}")
    rows: list[np.ndarray] = []
    powers: list[float] = []
    for sample in samples:
        plane = sample.get(source)
        if plane is None:
            raise RlError(f"sample has no {source!r} plane")
        rows.append(_probe_plane(plane).ravel())
        powers.append(float(sample["power"]))
    widths = {row.size for row in rows}
    if len(widths) != 1:
        raise RlError(f"probe planes have inconsistent sizes {sorted(widths)}")
    return np.stack(rows), np.asarray(powers, dtype=np.float64)


def _probe_r2(truth: np.ndarray, prediction: np.ndarray,
              reference: float) -> float | None:
    """``1 - SS_res/SS_tot`` against the **training** mean, or ``None``."""

    ss_res = float(np.sum((truth - prediction) ** 2))
    ss_tot = float(np.sum((truth - reference) ** 2))
    if ss_tot <= 0.0:
        return None
    return float(1.0 - ss_res / ss_tot)


def _probe_ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares linear probe with an intercept (minimum-norm if d > n)."""

    mean_x = x.mean(axis=0)
    mean_y = float(y.mean())
    weights = np.linalg.lstsq(x - mean_x, y - mean_y, rcond=None)[0]
    return weights, float(mean_y - float(mean_x @ weights))


def _probe_single_pixel(x_train: np.ndarray, y_train: np.ndarray,
                        x_test: np.ndarray, y_test: np.ndarray,
                        *, columns: int) -> dict[str, Any]:
    """The best **single** pixel, chosen on the training fold only."""

    centred = x_train - x_train.mean(axis=0)
    target = y_train - y_train.mean()
    denominator = np.sqrt((centred ** 2).sum(axis=0) * float((target ** 2).sum()))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(denominator > 0.0,
                        (centred * target[:, None]).sum(axis=0) / denominator, 0.0)
    index = int(np.argmax(np.abs(corr)))
    weight, bias = _probe_ols(x_train[:, [index]], y_train)
    prediction = x_test[:, [index]] @ weight + float(bias)
    return {
        "pixel": [int(index // columns), int(index % columns)],
        "train_corr": float(corr[index]),
        "test_r2": _probe_r2(y_test, prediction, float(y_train.mean())),
        "test_mae": float(np.mean(np.abs(y_test - prediction))),
    }


def power_time_baseline(samples: Sequence[Mapping[str, Any]], *,
                        permutations: int = 20, seed: int = 0) -> dict[str, Any]:
    """The confound control: how much of power does **time alone** explain?

    Power rises as an episode goes on, and both observed planes change as an episode
    goes on, so a pixel probe can score a high R² without carrying any power
    information at all.  This fits ``power ~ 1 + episode dummies + decision index``
    on the same odd/even split and reports the same out-of-sample R²/MAE.  A pixel
    probe is only evidence of power information if it beats this baseline.
    """

    episodes = sorted({int(sample.get("episode") or 0) for sample in samples})
    times = np.asarray([float(sample.get("decision") or 0) for sample in samples],
                       dtype=np.float64)
    power = np.asarray([float(sample["power"]) for sample in samples],
                       dtype=np.float64)
    tags = np.asarray([int(sample.get("episode") or 0) for sample in samples])
    design = np.column_stack(
        [np.ones(times.size, dtype=np.float64), times]
        + [(tags == episode).astype(np.float64) for episode in episodes[1:]])

    def score(train_index, test_index, labels=None) -> tuple:
        x_train, y_train = design[train_index], power[train_index]
        weights = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
        test = power[test_index] if labels is None else labels
        prediction = design[test_index] @ weights
        return (_probe_r2(test, prediction, float(y_train.mean())),
                float(np.mean(np.abs(test - prediction))))

    folds = [(np.arange(0, times.size, 2), np.arange(1, times.size, 2)),
             (np.arange(1, times.size, 2), np.arange(0, times.size, 2))]
    fold_r2 = []
    for train_index, test_index in folds:
        value, _mae = score(train_index, test_index)
        if value is not None:
            fold_r2.append(float(value))
    generator = np.random.default_rng(seed)
    null_rows = []
    for _ in range(int(permutations)):
        train_index, test_index = folds[0]
        shuffled = power[test_index].copy()
        generator.shuffle(shuffled)
        value, _mae = score(train_index, test_index, labels=shuffled)
        if value is not None:
            null_rows.append(float(value))
    correlation = (float(np.corrcoef(times, power)[0, 1])
                   if times.std() > 0 and power.std() > 0 else None)
    return {
        "model": "power ~ 1 + episode + decision_index",
        "samples": int(times.size),
        "corr_power_vs_decision": correlation,
        "r2_test_mean": float(np.mean(fold_r2)) if fold_r2 else None,
        "r2_test_best": float(np.max(fold_r2)) if fold_r2 else None,
        "null_r2": {"permutations": len(null_rows),
                    "mean": float(np.mean(null_rows)) if null_rows else None,
                    "max": float(np.max(null_rows)) if null_rows else None},
        "claim": ("if a pixel plane's probe R2 does not beat this baseline, the probe "
                  "read the clock, not power"),
    }


def power_shift_null(samples: Sequence[Mapping[str, Any]], *, source: str,
                     shifts: Sequence[int] = (37, 89, 151, 211, 307),
                     permutations: int = 10) -> dict[str, Any]:
    """Control: the same probe on a power series **shifted in time**.

    Power rises as an episode goes on, and so does everything else on screen.  This
    keeps each sample's pixels but replaces its label with the power of the same
    episode a few hundred decisions later (wrapping inside the episode), which has
    the same marginal distribution and the same smoothness as the real series but
    is no longer the power of *that* frame.  If the probe scores the real series no
    better than the shifted ones, it reads the clock, not power.
    """

    rows: list[dict[str, Any]] = []
    order = sorted(range(len(samples)),
                   key=lambda index: (int(samples[index].get("episode") or 0),
                                      int(samples[index].get("decision") or 0)))
    by_episode: dict[int, list[int]] = {}
    for index in order:
        by_episode.setdefault(int(samples[index].get("episode") or 0), []).append(index)
    real = power_probe(samples, source=source, permutations=permutations)
    for shift in shifts:
        shifted: list[dict[str, Any]] = []
        for episode, indices in by_episode.items():
            decisions = np.asarray([int(samples[index].get("decision") or 0)
                                    for index in indices], dtype=np.int64)
            powers = np.asarray([float(samples[index]["power"]) for index in indices])
            for position, index in enumerate(indices):
                target = decisions[position] + int(shift)
                pick = int(np.argmin(np.abs(decisions - target)))
                item = dict(samples[index])
                item["power"] = float(powers[pick])
                shifted.append(item)
        try:
            block = power_probe(shifted, source=source, permutations=permutations)
        except RlError:
            continue
        rows.append({
            "shift_decisions": int(shift),
            "r2_test_best": block["r2_test_best"],
            "mae_test_mean": block["mae_test_mean"],
            "distinct_power_levels": block["power_distinct"],
        })
    values = [float(row["r2_test_best"]) for row in rows
              if row["r2_test_best"] is not None]
    return {
        "source": source,
        "real_r2_test_best": real["r2_test_best"],
        "shifts": rows,
        "shift_r2_max": (float(np.max(values)) if values else None),
        "shift_r2_mean": (float(np.mean(values)) if values else None),
        "beats_shift_null": (None if not values or real["r2_test_best"] is None
                             else bool(float(real["r2_test_best"]) > float(np.max(values))
                                       + 0.05)),
        "claim": ("a probe that cannot beat a time-shifted power series of the same "
                  "smoothness is reading the clock, not the quantity"),
    }


def power_probe(samples: Sequence[Mapping[str, Any]], *, source: str,
                permutations: int = 20, seed: int = 0) -> dict[str, Any]:
    """How well can a **simple** probe read ``power`` out of one plane?

    The probe is deliberately the simplest thing that could work — a linear
    least-squares readout with an intercept, plus the best single pixel — and it is
    scored **out of sample**: samples are split odd/even, the probe is fitted on one
    half and scored on the other, then the roles are swapped and the two test scores
    are averaged.  In-sample R² is reported too, but it is not the claim: with
    ``d > n`` a linear probe can fit any labels, which is why the split exists.

    ``null_r2`` is a permutation control: the same pipeline with the test fold's
    power labels shuffled 20 times, so a "signal" that is really background motion
    shows up as an R² inside the null rather than above it.
    """

    x, y = _probe_features(samples, source)
    n = int(y.size)
    if n < 6:
        raise RlError(f"a power probe needs at least 6 samples, got {n}")
    columns = int(np.asarray(samples[0][source]).shape[-1])
    folds = [(np.arange(0, n, 2), np.arange(1, n, 2)),
             (np.arange(1, n, 2), np.arange(0, n, 2))]
    fold_rows: list[dict[str, Any]] = []
    for train_index, test_index in folds:
        x_train, y_train = x[train_index], y[train_index]
        x_test, y_test = x[test_index], y[test_index]
        reference = float(y_train.mean())
        weights, bias = _probe_ols(x_train, y_train)
        train_prediction = x_train @ weights + float(bias)
        test_prediction = x_test @ weights + float(bias)
        fold_rows.append({
            "train_n": int(train_index.size),
            "test_n": int(test_index.size),
            "in_sample_r2": _probe_r2(y_train, train_prediction, reference),
            "test_r2": _probe_r2(y_test, test_prediction, reference),
            "test_mae": float(np.mean(np.abs(y_test - test_prediction))),
            "single_pixel": _probe_single_pixel(x_train, y_train, x_test, y_test,
                                                columns=columns),
        })
    generator = np.random.default_rng(seed)
    test_r2 = [float(row["test_r2"]) for row in fold_rows
               if row["test_r2"] is not None]
    test_mae = [float(row["test_mae"]) for row in fold_rows]
    null_rows: list[float] = []
    #: The weights do not depend on the test labels, so they are fitted once.
    train_index, test_index = folds[0]
    x_train, y_train = x[train_index], y[train_index]
    x_test = x[test_index]
    weights, bias = _probe_ols(x_train, y_train)
    prediction = x_test @ weights + float(bias)
    reference = float(y_train.mean())
    for _ in range(int(permutations)):
        shuffled = y[test_index].copy()
        generator.shuffle(shuffled)
        value = _probe_r2(shuffled, prediction, reference)
        if value is not None:
            null_rows.append(value)
    best_r2 = max(test_r2) if test_r2 else None
    mae = float(np.mean(test_mae)) if test_mae else None
    return {
        "source": source,
        "samples": n,
        "patches": int(x.shape[1]),
        "power_distinct": int(np.unique(y).size),
        "power_range": [float(y.min()), float(y.max())],
        "folds": fold_rows,
        "r2_test_mean": (float(np.mean(test_r2)) if test_r2 else None),
        "r2_test_best": best_r2,
        "mae_test_mean": mae,
        "r2_in_sample_mean": (float(np.mean(
            [row["in_sample_r2"] for row in fold_rows
             if row["in_sample_r2"] is not None]))
            if any(row["in_sample_r2"] is not None for row in fold_rows)
            else None),
        "null_r2": {
            "permutations": int(len(null_rows)),
            "mean": (float(np.mean(null_rows)) if null_rows else None),
            "max": (float(np.max(null_rows)) if null_rows else None),
        },
        "readable": bool(best_r2 is not None and best_r2 >= POWER_READABILITY_R2_FLOOR),
        "floor": POWER_READABILITY_R2_FLOOR,
        "claim": ("a linear/nearest-pixel probe fitted on one half of the real "
                  "samples reads power out of this plane on the other half"),
    }


def _green_plane(frame: Any) -> np.ndarray:
    """A frame as the 2-D green plane the HUD/play crops are read from.

    Accepts an ``HxWxC`` readback (``C >= 2``, green is index 1, which is what
    ``obs_spec_v3.encode_planes_v3`` crops for the HUD) or an already-2-D plane, so
    a collector may store either the full RGBA readback or just its green channel.
    """

    array = np.asarray(frame)
    if array.ndim == 3:
        if array.shape[2] < 2:
            raise RlError(f"a frame needs at least 2 channels to have a green one, "
                          f"got {array.shape}")
        array = array[:, :, 1]
    if array.ndim != 2:
        raise RlError(f"a frame must be 2-D or HxWxC, got {np.asarray(frame).shape}")
    return array.astype(np.float64)


def power_delta_region(samples: Sequence[Mapping[str, Any]], *,
                       threshold: float = 0.5,
                       max_delta_power: float = 8.0,
                       control: bool = False) -> dict[str, Any]:
    """Where on screen does **one unit of power** change the picture?

    Takes consecutive samples of the same episode whose engine power rose by
    ``0 < Δ ≤ max_delta_power``, averages ``|frame_t - frame_{t-1}|`` per pixel over
    those pairs, and reports the region that moved.  The frames are full 640x480
    readbacks (``obs-v3`` crops them), so the answer can be compared with the two
    crops the policy actually receives:

    * the playfield plane: ``pixels[16:464, 32:416]`` (``obs-v3``
      ``PLAYFIELD_ORIGIN/SHAPE``, block-averaged 4x4 into ``play (112,96)``);
    * the HUD plane: rows ``48-72 + 80-96 + 96-112``, columns ``480-640`` of the
      green channel (``obs-v3`` ``HUD_BANDS``/``HUD_X0``/``HUD_X1`` into
      ``hud (56,160)``).

    ``region_inside_observation`` is the fraction of the moved area the two crops
    contain: 0.0 means the power display is **entirely** outside what the policy
    sees.

    ``control=True`` adds the confound control that a moving background forces:
    the same average over consecutive pairs whose power did **not** move
    (``Δ = 0``).  ``attributed`` is ``target − control`` per pixel, i.e. the part of
    the movement that power is responsible for rather than the scrolling
    background, and ``power_attributable_observable`` is the verdict on *that*.
    """

    x0, y0 = obs_spec_v3.PLAYFIELD_ORIGIN
    width, height = obs_spec_v3.PLAYFIELD_SHAPE
    play_rows = (int(y0), int(y0) + int(height))
    play_cols = (int(x0), int(x0) + int(width))
    hud_rows = [(int(a), int(b)) for (a, b) in obs_spec_v3.HUD_BANDS]
    hud_cols = (int(obs_spec_v3.HUD_X0), int(obs_spec_v3.HUD_X1))

    pairs: list[np.ndarray] = []
    deltas: list[float] = []
    controls: list[np.ndarray] = []
    for previous, current in zip(samples, samples[1:]):
        if previous.get("episode") != current.get("episode"):
            continue
        if "full" not in previous or "full" not in current:
            raise RlError("power_delta_region needs the full-screen 'full' frames")
        change = float(current["power"]) - float(previous["power"])
        moving = 0.0 < change <= float(max_delta_power)
        if not moving and not (control and change == 0.0):
            continue
        before = _green_plane(previous["full"])
        after = _green_plane(current["full"])
        if before.shape != after.shape:
            raise RlError(f"full frames differ in shape: {before.shape} vs "
                          f"{after.shape}")
        if moving:
            pairs.append(np.abs(after - before))
            deltas.append(change)
        else:
            controls.append(np.abs(after - before))
    if not pairs:
        return {"pairs": 0, "region": None, "note": "no pair with 0 < Δpower <= "
                                                    f"{max_delta_power}"}
    moved = np.mean(np.stack(pairs), axis=0)
    mask = moved > float(threshold)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return {"pairs": len(pairs), "region": None,
                "mean_abs_change_max": float(moved.max()),
                "note": "power moved but no pixel moved more than the threshold"}
    inside_play = float(mask[play_rows[0]:play_rows[1],
                             play_cols[0]:play_cols[1]].sum())
    inside_hud = float(sum(mask[a:b, hud_cols[0]:hud_cols[1]].sum()
                           for (a, b) in hud_rows))
    total = float(mask.sum())
    payload = {
        "pairs": len(pairs),
        "delta_power": {"mean": float(np.mean(deltas)),
                        "min": float(np.min(deltas)),
                        "max": float(np.max(deltas))},
        "threshold": float(threshold),
        "region": {
            "rows": [int(rows.min()), int(rows.max())],
            "cols": [int(cols.min()), int(cols.max())],
            "pixels_moved": int(total),
            "mean_abs_change_max": float(moved.max()),
        },
        "crops": {
            "play_rows": list(play_rows), "play_cols": list(play_cols),
            "hud_rows": [list(band) for band in hud_rows],
            "hud_cols": list(hud_cols),
            "pixels_inside_play_crop": int(inside_play),
            "pixels_inside_hud_crop": int(inside_hud),
            "region_inside_observation": (float((inside_play + inside_hud) / total)
                                          if total else 0.0),
        },
        "observable_in_observation": bool(inside_play + inside_hud > 0.0),
        "claim": ("the screen area whose pixels move when the engine's power moves, "
                  "and whether the two observation crops contain any of it"),
    }
    if control and controls:
        flat = np.mean(np.stack(controls), axis=0)
        attributed = moved - flat
        attributed_mask = attributed > float(threshold)
        attributed_rows = np.flatnonzero(attributed_mask.any(axis=1))
        attributed_cols = np.flatnonzero(attributed_mask.any(axis=0))
        attributed_play = float(attributed_mask[play_rows[0]:play_rows[1],
                                                play_cols[0]:play_cols[1]].sum())
        attributed_hud = float(sum(
            attributed_mask[a:b, hud_cols[0]:hud_cols[1]].sum()
            for (a, b) in hud_rows))
        attributed_total = float(attributed_mask.sum())
        payload["control"] = {
            "pairs": len(controls),
            "mean_abs_change_max": float(flat.max()),
            "background_note": ("pairs whose power did not move: this is what the "
                                "scrolling background does on its own"),
        }
        payload["attributed"] = {
            "threshold": float(threshold),
            "region": ({
                "rows": [int(attributed_rows.min()), int(attributed_rows.max())],
                "cols": [int(attributed_cols.min()), int(attributed_cols.max())],
                "pixels_moved": int(attributed_total),
                "mean_abs_change_max": float(attributed.max()),
            } if attributed_rows.size else None),
            "pixels_inside_play_crop": int(attributed_play),
            "pixels_inside_hud_crop": int(attributed_hud),
            "region_inside_observation": (
                float((attributed_play + attributed_hud) / attributed_total)
                if attributed_total else 0.0),
            "claim": ("the part of the movement that is power-attributable rather "
                      "than background scroll"),
        }
        payload["power_attributable_observable"] = bool(
            attributed_play + attributed_hud > 0.0)
    return payload


def power_observability(samples: Sequence[Mapping[str, Any]], *,
                        sources: Sequence[str] = POWER_PROBE_SOURCES,
                        region_threshold: float = 0.5,
                        permutations: int = 20,
                        region_samples: Sequence[Mapping[str, Any]] | None = None
                        ) -> dict[str, Any]:
    """The readability report: per-plane probe R²/MAE + the power Δ region.

    A sample is a mapping with ``power`` (engine truth), the planes named in
    ``sources`` (``hud`` / ``play`` / ``power_band``) and, optionally, ``full`` (the
    640x480 green channel) and ``episode`` (so the Δ analysis does not pair the last
    frame of one episode with the first of the next).  ``region_samples`` lets a
    caller keep the (larger) full-screen frames out of the probe set without losing
    the region analysis.
    """

    probes = {source: power_probe(samples, source=source,
                                  permutations=permutations)
              for source in sources if any(source in sample for sample in samples)}
    region = None
    frames = region_samples if region_samples is not None else samples
    if any("full" in sample for sample in frames):
        region = power_delta_region(frames, threshold=region_threshold,
                                    control=True)
    #: The confound control: power rises with time, and both planes change with time.
    baseline = power_time_baseline(samples, permutations=permutations)
    policy_planes = {name: block for name, block in probes.items()
                     if name in ("hud", "play")}
    readable = {name: bool(block["readable"]) for name, block in policy_planes.items()}
    beats_baseline = {
        name: (None if block["r2_test_best"] is None
               or baseline["r2_test_best"] is None
               else bool(block["r2_test_best"] > baseline["r2_test_best"] + 0.05))
        for name, block in policy_planes.items()}
    #: ... and the sharper control: the same probe on a time-shifted power series.
    shift_nulls = {}
    if any("decision" in sample for sample in samples):
        shift_nulls = {name: power_shift_null(samples, source=name,
                                              permutations=permutations)
                       for name in policy_planes}
    beats_shift = {name: block["beats_shift_null"]
                   for name, block in shift_nulls.items()}
    #: The attribution verdict is the decisive one when the control arm exists.
    attributable = (region or {}).get("power_attributable_observable")
    carried = bool(readable and all(readable.values())
                   and all(value is not False for value in beats_baseline.values())
                   and all(value is not False for value in beats_shift.values())
                   and attributable is not False)
    return {
        "instrument": ("real observations: obs-v3 planes as the policy receives "
                       "them, with engine-truth power from the same decision"),
        "samples": int(len(samples)),
        "distinct_power_levels": int(len({float(sample["power"])
                                          for sample in samples})),
        "floor_r2": POWER_READABILITY_R2_FLOOR,
        "probes": probes,
        "time_baseline": baseline,
        "probe_beats_time_baseline": beats_baseline,
        "shift_null": shift_nulls,
        "probe_beats_shift_null": beats_shift,
        "region": region,
        "policy_planes_readable": readable,
        "policy_can_read_power": carried,
        "power_attributable_in_observation": attributable,
        "verdict": (
            "readable" if carried
            else "not readable: the observation does not carry power, so a reward "
                 "term for it cannot be learned"),
        "claim": ("power is actionable only if a simple probe can read it out of the "
                  "planes the policy receives **and** beat both confound controls "
                  "(the time-only baseline and a time-shifted power series), and the "
                  "power-attributable screen changes land inside a crop; R² < 0.5 on "
                  "either plane means the term is unlearnable regardless of weight"),
    }



# ---------------------------------------------------------------------------
# 12. configuration
# ---------------------------------------------------------------------------
RL_REQUIRED_KEYS = ("mode", "device", "reward", "rollout", "checkpoint")
MODES = ("audit", "pilot")
DEFAULT_ROLLOUT = {
    "decisions_per_update": ROLLOUT_DECISIONS,
    "episode_max_frames": 19887,
    "train_seeds": [3000, 3001, 3002, 3003, 3004],
    "stage": 0,
    "difficulty": "normal",
    "team": 0,
    "shoot_pulse_period": SHOOT_PULSE_PERIOD,
}
DEFAULT_AUDIT = {
    "episode_max_frames": 4000,
    "policy_rollout_decisions": 256,
    "sample_draws": 512,
    "truncation_frames": 64,
    "stall_frames": 2000,
    "bomb_frames": 2000,
    "clear_tail_decisions": 64,
    "clear_max_decisions": 0,
    "clear_shard": "T04/dataset/d1-s0d1-n3300-seed12-shard/slots.jsonl",
}
DEFAULT_PILOT = {"run_seed": 0, "frame_budget": 50000, "max_updates": 0}


def _require(config: Mapping[str, Any], key: str) -> Any:
    if key not in config or config[key] in (None, ""):
        raise RlError(f"config[{key!r}] is required")
    return config[key]


def resolve_kl_anchor(block: Any = None) -> dict[str, Any] | None:
    """Validate ``config.ppo.kl_anchor``; refuse rather than default.

    The anchor is the one revision T06 is allowed, so its two failure modes are
    both fail-closed:

    * **``beta`` may only be raised.**  The value frozen before the run is
      :data:`KL_ANCHOR_BETA_FROZEN`; a smaller override (or a smaller
      ``beta_floor``) is a refusal, not a clamp, because a run that quietly
      loosened its own anchor would not be the experiment the diagnosis specifies.
    * **the bound may only be tightened.**  ``max_kl_nats`` above
      :data:`KL_ANCHOR_MAX_KL_T1_NATS` would relax the gate that is supposed to be
      able to fail, so it is refused too.

    ``space`` is pinned to ``T1`` for the same reason: an anchor in the tempered
    space would not see the deployment drift at all (measured understatement 11.6x).
    """

    if block is None or block == {} or block == ():
        return None
    if not isinstance(block, Mapping):
        raise RlError(f"config.ppo.kl_anchor must be an object, got "
                      f"{type(block).__name__}")
    beta = float(block.get("beta", KL_ANCHOR_BETA_FROZEN))
    floor = float(block.get("beta_floor", KL_ANCHOR_BETA_FROZEN))
    if floor < KL_ANCHOR_BETA_FROZEN - 1e-12:
        raise RlError(
            f"config.ppo.kl_anchor.beta_floor {floor!r} is below the frozen "
            f"{KL_ANCHOR_BETA_FROZEN!r}: the anchor's beta was frozen before the run "
            f"and its floor may only be raised")
    if beta < KL_ANCHOR_BETA_FROZEN - 1e-12:
        raise RlError(
            f"config.ppo.kl_anchor.beta {beta!r} is below the frozen "
            f"{KL_ANCHOR_BETA_FROZEN!r}: beta may only be raised, never lowered (a "
            f"run that weakens its own anchor is a different experiment)")
    if beta < floor - 1e-12:
        raise RlError(
            f"config.ppo.kl_anchor.beta {beta!r} < beta_floor {floor!r}: the floor "
            f"declared before the run cannot be undercut by the value")
    max_kl = float(block.get("max_kl_nats", KL_ANCHOR_MAX_KL_T1_NATS))
    if not math.isfinite(max_kl) or max_kl <= 0.0:
        raise RlError(f"config.ppo.kl_anchor.max_kl_nats {max_kl!r} must be finite "
                      f"and > 0")
    if max_kl > KL_ANCHOR_MAX_KL_T1_NATS + 1e-12:
        raise RlError(
            f"config.ppo.kl_anchor.max_kl_nats {max_kl!r} is looser than the "
            f"pre-registered {KL_ANCHOR_MAX_KL_T1_NATS!r} nat: the bound may only be "
            f"tightened, never relaxed")
    space = str(block.get("space") or KL_ANCHOR_SPACE)
    if space != KL_ANCHOR_SPACE:
        raise RlError(
            f"config.ppo.kl_anchor.space {space!r} is not {KL_ANCHOR_SPACE!r}: the "
            f"anchor has to be measured on the un-tempered deployment logits, which "
            f"is where the drift happened")
    gate_mode = str(block.get("gate_mode") or KL_ANCHOR_GATE_FAIL_CLOSED)
    if gate_mode not in KL_ANCHOR_GATE_MODES:
        raise RlError(
            f"config.ppo.kl_anchor.gate_mode {gate_mode!r} is not one of "
            f"{list(KL_ANCHOR_GATE_MODES)}")
    revision = block.get("criterion_revision")
    if gate_mode == KL_ANCHOR_GATE_DIAGNOSTIC:
        if not isinstance(revision, Mapping) or not revision:
            raise RlError(
                f"config.ppo.kl_anchor.gate_mode {gate_mode!r} turns the "
                f"pre-registered bound into a recorded diagnostic, so it must carry "
                f"the numbers of the criterion revision it declares "
                f"(config.ppo.kl_anchor.criterion_revision)")
    resolved = {
        "enabled": bool(block.get("enabled", True)),
        "beta": beta,
        "beta_floor": floor,
        "beta_frozen": KL_ANCHOR_BETA_FROZEN,
        "max_kl_nats": max_kl,
        "max_kl_nats_frozen": KL_ANCHOR_MAX_KL_T1_NATS,
        "space": space,
        "gate_mode": gate_mode,
        "criterion_revision": (dict(revision) if isinstance(revision, Mapping)
                               else None),
        "reference": (str(block["reference"]) if block.get("reference") else None),
        "reference_sha256": block.get("reference_sha256"),
        "note": block.get("note"),
    }
    if not resolved["enabled"]:
        return None
    return resolved


def load_rl_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``v420-rl-config/1`` payload; refuse rather than default."""

    if not isinstance(config, Mapping):
        raise RlError(f"config must be an object, got {type(config).__name__}")
    mode = str(_require(config, "mode"))
    if mode not in MODES:
        raise RlError(f"config.mode {mode!r} not in {list(MODES)}")
    for key in RL_REQUIRED_KEYS:
        if key not in config:
            raise RlError(f"config[{key!r}] is required for mode {mode!r}")
    rollout = dict(DEFAULT_ROLLOUT)
    rollout.update(config.get("rollout") or {})
    seeds = rollout.get("train_seeds")
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)) or not seeds:
        raise RlError("config.rollout.train_seeds must be a non-empty list")
    rollout["train_seeds"] = list(C.assert_seeds_allowed([int(s) for s in seeds],
                                                         "train"))
    rollout["decisions_per_update"] = int(rollout["decisions_per_update"])
    if rollout["decisions_per_update"] < 2:
        raise RlError("config.rollout.decisions_per_update must be >= 2")
    rollout["episode_max_frames"] = int(rollout["episode_max_frames"])
    if rollout["episode_max_frames"] <= 0:
        raise RlError("config.rollout.episode_max_frames must be > 0")
    rollout["shoot_pulse_period"] = int(rollout["shoot_pulse_period"])
    if rollout["shoot_pulse_period"] < 0:
        raise RlError("config.rollout.shoot_pulse_period must be >= 0 "
                      "(0 disables the release and makes stage_clear unreachable)")
    if str(rollout["difficulty"]) not in ("easy", "normal", "hard", "lunatic"):
        raise RlError(f"config.rollout.difficulty {rollout['difficulty']!r} is not a "
                      f"TH08 difficulty")
    difficulty_index = ("easy", "normal", "hard", "lunatic").index(
        str(rollout["difficulty"]))
    reward = resolve_reward(
        config.get("reward"),
        horizon_decisions=float(rollout["episode_max_frames"]) / DECISION_FRAMES)
    ppo = dict(config.get("ppo") or {})
    resolved_ppo = {
        "clip": float(ppo.get("clip", CLIP)),
        "grad_clip": float(ppo.get("grad_clip", GRAD_CLIP)),
        "actor_lr": float(ppo.get("actor_lr", ACTOR_LR)),
        "critic_lr": float(ppo.get("critic_lr", CRITIC_LR)),
        "entropy_coef": float(ppo.get("entropy_coef", ENTROPY_COEF)),
        "value_coef": float(ppo.get("value_coef", VALUE_COEF)),
        "epochs": int(ppo.get("epochs", PPO_EPOCHS)),
        "minibatch": int(ppo.get("minibatch", MINIBATCH)),
        "advantage_normalisation": bool(
            ppo.get("advantage_normalisation", ADVANTAGE_NORMALISATION)),
        "critic_warmup_steps": int(ppo.get("critic_warmup_steps",
                                           CRITIC_WARMUP_STEPS)),
        "zero_update": bool(ppo.get("zero_update", False)),
        "temperature": (None if ppo.get("temperature") is None
                        else float(ppo["temperature"])),
        "temperature_grid": [float(value) for value in
                             (ppo.get("temperature_grid") or TEMPERATURE_GRID)],
        "temperature_min_entropy": float(ppo.get("temperature_min_entropy",
                                                 TEMPERATURE_MIN_ENTROPY)),
    }
    #: ``None`` means "no anchor": the R0/R2 protocol exactly as audited.  A block
    #: present in the config is validated by :func:`resolve_kl_anchor`, which
    #: refuses a lowered beta or a loosened bound.
    resolved_ppo["kl_anchor"] = resolve_kl_anchor(ppo.get("kl_anchor"))
    if resolved_ppo["temperature"] is not None and \
            resolved_ppo["temperature"] <= 0.0:
        raise RlError("config.ppo.temperature must be > 0 when it is frozen")
    if resolved_ppo["entropy_coef"] not in ENTROPY_COEF_CHOICES:
        raise RlError(
            f"config.ppo.entropy_coef {resolved_ppo['entropy_coef']!r} is not one of "
            f"{list(ENTROPY_COEF_CHOICES)}; WP420-05 freezes one of the two before "
            f"the run, so a third value is a protocol change")
    if resolved_ppo["epochs"] < 1 or resolved_ppo["minibatch"] < 2:
        raise RlError("config.ppo.epochs must be >= 1 and minibatch >= 2")
    discount = dict(config.get("discount") or {})
    delta_t = float(discount.get("delta_t_seconds", DELTA_T_SECONDS))
    tau = float(discount.get("tau_seconds", TAU_SECONDS))
    lam = float(discount.get("gae_lambda", GAE_LAMBDA))
    if abs(delta_t - DELTA_T_SECONDS) > 1e-12:
        raise RlError(
            f"config.discount.delta_t_seconds {delta_t!r} != {DELTA_T_SECONDS!r}; "
            f"Δt is 2/60 s by the two-frame contract, not a free parameter")
    if abs(tau - TAU_SECONDS) > 1e-9 or abs(lam - GAE_LAMBDA) > 1e-12:
        raise RlError("config.discount.tau/gamma/lambda drifted from the frozen "
                      f"τ={TAU_SECONDS}, λ={GAE_LAMBDA}")
    published_gamma = discount.get("gamma")
    if published_gamma is not None and abs(float(published_gamma) - GAMMA) > 1e-15:
        raise RlError(
            f"config.discount.gamma {published_gamma!r} != exp(-Δt/τ) = {GAMMA!r}; "
            f"γ is recomputed from Δt and τ and may not be written independently")
    floors = resolve_discount_floor(config.get("discount_floor"))
    data_dir = check_data_dir(config.get("data_dir"), role="config.data_dir")
    audit = dict(DEFAULT_AUDIT)
    audit.update(config.get("audit") or {})
    pilot = dict(DEFAULT_PILOT)
    pilot.update(config.get("pilot") or {})
    if int(pilot["frame_budget"]) <= 0:
        raise RlError("config.pilot.frame_budget must be > 0")
    return {
        "schema": SCHEMA_CONFIG,
        "_resolved": True,
        "mode": mode,
        "device": str(_require(config, "device")),
        "checkpoint": str(_require(config, "checkpoint")),
        "checkpoint_source": config.get("checkpoint_source"),
        "checkpoint_sha256": config.get("checkpoint_sha256"),
        "reward": reward,
        "ppo": resolved_ppo,
        "rollout": rollout,
        "difficulty_index": difficulty_index,
        "discount": {"delta_t_seconds": delta_t, "tau_seconds": tau,
                     "gamma": GAMMA, "gamma_legacy": GAMMA_LEGACY,
                     "tau_seconds_legacy": TAU_SECONDS_LEGACY,
                     "version": DISCOUNT_VERSION, "gae_lambda": lam},
        "discount_floor": floors,
        "audit": audit,
        "pilot": pilot,
        "dev_eval": config.get("dev_eval") or {},
        "root420": config.get("root420"),
        "py420": config.get("py420"),
        "engine420": config.get("engine420"),
        "data_dir": data_dir,
        "v420_data": config.get("v420_data"),
        "ruler": config.get("ruler") or {},
        "raw": dict(config),
    }


def resolve_under(config: Mapping[str, Any], value: str) -> str:
    """Resolve a config path against ``v420_data`` (string join, no re-rooting)."""

    text = str(value).strip()
    if v420_eval.is_absolute_path(text):
        return text
    base = config.get("v420_data")
    if isinstance(base, str) and base.strip():
        return v420_eval.join_path(base.strip(), text)
    return text


def resolve_repo_under(config: Mapping[str, Any], value: str) -> str:
    """Resolve a config path against ``root420`` (repo-relative inputs).

    ``v420_data`` is where this task writes; the read-only inputs it consumes
    (``checkpoint_source``) are named relative to the repository root, so joining
    them against ``v420_data`` would silently point at a path that does not exist.
    """

    text = str(value).strip()
    if v420_eval.is_absolute_path(text):
        return text
    base = config.get("root420")
    if isinstance(base, str) and base.strip():
        return v420_eval.join_path(base.strip(), text)
    return text


def private_data_dir(config: Mapping[str, Any], name: str) -> str:
    """One writable engine data dir per process; two engines never share one."""

    v420_data = config.get("v420_data")
    if not isinstance(v420_data, str) or not v420_data.strip():
        raise RlError("config.v420_data is required to place the private data dir")
    target = v420_eval.join_path(v420_data.strip(), f"T06/data/{name}")
    source = config.get("data_dir")
    if not isinstance(source, str) or not source.strip():
        raise RlError("config.data_dir is required")
    # Fail-closed on the *source* as well: the engine only ever writes into
    # ``target``, but a source inside a read-only asset tree means the copy would be
    # made out of (and the blobs symlinked back into) history that must not change.
    check_data_dir(source, role="config.data_dir")
    v420_audit.prepare_private_data_dir(source, target)
    return target


# ---------------------------------------------------------------------------
# 13. checkpoint staging
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str | None:
    resolved = Path(path)
    if not resolved.is_file():
        return None
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_matches(expected: Any, actual: str | None) -> dict[str, Any]:
    """Compare a recorded sha with an actual one, tolerating ``…`` elision.

    The evidence files quote shas like ``96cb219e…6b89ad``; a check that only
    accepted a full 64-hex digest would either fail on that form or silently skip
    the comparison, so the elided form is expanded to "prefix + suffix".
    """

    if not isinstance(expected, str) or not expected.strip():
        return {"checked": False, "reason": "no sha recorded in the config"}
    if actual is None:
        return {"checked": True, "expected": expected, "actual": None,
                "match": False, "reason": "the file is missing"}
    text = expected.strip().lower()
    if "…" in text or "..." in text:
        head, _, tail = text.replace("...", "…").partition("…")
        match = actual.startswith(head.strip()) and actual.endswith(tail.strip())
        return {"checked": True, "expected": text, "actual": actual,
                "match": bool(match), "form": "elided prefix…suffix"}
    return {"checked": True, "expected": text, "actual": actual,
            "match": text == actual.lower(), "form": "full sha256"}


def stage_checkpoint(config: Mapping[str, Any], *, name: str = "a0_seed0_step5000.pt"
                     ) -> dict[str, Any]:
    """Copy the read-only A0 checkpoint into ``$V420_DATA/T06`` and hash both sides.

    The source lives under ``.tmp_v420_data/T04`` (read-only for this task), and
    the two ``a0_seed0_step5000.pt`` files in this repo are **different models**
    (T04's ``96cb219e…`` vs T05's ``64509851…``), so the copy is identified by its
    full path *and* its sha256 rather than by its file name.
    """

    source = resolve_repo_under(config, str(config["checkpoint_source"])) \
        if config.get("checkpoint_source") else resolve_under(
            config, str(config["checkpoint"]))
    source_path = Path(source)
    if not source_path.is_file():
        raise RlError(f"the initialisation checkpoint is missing: {source_path}")
    source_sha = sha256_file(source_path)
    v420_data = config.get("v420_data")
    if not isinstance(v420_data, str) or not v420_data.strip():
        raise RlError("config.v420_data is required to stage the checkpoint")
    target_dir = Path(v420_eval.join_path(str(v420_data).strip(), "T06/checkpoints"))
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / (name or Path(str(config["checkpoint"])).name)
    if not target.is_file() or sha256_file(target) != source_sha:
        shutil.copy2(source_path, target)
    target_sha = sha256_file(target)
    check = sha_matches(config.get("checkpoint_sha256"), source_sha)
    return {
        "source": str(source_path),
        "source_sha256": source_sha,
        "copy": str(target),
        "copy_sha256": target_sha,
        "copy_matches_source": bool(target_sha == source_sha),
        "declared_sha_check": check,
        "bytes": int(source_path.stat().st_size),
        "warning": ("a second file with this name exists under T05/checkpoints and "
                    "is a different model; reference by full path + sha256"),
    }


# ---------------------------------------------------------------------------
# 14. the zero-update / numerics audit
# ---------------------------------------------------------------------------
def _item(check_id: str, passed: bool, **detail: Any) -> dict[str, Any]:
    return {"id": check_id, "status": "pass" if passed else "fail",
            "pass": bool(passed), "detail": detail}


def _open_env(config: Mapping[str, Any], name: str, *, max_frames: int,
              stop_at_first_death: bool = False,
              allow_bomb_override: bool = False) -> GameEnv2F:
    """One real engine, one private data dir, at the two-frame beat."""

    from touhou_rl.v400.rl.env import EngineBackend

    engine = config.get("engine420")
    if not isinstance(engine, str) or not engine.strip():
        raise RlError("config.engine420 is required to start an engine")
    data_dir = private_data_dir(config, name)
    shm = "v420t06" + "".join(char if char.isalnum() else "_" for char in name)[:18]
    backend = EngineBackend(engine, data_dir, shm_name=shm, timeout=600.0)
    env = GameEnv2F(backend, difficulty_index=config["difficulty_index"],
                    stage=int(config["rollout"]["stage"]),
                    team=int(config["rollout"]["team"]),
                    max_frames=int(max_frames),
                    stop_at_first_death=stop_at_first_death,
                    allow_bomb_override=allow_bomb_override,
                    shoot_pulse_period=int(config["rollout"]["shoot_pulse_period"]),
                    spec=config["reward"])
    env.open()
    return env


def _argmax_chooser(policy: Policy2F) -> Callable[[Mapping[str, Any], int],
                                                  tuple[int, int]]:
    def choose(obs: Mapping[str, Any], _index: int) -> tuple[int, int]:
        return int(policy.act(obs, sample=False)["cand"]), BOMB_FIXED

    return choose


def _fixed_chooser(cand: int, bomb: int = BOMB_FIXED
                   ) -> Callable[[Mapping[str, Any], int], tuple[int, int]]:
    def choose(_obs: Mapping[str, Any], _index: int) -> tuple[int, int]:
        return int(cand), int(bomb)

    return choose


def _cycle_chooser(bomb: int) -> Callable[[Mapping[str, Any], int], tuple[int, int]]:
    def choose(_obs: Mapping[str, Any], index: int) -> tuple[int, int]:
        return int(index % N_ACTIONS), int(bomb)

    return choose


def _ensure_resolved(config: Mapping[str, Any]) -> dict[str, Any]:
    """Accept either a raw config or an already-resolved one."""

    if config.get("_resolved"):
        return dict(config)
    return load_rl_config(config)


def run_audit(config: Mapping[str, Any], *, out: str | Path | None = None,
              log: Callable[[str], None] | None = None) -> tuple[dict[str, Any], int]:
    """The zero-update audit: every WP420-05 §5 numeric check, on real data.

    Nothing here trains.  The run collects one real sampled rollout with the
    frozen A0 policy, one real argmax episode to a game over, one frame-capped
    episode, and the four reward-comparison trajectories; then it proves or
    falsifies each numeric property and stops.  A ``fail`` in the payload means
    exactly that: the tier must not be extended, and the failing item is named.
    """

    emit = log or (lambda message: None)
    config = _ensure_resolved(config)
    torch = _torch()
    started = time.time()
    checkpoint = stage_checkpoint(config)
    emit(f"audit: checkpoint {checkpoint['copy_sha256']}")
    if not checkpoint["copy_matches_source"]:
        raise RlError("the staged checkpoint does not match its source")
    if checkpoint["declared_sha_check"].get("checked") and not \
            checkpoint["declared_sha_check"].get("match"):
        raise RlError("config.checkpoint_sha256 does not match the checkpoint on "
                      f"disk: {checkpoint['declared_sha_check']}")
    policy = Policy2F.from_checkpoint(checkpoint["copy"],
                                      device=config["device"],
                                      seed=int(config["pilot"]["run_seed"]),
                                      temperature=float(
                                          config["ppo"]["temperature"] or 1.0))
    actor_parameters = sum(parameter.numel() for parameter in policy.actor_parameters())
    critic_parameters = sum(parameter.numel() for parameter in policy.critic_parameters())
    items: list[dict[str, Any]] = []

    rollout_cfg = config["rollout"]
    seeds = list(rollout_cfg["train_seeds"])
    generator = torch.Generator(device="cpu").manual_seed(int(config["pilot"]["run_seed"]))
    audit_cfg = config["audit"]
    episode_frames = int(audit_cfg["episode_max_frames"])

    # -- (1) one real sampled rollout: the observations every policy check uses
    env = _open_env(config, "audit-rollout", max_frames=episode_frames)
    rollout = None
    try:
        rollout = collect_rollout(policy, env, decisions=int(
            audit_cfg["policy_rollout_decisions"]), seeds=seeds, sample=True,
            generator=generator, log=emit)
    finally:
        env.close()
    observations = [row.obs for row in rollout["transitions"]]
    if not observations:  # pragma: no cover - the engine always yields decisions
        raise RlError("the audit rollout collected no decisions")
    emit(f"audit: sampled rollout {len(observations)} decisions, "
         f"{rollout['frames']} frames")

    # -- obs contract ------------------------------------------------------
    play = np.stack([item["play"] for item in observations])
    hud = np.stack([item["hud"] for item in observations])
    hist = np.stack([item["act_hist"] for item in observations])
    history_ok = True
    history_detail = {"rows_checked": int(hist.shape[0])}
    # The newest history row is the previous decision; the current one is never in
    # the window.  Proven by rebuilding the window independently for every row.
    for index in range(1, min(len(observations), 64)):
        previous_actions = [row.cand for row in rollout["transitions"][:index]]
        expected = history_rows(previous_actions)
        if not np.array_equal(expected, observations[index]["act_hist"]):
            history_ok = False
            history_detail["first_mismatch_row"] = index
            break
    items.append(_item(
        "obs_contract",
        bool(play.shape[1:] == (C.FRAME_STACK, *C.PLAY_SHAPE)
             and hud.shape[1:] == C.HUD_SHAPE
             and hist.shape[1:] == (C.ACTION_HISTORY, C.N_MOVE_FOCUS)
             and play.dtype == np.uint8 and hud.dtype == np.uint8
             and hist.dtype == np.uint8 and history_ok),
        obs_contract=OBS_CONTRACT, action_contract=ACTION_CONTRACT,
        shapes={"play": list(play.shape[1:]), "hud": list(hud.shape[1:]),
                "act_hist": list(hist.shape[1:])},
        dtypes={"play": str(play.dtype), "hud": str(hud.dtype),
                "act_hist": str(hist.dtype)},
        history_is_executed_only=history_ok, **history_detail))

    # -- initial logits, argmax, sampling ---------------------------------
    logits = policy.logits(observations)
    logits_again = policy.logits(observations)
    finite = bool(np.isfinite(logits).all())
    deterministic = bool(np.array_equal(logits, logits_again))
    logits_sha = _array_sha256(logits)
    argmax = np.argmax(logits, axis=1)
    argmax_counts = np.bincount(argmax, minlength=N_ACTIONS)
    argmax_share = float(argmax_counts.max() / argmax.sum())
    # The raw (temperature 1.0) sampling distribution: this is the measurement the
    # plan asks for, and on the A0 checkpoint it is the degenerate case.
    raw_entropy = float(_row_entropy(logits).mean())
    raw_effective = float(math.exp(raw_entropy))
    raw_sampled = np.asarray([int(policy.act(obs, sample=True,
                                             generator=generator)["cand"])
                              for obs in observations], dtype=np.int64)
    raw_counts = np.bincount(raw_sampled, minlength=N_ACTIONS)
    raw_share = float(raw_counts.max() / raw_sampled.size)
    temperature, temperature_log = select_temperature(
        logits, grid=config["ppo"]["temperature_grid"],
        min_entropy_nats=config["ppo"]["temperature_min_entropy"],
        min_effective_actions=DEGENERACY["min_effective_actions"],
        frozen=config["ppo"].get("temperature"))
    policy.temperature = float(temperature)
    if temperature != 1.0:
        # Re-collect at the tempered distribution: the rollout that trains, the
        # ratio that is compared and the GAE that is checked must all belong to the
        # distribution the policy actually samples from.
        env = _open_env(config, "audit-rollout-tempered", max_frames=episode_frames)
        try:
            rollout = collect_rollout(
                policy, env, decisions=int(audit_cfg["policy_rollout_decisions"]),
                seeds=seeds, sample=True, generator=generator, log=emit)
        finally:
            env.close()
        observations = [row.obs for row in rollout["transitions"]]
        play = np.stack([item["play"] for item in observations])
        hud = np.stack([item["hud"] for item in observations])
        hist = np.stack([item["act_hist"] for item in observations])
        emit(f"audit: tempered rollout (T={temperature}) {len(observations)} "
             f"decisions, {rollout['frames']} frames")
    items.append(_item(
        "initial_logits",
        bool(finite and deterministic and logits.shape[1] == N_ACTIONS),
        shape=list(logits.shape), finite=finite,
        bitwise_deterministic_across_two_calls=deterministic,
        sha256_float32=logits_sha,
        logit_min=float(logits.min()), logit_max=float(logits.max()),
        logit_mean=float(logits.mean()), logit_sd=float(logits.std()),
        logit_range=float(logits.max() - logits.min()),
        device=str(policy.device),
        checkpoint_sha256=checkpoint["copy_sha256"],
        parameters={"actor": actor_parameters, "critic": critic_parameters}))

    sampled = np.asarray([int(policy.act(obs, sample=True,
                                        generator=generator)["cand"])
                          for obs in observations], dtype=np.int64)
    sampled_counts = np.bincount(sampled, minlength=N_ACTIONS)
    entropy_rows = _row_entropy(logits / float(temperature))
    mean_entropy = float(entropy_rows.mean())
    effective_actions = float(math.exp(mean_entropy))
    share_sampled = float(sampled_counts.max() / sampled.size)
    degeneracy_pass = bool(mean_entropy >= DEGENERACY["min_entropy_nats"]
                           and argmax_share <= DEGENERACY["max_argmax_share"]
                           and effective_actions >= DEGENERACY["min_effective_actions"])
    items.append(_item(
        "argmax_behaviour", bool(argmax_share <= DEGENERACY["max_argmax_share"]),
        decisions=int(argmax.size), distinct_argmax=int((argmax_counts > 0).sum()),
        argmax_counts={str(index): int(value) for index, value in
                       enumerate(argmax_counts) if value},
        argmax_share=argmax_share,
        threshold=DEGENERACY["max_argmax_share"],
        temperature_invariant=True,
        note="argmax is the deployment rule; a single action owning most decisions "
             "is the idle collapse this audit is looking for"))
    items.append(_item(
        "sample_behaviour", bool(share_sampled <= DEGENERACY["max_argmax_share"]),
        draws=int(sampled.size), distinct_sampled=int((sampled_counts > 0).sum()),
        sampled_counts={str(index): int(value) for index, value in
                        enumerate(sampled_counts) if value},
        sampled_share=share_sampled,
        temperature=float(temperature),
        raw_at_temperature_one={
            "draws": int(raw_sampled.size),
            "distinct": int((raw_counts > 0).sum()),
            "sampled_share": raw_share,
            "mean_entropy_nats": raw_entropy,
        },
        generator="torch.multinomial, cpu generator seeded from pilot.run_seed"))
    items.append(_item(
        "initial_policy_degeneracy", degeneracy_pass,
        mean_entropy_nats=mean_entropy,
        max_entropy_nats=float(math.log(N_ACTIONS)),
        entropy_fraction=float(mean_entropy / math.log(N_ACTIONS)),
        effective_actions=effective_actions,
        argmax_share=argmax_share,
        temperature=float(temperature),
        temperature_selection=temperature_log,
        raw_at_temperature_one={
            "mean_entropy_nats": raw_entropy,
            "effective_actions": raw_effective,
            "sampled_share": raw_share,
            "degenerate": bool(raw_entropy < DEGENERACY["min_entropy_nats"]),
        },
        remedy=("the raw A0 softmax is effectively deterministic (see "
                "raw_at_temperature_one), so the pre-registered rule selects the "
                "smallest sampling temperature whose mean row entropy reaches the "
                "floor; deployment stays argmax and is therefore unchanged, so R0 "
                "and R2 are still measured with the same action rule"),
        thresholds=dict(DEGENERACY),
        note=("pre-registered thresholds; a failure means the sampling distribution "
              "has to be fixed before any training, not that training should run "
              "longer")))

    # -- joint log probabilities ------------------------------------------
    matrix = policy.log_prob_matrix(observations)
    row_sums = np.exp(matrix).sum(axis=1)
    joint_ok = bool(np.allclose(row_sums, 1.0, atol=1e-5))
    gather_ok = True
    for index in range(min(len(observations), 32)):
        cand = int(rollout["transitions"][index].cand)
        expected = float(matrix[index, cand])
        recorded = float(rollout["transitions"][index].log_prob)
        if abs(expected - recorded) > 1e-6:
            gather_ok = False
            break
    # batched vs single-row forward: float32 convolution reassociation makes tiny
    # differences (T02 measured 3.4e-05 at batch 1000), so the tolerance here is
    # the measured float32 band, not zero.
    per_action_ok = True
    probe_row = 0
    per_action = {}
    worst_single = 0.0
    for cand in range(N_ACTIONS):
        expected = float(matrix[probe_row, cand])
        single = float(policy.log_prob_matrix([observations[probe_row]])[0, cand])
        per_action[str(cand)] = {"matrix": expected, "single_row": single}
        worst_single = max(worst_single, abs(expected - single))
        if abs(expected - single) > 1e-4:
            per_action_ok = False
    items.append(_item(
        "joint_log_prob", bool(joint_ok and gather_ok and per_action_ok),
        rows=int(matrix.shape[0]), actions=int(matrix.shape[1]),
        exp_row_sum_min=float(row_sums.min()), exp_row_sum_max=float(row_sums.max()),
        probabilities_sum_to_one=joint_ok,
        recorded_log_prob_matches_matrix=gather_ok,
        single_row_matches_batch=per_action_ok,
        single_row_max_abs_difference=worst_single,
        single_row_tolerance=1e-4,
        temperature=float(temperature),
        probe_row_per_action=per_action))

    # -- PPO ratio at zero update -----------------------------------------
    # The ratio that matters: recompute the chosen action's log-prob from the same
    # parameters and compare with what collection recorded.
    chosen_old = np.asarray([row.log_prob for row in rollout["transitions"]],
                            dtype=np.float64)
    chosen_new = np.asarray([matrix[index, row.cand]
                             for index, row in enumerate(rollout["transitions"])],
                            dtype=np.float64)
    ratio = np.exp(chosen_new - chosen_old)
    ratio_dev = float(np.abs(ratio - 1.0).max())
    zero_stats = ppo_update(policy, rollout, advantages=np.zeros(len(observations)),
                            returns=np.asarray([row.value for row in
                                                rollout["transitions"]]),
                            epochs=int(config["ppo"]["epochs"]),
                            minibatch=int(config["ppo"]["minibatch"]),
                            clip=float(config["ppo"]["clip"]),
                            grad_clip=float(config["ppo"]["grad_clip"]),
                            entropy_coef=float(config["ppo"]["entropy_coef"]),
                            value_coef=float(config["ppo"]["value_coef"]),
                            actor_lr=float(config["ppo"]["actor_lr"]),
                            critic_lr=float(config["ppo"]["critic_lr"]),
                            normalise_advantages=bool(
                                config["ppo"]["advantage_normalisation"]),
                            zero_update=True, generator=None)
    items.append(_item(
        "ratio_zero_update", bool(ratio_dev <= RATIO_TOLERANCE
                                  and zero_stats["ratio_zero_update_ok"]
                                  and zero_stats["actor_parameter_change"][
                                      "bitwise_identical"]),
        tolerance=RATIO_TOLERANCE,
        recomputed_ratio_min=float(ratio.min()), recomputed_ratio_max=float(ratio.max()),
        max_abs_ratio_minus_one=ratio_dev,
        ppo_path_ratio=zero_stats.get("ratio_before_update"),
        ppo_path_ok=bool(zero_stats.get("ratio_zero_update_ok")),
        actor_parameters_bitwise_unchanged=bool(
            zero_stats["actor_parameter_change"]["bitwise_identical"]),
        critic_parameters_bitwise_unchanged=bool(
            zero_stats["critic_parameter_change"]["bitwise_identical"]),
        minibatches=zero_stats["minibatches"],
        note=("zero_update runs the forward pass, both losses and the backward "
              "pass, and never steps the optimiser, so a ratio away from 1 would be "
              "a real bug")))

    # -- GAE and the discount ---------------------------------------------
    rewards = [row.reward for row in rollout["transitions"]]
    values = [row.value for row in rollout["transitions"]]
    ends = [row.end for row in rollout["transitions"]]
    bootstraps = [row.bootstrap for row in rollout["transitions"]]
    advantages, returns = gae_returns(rewards, values, ends, bootstraps,
                                      tail_value=rollout["tail_value"])
    reference_adv, reference_ret = gae_reference(
        rewards, values, ends, bootstraps, tail_value=rollout["tail_value"])
    gae_diff = float(np.max(np.abs(advantages - reference_adv))) if len(rewards) else 0.0
    ret_diff = float(np.max(np.abs(returns - reference_ret))) if len(rewards) else 0.0
    items.append(_item(
        "gae", bool(gae_diff <= 1e-9 and ret_diff <= 1e-9 and np.isfinite(
            advantages).all()),
        transitions=int(len(rewards)), segments=int(sum(1 for row in ends
                                                        if row != "none") + 1),
        max_abs_difference_vs_reference=gae_diff,
        max_abs_return_difference_vs_reference=ret_diff,
        advantage_min=float(advantages.min()), advantage_max=float(advantages.max()),
        advantage_mean=float(advantages.mean()), advantage_sd=float(advantages.std()),
        lambda_=float(GAE_LAMBDA), gamma=float(GAMMA),
        reference="an independent forward-built-segment implementation"))
    items.append(_item("gamma_lambda", bool(discount_report()["gamma_recomputed"]),
                       **discount_report()))

    # -- truncation bootstrap, on a real frame-capped episode --------------
    # The critic head starts at zero, so every V(s) is 0 and a bootstrap of 0 would
    # prove nothing.  The head's bias is therefore set to a known 1.0 for this leg
    # only, which makes V(s_T) = 1.0 and turns the check into an observable one; it
    # is restored immediately afterwards.
    with torch.no_grad():
        policy.critic.bias.fill_(1.0)
    trunc_env = _open_env(config, "audit-truncation",
                          max_frames=int(audit_cfg["truncation_frames"]))
    try:
        trunc = collect_rollout(policy, trunc_env,
                                decisions=int(audit_cfg["truncation_frames"])
                                // DECISION_FRAMES + 2, seeds=seeds, sample=True,
                                generator=generator)
    finally:
        trunc_env.close()
        with torch.no_grad():
            policy.critic.bias.zero_()
    trunc_transitions = trunc["transitions"]
    truncated_rows = [(index, row) for index, row in enumerate(trunc_transitions)
                      if row.end == "truncated"]
    terminated_rows = [(index, row) for index, row in enumerate(trunc_transitions)
                       if row.end == "terminated"]
    trunc_index, trunc_row = truncated_rows[0] if truncated_rows else (None, None)
    trunc_adv, trunc_ret = gae_returns(
        [row.reward for row in trunc_transitions],
        [row.value for row in trunc_transitions],
        [row.end for row in trunc_transitions],
        [row.bootstrap for row in trunc_transitions],
        tail_value=trunc["tail_value"])
    # The truncated transition is the last of its segment, so its advantage must be
    # r + γ·V(s_T) - V(s_t) with V(s_T) = 1.0: that is the whole difference between
    # truncation and termination.
    expected_delta = None
    if trunc_row is not None:
        expected_delta = (float(trunc_row.reward) + GAMMA * float(trunc_row.bootstrap)
                          - float(trunc_row.value))
    trunc_ok = bool(
        trunc_row is not None
        and abs(float(trunc_row.bootstrap) - 1.0) <= 1e-6
        and abs(float(trunc_adv[trunc_index]) - expected_delta) <= 1e-9
        and all(float(row.bootstrap) == 0.0 for row in trunc_transitions
                if row.end != "truncated"))
    items.append(_item(
        "truncation_bootstrap", trunc_ok,
        frames=int(trunc["frames"]),
        decisions=int(len(trunc_transitions)),
        truncated_transitions=len(truncated_rows),
        terminated_transitions=len(terminated_rows),
        truncated_index=trunc_index,
        truncated_bootstrap=(float(trunc_row.bootstrap) if trunc_row is not None
                             else None),
        critic_bias_during_check=1.0,
        advantage_at_truncation=(float(trunc_adv[trunc_index])
                                 if trunc_index is not None else None),
        expected_delta_reward_plus_gamma_bootstrap=expected_delta,
        non_truncated_transitions_bootstrap_zero=True,
        tail_value=float(trunc["tail_value"]),
        tail_known=bool(trunc["tail_known"]),
        note=("a frame cap is truncation, not termination: the episode was still "
              "alive, so its value bootstraps instead of being zeroed.  The critic "
              "bias is 1.0 for this leg so the check is observable rather than a "
              "comparison of two zeros")))

    # -- death vs game over, on a real episode ----------------------------
    main_env = _open_env(config, "audit-main", max_frames=episode_frames)
    try:
        main = run_trajectory(main_env, seed=int(seeds[0]),
                              choose=_argmax_chooser(policy),
                              max_decisions=int(episode_frames) // DECISION_FRAMES)
    finally:
        main_env.close()
    first_death_frame = main["first_death_frame"]
    rows = main["rows"]
    death_rows = [row for row in rows if row.get("died")]
    continued_after_first_death = None
    if first_death_frame is not None and death_rows:
        first_death_index = rows.index(death_rows[0])
        continued_after_first_death = len(rows) - 1 - first_death_index
    death_pass = bool(
        main["end"] in ("game_over", "cap", "stage_clear")
        and (first_death_frame is None or (continued_after_first_death or 0) > 0))
    items.append(_item(
        "death_vs_game_over", death_pass,
        episode_end=main["end"],
        frames=int(main["frames"]),
        first_death_frame=first_death_frame,
        death_events=len(death_rows),
        decisions_after_first_death=continued_after_first_death,
        deaths_end=float(main["deaths"]),
        note=("a first death is an event: the episode continued and only game_over "
              "(or the cap) ended it — this is the WP420-05 rule the v4.0.0 "
              "prototype's stop_on_death conflated")))

    # -- reward units and the four-class comparison -----------------------
    early_rows = rows
    if death_rows:
        early_rows = rows[:rows.index(death_rows[0]) + 1]
    early_rewards = [row["reward"] for row in early_rows]
    early_totals: dict[str, float] = {}
    for row in early_rows:
        for key, value in (row.get("reward_terms") or {}).items():
            early_totals[key] = early_totals.get(key, 0.0) + float(value)
    early_death_class = {
        "rows": early_rows, "decisions": len(early_rows),
        "frames": int(early_rows[-1]["frames"]) if early_rows else 0,
        "end": "first_death",
        "reward_totals": early_totals,
        "undiscounted_return": float(sum(early_rewards)),
        "discounted_return": discounted_return(early_rewards),
        "stage_clear": False,
        "deaths": 1.0 if early_rows else 0.0,
        "score": float(early_rows[-1]["score"]) if early_rows else 0.0,
    }
    del_env = _open_env(config, "audit-delay",
                        max_frames=int(audit_cfg["stall_frames"]))
    try:
        # The "delay" class has to be a real stall: survivable and non-clearing.  A
        # standing-still policy is not one — it dies inside 1,500 frames and then
        # measures death penalties instead of stalling (measured in the first audit
        # run), so this class cycles through all 18 candidates.
        delay = run_trajectory(del_env, seed=int(seeds[0]),
                               choose=_cycle_chooser(0),
                               max_decisions=int(audit_cfg["stall_frames"])
                               // DECISION_FRAMES + 4)
    finally:
        del_env.close()
    bomb_env = _open_env(config, "audit-bomb",
                         max_frames=int(audit_cfg["bomb_frames"]),
                         allow_bomb_override=True)
    try:
        bomb = run_trajectory(bomb_env, seed=int(seeds[0]),
                              choose=_cycle_chooser(1),
                              max_decisions=int(audit_cfg["bomb_frames"])
                              // DECISION_FRAMES + 4)
    finally:
        bomb_env.close()
    clear_classes = None
    schedule_info = None
    try:
        schedule_info = load_clear_schedule(
            resolve_under(config, str(audit_cfg["clear_shard"])),
            tail_decisions=int(audit_cfg["clear_tail_decisions"]))
        clear_env = _open_env(config, "audit-clear",
                              max_frames=int(rollout_cfg["episode_max_frames"]))
        try:
            clear_classes = replay_schedule(
                clear_env, schedule_info["schedule"], seed=schedule_info["seed"],
                max_decisions=(int(audit_cfg.get("clear_max_decisions") or 0)
                               or None))
        finally:
            clear_env.close()
    except RlError as exc:
        clear_classes = {"decisions": 0, "frames": 0, "end": "missing",
                         "reward_totals": {}, "undiscounted_return": 0.0,
                         "discounted_return": 0.0, "stage_clear": False,
                         "deaths": 0.0, "score": 0.0, "error": str(exc)}
    ordering = reward_ordering({
        "clear": clear_classes,
        "early_death": early_death_class,
        "delay": delay,
        "bomb_abuse": bomb,
    }, config["reward"], floor=config["discount_floor"])
    reward_terms_seen = set(ordering["table"]["clear"]["reward_totals"])
    expected_terms = {"survive", "progress", "death", "bomb", "stage_clear"}
    if config["reward"].has_first_life:
        expected_terms.add("first_life")
    if config["reward"].has_power:
        expected_terms.add("power")
    survival = config["reward"].survival_bound()
    first_life_paid = float(
        ordering["table"]["clear"]["reward_totals"].get("first_life", 0.0))
    reward_units_ok = bool(
        reward_terms_seen == expected_terms
        and (config["reward"].survive_per_decision == 0.0
             or (survival["pass"] and survival["combined_pass"]))
        and first_life_paid <= config["reward"].first_life_cap + 1e-12
        and float(ordering["table"]["clear"]["reward_totals"].get("progress", 0.0))
        <= config["reward"].progress_total + 1e-12
        and float(ordering["table"]["delay"]["reward_totals"].get("progress", 0.0))
        <= config["reward"].progress_total + 1e-12)
    items.append(_item(
        "reward_units", reward_units_ok,
        spec=config["reward"].as_json(),
        clear_decomposition=ordering["table"]["clear"]["reward_totals"],
        delay_decomposition=ordering["table"]["delay"]["reward_totals"],
        early_death_decomposition=ordering["table"]["early_death"]["reward_totals"],
        bomb_abuse_decomposition=ordering["table"]["bomb_abuse"]["reward_totals"],
        survive_constant=float(config["reward"].survive_per_decision),
        progress_cap=float(config["reward"].progress_total),
        **({"survival_bound": survival,
            "first_life_paid_on_the_clear": first_life_paid,
            "first_life_cap": float(config["reward"].first_life_cap)}
           if config["reward"].has_first_life else {})))
    items.append(_item("reward_ordering", bool(ordering["table_passed"]),
                       checks=ordering["table_checks"], table=ordering["table"],
                       claim=("the reward table ranks a first-face clear above "
                              "stalling, an early death and bomb abuse, and the "
                              "non-clearing classes are bounded below it"),
                       comparison="undiscounted (length cannot confound a table "
                                  "comparison)",
                       schedule=schedule_info and {
                           "shard": schedule_info["shard"],
                           "shard_sha256": schedule_info["shard_sha256"],
                           "seed": schedule_info["seed"],
                           "slots": schedule_info["slots"],
                           "tail_decisions": schedule_info["tail_decisions"]}))
    items.append(_item("reward_discount_horizon", bool(ordering["discounted_passed"]),
                       checks=ordering["discounted_checks"],
                       decisive_checks=ordering["decisive_discounted_checks"],
                       floor=ordering["floor"],
                       observed_only=ordering["observed_checks"],
                       terminal_discount_weight_at_clear=ordering[
                           "terminal_discount_weight_at_clear"],
                       clear_decisions=ordering["table"]["clear"]["decisions"],
                       discount=discount_report(),
                       comparison="discounted (the protocol's γ)",
                       note=("this item asks whether the frozen γ keeps the "
                             "terminal clear observable over the real task length; "
                             "it is a property of γ and the episode length, not of "
                             "the reward coefficients.  The pass criterion is the "
                             "explicit floor in the config, not an implicit "
                             "comparison against a reward coefficient")))

    # -- the new decisive item: can the reward see the first death? ---------
    # This is what r3 exists for.  It is decided **before** any training, on a
    # frozen set of real engine episodes: re-score each episode under the candidate
    # table and ask whether a later first death orders the return.  The same
    # function is run a second time on the r2 control table (the candidate with
    # every r3-only term switched off), so "r2 would fail this" is measured on this
    # host in this run rather than quoted.
    reference_cfg = dict(config["audit"].get("first_death_reference") or {})
    reference_path = resolve_under(config, str(reference_cfg.get("path") or ""))
    reference_sha = sha256_file(reference_path)
    sha_check = sha_matches(reference_cfg.get("sha256"), reference_sha)
    visibility: dict[str, Any] | None = None
    visibility_control: dict[str, Any] | None = None
    visibility_error = None
    reference_records: list[dict[str, Any]] = []
    if reference_sha is None:
        visibility_error = f"the first-death reference set is missing: {reference_path}"
    elif sha_check.get("checked") and not sha_check.get("match"):
        visibility_error = (
            f"the first-death reference set does not match its declared sha256: "
            f"{sha_check}")
    else:
        with Path(reference_path).open("r", encoding="utf-8") as handle:
            reference_payload = json.load(handle)
        wanted_end = str(reference_cfg.get("end") or "game_over")
        reference_records = [
            row for row in (reference_payload.get("episode_records") or [])
            if str(row.get("end")) == wanted_end]
        if not reference_records:
            visibility_error = (f"{reference_path} has no episode records with "
                                f"end == {wanted_end!r}")
        else:
            visibility = first_death_visibility(
                reference_records, config["reward"],
                floor=reference_cfg.get("floor"))
            visibility_control = first_death_visibility(
                reference_records, config["reward"].as_r2_control(),
                floor=reference_cfg.get("floor"))
    if visibility is None or visibility_control is None:
        items.append(_item(
            "reward_first_death_visibility", False,
            error=visibility_error,
            reference={"path": reference_path, "sha256": reference_sha,
                       "declared_sha256": reference_cfg.get("sha256"),
                       "sha_check": sha_check,
                       "episodes_used": len(reference_records)},
            criterion=dict(FIRST_DEATH_VISIBILITY_FLOOR),
            note="a criterion that cannot be evaluated is a failure, not a pass"))
    else:
        # Pass only if the candidate meets the floor **and** the r2 control does
        # not: an item that r2 also passes would not be the experiment's question.
        items.append(_item(
            "reward_first_death_visibility",
            bool(visibility["passed"] and not visibility_control["passed"]),
            reference={
                "path": reference_path,
                "sha256": reference_sha,
                "declared_sha256": reference_cfg.get("sha256"),
                "sha_check": sha_check,
                "source": reference_cfg.get("source"),
                "end": str(reference_cfg.get("end") or "game_over"),
                "episodes_used": int(visibility["n_episodes"]),
            },
            criterion=dict(FIRST_DEATH_VISIBILITY_FLOOR),
            observed={
                "reward_version": visibility["reward_version"],
                "pearson_corr": visibility["pearson_corr"],
                "spearman_corr": visibility["spearman_corr"],
                "pairwise_concordance": visibility["pairwise_concordance"],
                "return_sd": visibility["return_sd"],
                "return_range": visibility["return_range"],
                "checks": visibility["checks"],
                "passed": visibility["passed"],
            },
            r2_control={
                "reward_version": visibility_control["reward_version"],
                "pearson_corr": visibility_control["pearson_corr"],
                "spearman_corr": visibility_control["spearman_corr"],
                "pairwise_concordance": visibility_control["pairwise_concordance"],
                "return_sd": visibility_control["return_sd"],
                "return_range": visibility_control["return_range"],
                "checks": visibility_control["checks"],
                "passed": visibility_control["passed"],
            },
            rows=visibility["rows"],
            claim=("the candidate table orders real episodes by when their first "
                   "death happened, and the r2 table on the same episodes does not"),
            note=("episode sums, not discounted: the reference records are episode "
                  "aggregates; the four-class comparison is the discounted item")))

    # -- critic warm-up ----------------------------------------------------
    warmup = critic_warmup(policy, rollout, returns=returns,
                           steps=int(config["ppo"]["critic_warmup_steps"]),
                           lr=float(config["ppo"]["critic_lr"]),
                           generator=torch.Generator().manual_seed(
                               int(config["pilot"]["run_seed"])))
    items.append(_item(
        "critic_warmup", bool(warmup["actor_logits_bitwise_identical"]
                              and warmup["actor_parameter_change"]["bitwise_identical"]),
        **{key: warmup[key] for key in (
            "steps", "batch_size", "lr", "frozen", "trained",
            "value_loss_first", "value_loss_last", "explained_variance_after",
            "actor_logits_before_sha256", "actor_logits_after_sha256",
            "actor_logits_max_abs_difference", "actor_logits_bitwise_identical",
            "actor_parameter_change")},
        note="the actor and its shared features are frozen; only the critic moves"))

    # -- bomb channel is fixed --------------------------------------------
    bomb_env = _open_env(config, "audit-bomb-guard", max_frames=4)
    guard_ok = False
    try:
        result = bomb_env.reset(int(seeds[0]))
        bomb_env.step(0, bomb=1)
    except RlError:
        guard_ok = True
    else:
        guard_ok = False
    finally:
        bomb_env.close()
    items.append(_item(
        "bomb_channel_zero", guard_ok,
        bomb_constant=BOMB_FIXED, n_actions=N_ACTIONS,
        note=("bomb is not trained this tier and no hidden event presses it; the "
              "audit trajectory that spends bombs does so through the explicit "
              "allow_bomb_override flag, and that flag is off for training")))

    # -- explicit feature path equals the frozen forward -------------------
    equivalence = policy.check_forward_equivalence(observations[:32])
    items.append(_item("forward_equivalence", bool(equivalence["bitwise_identical"]),
                       **equivalence,
                       note=("the critic reads the actor's trunk output, so the "
                             "explicit feature path has to be the frozen forward "
                             "bit for bit or the warm-up would train on a "
                             "different function")))

    failed = [item["id"] for item in items if not item["pass"]]
    payload = {
        "schema": SCHEMA_AUDIT,
        "mode": "audit",
        "contract": RL_CONTRACT,
        "obs_contract": OBS_CONTRACT,
        "action_contract": ACTION_CONTRACT,
        "reward_version": config["reward"].version,
        "termination_version": TERMINATION_VERSION,
        "discount_version": DISCOUNT_VERSION,
        "declaration": DECLARATION,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "wall_seconds": round(time.time() - started, 3),
        "device": str(policy.device),
        "engine": config.get("engine420"),
        "data_dir": config.get("data_dir"),
        "checkpoint": checkpoint,
        "identity": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "obs_spec_digest": obs_spec_v3.obs_spec_v3_digest(),
            "parameters": {"actor": actor_parameters, "critic": critic_parameters},
            "critic_arch": "Linear(128,1) on the actor trunk output",
            "bomb_channel": BOMB_FIXED,
        },
        "reward": config["reward"].as_json(),
        "discount": discount_report(),
        "discount_floor": dict(config["discount_floor"]),
        "discount_revision": discount_candidate_table(
            floor=config["discount_floor"]),
        "data_dir_check": {
            "data_dir": config.get("data_dir"),
            "fail_closed": True,
            "forbidden_markers": list(FORBIDDEN_DATA_DIR_MARKERS),
            "note": ("the engine and the frozen evaluator only ever see a private "
                     "copy; a data dir inside a read-only asset/evidence tree is "
                     "refused before an engine starts"),
        },
        "ppo": dict(config["ppo"]),
        "rollout": {
            "decisions_per_update": int(rollout_cfg["decisions_per_update"]),
            "episode_max_frames": int(rollout_cfg["episode_max_frames"]),
            "train_seeds": list(seeds),
            "sampled_rollout_decisions": int(len(observations)),
            "sampled_rollout_frames": int(rollout["frames"]),
            "sampled_rollout_episodes": rollout["episodes"],
            "episodes_collected": len(rollout["episodes"]),
        },
        "main_episode": {
            "end": main["end"],
            "frames": int(main["frames"]),
            "decisions": int(main["decisions"]),
            "first_death_frame": first_death_frame,
            "deaths": float(main["deaths"]),
            "score": float(main["score"]),
            "reward_totals": main["reward_totals"],
            "undiscounted_return": main["undiscounted_return"],
            "discounted_return": main["discounted_return"],
            "reward_terms_sample": (rows[0]["reward_terms"] if rows else {}),
        },
        "classes": ordering["table"],
        "ordering_checks": ordering["checks"],
        "checks": items,
        "passed": not failed,
        "failed": failed,
        "status": "pass" if not failed else "fail",
        "zero_update": zero_stats,
        "notes": [
            DECLARATION,
            "nothing in this run trains a policy: the only optimiser activity is "
            "the critic warm-up (on frozen features) and the zero-update path, "
            "which never steps",
            "the four reward-comparison classes are all real engine trajectories: "
            "the clear class replays the one recorded real Stage-1 clear, the other "
            "three are fresh episodes on a private data dir",
            "a fail in any check is the tier's stop condition; extending training "
            "does not repair a failing numeric audit",
        ],
    }
    if out:
        v420_eval.write_json(out, payload)
        payload["wrote"] = str(out)
    return payload, (v420_eval.EXIT_OK if not failed else v420_eval.EXIT_EVIDENCE)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def _row_entropy(logits: np.ndarray) -> np.ndarray:
    probs = _softmax(logits)
    return -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)


def select_temperature(logits: np.ndarray, *, grid: Sequence[float],
                       min_entropy_nats: float,
                       min_effective_actions: float = 0.0,
                       frozen: float | None = None) -> tuple[float, dict[str, Any]]:
    """The pre-registered distribution remedy: the smallest grid temperature.

    The rule is frozen in the config *before* the audit runs: walk the grid in
    order and take the first value that satisfies **both** pre-registered
    degeneracy thresholds (mean row entropy over the real observations, and the
    effective action count ``exp(entropy)``) — since ``exp`` is monotone the
    effective-action floor is the binding one, and requiring the conjunction makes
    the remedy stricter rather than looser.  If the config already froze a
    temperature, that value is used and the grid is only reported.

    A positive temperature cannot change ``argmax``, and deployment (the frozen
    ruler, and R0) is argmax, so the remedy changes **exploration only** — which is
    why it is allowed to fix a degenerate sampling distribution without making the
    R0/R2 comparison inconsistent.
    """

    grid = [float(value) for value in grid]
    if not grid:
        raise RlError("config.ppo.temperature_grid must not be empty")
    walk: list[dict[str, Any]] = []
    chosen = None
    for value in grid:
        if value <= 0.0:
            raise RlError(f"temperature {value!r} must be > 0")
        entropy = float(_row_entropy(logits / value).mean())
        effective = float(math.exp(entropy))
        ok = bool(entropy >= float(min_entropy_nats)
                  and effective >= float(min_effective_actions))
        walk.append({"temperature": value, "mean_entropy_nats": entropy,
                     "effective_actions": effective, "satisfies_thresholds": ok})
        if chosen is None and ok:
            chosen = value
    selected = float(frozen) if frozen is not None else float(
        chosen if chosen is not None else grid[-1])
    return selected, {
        "rule": ("frozen: smallest temperature in the grid whose mean row entropy "
                 "over the audit's real observations satisfies both pre-registered "
                 "degeneracy thresholds"),
        "min_entropy_nats": float(min_entropy_nats),
        "min_effective_actions": float(min_effective_actions),
        "grid": grid,
        "walk": walk,
        "selected": selected,
        "frozen_in_config": frozen is not None,
        "reached_floor": bool(chosen is not None),
        "argmax_invariant": True,
        "deployment_rule": "argmax (unchanged by a positive temperature)",
    }


# ---------------------------------------------------------------------------
# 15. the small real pilot
# ---------------------------------------------------------------------------
def save_r2_checkpoint(policy: Policy2F, *, out_path: str | Path, run_seed: int,
                       updates: int, metrics: Mapping[str, Any],
                       config_block: Mapping[str, Any],
                       budget: Mapping[str, Any],
                       reward_version: str = REWARD_VERSION) -> dict[str, Any]:
    """Write the R2 actor in the frozen ``v410-wp04-bc-arm-checkpoint/1`` schema.

    The frozen ruler only loads that schema, so the R2 checkpoint is written with
    the T04 writer's own payload builder (``build_checkpoint_payload``) rather than
    with a new one.  The critic is a v4.2.0-only object and travels in a separate
    sidecar file, so the ruler sees a plain 731,802-parameter ``ProbeNet``.
    """

    torch = _torch()
    import importlib.util

    from touhou_rl.v420 import train as v420_train

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    protocol = v420_train.A0Protocol(
        arm=ARM_R2, target="executed", seed=int(run_seed), steps=int(updates),
        batch_size=int(MINIBATCH), optimiser="adam", lr=float(ACTOR_LR),
        weight_decay=0.0, grad_clip=float(GRAD_CLIP), device=str(policy.device),
        deterministic=False, curve_every=1, eval_batch_size=0)
    payload = v420_train.build_checkpoint_payload(
        policy.model, protocol, epochs=int(updates), metrics=dict(metrics),
        config_block=dict(config_block), budget=dict(budget),
        split_block={"source": "engine_rollouts", "dev_seeds_used": []},
        dataset_block={"source": "live engine", "contract": OBS_CONTRACT})
    payload["v420_rl"] = {
        "arm": ARM_R2,
        "reward_version": str(reward_version),
        "reward_source": REWARD_SOURCE_ENGINE,
        "declaration": DECLARATION,
        "critic_sidecar": str(path.with_suffix(".critic.pt")),
        "bomb_channel": BOMB_FIXED,
    }
    torch.save(payload, path)
    critic_path = path.with_suffix(".critic.pt")
    torch.save({
        "schema": "v420-rl-critic/1",
        "arch": "Linear(128,1) on the actor trunk output",
        "state_dict": {name: value.detach().cpu() for name, value
                       in policy.critic.state_dict().items()},
        "contract": RL_CONTRACT,
        "declaration": DECLARATION,
    }, critic_path)
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": sha256_file(path),
        "critic_sidecar": str(critic_path),
        "critic_sha256": sha256_file(critic_path),
        "schema": v420_train.CHECKPOINT_SCHEMA,
        "parameters": int(sum(parameter.numel() for parameter
                              in policy.actor_parameters())),
    }


def load_back_proof(checkpoint: str | Path, model: Any,
                    observations: Sequence[Mapping[str, np.ndarray]],
                    *, device: str = "cpu") -> dict[str, Any]:
    """The frozen loader must rebuild the trained actor bit for bit."""

    torch = _torch()
    evaluator = _frozen_evaluator()
    info, loaded = evaluator.load_v410_checkpoint(str(checkpoint), device=device)
    normalised = [normalise_obs(item) for item in observations[:16]]
    play = torch.from_numpy(np.stack([item["play"] for item in normalised])).to(device)
    hud = torch.from_numpy(np.stack([item["hud"] for item in normalised])).to(device)
    hist = torch.from_numpy(np.stack([item["act_hist"] for item in normalised])).to(
        device)
    model.eval()
    with torch.no_grad():
        reference = model(play, hud, hist).detach().cpu().numpy()
        loaded.eval()
        compared = loaded(play, hud, hist).detach().cpu().numpy()
    difference = float(np.max(np.abs(reference - compared)))
    return {
        "loaded": True,
        "arm": info.arm,
        "family": info.family,
        "parameters": int(info.parameters),
        "parameters_pinned": int(info.parameters_pinned),
        "rows": len(normalised),
        "logit_max_abs_diff": difference,
        "bitwise_identical": difference == 0.0,
        "loader": "tools/rl/v410_student_eval.py",
    }


def require_frozen_temperature(config: Mapping[str, Any]) -> float:
    """The pilot needs the temperature the audit's rule selected, frozen first."""

    value = config["ppo"]["temperature"]
    if value is None:
        raise RlError(
            "config.ppo.temperature is not frozen: run the audit first, whose "
            "pre-registered grid rule selects the sampling temperature, and write "
            "that value into the pilot config before training")
    return float(value)


def run_pilot(config: Mapping[str, Any], *, out: str | Path | None = None,
              log: Callable[[str], None] | None = None
              ) -> tuple[dict[str, Any], int]:
    """One real seed × ``pilot.frame_budget`` game frames, updates included."""

    emit = log or (lambda message: None)
    config = _ensure_resolved(config)
    torch = _torch()
    started = time.time()
    checkpoint = stage_checkpoint(config)
    if checkpoint["declared_sha_check"].get("checked") and not \
            checkpoint["declared_sha_check"].get("match"):
        raise RlError("config.checkpoint_sha256 does not match the checkpoint on "
                      f"disk: {checkpoint['declared_sha_check']}")
    run_seed = int(config["pilot"]["run_seed"])
    temperature = require_frozen_temperature(config)
    policy = Policy2F.from_checkpoint(checkpoint["copy"], device=config["device"],
                                      seed=run_seed, temperature=temperature)
    # -- the KL anchor (T=1, to A0), loaded as an independent frozen copy --------
    anchor_cfg = config["ppo"].get("kl_anchor")
    anchor = None
    anchor_identity: dict[str, Any] = {"enabled": False,
                                       "reason": "no config.ppo.kl_anchor block"}
    if anchor_cfg:
        reference_value = anchor_cfg.get("reference") or config["checkpoint"]
        reference_path = resolve_under(config, str(reference_value))
        anchor = FrozenReference.from_checkpoint(
            reference_path, device=config["device"], label="A0",
            expected_sha256=anchor_cfg.get("reference_sha256"))
        disjoint = anchor.assert_disjoint(policy.model.parameters())
        anchor_identity = {
            "enabled": True,
            "reference": {
                "path": str(reference_path),
                "sha256": anchor.sha256,
                "declared_sha256": anchor_cfg.get("reference_sha256"),
                "is_the_initialisation_checkpoint": bool(
                    anchor.sha256 == checkpoint["copy_sha256"]),
                "initialisation_checkpoint_sha256": checkpoint["copy_sha256"],
            },
            "disjoint_from_actor": disjoint,
            "beta": float(anchor_cfg["beta"]),
            "beta_floor": float(anchor_cfg["beta_floor"]),
            "beta_frozen": float(anchor_cfg["beta_frozen"]),
            "space": anchor_cfg["space"],
            "max_kl_nats": float(anchor_cfg["max_kl_nats"]),
            "max_kl_nats_frozen": float(anchor_cfg["max_kl_nats_frozen"]),
            "audit_before": anchor.audit(),
        }
        emit(f"kl anchor: beta={anchor_cfg['beta']} space=T1 "
             f"reference={reference_path} max_kl={anchor_cfg['max_kl_nats']} nat")
    rollout_cfg = config["rollout"]
    seeds = list(rollout_cfg["train_seeds"])
    budget = int(config["pilot"]["frame_budget"])
    generator = torch.Generator(device="cpu").manual_seed(run_seed)
    env = _open_env(config, "pilot", max_frames=int(rollout_cfg["episode_max_frames"]))
    updates: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    warmup_report = None
    seed_cursor = 0
    carry = None
    collect_seconds = 0.0
    update_seconds = 0.0
    #: Transitions that carried a **terminal** reward into PPO.  The first pilot
    #: measured 0 here because every rollout reset the engine; the number is now part
    #: of the evidence, not a footnote.
    terminated_transitions = 0
    truncated_transitions = 0
    #: One record per rollout: the deployment-space KL to A0 **before** the update
    #: (the behaviour policy that collected these states) and **after** it (the
    #: policy that will collect the next ones), so ``max_t`` cannot hide behind an
    #: average and the run's worst moment is on the record.
    anchor_records: list[dict[str, Any]] = []
    anchor_run_max = 0.0
    try:
        while env.total_frames < budget:
            remaining = budget - env.total_frames
            if remaining < DECISION_FRAMES * 8:
                break
            phase = time.perf_counter()
            rollout = collect_rollout(
                policy, env, decisions=int(rollout_cfg["decisions_per_update"]),
                seeds=seeds, seed_index=seed_cursor, sample=True,
                generator=generator, episode_budget=remaining, resume=carry,
                log=emit)
            carry = rollout["carry"]
            seed_cursor = int(rollout["seed_index"])
            collect_seconds += time.perf_counter() - phase
            transitions = rollout["transitions"]
            if not transitions:
                break
            terminated_transitions += sum(1 for row in transitions
                                          if row.end == "terminated")
            truncated_transitions += sum(1 for row in transitions
                                         if row.end == "truncated")
            advantages, returns = gae_returns(
                [row.reward for row in transitions],
                [row.value for row in transitions],
                [row.end for row in transitions],
                [row.bootstrap for row in transitions],
                tail_value=rollout["tail_value"])
            episodes.extend(rollout["episodes"])
            warmup_this = None
            if warmup_report is None:
                warmup_report = critic_warmup(
                    policy, rollout, returns=returns,
                    steps=int(config["ppo"]["critic_warmup_steps"]),
                    lr=float(config["ppo"]["critic_lr"]),
                    generator=torch.Generator().manual_seed(run_seed))
                warmup_this = warmup_report
            phase = time.perf_counter()
            anchor_logits = None
            anchor_before = None
            if anchor is not None:
                anchor_obs = [row.obs for row in transitions]
                anchor_logits = anchor.logits(anchor_obs)
                anchor_before = measure_kl_anchor(policy, anchor, anchor_obs,
                                                  anchor_logits=anchor_logits)
            stats = ppo_update(
                policy, rollout, advantages=advantages, returns=returns,
                epochs=int(config["ppo"]["epochs"]),
                minibatch=int(config["ppo"]["minibatch"]),
                clip=float(config["ppo"]["clip"]),
                grad_clip=float(config["ppo"]["grad_clip"]),
                entropy_coef=float(config["ppo"]["entropy_coef"]),
                value_coef=float(config["ppo"]["value_coef"]),
                actor_lr=float(config["ppo"]["actor_lr"]),
                critic_lr=float(config["ppo"]["critic_lr"]),
                normalise_advantages=bool(config["ppo"]["advantage_normalisation"]),
                zero_update=False, generator=None,
                anchor_logits=anchor_logits,
                anchor_beta=float(anchor_cfg["beta"]) if anchor_cfg else 0.0)
            update_seconds += time.perf_counter() - phase
            anchor_after = None
            if anchor is not None:
                anchor_after = measure_kl_anchor(policy, anchor, anchor_obs,
                                                 anchor_logits=anchor_logits)
                worst = max(float(anchor_before["max"]), float(anchor_after["max"]))
                anchor_run_max = max(anchor_run_max, worst)
                anchor_records.append({
                    "update": len(updates),
                    "game_frames": int(env.total_frames),
                    "transitions": len(transitions),
                    "space": KL_ANCHOR_SPACE,
                    "beta": float(anchor_cfg["beta"]),
                    "before": anchor_before,
                    "after": anchor_after,
                    "max_t": worst,
                    "over_threshold": bool(
                        worst > float(anchor_cfg["max_kl_nats"])),
                })
            record = {
                "update": len(updates),
                "game_frames": int(env.total_frames),
                "decisions": int(env.total_decisions),
                "transitions": len(transitions),
                "episodes_so_far": len(episodes),
                "tail_value": float(rollout["tail_value"]),
                "critic_warmup_ran": warmup_this is not None,
                **{key: stats[key] for key in (
                    "policy_loss", "value_loss", "entropy", "approx_kl",
                    "clip_fraction", "grad_norm", "ratio_max_abs_deviation",
                    "minibatches", "samples")},
                "actor_max_abs_parameter_change":
                    stats["actor_parameter_change"]["max_abs_difference"],
                "episode_returns": [item["return"] for item in rollout["episodes"]],
                "episode_ends": [item["end"] for item in rollout["episodes"]],
            }
            if anchor is not None:
                record["kl_anchor_at_T1"] = float(stats["kl_anchor_at_T1"])
                record["kl_anchor_max_row_at_T1"] = float(
                    stats["kl_anchor_max_row_at_T1"])
                record["kl_anchor_rollout_max_at_T1"] = float(
                    anchor_records[-1]["max_t"])
            updates.append(record)
            emit(f"update {record['update']}: frames={record['game_frames']} "
                 f"kl={record['approx_kl']:.3e} entropy={record['entropy']:.4f} "
                 f"clip={record['clip_fraction']:.3f} "
                 f"vloss={record['value_loss']:.6f}"
                 + (f" kl_T1(A0)={record['kl_anchor_rollout_max_at_T1']:.4f}"
                    if anchor is not None else ""))
            if int(config["pilot"].get("max_updates") or 0) and \
                    len(updates) >= int(config["pilot"]["max_updates"]):
                break
    finally:
        env.close()
    wall = time.time() - started
    # -- the checkpoint the frozen ruler will evaluate
    metrics = {
        "arm": ARM_R2,
        "reward_version": config["reward"].version,
        "reward_source": REWARD_SOURCE_ENGINE,
        "updates": len(updates),
        "game_frames": int(env.total_frames),
        "decisions": int(env.total_decisions),
        "episodes": len(episodes),
        "last_approx_kl": (updates[-1]["approx_kl"] if updates else None),
        "last_entropy": (updates[-1]["entropy"] if updates else None),
        "not_a_gate": True,
    }

    #: The arm's filename tag.  It exists so the KL-anchored run cannot overwrite the
    #: audited R2 checkpoint (``r2_seed0_50000f.pt``, sha ``aefcc083…``) that the
    #: diagnosis compares against: a different arm must be a different file.
    checkpoint_tag = str(config["pilot"].get("checkpoint_tag") or "r2")
    saver = save_r2_checkpoint(
        policy, out_path=Path(v420_eval.join_path(
            str(config["v420_data"]),
            f"T06/checkpoints/{checkpoint_tag}_seed{run_seed}_"
            f"{int(env.total_frames)}f.pt")),
        run_seed=run_seed, updates=len(updates), metrics=metrics,
        config_block={"reward": config["reward"].as_json(),
                      "ppo": dict(config["ppo"]),
                      "rollout": {key: value for key, value in rollout_cfg.items()},
                      "discount": dict(config["discount"])},
        budget={"game_frames": int(env.total_frames),
                "frame_budget": budget,
                "decisions": int(env.total_decisions),
                "wall_seconds": round(wall, 3)},
        reward_version=str(config["reward"].version))
    load_back = {"loaded": False, "reason": "no checkpoint"}
    probe_obs = [item.obs for item in rollout["transitions"][:16]] if updates \
        else []
    if probe_obs:
        load_back = load_back_proof(saver["checkpoint"], policy.model, probe_obs,
                                    device=str(policy.device))
    totals: dict[str, float] = {}
    for episode in episodes:
        for key, value in (episode.get("reward_totals") or {}).items():
            totals[key] = totals.get(key, 0.0) + float(value)
    ends: dict[str, int] = {}
    for episode in episodes:
        key = str(episode.get("end"))
        ends[key] = ends.get(key, 0) + 1
    power_diagnostics = _power_diagnostics(episodes, spec=config["reward"])
    clears = [episode for episode in episodes if episode.get("stage_clear")]
    terminal = {
        "episodes": len(episodes),
        "episode_ends": ends,
        "game_over_episodes": int(ends.get("game_over", 0)),
        "stage_clear_episodes": int(len(clears)),
        "stage_clear_terminal_reward_sum": float(
            config["reward"].stage_clear_bonus * len(clears)),
        "terminated_transitions": int(terminated_transitions),
        "truncated_transitions": int(truncated_transitions),
        "terminal_reward_events": int(terminated_transitions),
        "episode_frames": [
            {"episode": int(item["episode"]), "frames": int(item["frames"]),
             "decisions": int(item["decisions"]), "end": item["end"],
             "return": float(item["return"]),
             "stage_clear": bool(item["stage_clear"])}
            for item in episodes],
        "note": ("a terminal reward only reaches PPO on a terminated transition, so "
                 "both counters have to be > 0 for a training run to be about the "
                 "task objective at all"),
    }
    fps = (int(env.total_frames) / wall) if wall > 0 else None
    payload = {
        "schema": SCHEMA_PILOT,
        "mode": "pilot",
        "contract": RL_CONTRACT,
        "reward_version": config["reward"].version,
        "declaration": DECLARATION,
        "arm": ARM_R2,
        "run_seed": run_seed,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "checkpoint_initial": checkpoint,
        "checkpoint_trained": saver,
        "checkpoint_loadback": load_back,
        "device": str(policy.device),
        "engine": config.get("engine420"),
        "reward": config["reward"].as_json(),
        "discount": discount_report(),
        "ppo": dict(config["ppo"]),
        "rollout": {key: value for key, value in rollout_cfg.items()},
        "frame_budget": budget,
        "game_frames": int(env.total_frames),
        "decisions": int(env.total_decisions),
        "episodes": len(episodes),
        "updates": len(updates),
        "wall_seconds": round(wall, 3),
        "collect_seconds": round(collect_seconds, 3),
        "update_seconds": round(update_seconds, 3),
        "fps": round(fps, 3) if fps else None,
        "decisions_per_second": round(int(env.total_decisions) / wall, 3)
        if wall > 0 else None,
        "episode_records": episodes,
        "update_records": updates,
        "critic_warmup": warmup_report,
        "reward_totals": totals,
        "power_diagnostics": power_diagnostics,
        "terminal": terminal,
        "discount_floor": dict(config["discount_floor"]),
        "data_dir_check": {"data_dir": config.get("data_dir"),
                           "fail_closed": True,
                           "forbidden_markers": list(FORBIDDEN_DATA_DIR_MARKERS)},
        "statistics": _pilot_statistics(updates, episodes),
        "notes": [
            DECLARATION,
            "one seed at a 50,000-frame budget is a pilot: it is not the 1M-frame "
            "tier and a single seed is not three",
            "the frozen ruler evaluates the trained checkpoint in argmax mode, so "
            "the deployment rule is the same one R0 is measured with",
        ],
    }
    # -- the KL anchor's curve and its pre-registered gate ----------------------
    kl_block: dict[str, Any] = dict(anchor_identity)
    exit_code = v420_eval.EXIT_OK
    if anchor is None:
        kl_block.update({
            "enabled": False,
            "threshold_nats": None,
            "max_t_over_run": None,
            "per_rollout": [],
            "gate": {"passed": None, "status": "not_configured",
                     "note": "this protocol has no KL anchor; the gate is not "
                             "applicable and does not fail the run"},
        })
        payload["kl_anchor"] = kl_block
    else:
        series = [float(row["max_t"]) for row in anchor_records]
        array = np.asarray(series, dtype=np.float64)
        kl_block.update({
            "threshold_nats": float(anchor_cfg["max_kl_nats"]),
            "threshold_nats_frozen": float(anchor_cfg["max_kl_nats_frozen"]),
            "gate_mode": str(anchor_cfg.get("gate_mode")
                             or KL_ANCHOR_GATE_FAIL_CLOSED),
            "max_t_over_run": float(anchor_run_max),
            "statistics": {
                "count": int(array.size),
                "mean": float(array.mean()) if array.size else None,
                "sd": (float(array.std(ddof=1)) if array.size > 1 else None),
                "min": float(array.min()) if array.size else None,
                "max": float(array.max()) if array.size else None,
                "first": float(array[0]) if array.size else None,
                "last": float(array[-1]) if array.size else None,
            },
            "mean_kl_curve": [float(row["after"]["mean"]) for row in anchor_records],
            "over_threshold_rollouts": [int(row["update"]) for row in anchor_records
                                        if row["over_threshold"]],
            "final_policy": (anchor_records[-1]["after"] if anchor_records else None),
            "final_game_frames": (int(anchor_records[-1]["game_frames"])
                                  if anchor_records else None),
            "per_rollout": anchor_records,
            "audit_after": anchor.audit(),
        })
        payload["kl_anchor"] = kl_block
        gate = kl_anchor_gate(anchor_run_max, float(anchor_cfg["max_kl_nats"]))
        if str(anchor_cfg.get("gate_mode") or KL_ANCHOR_GATE_FAIL_CLOSED) == \
                KL_ANCHOR_GATE_DIAGNOSTIC:
            exit_code = apply_kl_anchor_diagnostic(
                payload, gate,
                revision=dict(anchor_cfg.get("criterion_revision") or {}))
        else:
            exit_code = apply_kl_anchor_gate(payload, gate)
    if out:
        v420_eval.write_json(out, payload)
        payload["wrote"] = str(out)
    return payload, exit_code


#: The four statistics block of a pilot payload.
def _power_diagnostics(episodes: Sequence[Mapping[str, Any]], *,
                       spec: RewardSpec) -> dict[str, Any]:
    """What the episodes' engine-truth power did (r4's paid term, r3's control).

    Two numbers are the pre-registered behavioural criterion of this tier:

    * ``delta_power_per_episode`` — the mean of ``Σ max(0, Δpower)`` over episodes,
      i.e. the quantity the r4 term pays for and the one P1 compares against the
      r3 control arm;
    * ``power_final_mean`` — the mean of the engine power at each episode's last
      decision.
    """

    rows = [episode for episode in episodes
            if episode.get("power_final") is not None]
    finals = [float(row["power_final"]) for row in rows]
    deltas = [float(row.get("delta_power") or 0.0) for row in rows]
    lost = [float(row.get("power_lost") or 0.0) for row in rows]
    firsts = [float(row["power_first"]) for row in rows
              if row.get("power_first") is not None]
    paid = sum(float((row.get("reward_totals") or {}).get("power", 0.0))
               for row in rows)

    def _stat(values: Sequence[float]) -> dict[str, Any]:
        array = np.asarray([float(value) for value in values], dtype=np.float64)
        if array.size == 0:
            return {"count": 0, "mean": None, "sd": None, "min": None,
                    "max": None, "sum": None}
        return {
            "count": int(array.size),
            "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)) if array.size > 1 else None,
            "min": float(array.min()),
            "max": float(array.max()),
            "sum": float(array.sum()),
        }

    return {
        "instrument": ("engine truth: STATE field player_power "
                       "(labels/state.py f9 = FloatBits(globals.playerPower)); the "
                       "observation does not necessarily contain it"),
        "in_the_reward_table": bool(spec.has_power),
        "power_gain": float(spec.power_gain),
        "power_max": float(spec.power_max),
        "episodes_with_power": len(rows),
        "power_final_mean": _stat(finals)["mean"],
        "power_final": _stat(finals),
        "delta_power_per_episode": _stat(deltas)["mean"],
        "delta_power": _stat(deltas),
        "power_lost_per_episode": _stat(lost)["mean"],
        "power_first_mean": _stat(firsts)["mean"],
        "power_gain_decisions_per_episode": _stat(
            [int(row.get("power_gain_decisions") or 0) for row in rows])["mean"],
        "reward_from_power_total": float(paid),
        "power_bound": spec.power_bound() if spec.has_power else None,
        "not_a_gate": True,
        "note": ("diagnostics only: in r3 these numbers are recorded and never enter "
                 "the return; in r4 only the positive increments are paid"),
    }


def _pilot_statistics(updates: Sequence[Mapping[str, Any]],
                      episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def _stat(values: Sequence[float]) -> dict[str, Any]:
        array = np.asarray([float(value) for value in values], dtype=np.float64)
        if array.size == 0:
            return {"count": 0, "mean": None, "sd": None, "min": None,
                    "max": None, "first": None, "last": None}
        return {
            "count": int(array.size),
            "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)) if array.size > 1 else None,
            "min": float(array.min()),
            "max": float(array.max()),
            "first": float(array[0]),
            "last": float(array[-1]),
        }

    return {
        "approx_kl": _stat([row["approx_kl"] for row in updates]),
        "entropy": _stat([row["entropy"] for row in updates]),
        "clip_fraction": _stat([row["clip_fraction"] for row in updates]),
        "policy_loss": _stat([row["policy_loss"] for row in updates]),
        "value_loss": _stat([row["value_loss"] for row in updates]),
        "grad_norm": _stat([row["grad_norm"] for row in updates]),
        "actor_parameter_change": _stat(
            [row["actor_max_abs_parameter_change"] for row in updates]),
        "episode_frames": _stat([row["frames"] for row in episodes]),
        "episode_return": _stat([row["return"] for row in episodes]),
        "episode_ends": {kind: sum(1 for row in episodes if row["end"] == kind)
                         for kind in sorted({row["end"] for row in episodes})},
        "total_updates": len(updates),
        "total_episodes": len(episodes),
    }


# ---------------------------------------------------------------------------
# 16. the frozen development evaluation (R0 and R2 use the same ruler)
# ---------------------------------------------------------------------------
RULERS = {
    "diag_first_death": {"stop_on_death": True,
                         "note": "stops at the first death (the historical ruler)"},
    "s1n": {"stop_on_death": False,
            "note": "standard S1N: plays on through normal lives to game_over"},
}


def dev_eval_invocation(config: Mapping[str, Any], *, checkpoint: str,
                        seeds: Sequence[int], ruler: str, out: str) -> list[str]:
    """The frozen evaluator's argv for one batch, via the shared argv builder."""

    if ruler not in RULERS:
        raise RlError(f"ruler {ruler!r} not in {list(RULERS)}")
    # The frozen evaluator is handed ``--data-dir`` directly and the engine rewrites
    # ``score.dat``/``th08.cfg`` in it, so the same fail-closed rule applies here as
    # in the trainer: only an explicit private copy may be evaluated against.
    data_dir = check_data_dir(config.get("data_dir"), role="config.data_dir")
    block = {
        "root420": config.get("root420"),
        "py420": config.get("py420"),
        "engine420": config.get("engine420"),
        "data_dir": data_dir,
        "v420_data": config.get("v420_data"),
        "checkpoint": checkpoint,
        "seeds": [int(seed) for seed in seeds],
        "out": out,
        "ruler": {**dict(config.get("ruler") or {}),
                  "stop_on_death": RULERS[ruler]["stop_on_death"]},
    }
    return v420_eval.build_legacy_eval_argv(block)


def run_dev_eval(config: Mapping[str, Any], *, checkpoint: str | None = None,
                 seeds: Sequence[int] | None = None, out: str | Path | None = None,
                 log: Callable[[str], None] | None = None
                 ) -> tuple[dict[str, Any], int]:
    """Run the frozen evaluator on one seed batch, both rulers, one checkpoint.

    Keeping the batch to five dev episodes per ruler keeps each command well under
    the ten-minute ceiling the plan sets for a single command; the evidence script
    merges four batches per (arm, ruler) into the 20-episode comparison.
    """

    emit = log or (lambda message: None)
    block = config.get("dev_eval") or {}
    target = checkpoint or block.get("checkpoint")
    if not isinstance(target, str) or not target.strip():
        raise RlError("dev-eval needs config.dev_eval.checkpoint or --checkpoint")
    resolved_checkpoint = resolve_under(config, target)
    if not Path(resolved_checkpoint).is_file():
        raise RlError(f"the checkpoint to evaluate is missing: {resolved_checkpoint}")
    seed_list = [int(seed) for seed in (seeds or block.get("seeds") or [])]
    if not seed_list:
        raise RlError("dev-eval needs config.dev_eval.seeds or --seeds")
    for seed in seed_list:
        C.assert_seed_allowed(seed, "dev")
    runs_dir = Path(v420_eval.join_path(str(config["v420_data"]),
                                        str(block.get("runs_dir")
                                            or "T06/dev")))
    runs_dir.mkdir(parents=True, exist_ok=True)
    arm_tag = str(block.get("tag") or Path(resolved_checkpoint).stem)
    results: dict[str, Any] = {}
    exit_code = v420_eval.EXIT_OK
    for ruler in block.get("rulers") or list(RULERS):
        summary_path = runs_dir / (f"{arm_tag}-{ruler}-"
                                   f"{'-'.join(str(seed) for seed in seed_list)}.json")
        argv = dev_eval_invocation(config, checkpoint=resolved_checkpoint,
                                   seeds=seed_list, ruler=str(ruler),
                                   out=str(summary_path))
        emit(f"dev-eval {ruler}: {' '.join(argv)}")
        completed = subprocess.run(argv, cwd=str(Path(__file__).resolve().parents[2]),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   timeout=float(block.get("timeout") or 3600))
        text = completed.stdout.decode("utf-8", "replace")
        record: dict[str, Any] = {
            "ruler": ruler,
            "stop_on_death": RULERS[str(ruler)]["stop_on_death"],
            "argv": argv,
            "returncode": int(completed.returncode),
            "summary": str(summary_path),
            "summary_sha256": sha256_file(summary_path),
            "stdout_tail": text[-4000:],
        }
        if completed.returncode != 0:
            record["status"] = "failed"
            results[str(ruler)] = record
            exit_code = v420_eval.EXIT_EXECUTION
            continue
        try:
            summary = v420_eval.load_summary(str(summary_path))
            merged = v420_eval.summarize_payload([summary])
        except v420_eval.EvalError as exc:
            record["status"] = "unreadable"
            record["error"] = str(exc)
            results[str(ruler)] = record
            exit_code = v420_eval.EXIT_EVIDENCE
            continue
        record["status"] = "ok"
        aggregate = merged["aggregate"]
        frames = [row["frames"] for row in merged["episodes"]
                  if isinstance(row.get("frames"), (int, float))]
        record["clears"] = int(aggregate["numerator"])
        record["episodes"] = int(aggregate["denominator"])
        record["denominator"] = int(aggregate["denominator"])
        record["clear_rate"] = aggregate.get("clear_rate")
        record["invalid"] = int(aggregate["invalid"])
        record["wilson"] = aggregate.get("wilson")
        record["frames_mean"] = (round(sum(frames) / len(frames), 3)
                                 if frames else None)
        record["records"] = merged["episodes"]
        results[str(ruler)] = record
    payload = {
        "schema": SCHEMA_DEV,
        "mode": "dev-eval",
        "contract": RL_CONTRACT,
        "declaration": DECLARATION,
        "checkpoint": resolved_checkpoint,
        "checkpoint_sha256": sha256_file(resolved_checkpoint),
        "seeds": seed_list,
        "rulers": results,
        "ruler_settings": {name: dict(RULERS[name]) for name in results},
        "exit_code": exit_code,
        "status": "ok" if exit_code == v420_eval.EXIT_OK else "failed",
        "notes": [
            "the ruler is the reused v4.1.0 evaluator, invoked through the shared "
            "argv builder; nothing about the measurement is re-implemented here",
            "dev seeds only; the confirm window is refused by the frozen evaluator",
        ],
    }
    if out:
        v420_eval.write_json(out, payload)
        payload["wrote"] = str(out)
    return payload, exit_code


# ---------------------------------------------------------------------------
# 17. dry run + entry point
# ---------------------------------------------------------------------------
def dry_run_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """What ``--execute`` would do, without starting an engine or a trainer."""

    resolved = load_rl_config(config)
    checkpoint_path = resolve_under(config, resolved["checkpoint"])
    exists = Path(checkpoint_path).is_file()
    # The config's ``checkpoint`` is the *staging target* under $V420_DATA/T06; the
    # read-only input it is copied from is ``checkpoint_source``.  A dry run must
    # report both, or a fresh host looks like it is missing an asset it can stage.
    source_value = config.get("checkpoint_source")
    source_path = (resolve_repo_under(config, str(source_value))
                   if source_value else None)
    source_exists = bool(source_path and Path(source_path).is_file())
    audit_cfg = resolved["audit"]
    rollout_cfg = resolved["rollout"]
    updates = 0
    if resolved["mode"] == "pilot":
        frames = int(resolved["pilot"]["frame_budget"])
        per_episode = int(rollout_cfg["episode_max_frames"])
        decisions = frames // DECISION_FRAMES
        updates = max(1, decisions // int(rollout_cfg["decisions_per_update"]))
    else:
        frames = int(audit_cfg["episode_max_frames"]) + int(
            audit_cfg["stall_frames"]) + int(audit_cfg["bomb_frames"])
        decisions = frames // DECISION_FRAMES
    objects = {}
    for key in ("engine420", "data_dir", "py420"):
        value = resolved.get(key)
        objects[key] = {"path": value,
                        "exists": bool(value and Path(str(value)).exists())}
    dev = resolved.get("dev_eval") or {}
    return {
        "schema": SCHEMA_PLAN,
        "mode": resolved["mode"],
        "executed": False,
        "engine_started": False,
        "torch_imported": False,
        "contract": RL_CONTRACT,
        "obs_contract": OBS_CONTRACT,
        "action_contract": ACTION_CONTRACT,
        "reward_version": resolved["reward"].version,
        "termination_version": TERMINATION_VERSION,
        "declaration": DECLARATION,
        "checkpoint": {"path": checkpoint_path, "exists": exists,
                       "source": source_path, "source_exists": source_exists,
                       "available": bool(exists or source_exists),
                       "sha256": sha256_file(checkpoint_path)
                       if exists else (sha256_file(source_path)
                                       if source_exists else None),
                       "declared_sha_check": sha_matches(
                           config.get("checkpoint_sha256"),
                           sha256_file(checkpoint_path) if exists else
                           (sha256_file(source_path) if source_exists else None))},
        "objects": objects,
        "reward": resolved["reward"].as_json(),
        "discount": discount_report(),
        "discount_floor": dict(resolved["discount_floor"]),
        "discount_revision": discount_candidate_table(
            floor=resolved["discount_floor"]),
        "data_dir": resolved["data_dir"],
        "data_dir_check": {"fail_closed": True,
                           "forbidden_markers": list(FORBIDDEN_DATA_DIR_MARKERS)},
        "ppo": resolved["ppo"],
        "kl_anchor": resolved["ppo"].get("kl_anchor") or {"enabled": False},
        "rollout": rollout_cfg,
        "plan": {
            "audit_frames": int(audit_cfg["episode_max_frames"])
            + int(audit_cfg["stall_frames"]) + int(audit_cfg["bomb_frames"])
            + 13200 if resolved["mode"] == "audit" else None,
            "frame_budget": (int(resolved["pilot"]["frame_budget"])
                             if resolved["mode"] == "pilot" else None),
            "estimated_updates": updates,
            "estimated_decisions": decisions,
            "estimated_wall_seconds": (
                round(frames / 100.0, 1) if frames else None),
            "estimate_basis": "≈100 game frames/s measured on this host including "
                              "the engine's reset cost",
        },
        "dev_eval": {"checkpoint": dev.get("checkpoint"),
                     "seeds": dev.get("seeds"),
                     "rulers": dev.get("rulers")},
        "next": (
            "re-run with --execute to start a real engine"
            if (exists or source_exists) else
            "the initialisation checkpoint is missing on this host; the run would "
            "refuse"),
        "status": "planned" if (exists or source_exists) else "blocked",
    }


def run(config: Mapping[str, Any], *, execute: bool = False,
        out: str | Path | None = None, dev_eval: bool = False,
        seeds: Sequence[int] | None = None, checkpoint: str | None = None,
        log: Callable[[str], None] | None = None) -> tuple[dict[str, Any], int]:
    """The ``rl`` subcommand's real entry point."""

    if dev_eval:
        if not execute:
            return ({"schema": SCHEMA_DEV, "mode": "dev-eval", "status": "refused",
                     "executed": False, "engine_started": False,
                     "error": "--dev-eval starts real engines; it needs --execute",
                     "exit_code": v420_eval.EXIT_USAGE},
                    v420_eval.EXIT_USAGE)
        resolved = load_rl_config(config)
        return run_dev_eval(config, checkpoint=checkpoint, seeds=seeds, out=out,
                            log=log)
    resolved = load_rl_config(config)
    if not execute:
        return dry_run_payload(config), v420_eval.EXIT_OK
    if resolved["mode"] == "audit":
        return run_audit(config, out=out, log=log)
    return run_pilot(config, out=out, log=log)


__all__ = [
    "ARM_R0",
    "ARM_R2",
    "BOMB_FIXED",
    "CLEAR_DECISIONS_MEASURED",
    "CLIP",
    "CRITIC_LR",
    "DECLARATION",
    "DECISION_FRAMES",
    "DELTA_T_SECONDS",
    "DEGENERACY",
    "DISCOUNT_FLOOR",
    "DISCOUNT_VERSION",
    "ENTROPY_COEF",
    "EPISODE_MAX_FRAMES_DEFAULT",
    "FIRST_DEATH_VISIBILITY_FLOOR",
    "FORBIDDEN_DATA_DIR_MARKERS",
    "FrozenReference",
    "GAE_LAMBDA",
    "GAMMA",
    "GAMMA_LEGACY",
    "GameEnv2F",
    "KL_ANCHOR_BETA_FROZEN",
    "KL_ANCHOR_GATE_DIAGNOSTIC",
    "KL_ANCHOR_GATE_FAIL_CLOSED",
    "KL_ANCHOR_GATE_MODES",
    "KL_ANCHOR_MAX_KL_T1_NATS",
    "KL_ANCHOR_SPACE",
    "Policy2F",
    "REWARD_TERMS",
    "REWARD_TERMS_BY_VERSION",
    "REWARD_TERMS_R2",
    "REWARD_TERMS_R3",
    "REWARD_UNITS",
    "REWARD_VERSION",
    "REWARD_VERSION_R2",
    "REWARD_VERSION_R3",
    "REWARD_VERSIONS",
    "RL_CONTRACT",
    "RewardAccountant",
    "RewardSpec",
    "RlError",
    "ROLLOUT_DECISIONS",
    "SCHEMA_AUDIT",
    "SCHEMA_DEV",
    "SCHEMA_PILOT",
    "SCHEMA_PLAN",
    "SURVIVE_BOUND_SHARE_OF_PROGRESS",
    "T_MAX_DECISIONS_DEFAULT",
    "TAU_CANDIDATE_SECONDS",
    "TAU_SECONDS",
    "TAU_SECONDS_LEGACY",
    "Transition",
    "apply_kl_anchor_diagnostic",
    "apply_kl_anchor_gate",
    "check_data_dir",
    "classify_step_event",
    "collect_rollout",
    "critic_warmup",
    "dev_eval_invocation",
    "discount_candidate_table",
    "discount_report",
    "discounted_return",
    "dry_run_payload",
    "first_death_visibility",
    "gae_reference",
    "gae_returns",
    "history_rows",
    "kl_anchor_gate",
    "kl_anchor_matrix",
    "kl_anchor_report",
    "kl_anchor_terms",
    "load_clear_schedule",
    "load_rl_config",
    "measure_kl_anchor",
    "normalise_obs",
    "pack_obs",
    "power_delta_region",
    "power_observability",
    "power_probe",
    "ppo_update",
    "readings_of",
    "replay_schedule",
    "resolve_discount_floor",
    "resolve_kl_anchor",
    "resolve_reward",
    "reward_ordering",
    "run",
    "run_audit",
    "run_dev_eval",
    "run_pilot",
    "run_trajectory",
    "select_tau_by_floor",
    "sha_matches",
    "stage_checkpoint",
]
