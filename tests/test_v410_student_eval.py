"""WP04.3/WP04.5 tests — the v410 real-engine evaluation entry point, engine-free.

``tools/rl/v410_student_eval.py`` is the closed-loop ruler for the v4.1.0
behaviour-cloned students.  The real runs drive dev seeds against the ``rl_v3``
engine under ``xvfb-run``; nothing here launches the engine.  What is pinned
instead is everything that could silently produce a flattering or incomparable
record:

* the **checkpoint load** — a real state dict for **each of the four WP04.2 arms**
  round-trips through the WP04.2 checkpoint schema: B0 ``ProbeNet`` (731,802), B1
  ``BombAuxNet`` (731,931), B2 ``SpatialBombNet`` (2,600,951) and B3
  ``SpatialBombNet`` + bomb head (2,601,464); every malformed checkpoint (missing
  file, not a torch file, wrong schema, missing keys, unknown arm, wrong
  model class/family, parameter drift, model-config drift, arm/model-config
  disagreement, arm_spec disagreement, state-dict mismatch) is refused with an
  :class:`EvalError` instead of a partial load,
* the **action rule** — argmax over the 18 move logits, lowest index on ties,
  NaN/Inf refused, and the wrapper's decision equals a direct forward; the B1/B3
  bomb head is read and recorded, never actuated, and a non-finite bomb logit is
  refused,
* the **seed policy** — dev 1000-1099 only; the confirm split 60000-60199 and the
  D410-S1 corpus seeds 1-20 are refused, including inside a mixed list or range,
* the **episode record** — the fields a reader needs (checkpoint/engine SHA, obs
  spec + plane shapes, seed, frames, deaths, stop_reason, stage_clear, actions,
  hashes) and the invariants that make them trustworthy (histogram sums to
  ``steps``, ``stage_clear`` agrees with the stage counters, a failed episode
  carries its error, the seed is a dev seed, the arm/family/model_class/
  parameters/bomb-head claims match the WP04.2 pre-registration),
* the **per-arm summary** — episodes, clears, Wilson interval, frames
  mean/median, action distribution, and the explicit ``not_a_gate`` /
  ``not_a_development_score`` flags,
* the **merge** — four per-arm summaries become one descriptive four-arm payload;
  duplicate arms, mixed engines/suites/seed lists and non-dev episodes are
  refused,
* the **CLI fail-closed order** — a confirm seed or a missing checkpoint is
  refused *before* any engine process could exist.

No test starts the game, downloads data or writes outside pytest's ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v410.student import bc as v410_bc
from touhou_rl.v410.student.diagnostics import ProbeNet

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "rl" / "v410_student_eval.py"
MODEL_KEYS = ("play_width", "hud_width", "hist_hidden", "readout", "trunk", "groups")
#: The WP04.0 model block without ``parameter_budget`` (which ProbeNet does not take).
DEFAULT_MODEL_CONFIG = {
    key: int(v410_bc.DIAG_DEFAULT_CONFIG["model"][key]) for key in MODEL_KEYS}
MODEL_CLASS = "touhou_rl.v410.student.diagnostics.ProbeNet"
BOMB_AUX_MODEL_CLASS = "touhou_rl.v410.student.bc.BombAuxNet"
SPATIAL_MODEL_CLASS = "touhou_rl.v410.student.bc.SpatialBombNet"
ARM_PARAMETERS = {arm: int(spec.parameters) for arm, spec in v410_bc.FORMAL_ARMS.items()}


def _load_tool():
    """Load the tool the way the other ``tools/rl`` tests do, without the engine."""

    spec = importlib.util.spec_from_file_location("v410_student_eval_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses/typing need the module registered
    spec.loader.exec_module(module)
    return module


TOOL_MODULE = _load_tool()


# ---------------------------------------------------------------------------
# fixtures: a real ProbeNet state dict, and a real checkpoint on disk
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def probe_model() -> ProbeNet:
    model = ProbeNet(**DEFAULT_MODEL_CONFIG)
    model.eval()
    return model


@pytest.fixture(scope="module")
def probe_state(probe_model: ProbeNet) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in probe_model.state_dict().items()}


def checkpoint_payload(*, state_dict, model_config=None, **overrides) -> dict:
    """A payload shaped exactly like the WP04.2 ``b0_seed0_last.pt`` checkpoint."""

    payload = {
        "schema": "v410-wp04-bc-arm-checkpoint/1",
        "wp": "WP04.2",
        "created_at": "2026-11-12T20:32:48Z",
        "arm": "B0",
        "arm_spec": {
            "arm": "B0",
            "family": "probe",
            "base": "B0",
            "model_class": MODEL_CLASS,
            "parameters": 731_802,
            "bomb_head": False,
            "bomb_aux_weight": 0.0,
        },
        "family": "probe",
        "seed": 0,
        "epochs": 20,
        "last_epoch": 20,
        "model_class": MODEL_CLASS,
        "model_config": dict(model_config or DEFAULT_MODEL_CONFIG),
        "parameters": 731_802,
        "state_dict": dict(state_dict),
        "metrics": {"train": {"top1": 0.9769}, "val": {"top1": 0.6280}},
    }
    payload.update(overrides)
    return payload


def save_checkpoint(path: Path, payload) -> Path:
    torch.save(payload, path)
    return path


@pytest.fixture(scope="module")
def good_checkpoint(tmp_path_factory, probe_state) -> Path:
    path = tmp_path_factory.mktemp("wp043_good") / "b0_seed0_last.pt"
    return save_checkpoint(path, checkpoint_payload(state_dict=probe_state))


# ---------------------------------------------------------------------------
# fixtures: the other three WP04.2 arms (B1/B2/B3)
# ---------------------------------------------------------------------------
def arm_checkpoint_payload(*, arm: str, state_dict, model_config=None,
                           **overrides) -> dict:
    """A payload shaped exactly like the WP04.2 ``<arm>_seed0_last.pt`` files."""

    spec = v410_bc.FORMAL_ARMS[arm]
    payload = {
        "schema": "v410-wp04-bc-arm-checkpoint/1",
        "wp": "WP04.2",
        "created_at": "2026-11-12T21:32:51Z",
        "arm": arm,
        "arm_spec": spec.as_json(),
        "family": spec.family,
        "seed": 0,
        "epochs": 20,
        "last_epoch": 20,
        "model_class": spec.model_class,
        "model_config": dict(model_config or {}),
        "parameters": int(spec.parameters),
        "state_dict": dict(state_dict),
        "metrics": {"train": {"top1": 0.98}, "val": {"top1": 0.65}},
    }
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module")
def bomb_aux_model():
    model = v410_bc.build_model("B1")
    model.eval()
    return model


@pytest.fixture(scope="module")
def bomb_aux_checkpoint(tmp_path_factory, bomb_aux_model) -> Path:
    state = {key: value.detach().clone()
             for key, value in bomb_aux_model.state_dict().items()}
    path = tmp_path_factory.mktemp("wp045_b1") / "b1_seed0_last.pt"
    return save_checkpoint(path, arm_checkpoint_payload(
        arm="B1", state_dict=state, model_config=DEFAULT_MODEL_CONFIG))


@pytest.fixture(scope="module")
def spatial_b2_model():
    model = v410_bc.build_formal_model("B2")
    model.eval()
    return model


@pytest.fixture(scope="module")
def spatial_b2_checkpoint(tmp_path_factory, spatial_b2_model) -> Path:
    state = {key: value.detach().clone()
             for key, value in spatial_b2_model.state_dict().items()}
    path = tmp_path_factory.mktemp("wp045_b2") / "b2_seed0_last.pt"
    return save_checkpoint(path, arm_checkpoint_payload(
        arm="B2", state_dict=state,
        model_config=v410_bc.model_config_of(spatial_b2_model)))


@pytest.fixture(scope="module")
def spatial_b3_model():
    model = v410_bc.build_formal_model("B3")
    model.eval()
    return model


@pytest.fixture(scope="module")
def spatial_b3_checkpoint(tmp_path_factory, spatial_b3_model) -> Path:
    state = {key: value.detach().clone()
             for key, value in spatial_b3_model.state_dict().items()}
    path = tmp_path_factory.mktemp("wp045_b3") / "b3_seed0_last.pt"
    return save_checkpoint(path, arm_checkpoint_payload(
        arm="B3", state_dict=state,
        model_config=v410_bc.model_config_of(spatial_b3_model)))


# ---------------------------------------------------------------------------
# constants / import surface
# ---------------------------------------------------------------------------
def test_module_constants():
    assert TOOL_MODULE.EPISODE_SCHEMA == "v410-student-eval-episode/1"
    assert TOOL_MODULE.SUMMARY_SCHEMA == "v410-student-eval-smoke/1"
    assert TOOL_MODULE.DEV_SEEDS == (1000, 1099)
    assert TOOL_MODULE.CONFIRM_SEEDS == (60000, 60199)
    assert TOOL_MODULE.CORPUS_SEEDS == frozenset(range(1, 21))
    assert TOOL_MODULE.N_ACTIONS == 18
    assert TOOL_MODULE.OBS_SHAPES == {
        "play": [4, 112, 96], "hud": [1, 56, 160], "act_hist": [8, 18]}
    assert TOOL_MODULE.VALID_STOP_REASONS == {
        "game_over", "death_stop", "stage_clear", "frame_cap", "engine_exit",
        "reset_failed", "error"}
    assert TOOL_MODULE.CHECKPOINT_SCHEMAS == {
        "v410-wp04-bc-arm-checkpoint/1", "v410-wp04-bc-checkpoint/1"}


def test_decision_is_every_two_frames():
    assert obs_spec_v3.DECISION_FRAMES == 2
    assert TOOL_MODULE._window_alignment("consecutive")["renders_per_decision"] == 2
    assert TOOL_MODULE._window_alignment("consecutive")["matches_training_obs"] is True
    assert TOOL_MODULE._window_alignment("strided")["renders_per_decision"] == 1


# ---------------------------------------------------------------------------
# checkpoint loading
# ---------------------------------------------------------------------------
def test_load_checkpoint_builds_the_b0_probenet(good_checkpoint, probe_state):
    info, model = TOOL_MODULE.load_v410_checkpoint(good_checkpoint)

    assert isinstance(info, TOOL_MODULE.CheckpointInfo)
    assert isinstance(model, ProbeNet)
    assert info.arm == "B0"
    assert info.family == "probe"
    assert info.schema == "v410-wp04-bc-arm-checkpoint/1"
    assert info.model_class == MODEL_CLASS
    assert info.parameters == 731_802 == sum(p.numel() for p in model.parameters())
    assert info.seed == 0 and info.epochs == 20 and info.last_epoch == 20
    assert info.model_config == DEFAULT_MODEL_CONFIG
    assert info.metrics["val"]["top1"] == pytest.approx(0.6280)
    assert info.sha256 == TOOL_MODULE.sha256_file(good_checkpoint)
    assert TOOL_MODULE._is_sha256(info.sha256)
    # Deployment discipline: eval mode, frozen parameters.
    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())
    # The loaded weights are the checkpoint's weights, not a fresh init.
    for key, value in model.state_dict().items():
        assert torch.equal(value.cpu(), probe_state[key]), key


def test_loaded_model_reproduces_the_checkpoint_logits(good_checkpoint, probe_model):
    _, model = TOOL_MODULE.load_v410_checkpoint(good_checkpoint)
    generator = torch.Generator().manual_seed(0)
    play = torch.rand((1, 4, 112, 96), generator=generator)
    hud = torch.rand((1, 1, 56, 160), generator=generator)
    hist = torch.zeros((1, 8, 18))
    with torch.no_grad():
        expected = probe_model(play, hud, hist)
        actual = model(play, hud, hist)
    assert torch.equal(actual, expected)


def test_checkpoint_missing_file_is_refused(tmp_path):
    with pytest.raises(TOOL_MODULE.EvalError, match="does not exist"):
        TOOL_MODULE.load_v410_checkpoint(tmp_path / "nope.pt")


def test_checkpoint_not_a_torch_file_is_refused(tmp_path):
    path = tmp_path / "not_a_checkpoint.pt"
    path.write_bytes(b"this is not a torch file")
    with pytest.raises(TOOL_MODULE.EvalError, match="not a readable torch file"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_payload_must_be_a_dict(tmp_path, probe_state):
    path = save_checkpoint(tmp_path / "list.pt", [1, 2, 3])
    with pytest.raises(TOOL_MODULE.EvalError, match="must be a dict"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_schema_is_refused(tmp_path, probe_state):
    payload = checkpoint_payload(state_dict=probe_state,
                                 schema="v400-student-checkpoint/1")
    path = save_checkpoint(tmp_path / "old.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="schema"):
        TOOL_MODULE.load_v410_checkpoint(path)


@pytest.mark.parametrize("key", ["schema", "arm", "model_config", "state_dict",
                                 "seed", "epochs"])
def test_checkpoint_missing_required_key_is_refused(tmp_path, probe_state, key):
    payload = checkpoint_payload(state_dict=probe_state)
    payload.pop(key)
    path = save_checkpoint(tmp_path / f"missing_{key}.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="missing fields"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_unknown_arm_is_refused(tmp_path, probe_state):
    payload = checkpoint_payload(state_dict=probe_state, arm="B9")
    path = save_checkpoint(tmp_path / "b9.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="not a WP04.2 arm"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_bomb_head_arm_without_its_bomb_weights_is_refused(
        tmp_path, probe_state):
    """B1 is a supported arm now, but a B0 state dict is still refused.

    Re-scoped from WP04.3's "B1 arm is out of scope": the arm claim is accepted,
    the missing ``bomb_head`` weights are not (``strict=True`` load).
    """

    payload = checkpoint_payload(
        state_dict=probe_state, arm="B1",
        model_class=BOMB_AUX_MODEL_CLASS,
        arm_spec={"arm": "B1", "family": "probe", "base": "B0",
                  "model_class": BOMB_AUX_MODEL_CLASS,
                  "parameters": 731_931, "bomb_head": True,
                  "bomb_aux_weight": 0.5},
        parameters=731_931)
    path = save_checkpoint(tmp_path / "b1.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="state_dict"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_spatial_arm_with_probe_weights_is_refused(
        tmp_path, probe_state, spatial_b2_model):
    """B2 is a supported arm now, but a probe state dict is still refused.

    Re-scoped from WP04.3's "spatial arm is out of scope": the arm, class and
    config are accepted, the 0.73 M probe weights are not.
    """

    spec = v410_bc.FORMAL_ARMS["B2"]
    payload = checkpoint_payload(
        state_dict=probe_state, arm="B2", family="spatial",
        model_class=SPATIAL_MODEL_CLASS,
        arm_spec=spec.as_json(),
        model_config=v410_bc.model_config_of(spatial_b2_model),
        parameters=2_600_951)
    path = save_checkpoint(tmp_path / "b2.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="state_dict"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_model_class_is_refused(tmp_path, probe_state):
    payload = checkpoint_payload(state_dict=probe_state,
                                 model_class="somewhere.else.Model")
    path = save_checkpoint(tmp_path / "class.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="model_class"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_parameter_drift_is_refused(tmp_path, probe_state):
    payload = checkpoint_payload(state_dict=probe_state, parameters=731_801)
    path = save_checkpoint(tmp_path / "drift.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="parameters"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_model_config_missing_key_is_refused(tmp_path, probe_state):
    config = dict(DEFAULT_MODEL_CONFIG)
    config.pop("groups")
    payload = checkpoint_payload(state_dict=probe_state, model_config=config)
    path = save_checkpoint(tmp_path / "config.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="model_config is missing"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_state_dict_mismatch_is_refused(tmp_path, probe_state):
    partial = {"play.0.weight": probe_state["play.0.weight"]}
    payload = checkpoint_payload(state_dict=partial)
    path = save_checkpoint(tmp_path / "partial.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="state_dict"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_state_dict_entry_must_be_tensor(tmp_path, probe_state):
    payload = checkpoint_payload(state_dict=probe_state)
    payload["state_dict"]["play.0.weight"] = "not a tensor"
    path = save_checkpoint(tmp_path / "entry.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="not a tensor"):
        TOOL_MODULE.load_v410_checkpoint(path)


# ---------------------------------------------------------------------------
# WP04.5: B1 / B2 / B3 checkpoint loading
# ---------------------------------------------------------------------------
def test_arm_pins_are_the_four_wp042_arms():
    assert TOOL_MODULE.SUPPORTED_ARMS == ("B0", "B1", "B2", "B3")
    assert set(TOOL_MODULE.ARM_PINS) == {"B0", "B1", "B2", "B3"}
    assert TOOL_MODULE.ARM_PINS["B0"].parameters == 731_802
    assert TOOL_MODULE.ARM_PINS["B1"].parameters == 731_931
    assert TOOL_MODULE.ARM_PINS["B2"].parameters == 2_600_951
    assert TOOL_MODULE.ARM_PINS["B3"].parameters == 2_601_464
    assert TOOL_MODULE.ARM_PINS["B1"].bomb_head is True
    assert TOOL_MODULE.ARM_PINS["B2"].bomb_head is False
    assert TOOL_MODULE.ARM_PINS["B3"].bomb_head is True


def test_load_checkpoint_builds_the_b1_bomb_aux_net(bomb_aux_checkpoint,
                                                     bomb_aux_model):
    info, model = TOOL_MODULE.load_v410_checkpoint(bomb_aux_checkpoint)

    assert isinstance(model, v410_bc.BombAuxNet)
    assert isinstance(model, ProbeNet)  # B1 is B0 + a head, same space
    assert info.arm == "B1" and info.family == "probe"
    assert info.model_class == BOMB_AUX_MODEL_CLASS
    assert info.parameters == 731_931 == sum(p.numel() for p in model.parameters())
    assert info.parameters_pinned == 731_931
    assert info.bomb_head is True and info.bomb_aux_weight == 0.5
    assert info.model_config == DEFAULT_MODEL_CONFIG
    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())
    for key, value in bomb_aux_model.state_dict().items():
        assert torch.equal(model.state_dict()[key].cpu(), value.cpu()), key
    generator = torch.Generator().manual_seed(0)
    play = torch.rand((1, 4, 112, 96), generator=generator)
    hud = torch.rand((1, 1, 56, 160), generator=generator)
    hist = torch.zeros((1, 8, 18))
    with torch.no_grad():
        assert torch.equal(model(play, hud, hist),
                           bomb_aux_model(play, hud, hist))


def test_load_checkpoint_builds_the_b2_spatial_net(spatial_b2_checkpoint,
                                                   spatial_b2_model):
    info, model = TOOL_MODULE.load_v410_checkpoint(spatial_b2_checkpoint)

    assert isinstance(model, v410_bc.SpatialBombNet)
    assert info.arm == "B2" and info.family == "spatial"
    assert info.model_class == SPATIAL_MODEL_CLASS
    assert info.parameters == 2_600_951 == sum(p.numel() for p in model.parameters())
    assert info.parameters_pinned == 2_600_951
    assert info.bomb_head is False and info.bomb_aux_weight == 0.0
    assert info.model_config == v410_bc.model_config_of(spatial_b2_model)
    assert model.training is False
    generator = torch.Generator().manual_seed(1)
    play = torch.rand((1, 4, 112, 96), generator=generator)
    hud = torch.rand((1, 1, 56, 160), generator=generator)
    hist = torch.zeros((1, 8, 18))
    with torch.no_grad():
        assert torch.equal(model(play, hud, hist),
                           spatial_b2_model(play, hud, hist))


def test_load_checkpoint_builds_the_b3_spatial_bomb_net(spatial_b3_checkpoint,
                                                        spatial_b3_model):
    info, model = TOOL_MODULE.load_v410_checkpoint(spatial_b3_checkpoint)

    assert isinstance(model, v410_bc.SpatialBombNet)
    assert info.arm == "B3" and info.family == "spatial"
    assert info.parameters == 2_601_464 == sum(p.numel() for p in model.parameters())
    assert info.parameters_pinned == 2_601_464
    assert info.bomb_head is True and info.bomb_aux_weight == 0.5
    generator = torch.Generator().manual_seed(2)
    play = torch.rand((1, 4, 112, 96), generator=generator)
    hud = torch.rand((1, 1, 56, 160), generator=generator)
    hist = torch.zeros((1, 8, 18))
    with torch.no_grad():
        logits, bomb = model.forward_heads(play, hud, hist)
        expected_logits, expected_bomb = spatial_b3_model.forward_heads(
            play, hud, hist)
    assert torch.equal(logits, expected_logits)
    assert bomb is not None and expected_bomb is not None
    assert torch.equal(bomb, expected_bomb)


def test_checkpoint_spatial_parameter_drift_is_refused(
        tmp_path, spatial_b2_model):
    state = spatial_b2_model.state_dict()
    payload = arm_checkpoint_payload(
        arm="B2", state_dict=state,
        model_config=v410_bc.model_config_of(spatial_b2_model),
        parameters=2_602_490)  # the canonical StudentV3 count, not B2's
    path = save_checkpoint(tmp_path / "b2_drift.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="parameters"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_probe_config_drift_is_refused(tmp_path, probe_state):
    config = dict(DEFAULT_MODEL_CONFIG)
    config["trunk"] = 256
    payload = checkpoint_payload(state_dict=probe_state, model_config=config)
    path = save_checkpoint(tmp_path / "probe_config_drift.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="probe space"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_spatial_config_arm_mismatch_is_refused(
        tmp_path, spatial_b3_model):
    """A B2 checkpoint may not carry B3's model_config (or vice versa)."""

    payload = arm_checkpoint_payload(
        arm="B2", state_dict=spatial_b3_model.state_dict(),
        model_config=v410_bc.model_config_of(spatial_b3_model))
    path = save_checkpoint(tmp_path / "b2_b3_config.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="model_config arm"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_spatial_config_bomb_head_mismatch_is_refused(
        tmp_path, spatial_b2_model):
    config = dict(v410_bc.model_config_of(spatial_b2_model))
    config["bomb_head"] = True
    payload = arm_checkpoint_payload(
        arm="B2", state_dict=spatial_b2_model.state_dict(), model_config=config)
    path = save_checkpoint(tmp_path / "b2_bomb_flag.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="bomb_head"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_spatial_config_missing_base_key_is_refused(
        tmp_path, spatial_b2_model):
    config = dict(v410_bc.model_config_of(spatial_b2_model))
    config["base"] = dict(config["base"])
    config["base"].pop("trunk")
    payload = arm_checkpoint_payload(
        arm="B2", state_dict=spatial_b2_model.state_dict(), model_config=config)
    path = save_checkpoint(tmp_path / "b2_base_key.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="base is missing keys"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_spatial_config_must_describe_the_built_adapter(
        tmp_path, spatial_b2_model):
    """A self-consistent-looking base that is not what gets built is refused."""

    config = dict(v410_bc.model_config_of(spatial_b2_model))
    config["base"] = dict(config["base"])
    config["base"]["trunk"] = 256
    payload = arm_checkpoint_payload(
        arm="B2", state_dict=spatial_b2_model.state_dict(), model_config=config)
    path = save_checkpoint(tmp_path / "b2_base_drift.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="does not describe the built"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_arm_spec_parameter_mismatch_is_refused(
        tmp_path, bomb_aux_model):
    payload = arm_checkpoint_payload(
        arm="B1", state_dict=bomb_aux_model.state_dict(),
        model_config=DEFAULT_MODEL_CONFIG)
    payload["arm_spec"] = dict(payload["arm_spec"])
    payload["arm_spec"]["parameters"] = 731_802
    path = save_checkpoint(tmp_path / "b1_arm_spec_pin.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="arm_spec pins"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_model_class_arm_mismatch_is_refused(
        tmp_path, bomb_aux_model):
    payload = arm_checkpoint_payload(
        arm="B1", state_dict=bomb_aux_model.state_dict(),
        model_config=DEFAULT_MODEL_CONFIG, model_class=MODEL_CLASS)
    path = save_checkpoint(tmp_path / "b1_class.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="model_class"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_family_claim_mismatch_is_refused(
        tmp_path, spatial_b2_model):
    payload = arm_checkpoint_payload(
        arm="B2", state_dict=spatial_b2_model.state_dict(),
        model_config=v410_bc.model_config_of(spatial_b2_model), family="probe")
    path = save_checkpoint(tmp_path / "b2_family.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="family"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_bomb_head_arm_spec_mismatch_is_refused(
        tmp_path, spatial_b2_model):
    payload = arm_checkpoint_payload(
        arm="B2", state_dict=spatial_b2_model.state_dict(),
        model_config=v410_bc.model_config_of(spatial_b2_model))
    payload["arm_spec"] = dict(payload["arm_spec"])
    payload["arm_spec"]["bomb_head"] = True
    path = save_checkpoint(tmp_path / "b2_arm_spec_bomb.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="bomb_head"):
        TOOL_MODULE.load_v410_checkpoint(path)


def test_checkpoint_missing_parameters_count_is_refused(tmp_path, probe_state):
    payload = checkpoint_payload(state_dict=probe_state)
    payload.pop("parameters")
    path = save_checkpoint(tmp_path / "no_parameters.pt", payload)
    with pytest.raises(TOOL_MODULE.EvalError, match="missing field 'parameters'"):
        TOOL_MODULE.load_v410_checkpoint(path)


# ---------------------------------------------------------------------------
# action rule
# ---------------------------------------------------------------------------
def test_argmax_action_picks_the_highest_logit():
    logits = torch.zeros(18)
    for cand in range(18):
        logits.zero_()
        logits[cand] = 3.5
        assert TOOL_MODULE.argmax_action(logits) == cand
        assert TOOL_MODULE.argmax_action(logits.unsqueeze(0)) == cand
        assert TOOL_MODULE.argmax_action(logits.numpy()) == cand


def test_argmax_tie_rule_on_the_18_way_head():
    logits = torch.zeros(18)
    logits[3] = logits[7] = 5.0
    assert TOOL_MODULE.argmax_action(logits) == 3
    negative = torch.full((18,), -1.0)
    assert TOOL_MODULE.argmax_action(negative) == 0


@pytest.mark.parametrize("bad", [
    torch.zeros(17),
    torch.zeros((2, 18)),
    torch.zeros((1, 1, 18)),
])
def test_argmax_action_refuses_bad_shapes(bad):
    with pytest.raises(TOOL_MODULE.EvalError, match="logits"):
        TOOL_MODULE.argmax_action(bad)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_argmax_action_refuses_non_finite_logits(value):
    logits = torch.zeros(18)
    logits[5] = value
    with pytest.raises(TOOL_MODULE.EvalError, match="NaN/Inf"):
        TOOL_MODULE.argmax_action(logits)


def test_policy_act_matches_a_direct_forward_and_is_deterministic(probe_model):
    policy = TOOL_MODULE.ProbePolicy(probe_model)
    generator = np.random.default_rng(4)
    play = generator.integers(0, 256, size=(4, 112, 96), dtype=np.uint8).astype(np.float32) / 255.0
    hud = generator.integers(0, 256, size=(1, 56, 160), dtype=np.uint8).astype(np.float32) / 255.0
    hist = np.zeros((8, 18), dtype=np.float32)
    first = policy.act(play, hud, hist)
    second = policy.act(play, hud, hist)
    with torch.no_grad():
        logits = probe_model(torch.from_numpy(play)[None], torch.from_numpy(hud)[None],
                             torch.from_numpy(hist)[None])
    assert 0 <= first < 18
    assert first == second == int(logits.argmax(dim=1).item())
    assert policy.decisions == 2
    assert policy.model.training is False


@pytest.mark.parametrize("plane", ["play", "hud", "act_hist"])
def test_policy_refuses_wrong_plane_shapes(probe_model, plane):
    policy = TOOL_MODULE.ProbePolicy(probe_model)
    arrays = {
        "play": np.zeros((4, 112, 96), dtype=np.float32),
        "hud": np.zeros((1, 56, 160), dtype=np.float32),
        "act_hist": np.zeros((8, 18), dtype=np.float32),
    }
    arrays[plane] = arrays[plane][..., :-1]
    with pytest.raises(TOOL_MODULE.EvalError, match="input must be"):
        policy.act(arrays["play"], arrays["hud"], arrays["act_hist"])


def test_policy_refuses_a_non_probenet_model():
    with pytest.raises(TOOL_MODULE.EvalError, match="must be ProbeNet"):
        TOOL_MODULE.ProbePolicy(torch.nn.Linear(3, 18))


# ---------------------------------------------------------------------------
# policy: the spatial arms and the bomb head
# ---------------------------------------------------------------------------
def _obs_planes(seed: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    play = (generator.integers(0, 256, size=(4, 112, 96), dtype=np.uint8)
            .astype(np.float32) / 255.0)
    hud = (generator.integers(0, 256, size=(1, 56, 160), dtype=np.uint8)
           .astype(np.float32) / 255.0)
    return play, hud, np.zeros((8, 18), dtype=np.float32)


def test_policy_accepts_the_spatial_arm(spatial_b2_model):
    policy = TOOL_MODULE.ProbePolicy(spatial_b2_model)
    play, hud, hist = _obs_planes()
    cand = policy.act(play, hud, hist)
    with torch.no_grad():
        logits = spatial_b2_model(torch.from_numpy(play)[None],
                                  torch.from_numpy(hud)[None],
                                  torch.from_numpy(hist)[None])
    assert cand == int(logits.argmax(dim=1).item())
    assert policy.bomb_head is False
    assert policy.bomb_decisions == 0


def test_policy_reads_the_bomb_logit_without_actuating_it(bomb_aux_model):
    policy = TOOL_MODULE.ProbePolicy(bomb_aux_model)
    play, hud, hist = _obs_planes()
    cand, bomb = policy.act_with_bomb(play, hud, hist)
    with torch.no_grad():
        logits, expected_bomb = bomb_aux_model.forward_heads(
            torch.from_numpy(play)[None], torch.from_numpy(hud)[None],
            torch.from_numpy(hist)[None])
    assert cand == int(logits.argmax(dim=1).item())
    assert bomb == pytest.approx(float(expected_bomb[0]))
    assert policy.decisions == 1 and policy.bomb_decisions == 1
    # ``act`` stays the move-only contract and does not actuate a bomb.
    assert policy.act(play, hud, hist) == cand


def test_policy_reads_the_spatial_bomb_net_head(spatial_b3_model):
    policy = TOOL_MODULE.ProbePolicy(spatial_b3_model)
    play, hud, hist = _obs_planes(7)
    cand, bomb = policy.act_with_bomb(play, hud, hist)
    with torch.no_grad():
        logits, expected_bomb = spatial_b3_model.forward_heads(
            torch.from_numpy(play)[None], torch.from_numpy(hud)[None],
            torch.from_numpy(hist)[None])
    assert cand == int(logits.argmax(dim=1).item())
    assert bomb == pytest.approx(float(expected_bomb[0]))
    assert policy.bomb_head is True


def test_policy_refuses_non_finite_bomb_logits(bomb_aux_model, monkeypatch):
    policy = TOOL_MODULE.ProbePolicy(bomb_aux_model)
    play, hud, hist = _obs_planes()
    with torch.no_grad():
        logits, _ = bomb_aux_model.forward_heads(
            torch.from_numpy(play)[None], torch.from_numpy(hud)[None],
            torch.from_numpy(hist)[None])

    def broken(*_args, **_kwargs):
        return logits, torch.tensor([float("nan")])

    monkeypatch.setattr(policy.model, "forward_heads", broken)
    with pytest.raises(TOOL_MODULE.EvalError, match="bomb logits"):
        policy.act_with_bomb(play, hud, hist)


# ---------------------------------------------------------------------------
# seed policy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1000, 1050, 1099])
def test_seed_policy_allows_dev_seeds(seed):
    assert TOOL_MODULE.check_seed_policy(seed) == seed


@pytest.mark.parametrize("seed", [60000, 60050, 60199])
def test_seed_policy_refuses_the_confirm_split(seed):
    with pytest.raises(TOOL_MODULE.EvalError, match="confirm split"):
        TOOL_MODULE.check_seed_policy(seed)


@pytest.mark.parametrize("seed", [1, 7, 14, 15, 17, 18, 20])
def test_seed_policy_refuses_corpus_seeds(seed):
    with pytest.raises(TOOL_MODULE.EvalError, match="corpus seed"):
        TOOL_MODULE.check_seed_policy(seed)


@pytest.mark.parametrize("seed", [0, 999, 1100, 70000])
def test_seed_policy_refuses_non_dev_seeds(seed):
    with pytest.raises(TOOL_MODULE.EvalError, match="not a dev seed"):
        TOOL_MODULE.check_seed_policy(seed)


@pytest.mark.parametrize("seed", ["1000", 1000.0, True, None])
def test_seed_policy_refuses_non_int_seeds(seed):
    with pytest.raises(TOOL_MODULE.EvalError, match="must be an int"):
        TOOL_MODULE.check_seed_policy(seed)


@pytest.mark.parametrize("spec,expected", [
    ("1000,1001", [1000, 1001]),
    ("1000-1002", [1000, 1001, 1002]),
    ("1000,1002-1003", [1000, 1002, 1003]),
    ("1000,1000-1001", [1000, 1001]),
    ("1005", [1005]),
])
def test_parse_seeds_forms(spec, expected):
    assert TOOL_MODULE.parse_seeds(spec) == expected


@pytest.mark.parametrize("spec,message", [
    ("", "no seeds given"),
    ("   ", "no seeds given"),
    ("abc", "not a non-negative integer"),
    ("1000-", "not numeric"),
    ("1000-1002-1003", "not 'lo-hi'"),
    ("1002-1000", "reversed"),
    ("1000,60000", "confirm split"),
    ("1000,60001-60002", "confirm split"),
    ("1000,1", "corpus seed"),
    ("1000-1200", "cap"),
    ("999", "not a dev seed"),
])
def test_parse_seeds_refusals(spec, message):
    with pytest.raises(TOOL_MODULE.EvalError, match=message):
        TOOL_MODULE.parse_seeds(spec)


def test_parse_seeds_cap_is_the_dev_pool():
    assert TOOL_MODULE.MAX_SEEDS == 100
    assert len(TOOL_MODULE.parse_seeds("1000-1099")) == 100


# ---------------------------------------------------------------------------
# episode record validation
# ---------------------------------------------------------------------------
def valid_record() -> dict:
    return {
        "schema": TOOL_MODULE.EPISODE_SCHEMA,
        "controller": "tools/rl/v410_student_eval.py",
        "checkpoint": ".tmp_v410_wp04_arms/b0_seed0_last.pt",
        "checkpoint_sha256": "3bc0ec4461701bebb2ffc551d61dffff77f15cd486125baf9db6eaafc741b3a6",
        "checkpoint_schema": "v410-wp04-bc-arm-checkpoint/1",
        "arm": "B0",
        "arm_family": "probe",
        "model_class": MODEL_CLASS,
        "parameters": 731_802,
        "arm_parameters_pinned": 731_802,
        "arm_bomb_head": False,
        "arm_bomb_aux_weight": 0.0,
        "obs_spec_version": obs_spec_v3.OBS_SPEC_VERSION,
        "obs_spec_digest": obs_spec_v3.obs_spec_v3_digest(),
        "obs_shapes": {"play": [4, 112, 96], "hud": [1, 56, 160],
                       "act_hist": [8, 18]},
        "seed": 1000,
        "seed_role": "dev",
        "suite": "S1N",
        "stage": 0,
        "difficulty": "normal",
        "max_frames": 19887,
        "decision_frames": 2,
        "obs_window": "consecutive",
        "stop_on_death": True,
        "privilege": "deploy_pixel",
        "policy_input": "play96x112 4-frame stack + hud 56x160 + act_hist 8x18",
        "engine": "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
        "engine_sha256": "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6",
        "frames": 1234,
        "steps": 617,
        "renders": 1235,
        "deaths": 1.0,
        "score": 4321,
        "stage_start": 0,
        "stage_end": 0,
        "stage_clear": False,
        "stop_reason": "death_stop",
        "exit": "controller",
        "actions": {"histogram": [617] + [0] * 17, "decisions": 617,
                    "action0_share": 1.0, "unique_actions": 1,
                    "bomb": {"head_present": False, "actuated": False,
                             "decisions_read": 0, "decisions": 617,
                             "mean_logit": None, "min_logit": None,
                             "max_logit": None, "share_positive": None}},
        "action_sequence_sha256": "c" * 64,
        "policy_input_sha256": "d" * 64,
        "wall_s": 12.5,
        "not_a_gate": True,
        "not_a_dev_score": True,
        "not_the_confirm_split": True,
        "error": None,
    }


def test_valid_record_is_accepted():
    TOOL_MODULE.validate_episode_record(valid_record())
    TOOL_MODULE.validate_episode_record(valid_record(), expected_spec=(
        obs_spec_v3.OBS_SPEC_VERSION, obs_spec_v3.obs_spec_v3_digest()))


@pytest.mark.parametrize("key", [
    "schema", "checkpoint_sha256", "obs_spec_version", "obs_spec_digest", "seed",
    "frames", "deaths", "stop_reason", "stage_clear", "actions",
    "action_sequence_sha256", "engine_sha256", "not_a_gate"])
def test_record_missing_field_is_refused(key):
    record = valid_record()
    record.pop(key)
    with pytest.raises(TOOL_MODULE.EvalError, match="missing fields"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_dirty_privilege_is_refused():
    record = valid_record()
    record["privilege"] = "privileged_state"
    with pytest.raises(TOOL_MODULE.EvalError, match="deploy_pixel"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_gate_label_is_refused():
    record = valid_record()
    record["not_a_gate"] = False
    with pytest.raises(TOOL_MODULE.EvalError, match="not_a_gate"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_dev_score_label_is_refused():
    record = valid_record()
    record["not_a_dev_score"] = False
    with pytest.raises(TOOL_MODULE.EvalError, match="not_a_dev_score"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_confirm_split_label_is_refused():
    record = valid_record()
    record["not_the_confirm_split"] = False
    with pytest.raises(TOOL_MODULE.EvalError, match="not_the_confirm_split"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_confirm_seed_is_refused():
    record = valid_record()
    record["seed"] = 60000
    with pytest.raises(TOOL_MODULE.EvalError, match="confirm split"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_corpus_seed_is_refused():
    record = valid_record()
    record["seed"] = 3
    with pytest.raises(TOOL_MODULE.EvalError, match="corpus seed"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_seed_role_must_be_dev():
    record = valid_record()
    record["seed_role"] = "train"
    with pytest.raises(TOOL_MODULE.EvalError, match="seed_role"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_obs_spec_must_match_the_checkpoint():
    record = valid_record()
    record["obs_spec_version"] = "obs-v1"
    with pytest.raises(TOOL_MODULE.EvalError, match="obs spec"):
        TOOL_MODULE.validate_episode_record(record)
    record = valid_record()
    record["obs_spec_digest"] = "e" * 64
    with pytest.raises(TOOL_MODULE.EvalError, match="obs spec digest"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_obs_shapes_are_pinned():
    record = valid_record()
    record["obs_shapes"]["play"] = [4, 96, 112]
    with pytest.raises(TOOL_MODULE.EvalError, match="obs_shapes"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_decision_frames_is_pinned():
    record = valid_record()
    record["decision_frames"] = 4
    with pytest.raises(TOOL_MODULE.EvalError, match="decision_frames"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_stage_clear_must_agree_with_the_counters():
    record = valid_record()
    record["stage_clear"] = True
    with pytest.raises(TOOL_MODULE.EvalError, match="stage_clear"):
        TOOL_MODULE.validate_episode_record(record)
    record = valid_record()
    record["stage_end"] = 1
    with pytest.raises(TOOL_MODULE.EvalError, match="stage_clear"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_action_histogram_must_account_for_every_decision():
    record = valid_record()
    record["actions"]["histogram"] = [616] + [0] * 17
    with pytest.raises(TOOL_MODULE.EvalError, match="sums to"):
        TOOL_MODULE.validate_episode_record(record)
    record = valid_record()
    record["actions"]["decisions"] = 616
    with pytest.raises(TOOL_MODULE.EvalError, match="decisions"):
        TOOL_MODULE.validate_episode_record(record)
    record = valid_record()
    record["actions"]["histogram"] = [617] * 17
    with pytest.raises(TOOL_MODULE.EvalError, match="18 ints"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_frames_cannot_exceed_the_cap():
    record = valid_record()
    record["frames"] = 20000
    with pytest.raises(TOOL_MODULE.EvalError, match="exceeded max_frames"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_hashes_must_be_sha256():
    record = valid_record()
    record["action_sequence_sha256"] = "not-a-hash"
    with pytest.raises(TOOL_MODULE.EvalError, match="sha256"):
        TOOL_MODULE.validate_episode_record(record)
    record = valid_record()
    record["engine_sha256"] = "ZZ" * 32
    with pytest.raises(TOOL_MODULE.EvalError, match="sha256"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_failed_episode_must_carry_its_error():
    record = valid_record()
    record["stop_reason"] = "error"
    record["exit"] = "none"
    with pytest.raises(TOOL_MODULE.EvalError, match="must carry its error"):
        TOOL_MODULE.validate_episode_record(record)
    record["error"] = "EvalError: STEP advanced no frames"
    TOOL_MODULE.validate_episode_record(record)
    record = valid_record()
    record["error"] = "stale failure"
    with pytest.raises(TOOL_MODULE.EvalError, match="carries error"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_stop_reason_is_closed():
    record = valid_record()
    record["stop_reason"] = "cleared"
    with pytest.raises(TOOL_MODULE.EvalError, match="stop_reason"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_arm_must_be_a_wp042_arm():
    record = valid_record()
    record["arm"] = "B9"
    with pytest.raises(TOOL_MODULE.EvalError, match="WP04.2 arms"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_parameters_must_match_the_arm_pin():
    record = valid_record()
    record["parameters"] = 731_931
    with pytest.raises(TOOL_MODULE.EvalError, match="parameters"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_bomb_head_claim_must_match_the_arm_pin():
    record = valid_record()
    record["arm_bomb_head"] = True
    with pytest.raises(TOOL_MODULE.EvalError, match="arm_bomb_head"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_bomb_aux_weight_must_match_the_arm_pin():
    record = valid_record()
    record["arm_bomb_aux_weight"] = 0.5
    with pytest.raises(TOOL_MODULE.EvalError, match="arm_bomb_aux_weight"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_bomb_block_must_match_the_arm():
    record = valid_record()
    record["actions"]["bomb"]["head_present"] = True
    with pytest.raises(TOOL_MODULE.EvalError, match="head_present"):
        TOOL_MODULE.validate_episode_record(record)
    record = valid_record()
    record["actions"]["bomb"]["actuated"] = True
    with pytest.raises(TOOL_MODULE.EvalError, match="actuated"):
        TOOL_MODULE.validate_episode_record(record)


def test_record_for_the_bomb_head_arm_is_accepted():
    record = valid_record()
    pin = v410_bc.FORMAL_ARMS["B1"]
    record.update(arm="B1", arm_family=pin.family, model_class=pin.model_class,
                  parameters=pin.parameters,
                  arm_parameters_pinned=pin.parameters,
                  arm_bomb_head=pin.bomb_head,
                  arm_bomb_aux_weight=pin.bomb_aux_weight)
    record["actions"]["bomb"] = {
        "head_present": True, "actuated": False,
        "decisions_read": 617, "decisions": 617,
        "mean_logit": -8.5, "min_logit": -9.0, "max_logit": -7.9,
        "share_positive": 0.0}
    TOOL_MODULE.validate_episode_record(record)


def test_record_bomb_head_arm_must_read_a_logit_per_decision():
    record = valid_record()
    pin = v410_bc.FORMAL_ARMS["B1"]
    record.update(arm="B1", arm_family=pin.family, model_class=pin.model_class,
                  parameters=pin.parameters,
                  arm_parameters_pinned=pin.parameters,
                  arm_bomb_head=pin.bomb_head,
                  arm_bomb_aux_weight=pin.bomb_aux_weight)
    record["actions"]["bomb"] = {
        "head_present": True, "actuated": False,
        "decisions_read": 616, "decisions": 617,
        "mean_logit": -8.5, "min_logit": -9.0, "max_logit": -7.9,
        "share_positive": 0.0}
    with pytest.raises(TOOL_MODULE.EvalError, match="read 616"):
        TOOL_MODULE.validate_episode_record(record)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def checkpoint_info():
    return TOOL_MODULE.CheckpointInfo(
        path=".tmp_v410_wp04_arms/b0_seed0_last.pt",
        sha256="3bc0ec4461701bebb2ffc551d61dffff77f15cd486125baf9db6eaafc741b3a6",
        schema="v410-wp04-bc-arm-checkpoint/1",
        arm="B0",
        family="probe",
        model_class=MODEL_CLASS,
        model_config=dict(DEFAULT_MODEL_CONFIG),
        parameters=731_802,
        seed=0,
        epochs=20,
        last_epoch=20,
        metrics={"val": {"top1": 0.6280}},
    )


def two_records() -> list[dict]:
    records = []
    for seed, frames, stop, clear in ((1000, 1234, "death_stop", False),
                                      (1001, 19887, "frame_cap", False)):
        record = valid_record()
        record.update(seed=seed, frames=frames, steps=frames // 2,
                      actions={"histogram": [frames // 2] + [0] * 17,
                               "decisions": frames // 2,
                               "action0_share": 1.0, "unique_actions": 1},
                      stop_reason=stop, stage_clear=clear)
        records.append(record)
    return records


def test_summary_says_it_is_not_a_gate():
    summary = TOOL_MODULE.summarise(
        two_records(), checkpoint=checkpoint_info(), seeds=[1000, 1001],
        engine="/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
        engine_sha256="691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6",
        stage=0, difficulty="normal", max_frames=19887, stop_on_death=True,
        obs_window="consecutive", argv=["--seeds", "1000,1001"], device="cpu")

    assert summary["schema"] == TOOL_MODULE.SUMMARY_SCHEMA
    assert summary["wp"] == "WP04.3"
    assert summary["verdict"] == {
        "what_this_is": "smoke: the v410 checkpoint ran in the real engine under "
                        "the S1N dev ruler",
        "is_a_gate": False,
        "is_a_development_score": False,
        "is_a_pass_rate": False,
        "is_a_four_arm_comparison": False,
        "conclusion_allowed": False,
    }
    assert "not G410-2" in summary["not_claimed"]
    assert any("SMOKE" in line for line in summary["limits"])
    assert summary["aggregate"]["n"] == 2
    assert summary["aggregate"]["frames"] == [1234, 19887]
    assert summary["aggregate"]["frames_stats"]["ci_reportable"] is False
    assert summary["aggregate"]["clears"] == 0
    assert summary["seed_policy"]["all_dev"] is True
    assert summary["seed_policy"]["seeds_requested"] == [1000, 1001]
    assert summary["checkpoint"]["parameters"] == 731_802
    assert summary["obs_spec"]["version"] == "obs-v3"
    assert summary["suite"]["max_frames"] == 19887
    # Round-trips as JSON: the evidence file must be readable by a reader.
    assert json.loads(json.dumps(summary))["aggregate"]["n"] == 2


def test_describe_frames_has_no_interval_below_twenty():
    assert TOOL_MODULE.describe_frames([])["n"] == 0
    small = TOOL_MODULE.describe_frames([1000, 2000])
    assert small["n"] == 2 and small["mean"] == 1500.0
    assert small["ci_reportable"] is False
    large = TOOL_MODULE.describe_frames(list(range(1000, 1020)))
    assert large["ci_reportable"] is True


# ---------------------------------------------------------------------------
# WP04.5: per-arm summary (clears / Wilson / frames / actions)
# ---------------------------------------------------------------------------
def arm_checkpoint_info(arm: str):
    pin = v410_bc.FORMAL_ARMS[arm]
    probe = pin.family == "probe"
    return TOOL_MODULE.CheckpointInfo(
        path=f".tmp_v410_wp04_arms/{arm.lower()}_seed0_last.pt",
        sha256="a" * 64,
        schema="v410-wp04-bc-arm-checkpoint/1",
        arm=arm,
        family=pin.family,
        model_class=pin.model_class,
        model_config=(dict(DEFAULT_MODEL_CONFIG) if probe
                      else {"adapter": SPATIAL_MODEL_CLASS,
                            "source": "touhou_rl.v400.student.model_v3.StudentV3",
                            "arm": arm, "bomb_head": pin.bomb_head, "base": {}}),
        parameters=pin.parameters,
        seed=0,
        epochs=20,
        last_epoch=20,
        metrics={"val": {"top1": 0.65}},
        bomb_head=pin.bomb_head,
        bomb_aux_weight=pin.bomb_aux_weight,
        parameters_pinned=pin.parameters,
    )


def records_for_arm(arm: str) -> list[dict]:
    """Two valid seed 1000/1001 records claiming ``arm`` (not engine output)."""

    pin = v410_bc.FORMAL_ARMS[arm]
    records = two_records()
    for record in records:
        record.update(arm=arm, arm_family=pin.family,
                      model_class=pin.model_class, parameters=pin.parameters,
                      arm_parameters_pinned=pin.parameters,
                      arm_bomb_head=pin.bomb_head,
                      arm_bomb_aux_weight=pin.bomb_aux_weight)
        record["actions"]["bomb"] = {
            "head_present": pin.bomb_head,
            "actuated": False,
            "decisions_read": record["steps"] if pin.bomb_head else 0,
            "decisions": record["steps"],
            "mean_logit": -8.5 if pin.bomb_head else None,
            "min_logit": -9.0 if pin.bomb_head else None,
            "max_logit": -7.9 if pin.bomb_head else None,
            "share_positive": 0.0 if pin.bomb_head else None,
        }
    return records


def summary_for(arm: str, records=None):
    records = records if records is not None else records_for_arm(arm)
    return TOOL_MODULE.summarise(
        records, checkpoint=arm_checkpoint_info(arm), seeds=[1000, 1001],
        engine="/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
        engine_sha256="691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6",
        stage=0, difficulty="normal", max_frames=19887, stop_on_death=True,
        obs_window="consecutive", argv=["--seeds", "1000,1001"], device="cpu")


def test_arm_summary_reports_clears_wilson_frames_and_actions():
    summary = summary_for("B0")
    arm = summary["arm_summary"]
    assert arm["arm"] == "B0" and arm["n_episodes"] == 2
    assert arm["n_measured"] == 2 and arm["clears"] == 0
    assert arm["clear_rate"] == 0.0
    assert arm["wilson_95"]["successes"] == 0 and arm["wilson_95"]["n"] == 2
    assert arm["wilson_95"]["low"] == 0.0 and arm["wilson_95"]["high"] > 0.0
    assert arm["wilson_95"]["descriptive_only"] is True
    assert arm["frames"]["mean"] == pytest.approx(10560.5)
    assert arm["frames"]["median"] == pytest.approx(10560.5)
    assert arm["frames"]["n"] == 2
    assert arm["actions"]["decisions"] == 617 + 9943
    assert arm["actions"]["idle_share"] == pytest.approx(1.0)
    assert arm["actions"]["share"][0] == pytest.approx(1.0)
    assert len(arm["actions"]["share"]) == 18
    assert arm["bomb"] is None  # B0 has no auxiliary head
    assert arm["not_a_gate"] is True
    assert arm["not_a_development_score"] is True
    assert arm["not_g410_2"] is True
    assert summary["not_a_gate"] is True
    assert summary["not_a_development_score"] is True
    assert summary["not_g410_2"] is True
    assert json.loads(json.dumps(summary))["arm_summary"]["n_episodes"] == 2


def test_arm_summary_of_the_bomb_head_arm_reports_the_aux_logits():
    summary = summary_for("B3")
    arm = summary["arm_summary"]
    assert arm["arm"] == "B3" and arm["bomb_head"] is True
    assert arm["bomb"]["head_present"] is True
    assert arm["bomb"]["actuated"] is False
    assert arm["bomb"]["decisions_read"] == 617 + 9943
    assert arm["bomb"]["mean_logit"] == pytest.approx(-8.5)
    assert arm["bomb"]["share_positive"] == pytest.approx(0.0)
    assert arm["not_g410_2"] is True


def test_wilson_interval_is_bounded_and_descriptive():
    empty = TOOL_MODULE.wilson_interval(0, 0)
    assert empty["low"] is None and empty["n"] == 0
    zero = TOOL_MODULE.wilson_interval(0, 20)
    assert zero["low"] == 0.0
    assert zero["high"] == pytest.approx(0.1611, abs=1e-3)
    full = TOOL_MODULE.wilson_interval(20, 20)
    assert full["low"] == pytest.approx(0.8389, abs=1e-3)
    assert full["high"] == 1.0
    assert full["method"].endswith("descriptive only")
    assert full["descriptive_only"] is True


def test_summarise_refuses_records_from_another_arm():
    with pytest.raises(TOOL_MODULE.EvalError, match="does not belong"):
        TOOL_MODULE.summarise(
            records_for_arm("B1"), checkpoint=arm_checkpoint_info("B0"),
            seeds=[1000, 1001], engine="e", engine_sha256="f" * 64,
            stage=0, difficulty="normal", max_frames=19887, stop_on_death=True,
            obs_window="consecutive", argv=[], device="cpu")


# ---------------------------------------------------------------------------
# WP04.5: merge mode
# ---------------------------------------------------------------------------
def write_summary(path: Path, arm: str, records=None) -> Path:
    summary = summary_for(arm, records)
    summary["exit_code"] = 0
    path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    return path


def write_raw(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_merge_summaries_builds_the_arms_payload(tmp_path):
    b0 = write_summary(tmp_path / "b0.json", "B0")
    b1 = write_summary(tmp_path / "b1.json", "B1")
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0), str(b1),
                             "--out", str(out)])
    assert code == 0
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged["schema"] == TOOL_MODULE.ARMS_SUMMARY_SCHEMA
    assert merged["wp"] == "WP04.5"
    assert merged["arm_order"] == ["B0", "B1"]
    assert set(merged["arms"]) == {"B0", "B1"}
    assert merged["arms"]["B0"]["n_episodes"] == 2
    assert merged["arms"]["B1"]["bomb"]["head_present"] is True
    assert merged["aggregate"]["n_episodes"] == 4
    assert merged["aggregate"]["clears"] == 0
    assert merged["aggregate"]["complete_arm_matrix"] is False
    assert merged["verdict"]["is_a_gate"] is False
    assert merged["verdict"]["is_a_development_score"] is False
    assert merged["verdict"]["is_a_g410_2_measurement"] is False
    assert merged["verdict"]["not_a_gate"] is True
    assert merged["verdict"]["not_a_development_score"] is True
    assert merged["not_claimed"] == list(TOOL_MODULE.NOT_CLAIMED)
    assert merged["exit_code"] == 0
    assert len(merged["source_summaries"]) == 2
    assert merged["episodes"]["B0"][0]["seed"] == 1000


def test_merge_refuses_duplicate_arms(tmp_path, capsys):
    b0 = write_summary(tmp_path / "b0.json", "B0")
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0), str(b0),
                             "--out", str(out)])
    assert code == 2
    assert "two summaries" in capsys.readouterr().err
    assert not out.exists()


def test_merge_refuses_mixed_suites(tmp_path, capsys):
    b0 = write_summary(tmp_path / "b0.json", "B0")
    b1_summary = summary_for("B1")
    b1_summary["suite"] = dict(b1_summary["suite"])
    b1_summary["suite"]["stage"] = 1
    b1_summary["exit_code"] = 0
    b1 = write_raw(tmp_path / "b1.json", b1_summary)
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0), str(b1),
                             "--out", str(out)])
    assert code == 2
    assert "disagree on suite" in capsys.readouterr().err
    assert not out.exists()


def test_merge_refuses_mixed_seed_lists(tmp_path, capsys):
    b0 = write_summary(tmp_path / "b0.json", "B0")
    b1_summary = summary_for("B1")
    b1_summary["seed_policy"] = dict(b1_summary["seed_policy"])
    b1_summary["seed_policy"]["seeds_requested"] = [1000, 1002]
    b1_summary["exit_code"] = 0
    b1 = write_raw(tmp_path / "b1.json", b1_summary)
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0), str(b1),
                             "--out", str(out)])
    assert code == 2
    assert "disagree on seed_policy" in capsys.readouterr().err
    assert not out.exists()


def test_merge_refuses_a_foreign_schema(tmp_path, capsys):
    b0 = write_summary(tmp_path / "b0.json", "B0")
    foreign = write_raw(tmp_path / "foreign.json",
                        {"schema": TOOL_MODULE.ARMS_SUMMARY_SCHEMA})
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0), str(foreign),
                             "--out", str(out)])
    assert code == 2
    assert "per-arm runs only" in capsys.readouterr().err
    assert not out.exists()


def test_merge_refuses_a_non_dev_episode(tmp_path, capsys):
    b0_summary = summary_for("B0")
    b0_summary["episodes"][0]["seed"] = 3
    b0 = write_raw(tmp_path / "b0.json", b0_summary)
    b1 = write_summary(tmp_path / "b1.json", "B1")
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0), str(b1),
                             "--out", str(out)])
    assert code == 2
    assert "corpus seed" in capsys.readouterr().err
    assert not out.exists()


def test_merge_refuses_an_episode_of_another_arm(tmp_path, capsys):
    b0_summary = summary_for("B0")
    b0_summary["episodes"][0]["arm"] = "B1"
    b0 = write_raw(tmp_path / "b0.json", b0_summary)
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0), "--out", str(out)])
    assert code == 2
    assert "!= checkpoint arm" in capsys.readouterr().err
    assert not out.exists()


def test_merge_refuses_being_combined_with_an_engine(tmp_path, capsys):
    b0 = write_summary(tmp_path / "b0.json", "B0")
    out = tmp_path / "eval_arms.json"
    code = TOOL_MODULE.main(["--merge-summaries", str(b0),
                             "--engine", "e", "--out", str(out)])
    assert code == 2
    assert "cannot be combined" in capsys.readouterr().err
    assert not out.exists()


# ---------------------------------------------------------------------------
# CLI: refusal happens before any engine could start
# ---------------------------------------------------------------------------
def test_main_refuses_confirm_seed_before_the_engine(tmp_path, capsys):
    out = tmp_path / "eval.json"
    code = TOOL_MODULE.main([
        "--engine", str(tmp_path / "no-such-engine"),
        "--data-dir", str(tmp_path / "no-such-data"),
        "--checkpoint", str(tmp_path / "no-such-checkpoint.pt"),
        "--seeds", "1000,60000", "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 2
    assert "refused" in captured.err and "confirm split" in captured.err
    assert not out.exists()


def test_main_refuses_corpus_seed_before_the_engine(tmp_path, capsys):
    out = tmp_path / "eval.json"
    code = TOOL_MODULE.main([
        "--engine", str(tmp_path / "no-such-engine"),
        "--data-dir", str(tmp_path / "no-such-data"),
        "--checkpoint", str(tmp_path / "no-such-checkpoint.pt"),
        "--seeds", "1000,7", "--out", str(out)])
    assert code == 2
    assert "corpus seed" in capsys.readouterr().err
    assert not out.exists()


def test_main_refuses_a_missing_checkpoint(tmp_path, capsys):
    out = tmp_path / "eval.json"
    code = TOOL_MODULE.main([
        "--engine", str(TOOL),
        "--data-dir", str(tmp_path),
        "--checkpoint", str(tmp_path / "missing.pt"),
        "--seeds", "1000", "--out", str(out)])
    assert code == 2
    assert "checkpoint does not exist" in capsys.readouterr().err
    assert not out.exists()


def test_main_refuses_a_missing_engine(good_checkpoint, tmp_path, capsys):
    out = tmp_path / "eval.json"
    code = TOOL_MODULE.main([
        "--engine", str(tmp_path / "no-such-engine"),
        "--data-dir", str(tmp_path),
        "--checkpoint", str(good_checkpoint),
        "--seeds", "1000", "--out", str(out)])
    assert code == 2
    assert "engine binary does not exist" in capsys.readouterr().err
    assert not out.exists()


def test_main_refuses_a_missing_data_dir(good_checkpoint, tmp_path, capsys):
    out = tmp_path / "eval.json"
    code = TOOL_MODULE.main([
        "--engine", str(TOOL),
        "--data-dir", str(tmp_path / "no-such-data"),
        "--checkpoint", str(good_checkpoint),
        "--seeds", "1000", "--out", str(out)])
    assert code == 2
    assert "data dir does not exist" in capsys.readouterr().err
    assert not out.exists()


def test_parser_defaults_are_the_s1n_ruler():
    args = TOOL_MODULE.build_parser().parse_args([
        "--engine", "e", "--data-dir", "d", "--checkpoint", "c", "--out", "o"])
    assert args.seeds == "1000,1001"
    assert args.stage == 0
    assert args.difficulty == "normal"
    assert args.max_frames == 19887
    assert args.stop_on_death is False
    assert args.obs_window == "consecutive"
    assert args.device == "cpu"
    assert args.merge_summaries is None


def test_parser_accepts_merge_mode_without_an_engine():
    args = TOOL_MODULE.build_parser().parse_args(
        ["--merge-summaries", "a.json", "b.json", "--out", "o"])
    assert args.merge_summaries == ["a.json", "b.json"]
    assert args.engine is None
    assert args.checkpoint is None
    assert args.data_dir is None


def test_main_refuses_a_missing_engine_flag(good_checkpoint, tmp_path, capsys):
    out = tmp_path / "eval.json"
    code = TOOL_MODULE.main(["--data-dir", str(tmp_path),
                             "--checkpoint", str(good_checkpoint),
                             "--seeds", "1000", "--out", str(out)])
    assert code == 2
    assert "--engine is required" in capsys.readouterr().err
    assert not out.exists()


def test_main_refuses_a_missing_checkpoint_flag(tmp_path, capsys):
    out = tmp_path / "eval.json"
    code = TOOL_MODULE.main(["--engine", str(TOOL), "--data-dir", str(tmp_path),
                             "--seeds", "1000", "--out", str(out)])
    assert code == 2
    assert "--checkpoint is required" in capsys.readouterr().err
    assert not out.exists()
