"""v4.1.0 WP06.1 offline reward contract package.

The package freezes the event vocabulary, the seven-state streaming machine and
the per-frame label/split/seal contract used by the continuous pixel reward path.
It is deliberately **offline and fail-closed**:

* :mod:`touhou_rl.v410.reward.events` -- event types, visible vs engine anchors,
  delay/count conventions, one-to-one matching and Wilson bounds;
* :mod:`touhou_rl.v410.reward.state_machine` -- ALIVE/HIT_PENDING/RESPAWN/
  STAGE_TRANSITION/GAME_OVER/MENU/UNKNOWN with an explicit transition table;
* :mod:`touhou_rl.v410.reward.labels` -- per-frame label schema, trajectory/
  ancestor split isolation, one-shot confirmation seal and sample accounting.

:func:`build_contract` renders the machine-readable ``contract.json`` used by
``Document/Update/Alpha/v4.1.0/evidence/WP06``.  Nothing here launches the game,
collects data, trains a model or implements a detector; WP06.1 does not claim
G410-3.
"""

from __future__ import annotations

from typing import Any, Mapping

from . import events, labels, state_machine

__all__ = ["build_contract", "events", "labels", "state_machine"]

#: Schema of the rendered contract payload.
CONTRACT_SCHEMA = "v410-wp06-contract/1"

#: Human-readable contract version.
CONTRACT_VERSION = "wp06.1-contract/1"

#: Files this work package is allowed to create/modify.
WHITELIST: tuple[str, ...] = (
    "touhou_rl/v410/reward/__init__.py",
    "touhou_rl/v410/reward/events.py",
    "touhou_rl/v410/reward/state_machine.py",
    "touhou_rl/v410/reward/labels.py",
    "tests/test_v410_reward_events.py",
    "tests/test_v410_reward_state_machine.py",
    "Document/Update/Alpha/v4.1.0/evidence/WP06/CONTRACT.md",
    "Document/Update/Alpha/v4.1.0/evidence/WP06/contract.json",
    ".tmp_v410_wp06_contract/ (running directory, not committed)",
)

#: Test modules that exercise the contract.
TEST_FILES: tuple[str, ...] = (
    "tests/test_v410_reward_events.py",
    "tests/test_v410_reward_state_machine.py",
)

#: Acceptance commands frozen for this package.
COMMANDS: tuple[str, ...] = (
    "$env:PYTHONPATH='D:\\WorkShop\\Touhou_RL'",
    "python -m pytest -p no:cacheprovider --basetemp .tmp_v410_wp061_pytest -q "
    "tests/test_v410_reward_events.py tests/test_v410_reward_state_machine.py",
    "python -m compileall -q touhou_rl/v410/reward",
)

#: Things this work package explicitly does not claim.
NOT_CLAIMED: tuple[str, ...] = (
    "not G410-3 passed; no detector, no real continuous stream, no confirmation run",
    "no data collected, no training, no game/engine started in this work package",
    "no v400/v380/v390, tools/rl/v400_*, tests/test_v400_*, third_party, existing "
    "v410 files, tools/rl/v410*.py or existing tests/test_v410_* modified",
    "no state/journal/budget/assets or other WP evidence modified",
    "no commit/push, no deletion or overwrite of old files",
    "synthetic tests do not prove the pixel event detector can reach 99%; they only "
    "freeze the contract the detector will be scored against",
    "the W_hit/W_confirm defaults are placeholders, not measured gate constants",
    "no claim that the visible anchor is the old vgrad onset; independent annotation "
    "is still required before any anchor_version is frozen",
    "no claim that 400 events pass the 99%-confidence reading; n>=536 is required and "
    "550 is only a recommendation",
)

#: Known limits carried over from the WP06.0 audit.
LIMITATIONS: tuple[str, ...] = (
    "death observability via HUD alone caps at 342/530 (64.53%); last-life deaths "
    "need the pixel anchor",
    "the v4.0 stage-clear pixel onset leads the engine bit by ~112 frames; the old "
    "[edge, edge+10] window is retired for G410-3",
    "the v4.0 game-over static rule reports 89 frames late; the first-visible panel "
    "anchor is a separate detector problem",
    "the player locator T2a baseline is 11.59 px; local-window death detection needs "
    "a better pixel locator",
    "D1 frame_event_flags is a per-decision snapshot with death=0/bomb=0 in all "
    "469,216 rows and cannot be event truth",
    "menu truth has no engine bit; it needs input logs plus visible annotation",
    "confirmation data does not exist yet; the seal only defines how it must be "
    "frozen and opened once",
)


def build_contract(
    *,
    component_sha256: Mapping[str, str] | None = None,
    validation: Mapping[str, Any] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Render the machine-readable contract consumed by the evidence bundle.

    ``component_sha256`` and ``validation`` are supplied by the evidence build
    step (the package cannot hash itself at import time); everything else is
    derived from the frozen tables so the JSON cannot drift from the code.
    """

    payload: dict[str, Any] = {
        "schema": CONTRACT_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "work_package": "v4.1.0 WP06.1",
        "generated_at": generated_at,
        "status": "contract_frozen_detector_not_implemented",
        "scope": {
            "did": [
                "freeze 7 states, the explicit transition table and the visible vs "
                "engine anchor families",
                "freeze death/stage/game_over/menu latency definitions and the "
                "400/536/550 count conventions",
                "freeze the per-frame label schema, trajectory/ancestor split "
                "isolation and the one-shot confirmation seal",
                "implement a streaming state machine over per-frame pixel "
                "observations with resource attribution",
                "write synthetic contract tests (no engine, no data, no training)",
            ],
            "did_not": [
                "launch the game or any engine",
                "collect data or open the confirmation set",
                "train or tune any detector",
                "implement the pixel event detector (WP06.2/WP06.3)",
                "claim G410-3",
            ],
            "whitelist": list(WHITELIST),
        },
        "states": state_machine.state_machine_contract(),
        "events": events.events_contract(),
        "labels": labels.labels_contract(),
        "runtime_purity": {
            "rule": "the runtime path reads pixels and HUD pixels only",
            "engine_oracle": "EngineObservation is rejected unless "
            "allow_engine_oracle=True; it can annotate labels but never decide a "
            "transition or repair UNKNOWN",
            "forbidden_inputs": ["EVENTS", "STATE", "HUD", "PLAYER", "gameOverFlag",
                                 "stage_clear bit", "engine death bit"],
            "test": "scramble/delete the truth file; predictions must be identical",
        },
        "tests": {
            "files": list(TEST_FILES),
            "kind": "synthetic contract tests; no engine, no real frames",
            "commands": list(COMMANDS),
        },
        "commands": list(COMMANDS),
        "validation": dict(validation or {}),
        "not_claimed": list(NOT_CLAIMED),
        "limitations": list(LIMITATIONS),
        "next": {
            "id": "WP06.2",
            "objective": "full-resolution color HUD reader (template first, learned "
            "fallback) plus the player locator prerequisite for local-window events",
            "must_not": "train on confirmation data, reuse old G2 windows/thresholds "
            "as G410-3, or rescore with a different confidence convention",
        },
    }
    if component_sha256 is not None:
        payload["component_sha256"] = dict(component_sha256)
    return payload
