"""v4.1.0 WP05.2 -- the DAgger shard label-adaptation package.

A WP05.0 DAgger shard (``v410-dagger-shard/1``) stores, per decision, the raw
teacher label plus the student/teacher/executed/injected record, and it
deliberately leaves ``survival_status`` deferred.  This package is the adapter
that turns those rows into calibrated ``labels_v410`` rows; it never trains,
never collects and never launches the game.

The implementation lives in :mod:`touhou_rl.v410.dagger.labels`.  A converted
row is **not** a D1 work-row: a DAgger row has no D1 ``model_match`` channel, so
every row is tagged ``d1_work_row=False`` and keeps the raw teacher fields
verbatim next to the calibrated ones.  The calibrated survival channel is
derived with WP02.4's rule through
:func:`touhou_rl.v410.teacher_calibration.classify_plan`.

The public names are re-exported lazily (PEP 562) so that
``python -m touhou_rl.v410.dagger.labels`` runs without importing this module
twice.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "AUDIT_SCHEMA",
    "LABELS_FILE",
    "LABELS_SCHEMA",
    "RAW_LABEL_SCHEMA",
    "SHARD_SCHEMA",
    "SUMMARY_FILE",
    "SUMMARY_SCHEMA",
    "DaggerLabelError",
    "convert_dagger_row",
    "convert_shard",
]

_LAZY_NAMES = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name not in _LAZY_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from touhou_rl.v410.dagger import labels as _labels

    value = getattr(_labels, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_NAMES)
