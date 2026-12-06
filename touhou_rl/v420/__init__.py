"""v4.2.0 observation/time/action contract, review and run entry points.

The package mirrors the v4.1.0 layout (one module per work package surface, a
thin ``tools/rl/v420.py`` front-end) and contains **no** training, collection or
engine-driving code in T01:

* :mod:`touhou_rl.v420.contracts` — the ``obs-v420-2f`` / ``action-v420-2f``
  constants, :class:`~touhou_rl.v420.contracts.SlotRecord` and the nine
  fail-closed validators.  Standard library only (no numpy, no torch), so the
  contract can be imported and unit-tested without the asset host.
* :mod:`touhou_rl.v420.replay_audit` — the offline half of ``audit-time``: it
  re-reads a legacy v4.1.0 four-frame shard and counts every place where the old
  data cannot satisfy the two-frame contract.  The online half is T02.
* :mod:`touhou_rl.v420.eval` — argv construction, dry-run, and the
  summarise/Wilson/gate layer for the reused ``tools/rl/v410_student_eval.py``
  ruler.  It builds a command line; it never re-implements evaluation.
* :mod:`touhou_rl.v420.counterfactual` — T03's module, fail-closed in T01.

Nothing here launches the game.  ``audit-time --execute`` and
``counterfactual --execute`` belong to T02/T03.
"""

from __future__ import annotations

__all__ = [
    "__version__",
    "package",
]

#: Version string of the package, not of the contract.  The contract version is
#: :data:`touhou_rl.v420.contracts.CONTRACT_VERSION`.
__version__ = "4.2.0"


def package() -> dict[str, str]:
    """Identify the package without importing the heavy submodules."""

    return {
        "package": "touhou_rl.v420",
        "version": __version__,
        "contract_module": "touhou_rl.v420.contracts",
        "cli": "tools/rl/v420.py",
    }
