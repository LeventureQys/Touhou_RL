"""v4.1.0 WP00 minimal state and evidence entry points.

This package deliberately contains only the takeover skeleton:

* :mod:`touhou_rl.v410.evidence` probes the machine environment without
  launching the game, reads/validates the execution state ledger, validates
  ``evidence/WP00/assets.json`` fail-closed and keeps release verification
  fail-closed until every hard gate is passed.

Nothing here trains, collects data, launches the game or opens sealed assets.
The command line front-end lives in ``tools/rl/v410.py``.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "4.1.0"
