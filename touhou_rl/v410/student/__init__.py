"""Student-side reading and diagnostics for the WP04.0 gate (v4.1.0).

This package is **diagnostics only**.  Nothing here trains the formal 20-epoch
four-arm model, collects data, launches the game or writes outside
``.tmp_v410_wp04/`` and the WP04 evidence directory.

* :mod:`touhou_rl.v410.student.s1_data` — the D410-S1 adapter: seed-checked
  shard inventory from the WP03 audit, calibrated label parsing, mem-mapped
  obs-v3 planes, the fixed 256-sample selection, the label variants and the
  input perturbations.
* :mod:`touhou_rl.v410.student.diagnostics` — the four short diagnostics
  (small-set fit, input sensitivity, offline determinism, label-signal audit),
  the 0.4-0.8 M-parameter spatial probe network and the CLI that writes
  ``evidence/WP04/diag.json``.

The probe network deliberately sits *below* the P3 target architecture: WP04.0
asks whether a small model can fit 256 clear-preference samples at all, not
whether the target architecture converges.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "4.1.0"
