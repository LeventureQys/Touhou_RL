#!/usr/bin/env python3
"""Dry run of the train-time array build on whatever rows exist so far.

Reads the first N rows of a partial label file and checks that
``v450_cf_label.rebuild_hazards`` -> ``v431_arm_a.build_features`` reproduces the
``features_sha256_k12`` the collector stored (the same check ``--mode train``
does, but before the whole file exists).
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    paths = sorted(ROOT.glob("labels/seed*/labels_round*.jsonl.partial"))
    if not paths:
        print("no partial rows yet")
        return 64
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "v830", REPO / "tools" / "rl" / "v830_bombpol.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
        if len(rows) >= limit:
            break
    feats, labels, info = mod.build_arrays(rows)
    print("rows", len(rows), "feats", feats.shape, "labels", labels.shape)
    print("info", json.dumps(info, sort_keys=True))
    print("OK: every stored features_sha256_k12 reproduced from the stored obs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
