#!/usr/bin/env python3
"""v4.4.0 TERM-001 pre-flight probe (read-only): environment + frozen baselines."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
RUNNER = REPO / "tools" / "rl" / "v432_fork_arm.py"


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    out: dict = {"python": sys.version, "python_exe": sys.executable}
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception as exc:                                     # noqa: BLE001
        out["torch"] = f"ERROR {type(exc).__name__}: {exc}"
    out["runner_sha256"] = sha(RUNNER)
    out["runner_bytes"] = RUNNER.stat().st_size
    const = REPO / "Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json"
    payload = json.loads(const.read_text(encoding="utf-8"))
    out["constants_keys"] = list(payload)
    out["constants_cells"] = len(payload.get("cells", []))
    out["constants_first_cell"] = payload["cells"][0]
    out["constants_deployable"] = payload.get("deployable")
    out["constants_note_keys"] = {k: payload[k] for k in payload
                                  if k not in ("cells",)}
    # frozen reference numbers quoted in the task
    for key in ("cfair", "constant", "oracle"):
        if key in payload:
            out[f"constants_{key}"] = payload[key]
    probe = subprocess.run(["pgrep", "-c", "th08-modern"], capture_output=True,
                           text=True)
    out["pgrep_th08_modern"] = probe.stdout.strip() or "0"
    print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
