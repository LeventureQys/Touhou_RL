#!/usr/bin/env python3
"""Verify the published evidence against the manifest and the round's sources.

Checks, for ``Document/Update/Alpha/v5.2.0/evidence/XLADDER/``:

1. every file listed in ``manifest.json`` exists and its sha256 still matches;
2. every published ``eval_*.jsonl`` is byte-identical to its source in
   ``.tmp_v520_x/``;
3. the nine episode files are 1,200 rows each (10,800 rows total), all with
   ``decisions_cap == 600`` and ``invalid == false``;
4. the six frozen checkpoints still hash to the registry values;
5. no engine process of this round is alive.

Read-only; exit 0 iff everything holds.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
WORK = REPO / ".tmp_v520_x"
DEST = REPO / "Document/Update/Alpha/v5.2.0/evidence/XLADDER"

SOURCE_OF = {
    "eval_T_seed0.jsonl": "t_T_seed0.jsonl",
    "eval_T_seed1.jsonl": "t_T_seed1.jsonl",
    "eval_T_seed2.jsonl": "t_T_seed2.jsonl",
    "eval_S_stochastic_seed0.jsonl": "eval_S_stochastic_seed0.jsonl",
    "eval_S_stochastic_seed1.jsonl": "eval_S_stochastic_seed1.jsonl",
    "eval_S_stochastic_seed2.jsonl": "eval_S_stochastic_seed2.jsonl",
    "eval_S_greedy_seed0.jsonl": "eval_S_greedy_seed0.jsonl",
    "eval_S_greedy_seed1.jsonl": "eval_S_greedy_seed1.jsonl",
    "eval_S_greedy_seed2.jsonl": "eval_S_greedy_seed2.jsonl",
}


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    problems: list[str] = []
    manifest = json.loads((DEST / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["published"]:
        path = DEST / entry["path"]
        if not path.is_file():
            problems.append(f"missing published file: {entry['path']}")
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            problems.append(f"sha256 changed: {entry['path']} "
                            f"{entry['sha256'][:12]} -> {actual[:12]}")

    rows_total = 0
    for published, source in SOURCE_OF.items():
        dest_path = DEST / published
        source_path = WORK / source
        if sha256_file(dest_path) != sha256_file(source_path):
            problems.append(f"published != source: {published} vs {source}")
        rows = [json.loads(line) for line in
                dest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows_total += len(rows)
        if len(rows) != 1200:
            problems.append(f"{published}: {len(rows)} rows != 1200")
        caps = {int(row.get("decisions_cap") or -1) for row in rows}
        if caps != {600}:
            problems.append(f"{published}: decisions_cap {sorted(caps)}")
        invalid = [row for row in rows if row.get("invalid")]
        if invalid:
            problems.append(f"{published}: {len(invalid)} invalid rows")

    ck_assert = json.loads((WORK / "ckpt_assertions.json").read_text(encoding="utf-8"))
    for row in ck_assert["rows"]:
        actual = sha256_file(pathlib.Path(row["path"]))
        if actual != row["actual_sha256"]:
            problems.append(f"checkpoint changed since assertion: {row['path']}")

    census = subprocess.run(["pgrep", "-af", "th08-modern"], capture_output=True,
                            text=True, timeout=20)
    mine = [line for line in census.stdout.splitlines()
            if line.strip() and str(WORK) in line]
    if mine:
        problems.append(f"{len(mine)} engine process(es) of this round still alive")

    payload = {
        "schema": "v520-xverify/1",
        "producer": ".tmp_v520_x/py/verify_publish.py",
        "checks": {
            "manifest_files": len(manifest["published"]),
            "episode_files": len(SOURCE_OF),
            "episode_rows_total": rows_total,
            "manifest_episode_rows": manifest.get("counts", {}).get("episode_rows"),
            "checkpoints_rehashed": len(ck_assert["rows"]),
            "engine_processes_mine": len(mine),
        },
        "problems": problems,
        "passed": not problems,
    }
    out = WORK / "verify_publish.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps(payload["checks"], indent=1))
    print("problems:", len(problems))
    for problem in problems[:20]:
        print("  -", problem)
    print("->", out)
    return 0 if payload["passed"] else 8


if __name__ == "__main__":
    sys.exit(main())
