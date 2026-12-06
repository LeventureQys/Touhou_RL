#!/usr/bin/env python3
"""v5.2.0 XLADDER-001 step 2: assert the six frozen checkpoints are bit-identical.

The registry values are *read from the frozen evidence files*, never hardcoded:

* ``T`` = ``.tmp_v440_term/term_seed{0,1,2}.pt``: sha256 registered in
  ``Document/Update/Alpha/v4.4.0/evidence/TERM/RUN.md`` §12 (the ``checkpoint``
  table), parsed out of the markdown;
* ``S`` = ``.tmp_v450_cf/ckpt/seed{0,1,2}/round2.pt``: sha256 registered in
  ``Document/Update/Alpha/v4.5.0/evidence/CF/train_index.json`` under
  ``runs.seed{k}_round2.ckpt.sha256``.

Two prefixes were frozen in the v5.2.0 task text for ``S``
(``4abee069… / a93746bb… / c69960fc…``); they are asserted as well, as a
literal cross-check on the registry read.

Exit 0 iff all six match; 2 otherwise (S-ckpt: stop, never substitute).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
WORK = REPO / ".tmp_v520_x"

T_RUN_MD = REPO / "Document/Update/Alpha/v4.4.0/evidence/TERM/RUN.md"
S_INDEX = REPO / "Document/Update/Alpha/v4.5.0/evidence/CF/train_index.json"

# the two prefixes written into the v5.2.0 task text (fact-check only)
FROZEN_PREFIXES = {
    "S": ["4abee069", "a93746bb", "c69960fc"],
    "T": ["45915385", "5ddace76", "dd2b54c5"],
}


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_t_registry() -> dict[str, dict]:
    """Pull ``term_seed{k}.pt -> sha256`` out of the v4.4.0 RUN.md table."""

    text = T_RUN_MD.read_text(encoding="utf-8")
    out: dict[str, dict] = {}
    pattern = re.compile(r"^\|\s*`[^`]*?(term_seed(\d)\.pt)`\s*\|\s*`([0-9a-f]{64})`\s*\|")
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            name, index, sha = match.group(1), match.group(2), match.group(3)
            out[name] = {"sha256": sha, "line": line.strip(), "seed": int(index)}
    return out


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    t_reg = parse_t_registry()
    s_reg = json.loads(S_INDEX.read_text(encoding="utf-8"))["runs"]

    rows: list[dict] = []
    for kind, seeds, path_of, reg_of in (
        ("T", (0, 1, 2),
         lambda k: REPO / ".tmp_v440_term" / f"term_seed{k}.pt",
         lambda k: ({"sha256": t_reg[f"term_seed{k}.pt"]["sha256"],
                     "source": "Document/Update/Alpha/v4.4.0/evidence/TERM/RUN.md §12",
                     "line": t_reg[f"term_seed{k}.pt"]["line"]}
                    if f"term_seed{k}.pt" in t_reg else
                    {"sha256": None, "source": "MISSING", "line": None})),
        ("S", (0, 1, 2),
         lambda k: REPO / ".tmp_v450_cf" / "ckpt" / f"seed{k}" / "round2.pt",
         lambda k: {"sha256": s_reg[f"seed{k}_round2"]["ckpt"]["sha256"],
                    "source": ("Document/Update/Alpha/v4.5.0/evidence/CF/"
                               "train_index.json runs.seed%d_round2.ckpt.sha256" % k),
                    "line": None}),
    ):
        for k in seeds:
            path = path_of(k)
            reg = reg_of(k)
            row: dict = {"arm": kind, "seed": k, "path": str(path),
                         "registry_sha256": reg["sha256"],
                         "registry_source": reg["source"],
                         "registry_line": reg["line"]}
            if not path.is_file():
                row.update({"exists": False, "actual_sha256": None, "match": False,
                            "bytes": None})
                rows.append(row)
                continue
            actual = sha256_file(path)
            row.update({"exists": True, "actual_sha256": actual,
                        "bytes": path.stat().st_size,
                        "match": bool(reg["sha256"]) and actual == reg["sha256"],
                        "frozen_prefix_in_task": FROZEN_PREFIXES[kind][k],
                        "frozen_prefix_matches": actual.startswith(
                            FROZEN_PREFIXES[kind][k])})
            rows.append(row)

    all_match = bool(all(row["match"] for row in rows))
    payload = {
        "schema": "v520-xckpt-assertions/1",
        "producer": ".tmp_v520_x/py/ckpt_assert.py",
        "prereg": "Document/Update/Alpha/v5.2.0/PREREGISTRATION_XLADDER_001.md §3 S-ckpt",
        "created_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rule": ("any checkpoint missing or differing from the registered sha256 "
                 "stops the round; no substitute checkpoint may be used"),
        "registry_files": {"T": str(T_RUN_MD.relative_to(REPO)),
                           "S": str(S_INDEX.relative_to(REPO))},
        "t_registry_entries_found": sorted(t_reg),
        "rows": rows,
        "all_match": all_match,
        "verdict": ("PASS: 6/6 checkpoints match their registered sha256"
                    if all_match else
                    "FAIL: at least one checkpoint does not match the registry"),
    }
    out = WORK / "ckpt_assertions.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    for row in rows:
        print(f"{row['arm']} seed{row['seed']}: {row.get('actual_sha256')} "
              f"reg={row['registry_sha256']} match={row['match']} "
              f"prefix_ok={row.get('frozen_prefix_matches')}")
    print(f"all_match={all_match} -> {out}")
    return 0 if all_match else 2


if __name__ == "__main__":
    sys.exit(main())
