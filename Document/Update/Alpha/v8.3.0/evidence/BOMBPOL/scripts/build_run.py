#!/usr/bin/env python3
"""Assemble RUN.md from RUN.md.tmpl + the round's own JSON/TSV artifacts.

Every number that lands in RUN.md comes from a file this round wrote; nothing is
typed by hand.  Run after `--mode publish` (the file table lists the published
directory).  Read-only with respect to the evidence; it writes RUN.md only.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent


def load(name: str):
    path = ROOT / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def table_file(name: str) -> str:
    path = ROOT / name
    return path.read_text(encoding="utf-8").rstrip() if path.is_file() else \
        f"({name} missing)"


def commands() -> list[dict[str, str]]:
    path = ROOT / "commands.tsv"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:] if line.strip()]


def gate_rows() -> str:
    """The gate/step table, straight out of commands.tsv (all of them)."""
    wanted = {"preflight", "assert-start", "d3-fidelity", "selfcheck", "equiv",
              "merge", "train-s0", "train-s1", "train-s2", "train-summary",
              "smoke", "diagnostics", "audio-audit", "process-audit",
              "assert-final", "publish"}
    rows = []
    for row in commands():
        label = row["label"]
        if label.startswith("collect-") or label.startswith("eval-"):
            continue
        if label not in wanted:
            continue
        rows.append(f"| `{label}` | `{row['argv'][:96]}…` | **{row['exit']}** | "
                    f"{float(row['wall_s']):.2f} s |")
    collect = [row for row in commands() if row["label"].startswith("collect-")]
    collect_wall = sum(float(row["wall_s"]) for row in collect)
    collect_max = max((float(row["wall_s"]) for row in collect), default=0.0)
    rows.append(f"| `collect-*` (10 group runs, 9 in parallel) | "
                f"`v830_bombpol.py --mode collect --seed S --round R` | "
                f"**{','.join(sorted({row['exit'] for row in collect}))}** | "
                f"{collect_wall:.0f} s total, longest {collect_max:.0f} s |")
    evals = [row for row in commands() if row["label"].startswith("eval-")]
    eval_wall = sum(float(row["wall_s"]) for row in evals)
    eval_max = max((float(row["wall_s"]) for row in evals), default=0.0)
    rows.append(f"| `eval-*` (9 cells, 9 in parallel) | "
                f"`v830_bombpol.py --mode eval --decisions D --policy-seed S` | "
                f"**{','.join(sorted({row['exit'] for row in evals}))}** | "
                f"{eval_wall:.0f} s total, longest {eval_max:.0f} s |")
    out = ["| step | command | exit | wall |", "| --- | --- | --- | --- |"]
    return "\n".join(out + rows)


def file_rows() -> str:
    evid = ROOT.parent / "Document" / "Update" / "Alpha" / "v8.3.0" / "evidence" / "BOMBPOL"
    manifest = evid / "manifest.json"
    if not manifest.is_file():
        return "| (manifest missing) | - | - |"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    lines = ["| file | bytes | sha256 |", "| --- | --- | --- |"]
    for name, info in sorted(payload["files"].items()):
        lines.append(f"| `{name}` | {info['bytes']:,} | `{info['sha256'][:16]}…` |")
    return "\n".join(lines)


def main() -> int:
    template = (ROOT / "RUN.md.tmpl").read_text(encoding="utf-8")
    diag = load("diagnostics.json")
    assert_rec = load("ckpt_assertions.json")
    if diag is None:
        print("diagnostics.json missing: run --mode diagnostics first")
        return 64
    b300 = diag["budgets"]["300"]
    b600 = diag["budgets"]["600"]
    b900 = diag["budgets"]["900"]
    rate = {b: diag["budgets"][str(b)]["survived_fraction"] * 100.0
            for b in (300, 600, 900)}
    values = {
        "{engine_sha}": (assert_rec or {}).get("engine", {}).get("sha256", "?"),
        "{d300_full}": f"{b300['survived']:,}",
        "{d300_n}": f"{b300['episodes']:,}",
        "{d300_rate}": f"{rate[300]:.2f} %",
        "{d600_rate}": f"{rate[600]:.2f} %",
        "{d900_rate}": f"{rate[900]:.2f} %",
        "{p2_verdict}": ("**below** the 95 % bar" if rate[300] < 95.0
                         else "**at or above** the 95 % bar"),
        "{p2_gap}": f"{100.0 - rate[300]:.2f}",
    }
    text = template
    for key, value in values.items():
        text = text.replace(key, value)
    for name, file_name in (("labels", "tables_labels.md"),
                            ("train", "tables_train.md"),
                            ("eval", "tables_eval.md"),
                            ("bomb", "tables_bomb.md"),
                            ("refs", "tables_refs.md")):
        text = text.replace(f"<!--TABLES:{name}-->", table_file(file_name))
    text = text.replace("{gate_rows}", gate_rows())
    text = text.replace("{file_rows}", file_rows())
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "RUN.md"
    target.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size} bytes)")
    unresolved = [line for line in text.splitlines()
                  if "{" in line and "}" in line and line.count("{") == 1
                  and ("d300" in line or "p2_" in line or "engine_sha" in line)]
    if unresolved:
        print("WARNING: unresolved placeholders:", unresolved[:3])
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
