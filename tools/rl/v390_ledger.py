"""Append-only budget ledger CLI for the v3.9.0 execution contract.

    python tools/rl/v390_ledger.py append --stage E0 --substage A1 --kind audit \
        --command "..." --wall-s 12.5 --gpu-s 0 --decisions 0 --logic-frames 0 \
        --sgd-samples 0 --disk-bytes 0 --note "..."
    python tools/rl/v390_ledger.py report
    python tools/rl/v390_ledger.py verify

``append`` derives ``seq`` from the file (last line + 1, or 1 for a new file); it
is deliberately impossible to pass ``seq`` by hand.  ``report`` is read-only.
``verify`` recomputes the schema and the ``seq`` continuity of every line and
prints the offending line numbers.

Exit codes: 0 ok, 2 schema/sequence problem, 1 unexpected error.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.v390 import budget  # noqa: E402

DEFAULT_LEDGER = ROOT / "Document/Update/Alpha/v3.9.0/budget-ledger.jsonl"


def _ledger_path() -> Path:
    """Read at call time so tests can point the CLI at a temporary ledger."""
    return Path(DEFAULT_LEDGER)


def _next_seq(path: Path) -> int:
    if not path.exists():
        return 1
    entries = budget.read(path)
    return entries[-1].seq + 1 if entries else 1


def _format_number(value) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.2f}"


def _cmd_append(args) -> int:
    path = _ledger_path()
    entry = budget.LedgerEntry(
        seq=_next_seq(path),
        stage=args.stage,
        substage=args.substage,
        kind=args.kind,
        command=args.command,
        run_id=args.run_id,
        started_at=args.started_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        wall_s=args.wall_s,
        gpu_s=args.gpu_s,
        decisions=args.decisions,
        logic_frames=args.logic_frames,
        sgd_samples=args.sgd_samples,
        disk_bytes=args.disk_bytes,
        note=args.note,
    )
    budget.append(path, entry)
    print(f"[ledger] appended seq={entry.seq} kind={entry.kind} stage={entry.stage} to {path}")
    return 0


def _cmd_report(args) -> int:
    path = _ledger_path()
    if not path.is_file():
        print(f"[ledger] not found: {path}", file=sys.stderr)
        return 2
    entries = budget.read(path)
    summary = budget.summarise(entries)
    print(f"[ledger] report {path}")
    print(f"  entries={summary['entries']} schema={summary['schema']} t0={summary['t0']}")
    print(f"  {'metric':<12} {'total':>16} {'used':>16} {'remaining':>16} {'fraction':>12}")
    for name in budget.TOTALS:
        print(
            f"  {name:<12} {_format_number(summary['totals'][name]):>16} "
            f"{_format_number(summary['used'][name]):>16} "
            f"{_format_number(summary['remaining'][name]):>16} "
            f"{summary['fraction'][name]:>12.6f}"
        )
    for label, table in (("stage", summary["by_stage"]), ("kind", summary["by_kind"])):
        print(f"  by {label}:")
        for key in sorted(table):
            bucket = table[key]
            print(
                f"    {key:<12} entries={bucket['entries']} wall_s={_format_number(bucket['wall_s'])} "
                f"gpu_s={_format_number(bucket['gpu_s'])} decisions={_format_number(bucket['decisions'])} "
                f"logic_frames={_format_number(bucket['logic_frames'])} "
                f"sgd_samples={_format_number(bucket['sgd_samples'])} "
                f"disk_bytes={_format_number(bucket['disk_bytes'])}"
            )
    print(f"  check: {json.dumps(budget.check(entries), ensure_ascii=False)}")
    return 0


def _cmd_verify(args) -> int:
    path = _ledger_path()
    if not path.is_file():
        print(f"[ledger] not found: {path}", file=sys.stderr)
        return 2
    problems: list[str] = []
    expected = 1
    count = 0
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            entry = budget.LedgerEntry.from_json(json.loads(raw))
        except json.JSONDecodeError as exc:
            problems.append(f"line {number}: not JSON ({exc})")
            continue
        except budget.LedgerError as exc:
            problems.append(f"line {number}: {exc}")
            continue
        count += 1
        if entry.seq != expected:
            problems.append(f"line {number}: seq {entry.seq} != expected {expected}")
        expected = entry.seq + 1
    if problems:
        for problem in problems:
            print(f"[ledger] {problem}", file=sys.stderr)
        return 2
    last = count if count else 0
    print(f"[ledger] ok: {count} entries, seq 1..{last} in {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v390-ledger", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    append = commands.add_parser("append", help="append one expenditure line")
    append.add_argument("--stage", required=True, help='e.g. "E0"')
    append.add_argument("--substage", default="", help='e.g. "A1" (may be empty)')
    append.add_argument("--kind", required=True, choices=list(budget.ENTRY_KINDS))
    append.add_argument("--command", default="", help="command or activity this line accounts for")
    append.add_argument("--run-id", default="", help="run identifier (may be empty)")
    append.add_argument("--started-at", default="", help="ISO8601 with timezone (default: now)")
    append.add_argument("--wall-s", type=float, default=0.0)
    append.add_argument("--gpu-s", type=float, default=0.0)
    append.add_argument("--decisions", type=int, default=0)
    append.add_argument("--logic-frames", type=int, default=0)
    append.add_argument("--sgd-samples", type=int, default=0)
    append.add_argument("--disk-bytes", type=int, default=0)
    append.add_argument("--note", default="")
    append.set_defaults(handler=_cmd_append)

    report = commands.add_parser("report", help="print totals, used, remaining, fractions")
    report.set_defaults(handler=_cmd_report)

    verify = commands.add_parser("verify", help="recheck schema and seq continuity")
    verify.set_defaults(handler=_cmd_verify)

    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except budget.LedgerError as exc:
        print(f"[ledger] {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"[ledger] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
