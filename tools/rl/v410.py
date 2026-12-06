#!/usr/bin/env python3
"""v4.1.0 thin CLI: preflight / status / check / verify-release.

It dispatches to :mod:`touhou_rl.v410.evidence`; it does not train, collect,
launch the game or read sealed assets.  Exit codes follow the v4.1.0 spec:

* 0 requested check actually passed
* 2 argument / protocol error
* 3 evidence or dependency not satisfied
* 4 environment / external resource missing
* 5 run timed out or failed
* 6 budget insufficient
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v410 import evidence as ev  # noqa: E402
from touhou_rl.v410 import wp01 as wp01_evidence  # noqa: E402


def _emit(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False))


def cmd_preflight(args: argparse.Namespace) -> int:
    config = Path(args.config)
    out_dir = Path(args.out)
    payload = ev.run_preflight(config, out_dir, REPO_ROOT)
    _emit(payload)
    return ev.preflight_exit_code(payload)


def cmd_status(args: argparse.Namespace) -> int:
    state_path = Path(args.state)
    try:
        payload = ev.status_payload(state_path)
    except ev.EvidenceError as exc:
        _emit({"schema": "v410-status/1", "status": "failed", "exit_code": ev.EXIT_EVIDENCE, "error": str(exc)})
        return ev.EXIT_EVIDENCE
    _emit(payload)
    return ev.EXIT_OK


def cmd_check(args: argparse.Namespace) -> int:
    if args.wp == "WP01":
        result = wp01_evidence.check_wp01(Path(args.evidence), strict=True)
        _emit(result)
        return int(result["exit_code"])
    if args.wp != "WP00":
        _emit(
            {
                "schema": "v410-check/1",
                "wp": args.wp,
                "status": "failed",
                "exit_code": ev.EXIT_EVIDENCE,
                "message": f"check --wp {args.wp}: not implemented in WP00; dependency not satisfied",
            }
        )
        return ev.EXIT_EVIDENCE
    result = ev.check_wp00(Path(args.evidence), repo_root=REPO_ROOT)
    _emit(result)
    return int(result["exit_code"])


def cmd_verify_release(args: argparse.Namespace) -> int:
    _emit(
        {
            "schema": "v410-release/1",
            "scope": args.scope,
            "status": "failed",
            "exit_code": ev.EXIT_EVIDENCE,
            "message": "verify-release: not implemented; WP00 only establishes the state/evidence entry point",
        }
    )
    return ev.EXIT_EVIDENCE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    preflight = sub.add_parser("preflight", help="probe the machine without launching the game")
    preflight.add_argument("--config", default="configs/v410/local.json")
    preflight.add_argument("--out", default="Document/Update/Alpha/v4.1.0/evidence/WP00")
    preflight.set_defaults(func=cmd_preflight)

    status = sub.add_parser("status", help="read and validate state.json")
    status.add_argument("--state", default="Document/Update/Alpha/v4.1.0/state.json")
    status.set_defaults(func=cmd_status)

    check = sub.add_parser("check", help="validate WP evidence")
    check.add_argument("--wp", required=True)
    check.add_argument("--evidence", required=True)
    check.set_defaults(func=cmd_check)

    release = sub.add_parser("verify-release", help="validate a release scope")
    release.add_argument("--state", default="Document/Update/Alpha/v4.1.0/state.json")
    release.add_argument("--scope", default="project")
    release.set_defaults(func=cmd_verify_release)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
