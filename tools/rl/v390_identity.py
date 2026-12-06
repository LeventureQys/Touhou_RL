"""Freeze and check the v3.9.0 execution-contract identity (``e0-protocol.json``).

    python tools/rl/v390_identity.py freeze --out Document/Update/Alpha/v3.9.0/e0-protocol.json
    python tools/rl/v390_identity.py verify
    python tools/rl/v390_identity.py fill --field task.stage --value 1 --evidence <path>
    python tools/rl/v390_identity.py show

``freeze`` writes the four trees below (task/data/metrics/stop) plus git,
submodule, source, binary, asset and address identity.  It never overwrites: a
second ``freeze`` exits 2.  ``verify`` prints one line per check
(``name ok=True/False detail=...``) and then the ``hard``/``soft``/``unverified``
lists; ``fill`` is the only way to replace an ``"unverified"`` sentinel and it
records the evidence hash.

Exit codes: 0 verified (soft drift is printed but tolerated), 2 hard identity
failure or refused command, 3 fields still unverified, 1 unexpected error.

The four trees are frozen values of the batch; ``task.stage`` and
``task.actuation`` stay ``"unverified"`` until the A2 probe measures them on the
real machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.v390 import identity  # noqa: E402

DEFAULT_PROTOCOL = "Document/Update/Alpha/v3.9.0/e0-protocol.json"

TASK = {
    "game": "TH08",
    "build": "build_fence",
    "difficulty": "normal",
    "team": 0,
    "stage": "unverified",          # A2 probe measures it, then fill
    "period_frames": 2,
    "action_space": {
        "flat_actions": 72,
        "dims": [9, 2, 2, 2],
        "dim_names": ["move", "shoot", "focus", "bomb"],
        "encode": "flat = move*8 + shoot*4 + focus*2 + bomb",
        "moves": ["idle", "N", "NE", "E", "SE", "S", "SW", "W", "NW"],
        "buttons": {"shoot": 1, "bomb": 2, "focus": 4, "up": 16, "down": 32,
                    "left": 64, "right": 128, "menu": 8, "skip": 256},
        "v380_env_default": {"shoot": 1, "bomb": 0, "effective_actions": 18},
        "note": "v380 FenceStepEnv.env_action defaults to shoot=1/bomb=0, so 18 effective actions; full space is 72",
    },
    "actuation": "unverified",      # A2 probe measures it, then fill
    "fire": "always_on_during_dodge",
    "bomb": "finite_inventory",
    "entry_full_run": {"practice_stage": None},
    "entry_local_event": {"practice_stage": 0},
}

DATA = {
    "dev": "unverified",            # A4 audit fills the list (possibly empty)
    "dev_status": "unverified",     # A4 audit fills "reusable" | "recollect_required"
    "confirm": [],
    "confirm_status": "not_created",
    "forbidden": [
        {"name": "v376-sealed-test-events",
         "reason": "用户明确禁止打开旧 sealed test 的像素/标签/缓存",
         "path": "third_party/th08/build/rl/f2/v376-dataset-20261105-r4 (test split)"},
        {"name": "v376-sealed-test-replay",
         "reason": "同上",
         "path": "Th8_ud2558.rpy"},
    ],
}

METRICS = {
    "primary": {"name": "no_death_completion_rate", "unit": "episode",
                "definition": "episode 在决策预算内未发生死亡且未被判 abort"},
    "secondary": {"name": "deaths_per_10k_frames", "unit": "logical_frame",
                  "poisson": True},
    "diagnostic": ["return", "entropy", "policy_lag", "change_recall", "critic_ev"],
    "effect_size": {"metric": "no_death_completion_rate", "min_pp": 15.0,
                    "statistic": "B3_minus_B0", "interval": "bootstrap_95",
                    "test": "permutation", "preregistered": True},
    "forbidden_as_primary": ["imitation_accuracy", "change_recall", "loss",
                             "mean_survival_frames", "action_accuracy"],
}

STOP = {
    "conditions": [
        "budget.check() 非空（任一总量到顶）",
        "同一 SubStage 连续失败 3 次",
        "身份硬失败（v390_identity.py verify 退出码 2）",
        "forbidden 资产被打开",
        "用户要求停止",
        "环境不可用且 3 次重试仍不可用",
    ],
    "on_stop": "写结算记录 + 更新账本末行 + 报告用户；不得新建 run 绕过",
}


def _existing_protocol(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protocol", default=argparse.SUPPRESS,
                        help=f"protocol file (default: {DEFAULT_PROTOCOL})")


def _require_protocol(path: Path) -> bool:
    if path.is_file():
        return True
    print(f"[identity] protocol not found: {path}", file=sys.stderr)
    return False


def _cmd_freeze(args) -> int:
    out = Path(args.out) if args.out else Path(args.protocol)
    if out.exists():
        print(f"[identity] protocol already frozen: {out}", file=sys.stderr)
        return 2
    protocol = identity.freeze_protocol(
        ROOT, task=deepcopy(TASK), data=deepcopy(DATA), metrics=deepcopy(METRICS),
        stop=deepcopy(STOP), out=out,
    )
    recorded = protocol["identity"]
    environment = recorded["environment"]
    budget_block = protocol["budget"]
    verdict = protocol["verdict"]
    print(f"[identity] frozen {out}")
    print(f"[identity] keys={','.join(identity.PROTOCOL_KEYS)}")
    print(f"[identity] schema={protocol['schema']} t0={protocol['t0']} created_at={protocol['created_at']}")
    print(f"[identity] source_snapshot_sha256={recorded['source_snapshot_sha256']}")
    print(f"[identity] git.head={recorded['git']['head']} status_count={recorded['git']['status_count']}")
    for path, record in recorded["submodules"].items():
        print(f"[identity] submodule {path} sha={record['sha']} dirty={record['dirty']}")
    print(f"[identity] python={recorded['python']['version']} packages={sorted(recorded['packages'])}")
    print(f"[identity] cuda available={recorded['cuda']['available']} devices={len(recorded['cuda']['devices'])}")
    print(f"[identity] budget totals={budget_block['totals']} ledger={budget_block['ledger']}")
    print(f"[identity] environment exit_code={environment['exit_code']}")
    for name, record in environment["binaries"].items():
        print(f"[identity] binary {name} sha256={record['sha256']}")
    for name, record in environment["assets"].items():
        print(f"[identity] asset {name} bytes={record['bytes']} sha256={record['sha256']}")
    print(f"[identity] addresses sha256={environment['addresses']['sha256']}")
    print(
        f"[identity] verdict identity_verified={verdict['identity_verified']} "
        f"unverified={json.dumps(verdict['unverified_fields'], ensure_ascii=False)}"
    )
    if environment.get("exit_code", 0) != 0:
        print(
            f"[identity] WARNING: {identity.ENVIRONMENT_SCRIPT} exited {environment['exit_code']}; "
            f"unmeasured identity fields stay {identity.UNVERIFIED}",
            file=sys.stderr,
        )
        return 3
    return 0


def _cmd_verify(args) -> int:
    path = Path(args.protocol)
    if not _require_protocol(path):
        return 2
    protocol = identity.load_protocol(path)
    result = identity.verify(ROOT, protocol)
    for check in result["checks"]:
        print(f"{check['name']} ok={check['ok']} detail={check['detail']}")
    print(f"hard: {json.dumps(result['hard'], ensure_ascii=False)}")
    print(f"soft: {json.dumps(result['soft'], ensure_ascii=False)}")
    print(f"unverified: {json.dumps(result['unverified'], ensure_ascii=False)}")
    if result["hard"]:
        return 2
    if result["unverified"]:
        return 3
    return 0


def _cmd_fill(args) -> int:
    path = Path(args.protocol)
    if not _require_protocol(path):
        return 2
    try:
        value = json.loads(args.value)
    except json.JSONDecodeError as exc:
        print(f"[identity] --value is not JSON: {args.value!r} ({exc})", file=sys.stderr)
        return 2
    protocol = identity.fill_unverified(
        path, field=args.field, value=value, evidence=Path(args.evidence),
    )
    print(f"[identity] filled {args.field} = {json.dumps(value, ensure_ascii=False)}")
    print(
        f"[identity] fills={len(protocol.get('fills', []))} "
        f"unverified={json.dumps(identity.unverified_fields(protocol), ensure_ascii=False)}"
    )
    return 0


def _summary_value(value, limit: int = 120) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _cmd_show(args) -> int:
    path = Path(args.protocol)
    if not _require_protocol(path):
        return 2
    protocol = identity.load_protocol(path)
    task, data = protocol["task"], protocol["data"]
    metrics, stop = protocol["metrics"], protocol["stop"]
    print(f"protocol {path}")
    print(f"  schema={protocol['schema']} t0={protocol['t0']} created_at={protocol['created_at']}")
    print(
        f"  task    game={task.get('game')} build={task.get('build')} "
        f"difficulty={task.get('difficulty')} team={task.get('team')} "
        f"stage={task.get('stage')} actuation={task.get('actuation')} "
        f"period_frames={task.get('period_frames')}"
    )
    action_space = task.get("action_space")
    print(f"  action  {_summary_value(action_space)}")
    print(
        f"  data    dev={_summary_value(data.get('dev'))} dev_status={data.get('dev_status')} "
        f"confirm_status={data.get('confirm_status')} forbidden={len(data.get('forbidden') or [])}"
    )
    print(f"  metrics primary={_summary_value(metrics.get('primary'))}")
    print(f"          secondary={_summary_value(metrics.get('secondary'))}")
    print(f"          effect_size={_summary_value(metrics.get('effect_size'))}")
    print(f"  stop    {len(stop.get('conditions') or [])} conditions")
    budget = protocol["budget"]
    print(f"  budget  totals={budget['totals']} t0={budget['t0']} ledger={budget['ledger']}")
    verdict = protocol["verdict"]
    print(
        f"  verdict identity_verified={verdict.get('identity_verified')} "
        f"unverified={json.dumps(verdict.get('unverified_fields') or [], ensure_ascii=False)} "
        f"hard={_summary_value(verdict.get('hard') or [])} soft={_summary_value(verdict.get('soft') or [])}"
    )
    print(f"  fills   {len(protocol.get('fills') or [])}")
    for record in protocol.get("fills") or []:
        print(f"          {record.get('field')} = {_summary_value(record.get('value'), 60)} "
              f"evidence_sha256={str(record.get('evidence_sha256'))[:16]} at={record.get('at')}")
    print(f"  unverified {json.dumps(identity.unverified_fields(protocol), ensure_ascii=False)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v390-identity", description=__doc__)
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL,
                        help=f"protocol file (default: {DEFAULT_PROTOCOL})")
    commands = parser.add_subparsers(dest="command", required=True)

    freeze = commands.add_parser("freeze", help="write the protocol once")
    _existing_protocol(freeze)
    freeze.add_argument("--out", default="", help="output path (default: --protocol)")
    freeze.set_defaults(handler=_cmd_freeze)

    verify = commands.add_parser("verify", help="re-check the frozen identity")
    _existing_protocol(verify)
    verify.set_defaults(handler=_cmd_verify)

    fill = commands.add_parser("fill", help="replace one 'unverified' sentinel")
    _existing_protocol(fill)
    fill.add_argument("--field", required=True, help="dotted path, e.g. task.stage")
    fill.add_argument("--value", required=True, help="JSON literal")
    fill.add_argument("--evidence", required=True, help="evidence file the value is based on")
    fill.set_defaults(handler=_cmd_fill)

    show = commands.add_parser("show", help="human-readable protocol summary")
    _existing_protocol(show)
    show.set_defaults(handler=_cmd_show)

    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except identity.IdentityError as exc:
        print(f"[identity] {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"[identity] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
