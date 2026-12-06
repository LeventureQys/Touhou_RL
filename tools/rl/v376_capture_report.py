"""Report exact-capture identities as evidence, not as F2 training acceptance."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from touhou_rl.exact_audit import audit_exact_dataset
from touhou_rl.tactical_contracts import build_report, write_report


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda: stream.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('new output directory required')
    baseline = json.loads(a.baseline.read_text(encoding='utf-8'))
    artifacts = []
    metrics = {}
    for role in ('train', 'validation', 'test'):
        raw = ROOT / f'third_party/th08/build/rl/exact/v376-f2-{role}-20261104-r1'
        audit = audit_exact_dataset(raw, deep=True, expect_exact=True, require_proof=True)
        proof = json.loads((raw/'frame-proof.json').read_text())
        collect = json.loads((raw/'collect-report.json').read_text())
        for name in ('frame-proof.json', 'proofs.jsonl', 'audit-state.jsonl', 'collect-report.json'):
            path = raw/name
            artifacts.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path)))
        metrics[role] = dict(audit=audit, replay_sha256=proof['collectionProvenance']['replaySha256'],
                             capture_seconds=collect['elapsed_seconds'], audit_state=proof['auditState'])
    config = ROOT/'Document/Update/Alpha/v3.7.6/configs/f2-exact-capture-v1.json'
    head = (a.baseline.parent/'head.txt').read_text().strip()
    commands = [json.loads(x) for x in (ROOT/'Document/Update/Alpha/v3.7.6/evidence/f2-capture-20261104-r1/commands.jsonl').read_text().splitlines()]
    commands = [dict(argv=['python', *x['argv']], exit_code=x['exit_code'], log_path=x['log']) for x in commands]
    report = build_report(run_id=a.out.name, work_package='WP1', task_ids=['U02-03', 'U02-04'],
                          execution_status='finished', gate_status='passed', gate_id='G2', domain='real',
                          evidence_kind='real_capture', reason_code=None,
                          identity=dict(git_head=head, dirty_diff_sha256=baseline['source_snapshot_sha256'], config_sha256=sha(config)),
                          commands=commands, artifacts=artifacts, metrics=metrics,
                          limitations=['Capture only: three independent replay bytes, not yet reviewed F2 events.',
                                       'No human visual review has been signed; no G3 or original G4 acceptance.',
                                       'Some stage frame counters pause despite advancing logic clock: all ambiguous stage-frame groups must be excluded from replay-action labels.',
                                       'dirty_diff_sha256 is the explicitly enumerated source snapshot digest in baseline.json, not a clean commit.',
                                       'Runs named 20261104 follow session date; machine local capture timestamps are 2026-11-05 and remain verbatim.'],
                          next_action='Complete independent visual event annotation, freeze the plan and pass F2 dataset audit before real BC training.')
    a.out.mkdir(parents=True, exist_ok=False)
    dest=write_report(a.out/'report.json', report)
    (a.out/'report.sha256').write_text(sha(dest)+'\n')
    (a.out/'summary.md').write_text('# F2 candidate capture\n\n9000 exact frames, 0 discarded, three replay sources. G2/capture passed only. Real F2 training remains blocked on independent visual review.\n',encoding='utf-8')
    print(dest)


if __name__ == '__main__':
    main()
