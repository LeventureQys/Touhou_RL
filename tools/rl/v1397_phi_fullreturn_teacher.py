"""Collect full-ending option values aligned with the retained originalPhi."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

PHI = Path('.tmp_v1347_temporal_option_training_20261201/baseline.ts')
NATURAL = Path('.tmp_v1395_phi_training_reference_20261201')


def run(out, label, command):
    with (out / (label + '.log')).open('w') as log:
        process = subprocess.Popen([sys.executable, '-u'] + command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        save_json(out / (label + '_process.json'), {'pid': process.pid, 'command': [sys.executable, '-u'] + command})
        status = process.wait()
    save_json(out / (label + '_exit.json'), {'returncode': status})
    if status:
        raise RuntimeError(f'{label} failed; preserve and inspect its actual log')


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    deadline = time.monotonic() + 14400
    save_json(args.out / 'waiting_plan.json', {'natural': str(NATURAL), 'prior': str(PHI),
        'purpose': 'align fullreturn labels with originalPhi rather than the disqualified20/32 student; training roots only',
        'lead_grid_decisions': [4, 8, 16], 'initial_commit_frames': 8, 'no_final_allocation': True})
    while not (NATURAL / 'results.json').exists():
        if (NATURAL / 'execution_failure.json').exists():
            raise RuntimeError('real Phi training reference failed')
        if time.monotonic() > deadline:
            raise TimeoutError('actual complete Phi training episodes required')
        time.sleep(10)
    reference = json.loads((NATURAL / 'results.json').read_text())
    assert len(reference['episodes']) == 16
    assert all(r['checkpoint_sha256'] == sha256(PHI) and r['mode'] == 'student' for r in reference['episodes'])
    candidates = [r for r in sorted(reference['episodes'], key=lambda row: row['seed'])
        if not r['normal_cleared'] and 7 in r['visited_stages'] and r['seed'] < 36752 and r['end'] != 'frame_cap']
    assert candidates, 'no eligible true Phi training failure; collect additional gradient-only roots before continuing'
    selected = candidates[:args.count]
    save_json(args.out / 'plan.json', {'prior_checkpoint': str(PHI), 'prior_checkpoint_sha256': sha256(PHI),
        'selected_failed_gradient_roots': [r['seed'] for r in selected], 'selection': 'actual failures among first12 training roots only; last4 heldout roots never teacher gradients',
        'lead_grid_decisions': [4, 8, 16], 'keep_unrescuable_states': True,
        'labels': 'all37 actual fullNormal fates; identicalPhi continuation after initial8f', 'goal_complete': False})
    entries = []
    for row in selected:
        for lead in (4, 8, 16):
            folder = args.out / f"seed-{row['seed']}-lead-{lead}"
            audit = args.out / f"audit-{row['seed']}-lead-{lead}"
            label = f"seed-{row['seed']}-lead-{lead}"
            run(args.out, label + '_teacher', ['tools/rl/v1377_fullending_option_teacher.py', '--source', str(NATURAL / f"campaign-{row['seed']}"),
                '--checkpoint', str(PHI), '--out', str(folder), '--lead', str(lead), '--batch', '8'])
            run(args.out, label + '_audit', ['tools/rl/v1386_fullending_cohort_audit.py', '--source', str(folder), '--out', str(audit)])
            proof = json.loads((audit / 'verification.json').read_text())
            assert proof['all37_fullending_cases_audited'] and proof['same_greedy_source_suffix'] is not None
            assert not proof['same_greedy_source_suffix']['source_normal_cleared']
            entries.append({'seed': row['seed'], 'lead': lead, 'source': str(folder), 'audit': str(audit),
                'audit_sha256': sha256(audit / 'verification.json'), 'winning_options': proof['winning_options']})
            save_json(args.out / 'progress.json', {'completed_teacher_states': len(entries),
                'actual_fullending_cases': len(entries) * 37, 'states_with_corrective_wins': sum(bool(e['winning_options']) for e in entries)})
            if proof['winning_options']:
                break
    save_json(args.out / 'manifest.json', {'prior_checkpoint': str(PHI), 'prior_checkpoint_sha256': sha256(PHI),
        'natural': str(NATURAL), 'sources': entries, 'states': len(entries), 'all37_fates_per_state': True,
        'scope': 'true Phi failure fullEnding contrast, with actual original failure suffix verified; all tested all-failure states retained; no student performance or final qualification claim', 'goal_complete': False})
    print('Phi-aligned true fullending contrasts collected', len(entries), 'states', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=3)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
