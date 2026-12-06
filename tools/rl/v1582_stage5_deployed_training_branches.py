"""Measure the terminal policy's previously unmeasured first training proposals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1557_stage5_first_trigger_endings import paired_endings
from tools.rl.v1565_stage5_mixed_action_evaluation import physical_choice
from tools.rl.v1567_stage5_coverage_endings import check, start
from tools.rl.v1572_stage5_timing_contrasts import baseline
from tools.rl.v1576_stage5_terminal_policy_screen import find_first
from touhou_rl.training_arena.logic import sha256


def prepare(case, model, out):
    source, row, data = baseline(case)
    proposal, count = find_first(model, data)
    assert proposal == case['first_proposal'] and count == case['causal_checks']
    i, actual = proposal['source_index'], proposal['action']
    assert data['stage'][i-1] == data['stage'][i+4] == 5
    ref = int(data['action'][i])
    assert ref == proposal['baseline_action']
    options = [('hold8', ref), ('west8', physical_choice(2, ref)), ('north8', physical_choice(1, ref))]
    control = next((arm, action) for arm, action in options if action != actual)
    out.mkdir()
    return [(out / arm, row, data, i, arm, action, source)
        for arm, action in ((proposal['arm'], actual), control)]


def main(survey, fit, out):
    identity()
    q = json.loads((survey / 'verification.json').read_text())
    p = json.loads((fit / 'plan.json').read_text())
    checkpoint = fit / 'policy.ts'
    assert q['candidate_sha256'] == sha256(checkpoint)
    assert q['training_only'] and [r['seed'] for r in q['rows']] == list(range(37400, 37432))
    assert set(range(37400, 37432)).isdisjoint(p['heldout_roots'])
    unknown = [r for r in q['rows'] if r['first_proposal'] is not None and r['exact_origin_action_outcome'] is None]
    losses, wins = ([r for r in unknown if r['normal_cleared'] == won] for won in (False, True))
    assert len(losses) == 8 and len(wins) >= 4
    controls = [wins[pos] for pos in np.linspace(0, len(wins) - 1, 4, dtype=int)]
    cases = [r for group in zip(losses[::2], losses[1::2], controls) for r in group]
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    sources = (Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1576_stage5_terminal_policy_screen.py',
        'tools/rl/v1565_stage5_mixed_action_evaluation.py', 'tools/rl/v1557_stage5_first_trigger_endings.py',
        'tools/rl/v1567_stage5_coverage_endings.py', 'tools/rl/v1509_early_stage_paired_audit.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')
    closure = {f: sha256(f) for f in sources}
    save_json(out / 'plan.json', {'cases': cases, 'source_sha256': closure, 'binary_sha256': sha256(BINARY),
        'Phi_sha256': sha256(REFERENCE), 'candidate_sha256': sha256(checkpoint),
        'survey_sha256': sha256(survey / 'verification.json'), 'SDL_AUDIODRIVER': 'dummy',
        'scope': 'training only, both native suffixes start at the same true first learner proposal',
        'control': 'first physically distinct among Hold, West, North; two actions measured, other actions left unknown'})
    model = torch.jit.load(str(checkpoint)).eval()
    checks, scores = [], []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        for off in range(0, len(cases), 3):
            assert all(sha256(f) == h for f, h in closure.items()) and sha256(checkpoint) == q['candidate_sha256']
            chunk = cases[off:off + 3]
            jobs = [j for c in chunk for j in prepare(c, model, out / f"seed-{c['seed']}")]
            outcomes = paired_endings(jobs, model.reference, start)
            tasks = []
            by_case = {c['seed']: c for c in chunk}
            for row in outcomes:
                folder = out / f"seed-{row['seed']}"
                c = by_case[row['seed']]
                replay = row['arm'] == c['first_proposal']['arm'] or row['normal_cleared'] != c['normal_cleared']
                tasks.append((folder / row['arm'], folder / f"audit-{row['arm']}", replay))
            verified = list(pool.map(check, tasks))
            assert len(verified) == len(jobs) and all(r['all_NN_actions_masks_memory_rewards_equal'] for r in verified)
            for c in chunk:
                pair = [r for r in verified if r['seed'] == c['seed']]
                assert len(pair) == 2 and pair[0]['origin_state'] == pair[1]['origin_state'] and pair[0]['origin_native'] == pair[1]['origin_native']
                chosen = next(r for r in pair if r['arm'] == c['first_proposal']['arm'])
                assert chosen['native_full576_replayed']
                scores.append({'seed': c['seed'], 'Phi_clear': c['normal_cleared'], 'selected_arm': chosen['arm'],
                    'candidate_clear': chosen['normal_cleared'], 'arms': {r['arm']: r['normal_cleared'] for r in pair}})
            checks.extend(verified)
            save_json(out / 'progress.json', {'roots': len(scores), 'branches': len(checks), 'scores': scores})
    assert all(r['native_full576_replayed'] for r in checks if r['normal_cleared'] != r['original_clear'])
    result = {'training_roots': len(scores), 'actual_suffixes': len(checks),
        'actual_controls': sum(r['decisions'] for r in checks), 'native_replays': sum(r['native_full576_replayed'] for r in checks),
        'chosen_rescues': [r['seed'] for r in scores if r['candidate_clear'] and not r['Phi_clear']],
        'chosen_regressions': [r['seed'] for r in scores if r['Phi_clear'] and not r['candidate_clear']],
        'new_gradient_updates': 0, 'training_only': True}
    save_json(out / 'verification.json', {**result, 'scores': scores, 'audits': checks})
    print('training first-proposal native outcomes verified', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('survey', 'fit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.survey, args.fit, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
