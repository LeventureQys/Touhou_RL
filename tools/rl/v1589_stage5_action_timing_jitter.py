"""Measure a literal physical action eight frames before and after its first use."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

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
from tools.rl.v1588_stage5_native_hit_forecast import native_hit_distances
from touhou_rl.training_arena.logic import sha256

OFFSETS = (-4, 4)


def read(path):
    return json.loads(path.read_text())


def shifts(case):
    _, row, data = baseline(case)
    proposal = case['first_proposal']
    physical = proposal['action']
    index = proposal['source_index']
    assert data['frame'][index-1] == proposal['frame'] and data['action'][index] == proposal['baseline_action']
    assert physical % 2 == 0, 'this pilot shifts movement or hold without a Bomb press'
    x, stage = data['features'], data['stage']
    distance, _ = native_hit_distances(x, stage)
    targets = []
    for offset in OFFSETS:
        j = index + offset
        if not (2 < j < len(x)-4 and stage[j-1] == stage[j+4] == 5 and x[j, 8] > .5):
            continue
        ref = int(data['action'][j]) & ~1
        other = next(a for a in (ref, physical_choice(1, ref), physical_choice(2, ref)) if a != physical)
        targets.append({'index': j, 'offset_frames': offset * 2, 'frame': int(data['frame'][j-1]),
            'physical_action': physical, 'control_action': other,
            'frames_until_Phi_hit': int(distance[j]) if distance[j] < 180000 else None})
    assert row['seed'] == case['seed']
    return targets


def main(source_run, out):
    identity()
    inputs, result = [read(source_run / p) for p in ('plan.json', 'verification.json')]
    assert result['training_only'] and result['actual_suffixes'] == 24
    original = {r['seed']: r for r in result['scores']}
    changed = set(result['chosen_rescues'] + result['chosen_regressions'])
    assert len(changed) == 4 and all(37400 <= seed < 37432 for seed in changed)
    cases = [{**row, 'original_pair': original[row['seed']], 'timings': shifts(row)}
        for row in inputs['cases'] if row['seed'] in changed]
    assert len(cases) == len(changed) and all(c['timings'] for c in cases)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    sources = (Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1588_stage5_native_hit_forecast.py',
        'tools/rl/v1557_stage5_first_trigger_endings.py', 'tools/rl/v1567_stage5_coverage_endings.py',
        'tools/rl/v1508_early_stage_paired_endings.py', 'tools/rl/v1509_early_stage_paired_audit.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')
    closure = {p: sha256(p) for p in sources}
    save_json(out / 'plan.json', {'cases': cases, 'source_sha256': closure, 'Phi_sha256': sha256(REFERENCE),
        'binary_sha256': sha256(BINARY), 'source_proof_sha256': sha256(source_run / 'verification.json'),
        'source_plan_sha256': sha256(source_run / 'plan.json'), 'SDL_AUDIODRIVER': 'dummy',
        'scope': 'training only; use the identical eight-frame physical input eight frames earlier or later',
        'control': 'first physically distinct non-Bomb arm among current original, North, West at each alternate time'})
    reference = torch.jit.load(str(REFERENCE)).eval()
    checks, rows = [], []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as auditor:
        for case in cases:
            assert all(sha256(k) == h for k, h in closure.items())
            source, episode, data = baseline(case)
            root = out / f"seed-{case['seed']}"
            root.mkdir()
            jobs, by_frame = [], {}
            for t in case['timings']:
                path = root / f"offset-{t['offset_frames']:+d}f"
                path.mkdir()
                by_frame[t['frame']] = path
                jobs.extend((path / name, episode, data, t['index'], name, t[field], source)
                    for name, field in (('same_input8', 'physical_action'), ('other_input8', 'control_action')))
            native = paired_endings(jobs, reference, start)
            tasks = []
            for v in native:
                folder = by_frame[v['origin_frame']]
                tasks.append((folder / v['arm'], folder / f"audit-{v['arm']}", True))
            observed = list(auditor.map(check, tasks))
            for t in case['timings']:
                group = {r['arm']: r for r in observed if r['origin_state']['frame'] == t['frame']}
                a, b = group['same_input8'], group['other_input8']
                assert a['origin_state'] == b['origin_state'] and a['origin_native'] == b['origin_native']
                assert a['original_clear'] == b['original_clear'] == case['normal_cleared']
                rows.append({'seed': case['seed'], **t, 'Phi_clear': a['original_clear'],
                    'original_proposal_cleared': case['original_pair']['candidate_clear'],
                    'shifted_action_cleared': a['normal_cleared'], 'other_shifted_action_cleared': b['normal_cleared']})
            checks.extend(observed)
            save_json(out / 'progress.json', {'verified_branches': len(checks), 'rows': rows})
    assert len(checks) == 2 * len(rows)
    assert all(r['native_full576_replayed'] and r['all_NN_actions_masks_memory_rewards_equal'] for r in checks)
    report = {'actual_training_roots': len(cases), 'actual_native_branches': len(checks),
        'actual_controls': sum(r['decisions'] for r in checks), 'native_full576_replays': len(checks),
        'shifted_same_action_changed_outcome': [r for r in rows if r['shifted_action_cleared'] != r['original_proposal_cleared']],
        'comparisons': rows, 'training_only': True, 'new_optimizer_updates': 0}
    save_json(out / 'verification.json', {**report, 'audits': checks})
    print('stage5 same-action timing jitter verified', {k: v for k, v in report.items() if k != 'comparisons'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    try:
        main(args.source_run, args.out)
    except Exception as error:
        if args.out.is_dir() and not (args.out / 'verification.json').exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
