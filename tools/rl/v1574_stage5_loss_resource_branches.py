"""Measure native ending and resource tradeoffs on the new training cohort."""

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
from tools.rl.v1565_stage5_mixed_action_evaluation import NAMES, physical_choice
from tools.rl.v1567_stage5_coverage_endings import check, start
from tools.rl.v1572_stage5_timing_contrasts import baseline
from touhou_rl.training_arena.logic import sha256

LEAD = 8
WIN_CONTROLS = (37410, 37420, 37431)


def last_hit_origin(data):
    features, stage = data['features'], data['stage']
    hit = (stage[:-1] == 5) & ((features[:-1, 8] > .5) | (features[:-1, 11] > .5))
    hit &= features[1:, 10] > .5
    for hit_index in reversed(np.flatnonzero(hit)):
        index = int(hit_index) - LEAD
        if index < 2 or stage[index - 1] != 5 or stage[index + 4] != 5 or features[index, 8] <= .5:
            continue
        obs = features[index]
        ref, prev = (int(data['action'][i]) for i in (index, index - 1))
        bomb_ok = bool(obs[3] > 0 and obs[393] == 0 and ref % 2 == prev % 2 == 0)
        arms = (1, 2, 3, 4) if bomb_ok else (1, 2)
        return {'source_index': index, 'hit_index': int(hit_index), 'frame': int(data['frame'][index-1]),
            'source_lives': float(obs[2]*4), 'source_bombs': float(obs[3]*8),
            'actions': {NAMES[a]: physical_choice(a, ref) for a in arms}, 'source_reference_action': ref}
    return None


def fetch_cases(cohort):
    plan_path, proof_path = cohort / 'plan.json', cohort / 'verification.json'
    plan, proof = [json.loads(p.read_text()) for p in (plan_path, proof_path)]
    assert plan['disjoint_from_development_validation_and_final']
    assert plan['seeds'] == list(range(37400, 37432))
    assert set(plan['seeds']).isdisjoint(plan['known_seeds_excluded_from_allocation'])
    assert proof['actual_audited_games'] == 32
    assert [r['seed'] for r in proof['rows']] == plan['seeds']
    assert all(r['all_physical_actions_equal_reference'] for r in proof['rows'])
    controls = [r for r in proof['rows'] if r['seed'] in WIN_CONTROLS]
    losses = [r for r in proof['rows'] if not r['normal_cleared']]
    assert len(controls) == len(WIN_CONTROLS) and all(r['normal_cleared'] for r in controls)
    assert len(losses) == 9
    cases, unavailable = [], []
    for row in losses + controls:
        row = {**row, 'audit': str(cohort / 'audit' / f"campaign-{row['seed']}" / 'verification.json'),
            'audit_sha256': row['all_action_audit_sha256']}
        _, episode, data = baseline(row)
        assert 7 in episode['visited_stages']
        origin = last_hit_origin(data)
        if origin is None:
            unavailable.append(row['seed'])
        else:
            cases.append({**row, 'origin': origin})
    assert any(not c['normal_cleared'] for c in cases)
    return cases, unavailable, sha256(plan_path), sha256(proof_path)


def execute(cohort, out):
    identity()
    cases, unavailable, plan_sha, proof_sha = fetch_cases(cohort)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    source_files = (Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1572_stage5_timing_contrasts.py',
        'tools/rl/v1557_stage5_first_trigger_endings.py', 'tools/rl/v1567_stage5_coverage_endings.py',
        'tools/rl/v1565_stage5_mixed_action_evaluation.py', 'tools/rl/v1508_early_stage_paired_endings.py',
        'tools/rl/v1509_early_stage_paired_audit.py', 'touhou_rl/training_arena/campaign_logic.py',
        'touhou_rl/training_arena/logic.py')
    closure = {p: sha256(p) for p in source_files}
    save_json(out / 'plan.json', {'cases': cases, 'no_eligible_origin': unavailable,
        'cohort_plan_sha256': plan_sha, 'cohort_proof_sha256': proof_sha, 'Phi_sha256': sha256(REFERENCE),
        'binary_sha256': sha256(BINARY), 'source_sha256': closure, 'SDL_AUDIODRIVER': 'dummy',
        'scope': 'train only; last eligible stage5 hit minus eight decisions; frozen continuation to native terminal',
        'action_scope': 'North/West for 8 frames; also Hold/Bomb for 8 frames with stock, clear cooldown and no held Bomb'})
    reference = torch.jit.load(str(REFERENCE)).eval()
    checks, outcomes = [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for offset in range(0, len(cases), 2):
            identity()
            assert all(sha256(f) == h for f, h in closure.items())
            chunk = cases[offset:offset + 2]
            jobs, folders = [], {}
            for case in chunk:
                source, row, data = baseline(case)
                origin = last_hit_origin(data)
                assert origin == case['origin']
                folder = out / f"seed-{row['seed']}"
                folder.mkdir()
                folders[row['seed']] = folder
                jobs.extend((folder / arm, row, data, origin['source_index'], arm, action, source)
                    for arm, action in origin['actions'].items())
            rolled = paired_endings(jobs, reference, start)
            originals = {c['seed']: c['normal_cleared'] for c in chunk}
            actual = list(pool.map(check, [
                (folders[r['seed']] / r['arm'], folders[r['seed']] / f"audit-{r['arm']}",
                    r['normal_cleared'] != originals[r['seed']] or r['seed'] == chunk[0]['seed'])
                for r in rolled]))
            for case in chunk:
                rows = [r for r in actual if r['seed'] == case['seed']]
                assert set(r['arm'] for r in rows) == set(case['origin']['actions'])
                assert all(r['origin_state'] == rows[0]['origin_state'] and r['origin_native'] == rows[0]['origin_native'] for r in rows)
                outcomes.append({'seed': case['seed'], 'Phi_clear': case['normal_cleared'],
                    'measured_arms': {r['arm']: {'clear': r['normal_cleared'], 'entry6B': r['entry6B']} for r in rows}})
            checks.extend(actual)
            save_json(out / 'progress.json', {'audited_roots': len(outcomes), 'audited_branches': len(checks),
                'actual_suffix_controls': sum(r['decisions'] for r in checks), 'results': outcomes})
    assert len(checks) == sum(len(c['origin']['actions']) for c in cases)
    assert all(r['all_NN_actions_masks_memory_rewards_equal'] for r in checks)
    assert all(r['native_full576_replayed'] for r in checks if r['normal_cleared'] != r['original_clear'])
    summary = {'actual_roots': len(outcomes), 'actual_audited_branches': len(checks),
        'actual_suffix_controls': sum(r['decisions'] for r in checks),
        'native_replays': sum(r['native_full576_replayed'] for r in checks), 'no_eligible_origin': unavailable,
        'rescued_roots': [r['seed'] for r in outcomes if not r['Phi_clear'] and any(a['clear'] for a in r['measured_arms'].values())],
        'harmed_roots': [r['seed'] for r in outcomes if r['Phi_clear'] and any(not a['clear'] for a in r['measured_arms'].values())],
        'all_changed_endings_replayed': True, 'new_gradient_updates': 0}
    save_json(out / 'verification.json', {**summary, 'result': outcomes, 'audits': checks})
    print('new stage5 training branches verified', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        execute(args.cohort, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
