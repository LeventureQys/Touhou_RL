"""Collect complete-ending32frame interventions at all new training failures."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import cleared, summary
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
import tools.rl.v1058_terminal_branch_teacher as critical

OUT = Path('.tmp_v1061_extended_branch_teacher_20261130')
LEAD_DECISIONS = 4
FORCED_DECISIONS = 16


def baseline_check(states, group):
    seeds = [s['seed'] for s in states]
    prefixes = {s['seed']: (Path(s['folder']), critical.REFERENCE) for s in states}
    folder = OUT/f'baseline-{group}'
    rows = batch_campaigns(critical.BINARY, '/root/v400-data/game', folder, seeds, critical.CONTROLLER,
                           critical.RECIPE, env_class=PhaseLogicEnv, warm_prefixes=prefixes)
    proofs = []
    keys = ('features', 'action', 'mask', 'frame', 'stage', 'native_deaths_delta', 'native_bombs_spent', 'native_stage_change', 'reward')
    for state, row in zip(states, rows):
        source = Path(state['source'])
        with np.load(source/'trajectory.npz', allow_pickle=False) as data:
            original = {key: data[key][state['source_decisions']:].copy() for key in keys}
        with np.load(folder/f"campaign-{row['seed']}"/'trajectory.npz', allow_pickle=False) as data:
            equal = {key: np.array_equal(data[key], original[key]) for key in keys}
        old = json.loads((source/'episode.json').read_text())
        assert all(equal.values()) and row['final_native_status'] == old['final_native_status'], (row['seed'], equal)
        differences = {key: [old['final_state'][key], value] for key, value in row['final_state'].items() if old['final_state'][key] != value}
        assert set(differences).issubset({'stage_generation'})
        proofs.append({'seed': row['seed'], 'equal': equal, 'observer_origin_differences': differences})
    save_json(OUT/f'baseline-{group}.json', {'cases': proofs})
    return proofs


def collect(job):
    choice, group, states = job
    seeds = [s['seed'] for s in states]
    prefixes = {s['seed']: (Path(s['folder']), critical.REFERENCE) for s in states}
    actions = {s['seed']: (choice//2)*4+s['shoot']*2+choice%2 for s in states}
    folder = OUT/f'choice-{choice}-group-{group}'
    rows = batch_campaigns(critical.BINARY, '/root/v400-data/game', folder, seeds, critical.CONTROLLER,
                           critical.RECIPE, mode='branch_probe', env_class=PhaseLogicEnv,
                           warm_prefixes=prefixes, first_actions=actions, forced_steps=FORCED_DECISIONS)
    for row in rows:
        assert row['end'] != 'frame_cap' and row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
        assert row['mode'] == 'branch_probe' and row['forced_action_steps'] == FORCED_DECISIONS
        assert row['final_native_status']['retries'] == row['final_native_status']['practice'] == 0
        with np.load(folder/f"campaign-{row['seed']}"/'trajectory.npz', allow_pickle=False) as data:
            assert np.all(data['action'][:min(FORCED_DECISIONS, row['decisions'])] == actions[row['seed']])
    result = {'choice': choice, 'group': group, 'episodes': rows, 'summary': summary(rows), 'scope': 'training teacher32frame forced native inputs then frozen continuation to full ending'}
    save_json(folder.with_suffix('.json'), result)
    print('extended teacher', choice, group, result['summary']['normal_clears'], '/', len(rows), flush=True)
    return choice, group, result


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    for relative in ('tools/rl/v1061_extended_branch_teacher.py', 'tools/rl/v1058_terminal_branch_teacher.py',
                     'tools/rl/v985_fast_campaign.py', 'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    manifest = json.loads(Path('.tmp_v1057_diverse_prefix_collection_20261130/manifest.json').read_text())
    assert manifest['usable'] and len(manifest['reference_episodes']) == 64
    chosen = []
    for row in manifest['reference_episodes']:
        if row['normal_cleared']:
            continue
        source = Path('.tmp_v1057_diverse_prefix_collection_20261130/reference')/f"campaign-{row['seed']}"
        with np.load(source/'trajectory.npz', allow_pickle=False) as data:
            x = data['features']; stages = data['stage']; dead = data['native_deaths_delta']; actions = data['action']
            hit = (x[:, 8] > .5) & np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
            events = np.flatnonzero((dead > 0) & (stages == 7))
            assert len(events), row['seed']
            hits = np.flatnonzero(hit & (stages == 7) & (np.arange(len(x)) <= events[-1]))
            assert len(hits), row['seed']
            onset = int(hits[-1])
            eligible = np.flatnonzero((np.arange(len(x)) >= max(2, onset-LEAD_DECISIONS)) & (np.arange(len(x)) <= onset) & (x[:, 8] > .5) & (stages == 7))
            assert len(eligible), row['seed']
            index = int(eligible[0])
            chosen.append({'seed': row['seed'], 'source': str(source), 'index': index, 'shoot': int(actions[index]//2 % 2),
                           'hit_onset_index': onset, 'last_native_death_index': int(events[-1]), 'source_normal_cleared': False})
    assert len(chosen) == 27 and len({s['seed'] for s in chosen}) == 27
    save_json(OUT/'plan.json', {'states': chosen, 'choices': 36, 'forced_decisions': FORCED_DECISIONS, 'decision_frames': 2,
              'maximum_lead_decisions_before_hit': LEAD_DECISIONS,
              'objective': 'actual native full Normal clear1/failure0, no short survival proxy',
              'reference_sha256': sha256(critical.REFERENCE), 'binary_sha256': sha256(critical.BINARY),
              'scope': 'all27 failures in64 training roots; no acceptance seeds or student performance; old assets preserved'})
    old = json.loads(Path('.tmp_v1058_terminal_branch_teacher_20261130/states.json').read_text())['states']
    reusable = {s['seed']: s for s in old} if LEAD_DECISIONS == 4 else {}
    critical.OUT = OUT
    with ProcessPoolExecutor(max_workers=2) as pool:
        new = list(pool.map(critical.build_state, [s for s in chosen if s['seed'] not in reusable]))
    reusable.update({s['seed']: s for s in new})
    states = [reusable[s['seed']] for s in chosen]
    save_json(OUT/'states.json', {'states': states})
    groups = [states[i:i+8] for i in range(0, len(states), 8)]
    proofs = []
    for group, items in enumerate(groups):
        proofs.extend(baseline_check(items, group))
    save_json(OUT/'baseline_verified.json', {'cases': proofs, 'scope': 'all27 original continuations exactly reproduced before32frame interventions'})
    records = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(collect, (choice, group, items)) for choice in range(36) for group, items in enumerate(groups)]
        for future in as_completed(pending):
            choice, group, record = future.result()
            records[(choice, group)] = record
            save_json(OUT/'progress.json', {'completed_groups': len(records), 'total_groups': 36*len(groups),
                      'actual_teacher_games': sum(len(r['episodes']) for r in records.values()),
                      'teacher_successes': sum(r['summary']['normal_clears'] for r in records.values())})
    labels = []
    for state in states:
        scores = [int(next(row for (c, _), record in records.items() if c == choice for row in record['episodes'] if row['seed'] == state['seed'])['normal_cleared']) for choice in range(36)]
        labels.append({'seed': state['seed'], 'scores': scores, 'mixed': 0 < sum(scores) < 36,
                       'winning_choices': [i for i, value in enumerate(scores) if value]})
    save_json(OUT/'results.json', {'labels': labels, 'teacher_trials': len(states)*36,
              'teacher_successes': sum(sum(s['scores']) for s in labels), 'mixed_states': sum(s['mixed'] for s in labels),
              'scope': 'full-ending32frame teacher labels on training failures, not student or held-out acceptance success', 'goal_complete': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--lead-decisions', type=int, default=4)
    parser.add_argument('--forced-decisions', type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    if not 1 <= args.lead_decisions <= 256:
        parser.error('lead decisions must be in1..256')
    OUT = args.out
    LEAD_DECISIONS = args.lead_decisions
    FORCED_DECISIONS = args.forced_decisions
    main()
