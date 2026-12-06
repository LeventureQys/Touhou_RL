"""Search for complete Normal clears using two genuine input interventions."""

from concurrent.futures import ProcessPoolExecutor, as_completed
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
from tools.rl.v1063_terminal_teacher_training import BINARY, REFERENCE, RECIPE
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT = Path('.tmp_v1083_two_intervention_teacher_20261130')
SOURCE = Path('.tmp_v1061_extended_branch_teacher_20261130')
CONTROLLER = Path('.tmp_v1038_terminal_group_update_20261130/initial.ts')
KEYS = ('features', 'action', 'mask', 'frame', 'stage', 'native_deaths_delta', 'native_bombs_spent', 'native_stage_change', 'reward')


def build_state(item):
    source = Path(item['source'])
    row = json.loads((source/'episode.json').read_text())
    assert row['mode'] == 'branch_probe' and row['forced_action_steps'] == 16 and not row['normal_cleared']
    assert row['checkpoint_sha256'] == sha256(CONTROLLER) and sha256(source/'trajectory.npz') == row['trajectory_sha256']
    parent = Path(row['warm_prefix']['folder'])
    assert sha256(parent/'metadata.json') == row['warm_prefix']['metadata_sha256']
    parent_meta = json.loads((parent/'metadata.json').read_text())
    assert sha256(parent/'prefix.npy') == parent_meta['prefix_sha256']
    with np.load(source/'trajectory.npz', allow_pickle=False) as data:
        values = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame')}
    index = item['index']
    assert index >= 18 and np.all(values['action'][:16] == row['forced_first_action'])
    suffix = np.repeat(values['mask'][:index], np.diff(np.r_[parent_meta['frames'], values['frame'][:index]])).astype(np.uint16)
    prefix = np.r_[np.load(parent/'prefix.npy', allow_pickle=False), suffix].astype(np.uint16)
    assert len(prefix) == values['frame'][index-1] and np.all(prefix[-2:] == values['mask'][index-1])
    prime = {'previous': int(values['action'][index-2]), 'cooldown': round(float(values['features'][index-1, 393])*32),
             'action': int(values['action'][index-1]), 'mask': int(values['mask'][index-1])}
    previous = int(values['action'][index-1])
    cooldown = round(float(values['features'][index, 393])*32)
    folder = OUT/'states'/f"seed-{row['seed']}"
    with PhaseLogicEnv(BINARY, '/root/v400-data/game', folder) as env:
        reset = env.reset(row['seed'])
        assert reset == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
        _, info = env.sequence(prefix[:-2])
        env.observe(prime['previous'], prime['cooldown'], RECIPE)
        state, vector, actual_cooldown, tail, native = env.fast_step(prime['action'], prime['mask'], prime['cooldown'], RECIPE, 2)
        assert not info['terminated'] and not tail['terminated'] and actual_cooldown == cooldown
        assert np.array_equal(vector, values['features'][index])
        assert state['stage'] == 7 and state['player_state'] == 0 and native['retries'] == native['practice'] == 0
        np.save(folder/'prefix.npy', prefix)
        np.save(folder/'expected_observation.npy', vector)
    record = {'seed': row['seed'], 'source': str(source), 'source_record_sha256': sha256(source/'episode.json'),
              'trajectory_sha256': row['trajectory_sha256'], 'checkpoint_sha256': row['checkpoint_sha256'],
              'reference_checkpoint_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'frames': len(prefix), 'source_decisions': parent_meta['source_decisions']+index, 'source_row_index': index,
              'previous': previous, 'cooldown': cooldown, 'state': state, 'native': native, 'reset_state': reset,
              'reset_hash': row['reset_hash'], 'recipe': row['recipe'], 'audio': env.audio,
              'prefix_sha256': sha256(folder/'prefix.npy'), 'observation_sha256': sha256(folder/'expected_observation.npy'),
              'sequence_seconds': info['seconds'], 'prime_tail': prime, 'folder': str(folder),
              'shoot': int(values['action'][index]//2 % 2),
              'teacher_intervention_history': {'parent_prefix_metadata_sha256': sha256(parent/'metadata.json'),
                   'first_intervention_source': str(source), 'forced_action': row['forced_first_action'], 'forced_decisions': 16,
                   'selection': item, 'source_reference': 'actual complete continuation of one legal intervention, not a student rollout'},
              'scope': 'actual full past inputs composed from verified parent prefix and real teacher suffix; no state or resource writes; teacher-only warm state'}
    save_json(folder/'metadata.json', record)
    return record


def collect(job):
    choice, states = job
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in states}
    actions = {s['seed']: (choice//2)*4+s['shoot']*2+choice % 2 for s in states} if choice is not None else None
    label = 'baseline' if choice is None else f'choice-{choice}'
    rows = batch_campaigns(BINARY, '/root/v400-data/game', OUT/label, [s['seed'] for s in states], CONTROLLER, RECIPE,
                           mode='branch_probe', env_class=PhaseLogicEnv, warm_prefixes=prefixes, first_actions=actions, forced_steps=4)
    assert all(row['end'] != 'frame_cap' and row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages']) for row in rows)
    record = {'choice': choice, 'episodes': rows, 'summary': summary(rows), 'scope': 'two-intervention teacher outcomes, not deployed student or final acceptance'}
    save_json(OUT/f'{label}.json', record)
    return choice, record


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    for relative in ('tools/rl/v1083_two_intervention_teacher.py', 'tools/rl/v985_fast_campaign.py',
                     'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    result = json.loads((SOURCE/'results.json').read_text())
    states = json.loads((SOURCE/'states.json').read_text())['states']
    chosen = []
    for seed in (36400, 36401):
        index = next(i for i, state in enumerate(states) if state['seed'] == seed)
        label = result['labels'][index]
        assert label['seed'] == seed and not any(label['scores'])
        options = []
        for choice in range(0, 36, 2):
            group = SOURCE/f'choice-{choice}-group-{index//8}'
            folder = group/f'campaign-{seed}'
            row = json.loads((folder/'episode.json').read_text())
            with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
                x = data['features']; dead = data['native_deaths_delta']
                events = np.flatnonzero(dead > 0)
                if not len(events):
                    continue
                hit = (x[:, 8] > .5) & np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
                hits = np.flatnonzero(hit & (np.arange(len(x)) <= events[-1]))
                if not len(hits) or hits[-1] < 24:
                    continue
                onset = int(hits[-1])
                eligible = np.flatnonzero((np.arange(len(x)) >= max(18, onset-4)) & (np.arange(len(x)) <= onset) & (x[:, 8] > .5))
                if not len(eligible):
                    continue
                at = int(eligible[0])
                options.append({'seed': seed, 'source': str(folder), 'index': at, 'first_choice': choice,
                                'second_hit_onset_row': onset, 'second_hit_absolute_frame': int(data['frame'][onset-1]),
                                'original_teacher_failed': True})
        assert options, seed
        chosen.append(max(options, key=lambda item: item['second_hit_absolute_frame']))
    save_json(OUT/'plan.json', {'sources': chosen, 'first_teacher_result_sha256': sha256(SOURCE/'results.json'),
              'selection': 'furthest real subsequent fatal hit selects a search frontier; no positive training label until native full ending succeeds',
              'first_intervention_decisions': 16, 'second_intervention_decisions': 4, 'second_choices': 36,
              'reference_sha256': sha256(REFERENCE), 'controller_sha256': sha256(CONTROLLER), 'binary_sha256': sha256(BINARY),
              'scope': 'beam-depth2 teacher pilot on two exposed training roots with zero first-depth complete wins; no student or acceptance claim'})
    states = [build_state(item) for item in chosen]
    save_json(OUT/'states.json', {'states': states})
    _, baseline = collect((None, states))
    proof = []
    for state, row in zip(states, baseline['episodes']):
        with np.load(Path(state['source'])/'trajectory.npz', allow_pickle=False) as source, np.load(OUT/'baseline'/f"campaign-{row['seed']}"/'trajectory.npz', allow_pickle=False) as actual:
            equal = {key: np.array_equal(source[key][state['source_row_index']:], actual[key]) for key in KEYS}
        old = json.loads((Path(state['source'])/'episode.json').read_text())
        assert all(equal.values()) and row['final_native_status'] == old['final_native_status']
        differences = {key: [old['final_state'][key], value] for key, value in row['final_state'].items() if value != old['final_state'][key]}
        assert set(differences).issubset({'stage_generation'})
        proof.append({'seed': row['seed'], 'equal': equal, 'observer_origin_differences': differences})
    save_json(OUT/'baseline_verified.json', {'cases': proof, 'scope': 'both actual one-intervention suffixes exactly reproduced before second intervention'})
    records = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(collect, (choice, states)) for choice in range(36)]
        for future in as_completed(pending):
            choice, record = future.result()
            records[str(choice)] = record
            save_json(OUT/'progress.json', {'completed_choices': len(records), 'teacher_successes': sum(r['summary']['normal_clears'] for r in records.values())})
            print('two-intervention teacher', choice, record['summary']['normal_clears'], '/2', flush=True)
    labels = []
    for state in states:
        wins = [choice for choice in range(36) if next(row for row in records[str(choice)]['episodes'] if row['seed'] == state['seed'])['normal_cleared']]
        labels.append({'seed': state['seed'], 'first_intervention': state['teacher_intervention_history'], 'second_winning_choices': wins})
    save_json(OUT/'results.json', {'labels': labels, 'teacher_trials': 72, 'teacher_successes': sum(len(label['second_winning_choices']) for label in labels),
              'repaired_training_roots': sum(bool(label['second_winning_choices']) for label in labels),
              'scope': 'complete native two-intervention teacher outcomes; positives credit both real macro segments, not a proxy reward or student result', 'goal_complete': False})


if __name__ == '__main__':
    main()
