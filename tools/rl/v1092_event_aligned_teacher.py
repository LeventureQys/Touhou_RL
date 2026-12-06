"""Target actual miss events even when a2frame observation skips ALIVE."""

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
import tools.rl.v1058_terminal_branch_teacher as critical

OUT = Path('.tmp_v1092_event_aligned_teacher_20261130')
CONTROLLER = Path('.tmp_v1038_terminal_group_update_20261130/initial.ts')
KEYS = ('features', 'action', 'mask', 'frame', 'stage', 'native_deaths_delta', 'native_bombs_spent', 'native_stage_change', 'reward')


def collect(job):
    action, duration, states = job
    label = 'baseline' if action is None else f'action-{action}-duration-{duration}'
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in states}
    actions = {s['seed']: action for s in states} if action is not None else None
    rows = batch_campaigns(BINARY, '/root/v400-data/game', OUT/label, [s['seed'] for s in states], CONTROLLER, RECIPE,
                           mode='branch_probe' if action is not None else 'student', env_class=PhaseLogicEnv,
                           warm_prefixes=prefixes, first_actions=actions, forced_steps=duration)
    assert all(row['end'] != 'frame_cap' and row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages']) for row in rows)
    result = {'action': action, 'forced_decisions': duration, 'episodes': rows, 'summary': summary(rows),
              'scope': 'actual mobile-state teacher input followed by frozen full continuation; no student or final performance claim'}
    save_json(OUT/f'{label}.json', result)
    return action, duration, result


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    for relative in ('tools/rl/v1092_event_aligned_teacher.py', 'tools/rl/v1058_terminal_branch_teacher.py',
                     'tools/rl/v985_fast_campaign.py', 'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    source = Path('.tmp_v1057_diverse_prefix_collection_20261130/reference/campaign-36405')
    row = json.loads((source/'episode.json').read_text())
    assert not row['normal_cleared'] and sha256(source/'trajectory.npz') == row['trajectory_sha256']
    with np.load(source/'trajectory.npz', allow_pickle=False) as data:
        x = data['features']; events = np.flatnonzero((data['native_deaths_delta'] > 0) & (data['stage'] == 7))
        event = int(events[-1])
        mobile = ((x[:, 8] > .5) | (x[:, 11] > .5)) & (data['stage'] == 7)
        before = np.flatnonzero(mobile & (np.arange(len(x)) < event))
        collision_input = int(before[-1])
        eligible = np.flatnonzero(mobile & (np.arange(len(x)) >= max(2, collision_input-4)) & (np.arange(len(x)) <= collision_input))
        index = int(eligible[0])
        assert collision_input >= event-2 and x[index, 11] > .5
        chosen = {'seed': 36405, 'source': str(source), 'index': index, 'shoot': int(data['action'][index]//2 % 2),
                  'allowed_states': [0, 3], 'last_native_miss_row': event, 'mobile_collision_input_row': collision_input,
                  'selection': 'last mobile state before final actual native miss, including invulnerable3; lead up to8frames'}
    save_json(OUT/'plan.json', {'state': chosen, 'actions': list(range(72)), 'forced_decisions': [4, 16],
              'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'scope': 'correct missed3-to2 transition target; all72 legal inputs including both shoot choices; full native ending labels only; no resource edits'})
    critical.OUT = OUT
    states = [critical.build_state(chosen)]
    save_json(OUT/'states.json', {'states': states})
    _, _, baseline = collect((None, 1, states))
    target = OUT/'baseline'/'campaign-36405'
    with np.load(source/'trajectory.npz', allow_pickle=False) as old, np.load(target/'trajectory.npz', allow_pickle=False) as actual:
        equal = {key: np.array_equal(old[key][index:], actual[key]) for key in KEYS}
    assert all(equal.values()) and baseline['episodes'][0]['final_native_status'] == row['final_native_status']
    differences = {key: [row['final_state'][key], value] for key, value in baseline['episodes'][0]['final_state'].items() if value != row['final_state'][key]}
    assert set(differences).issubset({'stage_generation'})
    save_json(OUT/'baseline_verified.json', {'seed': 36405, 'equal': equal, 'observer_origin_differences': differences,
              'scope': 'actual invulnerable target and original failed continuation exactly recovered before probing'})
    records = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(collect, (action, duration, states)) for duration in (4, 16) for action in range(72)]
        for future in as_completed(pending):
            action, duration, record = future.result()
            records[(action, duration)] = record
            save_json(OUT/'progress.json', {'completed_teacher_trials': len(records), 'total_trials': 144,
                      'teacher_successes': sum(record['summary']['normal_clears'] for record in records.values())})
            print('event-aligned teacher', action, duration, record['summary']['normal_clears'], flush=True)
    wins = [{'action': action, 'forced_decisions': duration} for (action, duration), record in records.items() if record['summary']['normal_clears']]
    save_json(OUT/'results.json', {'seed': 36405, 'teacher_trials': 144, 'teacher_successes': len(wins), 'winning_interventions': wins,
              'scope': 'event-aligned full ending teacher data from a real invulnerable3 state; no deployed student or held-out acceptance claim', 'goal_complete': False})


if __name__ == '__main__':
    main()
