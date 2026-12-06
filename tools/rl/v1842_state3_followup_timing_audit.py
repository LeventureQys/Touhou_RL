"""Compare identical physical actions at two clocks on the same natural training path."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1738_stage5_state3_targets import outcome
from touhou_rl.training_arena.logic import sha256


def record(row):
    arms = row['arms']
    deferred = next(arm for arm in arms if arm['arm'] == 'Phi')
    baseline = read(Path(deferred['source']) / 'episode.json')
    source = Path(baseline['source'])
    seed = row['seed']
    index = row['second_index']
    episode = read(source / 'episode.json')
    assert episode['seed'] == seed and episode['normal_cleared'] == row['first_path_clear']
    assert sha256(source / 'episode.json') == baseline['source_record_sha256']
    assert sha256(source / 'trajectory.npz') == episode['trajectory_sha256'] == baseline['source_trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as q:
        prior = int(q['action'][index])
        assert int(q['state3_age'][index]) == row['second_age']
    assert outcome(deferred, seed, index, prior)[:2] == (0, row['first_path_clear'])
    actions = {}
    for arm in arms:
        if arm['arm'] == 'Phi' or not arm['full_hold_in_deployable_scope']:
            continue
        option, clear, _ = outcome(arm, seed, index, prior)
        action = read(Path(arm['source']) / 'episode.json')['forced_action']
        assert option == 1 + 2 * (action // 4) and action not in actions
        actions[action] = clear
    return source, actions


def main(args):
    panel = registry()
    early_plan, late_plan = (read(path / 'plan.json') for path in (args.early, args.late))
    assert early_plan['training_only'] and late_plan['training_only']
    assert early_plan['registered_final_panels'] == late_plan['registered_final_panels'] == panel
    assert early_plan['first_proof_sha256'] == late_plan['first_proof_sha256']
    assert not early_plan.get('later_opportunity_after_declining_the_first', False)
    assert late_plan['later_opportunity_after_declining_the_first']
    early, late = (read(path / 'verification.json') for path in (args.early, args.late))
    assert early['training_only'] and late['training_only']
    by_seed = {row['seed']: row for row in early['rows']}
    comparisons = []
    for row in late['rows']:
        before = by_seed[row['seed']]
        assert all(row[name] == before[name] for name in ('first_index', 'first_age', 'first_path_clear'))
        assert before['second_age'] == 105 and row['second_age'] == 115 and row['second_index'] > before['second_index']
        source_early, early_actions = record(before)
        source_late, late_actions = record(row)
        assert source_early == source_late
        same_actions = [{'action': action, 'early_clear': early_actions[action], 'late_clear': late_actions[action]}
                        for action in sorted(early_actions.keys() & late_actions.keys())]
        comparisons.append({'seed': row['seed'], 'first_only_clear': row['first_path_clear'],
                            'same_action_pairs': same_actions,
                            'legal_early_wins': sum(early_actions.values()), 'legal_late_wins': sum(late_actions.values())})
    pairs = [item for row in comparisons for item in row['same_action_pairs']]
    assert registry() == panel and len(comparisons) == late['actual_second_origins']
    result = {'training_only': True, 'compared_paths': len(comparisons), 'same_physical_action_pairs': len(pairs),
              'early_win_late_loss': sum(item['early_clear'] and not item['late_clear'] for item in pairs),
              'early_loss_late_win': sum(not item['early_clear'] and item['late_clear'] for item in pairs),
              'early_proof_sha256': sha256(args.early / 'verification.json'),
              'late_proof_sha256': sha256(args.late / 'verification.json'), 'registered_final_panels': panel}
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'verification.json', {**result, 'rows': comparisons})
    print('paired decision timing', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('early', 'late', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
