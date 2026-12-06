"""Join audited original and new-world first-trigger contrasts without relabeling worlds."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def resources(folder):
    row = json.loads((Path(folder) / 'episode.json').read_text())
    entry = next((e for e in row['events'] if e['event'] == 'stage_enter' and e['state']['stage'] == 7), None)
    return None if entry is None else [entry['state'][k] for k in ('lives_remaining', 'bombs_remaining', 'deaths')]


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    protocol_path = Path('.tmp_v1530_diverse_refinement_protocol_20261202/protocol.json')
    protocol = json.loads(protocol_path.read_text())
    old = Path('.tmp_v1522_actual_trigger_merge_20261202')
    new = Path('.tmp_v1531_diverse_first_intervention_dataset_20261202')
    save_json(args.out / 'plan.json', {'old': str(old), 'new': str(new), 'protocol_sha256': sha256(protocol_path),
        'source': 'measured current-policy single intervention vs identical-prefix frozenPhi full ending',
        'validation37200_37231_never_loaded': True, 'new_gradient_updates': 0})
    deadline = time.monotonic() + 3600
    while not (new / 'manifest.json').exists():
        if (new / 'execution_failure.json').exists():
            raise RuntimeError((new / 'execution_failure.json').read_text())
        if time.monotonic() > deadline:
            raise TimeoutError('all new-world natural cases must complete auditing')
        time.sleep(5)
    old_proof = json.loads((old / 'verification.json').read_text())
    new_proof = json.loads((new / 'manifest.json').read_text())
    assert old_proof['all_rows_measured_original_and_actual_trigger_pairs']
    assert new_proof['no_development_or_holdout_label_used']
    assert old_proof['pairs_npz_sha256'] == sha256(old / 'measured_pairs.npz')
    assert new_proof['npz_sha256'] == sha256(new / 'actual_trigger_pairs.npz')
    with np.load(old / 'measured_pairs.npz', allow_pickle=False) as z:
        a = {k: z[k].copy() for k in ('features', 'delta', 'seed')}
    with np.load(new / 'actual_trigger_pairs.npz', allow_pickle=False) as z:
        b = {k: z[k].copy() for k in ('features', 'delta', 'seed')}
    assert not set(a['seed']) & set(b['seed'])
    values = {k: np.concatenate((a[k], b[k])) for k in a}
    gradients = sorted(protocol['old_gradient_roots'] + protocol['new_gradient_allowed_roots'])
    selection = sorted(protocol['old_selection_roots_never_gradient'] + protocol['new_selection_roots_never_gradient'])
    assert not set(gradients) & set(selection)
    assert set(values['seed']).issubset(set(gradients + selection))
    flags = np.isin(values['seed'], gradients)
    first = json.loads(Path('.tmp_v1511_west8_timing_audit_20261202/verification.json').read_text())['points']
    following = json.loads(Path('.tmp_v1521_first_intervention_dataset_20261202/manifest.json').read_text())['points']
    descriptions = first + following + new_proof['points']
    assert len(descriptions) == len(values['seed'])
    differences, resource_masks, rows = [], [], []
    for i, point in enumerate(descriptions):
        assert point['seed'] == values['seed'][i] and point['delta'] == values['delta'][i]
        if i < len(first):
            base = [point['baseline_entry6B'][k] for k in ('lives_remaining', 'bombs_remaining', 'deaths')]
            changed = [point['west_entry6B'][k] for k in ('lives_remaining', 'bombs_remaining', 'deaths')]
        else:
            base, changed = resources(point['baseline_source']), resources(point['source'])
        observed = base is not None and changed is not None
        differences.append(np.subtract(changed, base) if observed else np.full(3, np.nan))
        resource_masks.append(observed)
        rows.append({'seed': point['seed'], 'delta': point['delta'], 'gradient_allowed': bool(flags[i]),
            'baseline_entry6B_resources': base, 'intervention_entry6B_resources': changed,
            'actual_resources_both_observed': observed, 'source': point['source']})
    assert len({(int(s), x.tobytes()) for s, x in zip(values['seed'], values['features'])}) == len(rows)
    np.savez_compressed(args.out / 'measured_pairs.npz', **values, gradient_allowed=flags,
        actual_entry6B_resource_delta=np.array(differences, np.float32),
        resource_targets_observed=np.array(resource_masks, bool))
    save_json(args.out / 'verification.json', {'all_rows_measured_original_and_actual_trigger_pairs': True,
        'pairs_npz_sha256': sha256(args.out / 'measured_pairs.npz'), 'old_proof_sha256': sha256(old / 'verification.json'),
        'new_manifest_sha256': sha256(new / 'manifest.json'), 'rows': rows, 'actual_rows': len(rows),
        'actual_gradient_rows': int(flags.sum()), 'actual_selection_rows': int((~flags).sum()),
        'allowed_gradient_roots': gradients, 'selection_roots_never_gradient': selection,
        'actual_gradient_worlds': len(set(values['seed'][flags])),
        'actual_selection_worlds': len(set(values['seed'][~flags])),
        'class_counts': {str(k): int((values['delta'] == k).sum()) for k in (-1, 0, 1)},
        'resource_deltas_are_actual_auxiliary_labels_not_used_in_current_loss': True,
        'missing_resource_targets_are_masked_NaN_never_fabricated_entry_values': True,
        'no_development_or_holdout_label_used': True, 'new_gradient_updates': 0, 'new_final_allocation': False})
    print('new-world measured contrasts joined', len(rows), 'rows', int(flags.sum()), 'gradient', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
