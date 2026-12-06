"""Recover separate entry-resource and terminal labels from audited Phi continuations."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import REFERENCE
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1666_repeat_resource_gate_fit import SCREEN
from touhou_rl.training_arena.logic import sha256


def entry(path, checksum):
    assert sha256(path) == checksum
    with np.load(path, allow_pickle=False) as file:
        hit = np.flatnonzero(file['stage'] == 7)
        if not len(hit):
            return 0, -1, -1
        row = file['features'][hit[0]]
    return 1, int(row[2] * 4), int(row[3] * 8)


def main(args):
    history = read(args.history/'plan.json')
    outcome = read(args.history/'verification.json')
    causal = read(args.cohort/'verification.json')
    assert history['training_only'] and outcome['training_only'] and causal['training_only']
    assert history['Phi_sha256'] == sha256(REFERENCE)
    assert len(causal['rows']) == causal['actual_audited_games'] == 32
    protected = set(read(args.labels/'plan.json')['excluded_roots']) | set(history['protected_never_gradient']) | set(SCREEN)
    protected.update(s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds'])
    checksum = sha256(args.history/'targets.npz')
    assert checksum == outcome['dataset_sha256'] == history['dataset_sha256']
    with np.load(args.history/'targets.npz', allow_pickle=False) as f:
        old = {k: f[k] for k in f.files}
    measured = {(int(s),int(i),int(a)): j for j,(s,i,a) in enumerate(zip(old['seed'],old['origin'],old['action']))}
    sources = {r['seed']: r for r in causal['rows']}
    reference_entry = {}
    rows, checks, seen = [], [], set()
    verified_files = {}
    for path, source in history['new_measurement_sources'].items():
        file = Path(path)
        assert sha256(file) == source['sha256']
        verified_files[path] = source['sha256']
        cases = read(file)
        assert cases['training_only']
        for group in cases['rows']:
            seed = group['seed']
            assert 37700 <= seed < 37732
            if seed in protected:
                continue
            origin = sources[seed]
            assert origin['all_physical_actions_equal_reference'] and group['Phi_clear'] == origin['normal_cleared']
            folder = Path(origin['source'])
            if seed not in reference_entry:
                assert sha256(folder/'episode.json') == origin['record_sha256']
                reference_entry[seed] = entry(folder/'trajectory.npz', origin['trajectory_sha256'])
            before = reference_entry[seed]
            for arm in group['actual_arms']:
                first = arm['first_proposal']
                key = seed, first['index'], first['action']
                assert key not in seen and key in measured
                seen.add(key)
                j = measured[key]
                path = Path(arm['path'])
                audit = path/'audit'/'verification.json'
                course = path/'physical8'
                proof = read(audit)
                episode = read(course/'episode.json')
                assert sha256(audit) == arm['audit_sha256'] and sha256(course/'episode.json') == proof['episode_sha256']
                assert proof['native_full576_replayed'] and proof['all_NN_actions_masks_memory_rewards_equal']
                assert proof['full_final_state_status_equal'] and episode['source_trajectory_sha256'] == origin['trajectory_sha256']
                assert episode['initial_forced_frames'] == 8 and episode['checkpoint_sha256'] == sha256(REFERENCE)
                assert episode['source_index'] == key[1] and episode['forced_action'] == key[2]
                assert int(episode['normal_cleared']) == int(proof['normal_cleared']) == old['ending'][j]
                assert int(group['Phi_clear']) == old['phi'][j] and first['prior_action'] == old['prior'][j]
                after = entry(course/'trajectory.npz', episode['trajectory_sha256'])
                if after[0]:
                    assert (proof['entry6B']['lives_remaining'], proof['entry6B']['bombs_remaining']) == after[1:]
                else:
                    assert proof['entry6B'] is None
                rows.append((j, before, after))
                checks.append({'seed': seed, 'index': key[1], 'action': key[2], 'source': str(path),
                    'audit_sha256': arm['audit_sha256'], 'entry_before': before, 'entry_after': after})
    assert len(rows) >= 60
    ids = np.array([r[0] for r in rows])
    before, after = (np.asarray([r[i] for r in rows]) for i in (1,2))
    assert set(old['seed'][ids]).isdisjoint(protected)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out/Path(__file__).name)
    path = args.out/'phi_ending_targets.npz'
    np.savez_compressed(path, **{key: value[ids] for key,value in old.items()}, phi_entry_6B=before, option_entry_6B=after)
    save_json(args.out/'plan.json', {'training_only': True, 'excluded_roots': sorted(protected),
        'source_sha256': sha256(__file__), 'sealed_terminal_targets_sha256': checksum, 'source_audits': verified_files,
        'source_cohort_sha256': sha256(args.cohort/'verification.json'), 'Phi_sha256': sha256(REFERENCE),
        'scope': 'one same-shoot physical8 proposal followed by Phi; preserve this regime separately from repeated student'})
    result = {'training_only': True, 'actual_branches': len(rows), 'actual_roots': len(set(old['seed'][ids])),
        'audited_outcome_changes': int((old['phi'][ids] != old['ending'][ids]).sum()),
        'actual_resource_changes': int((before != after).any(-1).sum()), 'gradient_updates': 0,
        'dataset_sha256': sha256(path)}
    save_json(args.out/'verification.json', {**result,'rows': checks})
    print('Phi ending resource targets', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('history','cohort','labels','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    main(args)
