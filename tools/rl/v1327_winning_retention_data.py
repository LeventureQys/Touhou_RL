"""Retain teacher corrections, old wins and the current student's actual full wins."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.logic import sha256

SAMPLING = Path('.tmp_v1325_preserved_binary_sampling_20261201')
SOURCE = Path('.tmp_v1305_selected_preservation_gate_20261201')
DATA = Path('.tmp_v1298_campaign_preservation_data_20261201')
GATE = Path('.tmp_v1298_campaign_preservation_gate_20261201')


def frozen_components(model, x):
    priors, relative, scores, predictions, proposed_actions = [], [], [], [], []
    with torch.inference_mode():
        for values in torch.from_numpy(x).split(256):
            p, q, rel, score = model.components(values)
            p, q, rel, score = p.clone(), q.clone(), rel.clone(), score.clone()
            pa, qa = p.topk(2, dim=-1).values, q.topk(2, dim=-1).values
            boundary = ((pa[:, 0] - pa[:, 1] < 1e-4) | (qa[:, 0] - qa[:, 1] < 1e-4)
                        | ((score.sigmoid() - model.seed_threshold).abs() < 1e-4))
            for i in torch.nonzero(boundary).flatten().tolist():
                p[i], q[i], rel[i], score[i] = model.components(values[i])
            a, b = p.argmax(-1), q.argmax(-1)
            pred = torch.where(score.sigmoid() > model.seed_threshold, b, a)
            priors.append(p.numpy().copy())
            relative.append(rel.numpy().copy())
            scores.append(score.numpy().copy())
            predictions.append(pred.numpy().copy())
            proposed_actions.append(b.numpy().copy())
    return tuple(np.concatenate(items) for items in (priors, relative, scores, predictions, proposed_actions))


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    save_json(args.out / 'waiting_plan.json', {
        'fixed_training_panel': str(SOURCE / 'training-results.json'),
        'retention_dataset': str(DATA), 'initial': str(SAMPLING / 'initial.ts'),
        'scope': 'wait for all128 existing training outcomes; retain actual wins and all failures in provenance; no development/final labels',
    })
    deadline = time.monotonic() + 21600
    while not (SOURCE / 'training-results.json').exists() or not (SAMPLING / 'plan.json').exists():
        if (SAMPLING / 'execution_failure.json').exists():
            raise RuntimeError('preserved initial policy preparation failed')
        if time.monotonic() > deadline:
            raise TimeoutError('complete frozen128 training panel required')
        time.sleep(10)
    while True:
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))) * 1024
        if available >= 6 * 1024 ** 3:
            break
        if time.monotonic() > deadline:
            raise TimeoutError('6GiB host memory required before loading verified retention data')
        time.sleep(10)
    model = torch.jit.load(str(SAMPLING / 'initial.ts')).eval()
    sample_plan = json.loads((SAMPLING / 'plan.json').read_text())
    identity = sha256(SOURCE / 'policy.ts')
    assert sample_plan['seed_checkpoint_sha256'] == identity
    meta = json.loads((DATA / 'manifest.json').read_text())
    assert sha256(DATA / 'gate.npz') == meta['gate_sha256']
    seed = torch.jit.load(str(SOURCE / 'policy.ts')).eval()
    assert meta['body_sha256'] == str(seed.body_sha256)
    del seed
    with np.load(GATE / 'arbitration.npz', allow_pickle=False) as data:
        effective = data['effective_disagreement'].copy()
    with np.load(DATA / 'gate.npz', allow_pickle=False) as data:
        labels = data['intervene'].copy()
        mask = (labels > .5) | effective
        base_x = data['features'][mask].copy()
        base_y = labels[mask].copy()
    assert len(base_x) == 115548 and int(base_y.sum()) == 6964
    p, rel, score, pred, proposed = frozen_components(model, base_x)
    expected = np.where(base_y > .5, proposed, p.argmax(-1))
    assert np.array_equal(pred, expected), 'retention baseline must match its own old labels before PPO'
    xs, ys, priors, relatives = [base_x], [base_y], [p], [rel]
    training = json.loads((SOURCE / 'training-results.json').read_text())
    roots = json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())['training_roots']
    assert len(training['episodes']) == len(roots) == 128
    assert {r['seed'] for r in training['episodes']} == set(roots)
    dev = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert not set(roots) & (set(dev) | set(range(36676, 36692))) and max(roots) < 38000
    records = []
    for old in training['episodes']:
        folder = SOURCE / 'training' / f'campaign-{old["seed"]}'
        row = json.loads((folder / 'episode.json').read_text())
        assert row == old and row['checkpoint_sha256'] == identity
        assert row['mode'] == 'student' and row['warm_prefix'] is None and row['start_stage'] == 0
        assert row['reset_state']['stage'] == 0 and row['teacher_fork'] is None
        assert row['forced_first_action'] is None and row['stochastic_decisions'] == 0
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
        assert all(all(c[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for c in row['audio'])
        assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
        item = {'seed': row['seed'], 'source': str(folder), 'record_sha256': sha256(folder / 'episode.json'),
                'trajectory_sha256': row['trajectory_sha256'], 'normal_cleared': row['normal_cleared'], 'retention_rows': 0}
        if row['normal_cleared']:
            with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
                source_x = data['features']
                active = model.inner.active(torch.from_numpy(source_x)).numpy()
                x = source_x[active].copy()
                actions = data['action'][active].copy()
            del source_x
            if len(x):
                p, rel, score, pred, proposed = frozen_components(model, x)
                assert np.array_equal(pred, actions), (row['seed'], 'actual source NN disagreement on current active states')
                a = p.argmax(-1)
                keep = a != proposed
                xs.append(x[keep])
                ys.append((actions[keep] != a[keep]).astype(np.float32))
                priors.append(p[keep])
                relatives.append(rel[keep])
                item.update(active_states_checked=len(x), retention_rows=int(keep.sum()),
                            positive_rows=int((actions[keep] != a[keep]).sum()), source_action_mismatches=0)
        records.append(item)
        save_json(args.out / 'progress.json', {'outcomes_checked': len(records), 'total': 128,
            'winning_paths_checked': sum(r['normal_cleared'] for r in records),
            'current_winning_retention_rows': sum(r['retention_rows'] for r in records)})
    x, y, p, rel = (np.concatenate(items) for items in (xs, ys, priors, relatives))
    np.savez_compressed(args.out / 'retention.npz', features=x, intervene=y,
                        frozen_prior_logits=p, frozen_proposed_relative=rel)
    save_json(args.out / 'manifest.json', {
        'seed_checkpoint_sha256': identity, 'initial_checkpoint_sha256': sha256(SAMPLING / 'initial.ts'),
        'body_sha256': meta['body_sha256'], 'source_gate_manifest_sha256': sha256(DATA / 'manifest.json'),
        'source_arbitration_sha256': sha256(GATE / 'arbitration.npz'),
        'complete_training_results_sha256': sha256(SOURCE / 'training-results.json'),
        'rows': len(x), 'positive_rows': int(y.sum()), 'negative_rows': int((y < .5).sum()),
        'original_teacher_positive_rows': int(base_y.sum()), 'original_effective_rows': len(base_x),
        'current_training_winning_paths': sum(r['normal_cleared'] for r in records),
        'current_winning_active_states_checked': sum(r.get('active_states_checked', 0) for r in records),
        'current_winning_retention_rows': sum(r['retention_rows'] for r in records),
        'all_current_winning_source_actions_match': True, 'all_initial_retention_labels_match': True,
        'retention_sha256': sha256(args.out / 'retention.npz'), 'source_outcomes': records,
        'scope': 'teacher correction/known-win replay plus current frozen student complete training wins; cache only frozen current-observation expert arithmetic; all128 outcomes explicit, no heldout labels or fresh native capability claim',
    })
    print('complete winning-retention data', len(x), 'rows;', int(y.sum()), 'positive actions', flush=True)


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
