"""Replay all active states in complete Phi wins for the frozen576 action body."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

BODY = Path('.tmp_v1290_incremental_body_training_20261201/raw_policy.ts')


@lru_cache(maxsize=1)
def actor():
    torch.set_num_threads(1)
    return torch.jit.load(str(BODY)).eval()


def replay_and_select(job):
    label, source, indices, _ = job
    _, path = replay.attach(job)
    with np.load(path, allow_pickle=False) as d:
        values = d['features'].copy()
    with np.load(Path(source) / 'trajectory.npz', allow_pickle=False) as d:
        reference_actions = d['action'][indices].copy()
    proposed, margins = [], []
    with torch.no_grad():
        for x in torch.from_numpy(values).split(256):
            logits = actor()(x)[0]
            top = logits.topk(2, dim=-1).values
            proposed.append(logits.argmax(-1).numpy())
            margins.append((top[:, 0] - top[:, 1]).numpy())
    proposed, margins = np.concatenate(proposed), np.concatenate(margins)
    selected = (proposed != reference_actions) | (margins < .001)
    folder = Path(path).parent
    np.savez_compressed(folder / 'preservation.npz', features=values[selected], source_indices=indices[selected],
                        reference_action=reference_actions[selected], proposed_action=proposed[selected])
    record = {'label': label, 'source': str(source), 'source_record_sha256': sha256(Path(source) / 'episode.json'),
              'body_sha256': sha256(BODY), 'all_active_states_examined': len(indices),
              'actual_proposed_disagreements': int((proposed != reference_actions).sum()),
              'preservation_rows': int(selected.sum()), 'native_replay_verification': str(folder / 'verification.json'),
              'native_replay_verification_sha256': sha256(folder / 'verification.json'),
              'filtered_path': str(folder / 'preservation.npz'), 'filtered_sha256': sha256(folder / 'preservation.npz')}
    save_json(folder / 'selection.json', record)
    print('all-stage winning action coverage', label, len(indices), 'examined;', int(selected.sum()), 'potential changes', flush=True)
    return record


def main(args):
    args.out.mkdir(exist_ok=False)
    (args.out / 'shards').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    replay.OUT = args.out
    assert sha256(BODY) == '3198c6c34da4049baae4a825a5af4ea46dd2f0ee644a243a14d97b6b51d4725a'
    meta = json.loads(Path('.tmp_v1141_collision_labels_20261130/manifest.json').read_text())
    dev = set(json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'])
    jobs, records = [], []
    for item in meta['baseline_sources']:
        source = Path(item['source'])
        path = source / 'episode.json'
        assert sha256(path) == item['record_sha256']
        row = json.loads(path.read_text())
        assert row['seed'] < 38000 and row['seed'] not in dev
        assert row['checkpoint_sha256'] == sha256(REFERENCE)
        if not row['normal_cleared']:
            continue
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
            x = d['features'].copy()
        assert x.shape[1] == 522
        early = ((x[:, 164] > .5) | (x[:, 165] > .5)) & (x[:, 8] > .5)
        late = (x[:, 167] > .5) & ((x[:, 8] > .5) | (x[:, 11] > .5))
        indices = np.flatnonzero((early | late) & (x[:, 3] == 0))
        indices = indices[indices >= 2]
        if not len(indices):
            continue
        label = f'complete-win-{row["seed"]}'
        jobs.append((label, source, indices, x[indices]))
        records.append({'seed': row['seed'], 'source': str(source), 'source_record_sha256': item['record_sha256'],
                        'active_rows': len(indices), 'early_rows': int(early[indices].sum()), 'late_rows': int(late[indices].sum())})
    assert len(jobs) == len({r['seed'] for r in records}) == 123
    save_json(args.out / 'plan.json', {'reference_sha256': sha256(REFERENCE), 'body_sha256': sha256(BODY),
        'sources': records, 'all_active_rows': sum(len(j[2]) for j in jobs), 'workers': 4,
        'scope': 'every active4B/5/6B zeroBomb state on123 actual complete Phi wins; actual current576 replay then frozen-body disagreements plus1e-3 near ties; include legal losses, not96safety; no dev/final'})
    checks = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(replay_and_select, job) for job in jobs]):
            checks.append(future.result())
            save_json(args.out / 'progress.json', {'completed': len(checks), 'total': 123,
                'examined': sum(r['all_active_states_examined'] for r in checks),
                'selected': sum(r['preservation_rows'] for r in checks)})
    arrays = []
    for record in sorted(checks, key=lambda r: r['label']):
        assert sha256(Path(record['filtered_path'])) == record['filtered_sha256']
        with np.load(record['filtered_path'], allow_pickle=False) as d:
            arrays.append(d['features'].copy())
    anchors = np.concatenate(arrays)
    np.savez_compressed(args.out / 'anchors.npz', features=anchors)
    save_json(args.out / 'manifest.json', {'sources': sorted(checks, key=lambda r: r['label']), 'rows': len(anchors),
        'anchors_sha256': sha256(args.out / 'anchors.npz'), 'body_sha256': sha256(BODY),
        'reference_sha256': sha256(REFERENCE), 'all_winning_active_states_examined': sum(r['all_active_states_examined'] for r in checks),
        'all_body_disagreements_included': True, 'all_peeks_zero_advance': True,
        'scope': 'complete current-body potential-change coverage on123 known full-winning training paths; not123 new wins or heldout acceptance'})
    print('all-stage winning disagreement anchors complete', len(anchors), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
