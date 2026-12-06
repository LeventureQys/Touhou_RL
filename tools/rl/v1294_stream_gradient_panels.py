"""Append fixed next16 training roots at a time after real full-input proofs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v1256_campaign_teacher_data import selected_source
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def append_panel(old, folder, records, seeds, prior_roots):
    folder.mkdir(exist_ok=False)
    (folder / 'shards').mkdir()
    items, failures = [], []
    for seed in seeds:
        record = records[seed]
        if not record.get('verified_normal_clear'):
            failures.append(record)
            continue
        source, proof = Path(record['selected_source']), Path(record['selected_proof'])
        attempt = next(a for a in record['attempts'] if a.get('proof_exit_code') == 0)
        assert sha256(source / 'episode.json') == attempt['source_record_sha256']
        assert sha256(proof / 'verification.json') == attempt['verification_sha256']
        row = json.loads((source / 'episode.json').read_text())
        check = json.loads((proof / 'verification.json').read_text())
        assert check['all_per_frame_hashes_equal'] and check['per_frame_mismatches'] == 0 and check['seed'] == seed
        assert row['normal_cleared'] and row['reset_state']['stage'] == 0
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        items.append({'seed': seed, 'source': str(source), 'record_sha256': sha256(source / 'episode.json'),
                      'kind': 'expanded_full_reactive', 'verification': str(proof / 'verification.json'),
                      'verification_sha256': sha256(proof / 'verification.json')})
    assert items, 'No physically verified successful paths; do not fabricate labels'
    save_json(folder / 'selection_plan.json', {'fixed_roots': seeds, 'successful_paths': len(items),
        'failures': failures, 'prior_training_roots': prior_roots,
        'scope': 'all outcomes of the fixed numeric panel accounted for; successful verified paths only, failures explicitly retained'})
    with ProcessPoolExecutor(max_workers=4) as pool:
        prepared = list(pool.map(selected_source, items))
    replay.OUT = folder
    paths = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(replay.attach, p[0]) for p in prepared]):
            label, path = future.result()
            paths[label] = path
            save_json(folder / 'progress.json', {'native_replayed_sources': len(paths), 'total': len(prepared)})
    arrays = []
    for job, _, _, _ in prepared:
        with np.load(paths[job[0]], allow_pickle=False) as d:
            values = d['features'].copy()
        assert np.array_equal(values[:, :522], job[3])
        arrays.append(values)
    meta = json.loads((old / 'manifest.json').read_text())
    assert sha256(old / 'teacher_actions.npz') == meta['teacher_actions_sha256']
    assert sha256(old / 'gate.npz') == meta['gate_sha256']
    with np.load(old / 'teacher_actions.npz', allow_pickle=False) as d:
        x = np.concatenate([d['features'].copy()] + arrays)
        actions = np.concatenate([d['action'].copy()] + [p[1] for p in prepared])
        changed = np.concatenate([d['changed'].copy()] + [p[2] for p in prepared])
    with np.load(old / 'gate.npz', allow_pickle=False) as d:
        anchors = d['features'][meta['teacher_rows']:].copy()
    np.savez_compressed(folder / 'teacher_actions.npz', features=x, action=actions, changed=changed)
    np.savez_compressed(folder / 'gate.npz', features=np.r_[x, anchors],
                        intervene=np.r_[changed.astype(np.float32), np.zeros(len(anchors), np.float32)])
    save_json(folder / 'manifest.json', {**meta, 'teacher_rows': len(x), 'rows': len(x)+len(anchors),
        'positive': int(changed.sum()), 'source_changed_total': int(changed.sum()),
        'teacher_actions_sha256': sha256(folder / 'teacher_actions.npz'), 'gate_sha256': sha256(folder / 'gate.npz'),
        'sources': meta['sources'] + [p[3] for p in prepared], 'new_training_panel': prior_roots + seeds,
        'new_successful_sources': meta['new_successful_sources'] + len(prepared),
        'new_failed_teacher_records': meta.get('new_failed_teacher_records', []) + failures,
        'old_positive_rows': meta['positive'], 'old_manifest_sha256': sha256(old / 'manifest.json'),
        'scope': 'fixed additional gradient-training panel, real full natural teacher proofs and current576 replay; no internal-validation/dev/final labels'})
    print('fixed gradient data complete', len(prior_roots)+len(seeds), 'roots;', len(x)+len(anchors),
          'rows;', int(changed.sum()), 'actual corrections;', len(failures), 'new failures', flush=True)


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    protocol_path = args.collection / 'learning_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    gradient, validation = protocol['gradient_training_roots'], protocol['training_side_validation_roots']
    dev = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert gradient == list(range(36628, 36676)) and validation == list(range(36676, 36692))
    assert not set(gradient) & (set(validation) | set(dev)) and max(gradient) < 38000
    old = Path('.tmp_v1276_incremental_campaign_teacher_data_20261130')
    prior_roots = list(range(36628, 36644))
    assert json.loads((old / 'manifest.json').read_text())['new_training_panel'] == prior_roots
    save_json(args.out / 'plan.json', {'collection': str(args.collection), 'learning_protocol_sha256': sha256(protocol_path),
        'fixed_next_panels': [list(range(36644, 36660)), list(range(36660, 36676))],
        'excluded_internal_validation_roots': validation, 'old_dataset': str(old),
        'selection_source_sha256': sha256(ROOT / 'tools/rl/v1256_campaign_teacher_data.py'),
        'native_replay_source_sha256': sha256(ROOT / 'tools/rl/v1148_dual_collision_features.py'),
        'scope': 'wait all fixed-panel outcomes, append only true verified successes, retain all failures; no outcome-based seed replacement'})
    deadline = time.monotonic() + 21600
    for start in (36644, 36660):
        seeds = list(range(start, start+16))
        while True:
            records = json.loads((args.collection / 'progress.json').read_text())['records']
            selected = {r['seed']: r for r in records if r['seed'] in seeds}
            if set(selected) == set(seeds):
                break
            if time.monotonic() > deadline:
                raise TimeoutError('fixed next training panel outcomes not complete')
            time.sleep(10)
        folder = args.out / f'panel-{len(prior_roots)+16}'
        append_panel(old, folder, selected, seeds, prior_roots)
        old, prior_roots = folder, prior_roots + seeds
    save_json(args.out / 'completion.json', {'latest_dataset': str(old), 'gradient_roots': prior_roots,
        'held_out_internal_validation_roots': validation, 'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection', type=Path, default=Path('.tmp_v1291_teacher_continuation_20261201'))
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
