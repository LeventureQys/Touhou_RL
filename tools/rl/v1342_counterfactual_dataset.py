"""Replay verified teacher query origins and retain all37 real option outcomes."""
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
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

INVENTORY = Path('.tmp_v1341_counterfactual_inventory_20261201')


def main(args):
    args.out.mkdir(exist_ok=False)
    (args.out / 'shards').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    save_json(args.out / 'waiting_plan.json', {'inventory': str(INVENTORY), 'workers': 4,
        'scope': 'actual source-input replay, same native522 plus read-only current H32; all native alternative outcomes retained, no new future queries or SGD'})
    deadline = time.monotonic() + 21600
    while not (INVENTORY / 'manifest.json').exists():
        if (INVENTORY / 'execution_failure.json').exists():
            raise RuntimeError('verified counterfactual input inventory failed')
        if time.monotonic() > deadline:
            raise TimeoutError('complete actual48 source/query verification required')
        time.sleep(10)
    inventory = json.loads((INVENTORY / 'manifest.json').read_text())
    assert inventory['gradient_roots'] == list(range(36628, 36676))
    assert inventory['all_query_observations_equal_actual_parent_inputs']
    selected = [r for r in inventory['queries'] if r['current_zero_bomb_scope']]
    assert selected
    jobs = []
    grouped = []
    for seed in inventory['gradient_roots']:
        queries = [r for r in selected if r['seed'] == seed]
        assert queries
        source = Path(queries[0]['source'])
        row = json.loads((source / 'episode.json').read_text())
        assert row['checkpoint_sha256'] == sha256(REFERENCE)
        plan = json.loads((source / 'plan.json').read_text())
        assert plan['forced_frames'] == 32 and plan['repair_commit_frames'] == 8
        indices = np.asarray([r['parent_source_index'] for r in queries], np.int64)
        expected = np.stack([np.load(r['observation'], allow_pickle=False) for r in queries])
        label = f'counterfactual-{seed}'
        jobs.append((label, source, indices, expected))
        grouped.append((label, queries))
    replay.OUT = args.out
    paths = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(replay.attach, job) for job in jobs]):
            label, path = future.result()
            paths[label] = Path(path)
            save_json(args.out / 'progress.json', {'native_sources_replayed': len(paths), 'total': len(jobs)})
    xs, actions, scores, metadata = [], [], [], []
    for label, queries in grouped:
        path = paths[label]
        proof = json.loads(path.with_name('verification.json').read_text())
        assert proof['all_original522_equal'] and proof['all_peeks_zero_advance']
        assert sha256(path) == proof['features_sha256']
        with np.load(path, allow_pickle=False) as data:
            x = data['features'].copy()
        assert len(x) == len(queries)
        for i, query in enumerate(queries):
            assert np.array_equal(x[i, :522], np.load(query['observation'], allow_pickle=False))
            target = Path(query['outcomes'])
            assert sha256(target) == query['outcomes_sha256']
            raw = json.loads(target.read_text())
            baseline = [r for r in raw['cases'] if r['forced_action'] is None]
            alternatives = sorted([r for r in raw['cases'] if r['forced_action'] is not None],
                                  key=lambda r: (r['forced_action'] // 4, r['forced_action'] % 2))
            assert len(baseline) == 1 and len(alternatives) == 36
            ordered = baseline + alternatives
            act = np.asarray([-1] + [r['forced_action'] for r in alternatives], np.int64)
            assert np.array_equal(act[1:] // 4, np.repeat(np.arange(18), 2))
            assert np.array_equal(act[1:] % 2, np.tile([0, 1], 18))
            native = np.asarray([r['score'] for r in ordered], np.float64)
            assert native.shape == (37, 6) and np.isfinite(native).all()
            safe = (native[:, 1] == 0) & (native[:, 2] == 0)
            safe_moves = set((act[1:][safe[1:]] // 4).tolist())
            actions.append(act)
            scores.append(native)
            metadata.append({**query, 'replay_verification_sha256': sha256(path.with_name('verification.json')),
                             'safe_movement_choices': len(safe_moves),
                             'source_forced_frames': 32, 'teacher_actual_repair_commit_frames': 8})
        xs.append(x)
    x = np.concatenate(xs)
    action = np.stack(actions)
    native = np.stack(scores)
    safe = (native[:, :, 1] == 0) & (native[:, :, 2] == 0)
    reference = torch.jit.load(str(REFERENCE)).eval()
    prior = []
    with torch.inference_mode():
        for values in torch.from_numpy(x[:, :522]).split(256):
            logits = reference(values)[0]
            top = logits.topk(2, dim=-1).values
            for i in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
                logits[i] = reference(values[i])[0]
            prior.append(logits.numpy().copy())
    np.savez_compressed(args.out / 'counterfactuals.npz', features=x, candidate_action=action,
                        native_scores=native, safe96=safe, frozen_reference_logits=np.concatenate(prior))
    save_json(args.out / 'manifest.json', {
        'inventory_manifest_sha256': sha256(INVENTORY / 'manifest.json'), 'gradient_roots': inventory['gradient_roots'],
        'excluded_validation_roots': inventory['excluded_validation_roots'], 'rows': len(x), 'observation_features': 576,
        'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
        'option_encoding': '0=follow frozenPhi;1+move*2+bomb=forced move with source shoot bit;37columns',
        'counterfactual_forced_frames': 32, 'teacher_actual_repair_commit_frames': 8,
        'all_original522_equal': True, 'all_currentH32_reads_zero_advance': True,
        'alternative_outcomes': len(x) * 36, 'rows_with_multiple_safe_movement_choices': sum(r['safe_movement_choices'] > 1 for r in metadata),
        'rows_without_safe_alternative': int((safe[:, 1:].sum(-1) == 0).sum()),
        'counterfactuals_sha256': sha256(args.out / 'counterfactuals.npz'), 'queries': metadata,
        'scope': 'same actual current parent states with all37 recorded native short-horizon option outcomes; baseline is dynamicPhi, alternatives hold32f thenPhi, actual teacher commits8f; not full-game counterfactual reward or final capability evidence',
    })
    print('actual multi-option current-state data complete', len(x), 'states;', len(x) * 36, 'alternatives', flush=True)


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
