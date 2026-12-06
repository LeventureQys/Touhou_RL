"""Verify actual alternative-action outcomes on the fixed48 gradient teacher roots."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    collection = Path('.tmp_v1291_teacher_continuation_20261201')
    records = {r['seed']: r for r in json.loads((collection / 'progress.json').read_text())['records']}
    gradient = list(range(36628, 36676))
    assert set(gradient) <= records.keys()
    sources, queries = [], []
    for seed in gradient:
        record = records[seed]
        assert record['verified_normal_clear']
        source, proof = Path(record['selected_source']), Path(record['selected_proof'])
        assert source.resolve().is_relative_to(ROOT.resolve()) and proof.resolve().is_relative_to(ROOT.resolve())
        row = json.loads((source / 'episode.json').read_text())
        check = json.loads((proof / 'verification.json').read_text())
        attempt = next(a for a in record['attempts'] if a.get('proof_exit_code') == 0)
        assert sha256(source / 'episode.json') == attempt['source_record_sha256']
        assert sha256(proof / 'verification.json') == attempt['verification_sha256']
        assert check['all_per_frame_hashes_equal'] and check['per_frame_mismatches'] == 0
        assert row['normal_cleared'] and row['reset_state']['stage'] == 0
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
            features, frames = data['features'].copy(), data['frame'].copy()
        query_root = source / 'query_labels'
        assert query_root.is_dir()
        source_queries = []
        for folder in sorted(query_root.iterdir(), key=lambda p: p.name):
            if not folder.is_dir():
                continue
            target = folder / 'outcomes.json'
            result = json.loads(target.read_text())
            observation = folder / 'observation.npy'
            assert sha256(observation) == result['observation_sha256']
            x = np.load(observation, allow_pickle=False)
            assert x.shape == (522,) and np.isfinite(x).all()
            origin = int(result['origin_frame'])
            at = int(np.searchsorted(frames, origin + 2))
            assert at < len(frames) and frames[at] == origin + 2
            assert np.array_equal(features[at], x), (seed, folder.name, 'actual parent input mismatch')
            cases = result['cases']
            alternatives = [r for r in cases if r['forced_action'] is not None]
            assert len(cases) == 37 and len(alternatives) == 36
            actions = [int(r['forced_action']) for r in alternatives]
            assert len(set(actions)) == 36 and {a // 4 for a in actions} == set(range(18))
            assert all(len(r['score']) == 6 and r['score'][1] >= 0 and r['score'][2] in (0, 1) for r in cases)
            safe = [int(r['forced_action']) for r in alternatives if r['score'][1] == 0 and r['score'][2] == 0]
            early = bool((x[164] > .5 or x[165] > .5) and x[8] > .5)
            late = bool(x[167] > .5 and (x[8] > .5 or x[11] > .5))
            eligible = (early or late) and x[3] == 0
            item = {'seed': seed, 'label': folder.name, 'source': str(source), 'parent_source_index': at,
                'origin_frame': origin, 'outcomes': str(target), 'outcomes_sha256': sha256(target),
                'observation': str(observation), 'observation_sha256': result['observation_sha256'],
                'query_horizon_frames': result['query_horizon_frames'], 'alternative_actions': len(alternatives),
                'safe_alternative_actions': len(safe), 'multiple_safe_alternatives': len(safe) > 1,
                'current_zero_bomb_scope': bool(eligible), 'bombs': float(x[3] * 8),
                'actual_parent_observation_equal': True,
                'scope': 'real short-horizon native counterfactual labels; not complete Normal action-value truth'}
            queries.append(item)
            source_queries.append(item)
        sources.append({'seed': seed, 'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
            'trajectory_sha256': row['trajectory_sha256'], 'proof_sha256': sha256(proof / 'verification.json'),
            'query_states': len(source_queries), 'eligible_query_states': sum(r['current_zero_bomb_scope'] for r in source_queries)})
        save_json(args.out / 'progress.json', {'teacher_roots_checked': len(sources), 'total': 48,
            'actual_query_states': len(queries), 'actual_alternative_outcomes': sum(r['alternative_actions'] for r in queries)})
        print('actual counterfactual origins verified', seed, len(source_queries), len(sources), '/48', flush=True)
    save_json(args.out / 'manifest.json', {'gradient_roots': gradient,
        'excluded_validation_roots': list(range(36676, 36692)), 'sources': sources, 'queries': queries,
        'actual_query_states': len(queries), 'actual_alternative_outcomes': sum(r['alternative_actions'] for r in queries),
        'query_states_with_multiple_safe_alternatives': sum(r['multiple_safe_alternatives'] for r in queries),
        'query_states_without_safe_alternatives': sum(r['safe_alternative_actions'] == 0 for r in queries),
        'current_zero_bomb_query_states': sum(r['current_zero_bomb_scope'] for r in queries),
        'all_query_observations_equal_actual_parent_inputs': True,
        'scope': 'training-only existing actual alternative-action outcomes, exact current parent states and immutable source proof; no new engine/SGD, no heldout labels or final capability claim'})
    print('counterfactual training inventory complete', len(queries), 'states;', sum(r['alternative_actions'] for r in queries), 'alternatives', flush=True)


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
