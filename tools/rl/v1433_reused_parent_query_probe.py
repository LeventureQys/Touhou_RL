"""Compare full real37 sampling with a forward-only reused parent and parallel replays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1412_lastlife_counterfactuals import probe_group, collect_query as original_query, PHI
from tools.rl.v1371_onpolicy_option_counterfactuals import independent_case
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v1103_fork_teacher import BINARY as FORK_BINARY
from tools.rl.v1058_terminal_branch_teacher import RECIPE
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.logic import sha256, require_muted


def restore_incremental(env, row, arrays, index, last_index):
    if last_index is None:
        return restore(env, row, arrays, index)
    assert index > last_index >= 2
    assert env.frames == int(arrays['frame'][last_index - 1])
    duration = np.diff(np.r_[0, arrays['frame']])[last_index:index]
    masks = np.repeat(arrays['mask'][last_index:index], duration).astype(np.uint16)
    assert len(masks) >= 2
    if len(masks) > 2:
        env.sequence(masks[:-2])
    cooldown = round(float(arrays['features'][index - 1, 393]) * 32)
    state, current, _ = env.observe(int(arrays['action'][index - 2]), cooldown, RECIPE)
    assert np.array_equal(current, arrays['features'][index - 1])
    env.fast_step(int(arrays['action'][index - 1]), int(arrays['mask'][index - 1]), cooldown, RECIPE, 2)
    previous = int(arrays['action'][index - 1]); cooldown = round(float(arrays['features'][index, 393]) * 32)
    state, vector, _ = env.observe(previous, cooldown, RECIPE)
    assert env.frames == int(arrays['frame'][index - 1]) and np.array_equal(vector, arrays['features'][index])
    return state, vector, previous, cooldown


def collect_query(parent, source, row, arrays, index, last_index, model, output, horizon):
    output.mkdir(exist_ok=False)
    state, vector, previous, cooldown = restore_incremental(parent, row, arrays, index, last_index)
    assert risk_active(state) and bool(arrays['option_decision'][index])
    engine = AttachedBranches(parent)
    frozen_hash, frozen_state = engine.hash(), parent.state()
    debug = parent.client.debug()
    assert debug['threads'] == '1' and debug['subthread'] == debug['setupState'] == '0', debug
    template = engine.park()
    results = []
    for begin in range(0, 37, 6):
        results.extend(probe_group(parent, template, output / f'group-{begin:02d}', list(range(begin, min(37, begin + 6))),
            previous, cooldown, model, vector, horizon))
        assert engine.hash() == frozen_hash and parent.state() == frozen_state
    assert len(results) == 37 and [r['option_id'] for r in results] == list(range(37))
    selected = int(arrays['option'][index])
    assert selected == 0, 'source must be the actual originalPhi trajectory'
    actual = results[0]
    original_commit = min(len(actual['actions']), len(arrays['action']) - index)
    for step in range(original_commit):
        assert actual['actions'][step] == int(arrays['action'][index + step]), (index, step, 'full Phi96 control')
        assert np.array_equal(actual['features'][step], arrays['features'][index + step]), (index, step, 'full Phi96 input576')
    # Two independently reset ordinary actors replay the actual chosen
    # inputs, covering both the dynamic baseline and a distinct movement.
    checked = [0, selected if selected != 0 else 36]
    with ThreadPoolExecutor(max_workers=2) as pool:
        independent = list(pool.map(lambda choice: independent_case(row, arrays, index, results[choice], output / f'independent-{choice:02d}'), checked))
    assert engine.hash() == frozen_hash and parent.state() == frozen_state
    require_muted(parent.data)
    features = np.zeros((37, horizon, 576), np.float32)
    actions = np.full((37, horizon), -1, np.int16)
    lengths = np.array([len(r['actions']) for r in results], np.int64)
    scores = np.asarray([r['score'] for r in results], np.float64)
    for i, result in enumerate(results):
        features[i, :lengths[i]] = result['features']
        actions[i, :lengths[i]] = result['actions']
    np.savez_compressed(output / 'trace.npz', features=features, action=actions, lengths=lengths,
        native_scores=scores, initial_features=vector)
    record = {'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
        'source_trajectory_sha256': row['trajectory_sha256'], 'seed': row['seed'], 'source_index': index,
        'original576_equal': True, 'original_selected_option': selected, 'original_commit_decisions_equal': original_commit,
        'origin_frame': int(arrays['frame'][index - 1]), 'trace_sha256': sha256(output / 'trace.npz'),
        'parent_hash_unchanged': True, 'independent_cases': independent, 'parent_audio': parent.audio + [require_muted(parent.data)],
        'prefix_reused_from_source_index': last_index, 'two_ordinary_replays_concurrent': True,
        'cases': [{'option': r['option_id'], 'score': r['score'], 'decisions': len(r['actions']),
            'final_state': r['state'], 'native': r['status'], 'audio': r['audio']} for r in results],
        'scope': 'actual fixed32f with deployed scope-exit cancellation, then originalPhi until96f; option0 is dynamicPhi every2f; training counterfactuals, not completeNormal capability'}
    save_json(output / 'verification.json', record)
    return vector, scores, record


def main(args):
    args.out.mkdir(exist_ok=False)
    (args.out / 'original').mkdir()
    (args.out / 'optimized').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    indices = sorted(set(args.indices)); assert len(indices) == len(args.indices) and 2 <= len(indices) <= 8
    row = json.loads((args.source / 'episode.json').read_text())
    assert row['natural_start'] and row['warm_prefix'] is None and row['mode'] == 'student'
    assert sha256(args.source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(args.source / 'trajectory.npz', allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage', 'option', 'option_decision', 'native_deaths_delta')}
    model = torch.jit.load(str(PHI)).eval()
    records, original_seconds = [], []
    for index in indices:
        start = time.perf_counter()
        original_query(args.source, row, arrays, index, model, args.out / 'original' / f'row-{index}', 48)
        original_seconds.append(time.perf_counter() - start)
    optimized_seconds = []; start = time.perf_counter(); last = None
    with CampaignLogicEnv(FORK_BINARY, '/root/v400-data/game', args.out / 'persistent-parent') as parent:
        for index in indices:
            then = time.perf_counter()
            x, score, record = collect_query(parent, args.source, row, arrays, index, last, model,
                args.out / 'optimized' / f'row-{index}', 48)
            optimized_seconds.append(time.perf_counter() - then); last = index
            with np.load(args.out / 'original' / f'row-{index}' / 'trace.npz', allow_pickle=False) as old, np.load(args.out / 'optimized' / f'row-{index}' / 'trace.npz', allow_pickle=False) as new:
                assert old.files == new.files
                assert all(np.array_equal(old[k], new[k]) for k in old.files), index
            records.append({'index': index, 'all37_actual_traces_equal': True,
                'parent_hash_unchanged': record['parent_hash_unchanged'], 'two_independent_native576_replays': record['independent_cases']})
            print('reused natural parent real37 query equal', index, optimized_seconds[-1], flush=True)
        parent.close(); audio = parent.audio
    optimized_total = time.perf_counter() - start
    save_json(args.out / 'verification.json', {'source': str(args.source), 'source_record_sha256': sha256(args.source / 'episode.json'),
        'indices': indices, 'original_query_seconds': original_seconds, 'optimized_query_seconds': optimized_seconds,
        'original_total_seconds': sum(original_seconds), 'optimized_total_with_parent_lifetime_seconds': optimized_total,
        'measured_complete_query_ratio': sum(original_seconds) / optimized_total,
        'same_all37_traces': records, 'audio': audio, 'no_state_write_no_resource_change': True,
        'same_two_ordinary_native_replays_per_query': True, 'data_rows_added_to_training': 0,
        'scope': 'actual repeated known queries for sampler throughput/fidelity; parent advances only original natural inputs; not new independent capability', 'goal_complete': False})
    print('complete real37 reused-parent ratio', sum(original_seconds) / optimized_total, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True); p.add_argument('--indices', type=int, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
