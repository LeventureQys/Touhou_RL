"""Compare serial and batched read-only H32 requests on actual native branches."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1371_onpolicy_option_counterfactuals import ForkCampaignEnv
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v1103_fork_teacher import BINARY
from tools.rl.v1058_terminal_branch_teacher import RECIPE
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v904_logic_learning import action_mask, save_json
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256


def receive_short_and_submit_long(env, ticket, action, recipe):
    state, short, cooldown, info, native = PhaseLogicEnv.receive_fast_step(env, ticket)
    long_ticket = None
    if not info['terminated'] and risk_active(state):
        assert recipe.horizon == 16
        env.prepare_step(0, 1)
        env._parameters(action, cooldown, replace(recipe, horizon=32), 3)
        long_ticket = env.channel.submit(mask=0, frames=0, operation=6)
    return state, short, cooldown, info, native, long_ticket


def receive_long_and_finish(env, pending):
    state, short, cooldown, info, native, ticket = pending
    if ticket is None:
        vector = np.r_[short, np.zeros(54, np.float32)].astype(np.float32)
    else:
        other, reply = env.channel.receive(ticket)
        long = env._observation()
        assert other == state and reply['hash'] == info['reply']['hash'] and int(reply['advanced']) == 0
        assert np.array_equal(short[:339], long[:339]) and np.array_equal(short[393:], long[393:])
        assert env.status() == native
        vector = np.r_[short, long[339:393]].astype(np.float32)
    return state, vector, cooldown, info, native


def group(parent, template, out, choices, previous, cooldown, features, actions, lengths, cases, parallel):
    with ExitStack() as stack:
        rows = []
        for choice in choices:
            env = stack.enter_context(ForkCampaignEnv(parent, template, out / f'option-{choice:02d}'))
            state, vector, _ = env.observe(previous, cooldown, RECIPE)
            assert np.array_equal(vector, features[choice, 0])
            rows.append({'env': env, 'choice': choice, 'vector': vector, 'cooldown': cooldown})
        start = time.perf_counter(); decisions = long_requests = 0
        for i in range(int(lengths[choices].max())):
            active = [row for row in rows if i < lengths[row['choice']]]
            jobs = []
            for row in active:
                choice = row['choice']; env = row['env']
                assert np.array_equal(row['vector'], features[choice, i]), (parallel, choice, i, 'actual576 input')
                action = int(actions[choice, i])
                jobs.append((row, action, env.submit_fast_step(action, action_mask(action), row['cooldown'], RECIPE, 2)))
            if parallel:
                pending = [(row, receive_short_and_submit_long(row['env'], ticket, action, RECIPE)) for row, action, ticket in jobs]
                results = [(row, receive_long_and_finish(row['env'], value)) for row, value in pending]
            else:
                results = [(row, row['env'].receive_fast_step(ticket)) for row, action, ticket in jobs]
            for row, value in results:
                state, vector, cd, info, native = value
                choice = row['choice']; decisions += 1
                long_requests += int(not info['terminated'] and risk_active(state))
                if i + 1 < lengths[choice]:
                    assert np.array_equal(vector, features[choice, i + 1]), (parallel, choice, i, 'actual576 output')
                else:
                    difference = {k: [cases[choice]['final_state'][k], v] for k, v in state.items() if v != cases[choice]['final_state'][k]}
                    assert set(difference).issubset({'stage_generation'}), difference
                    assert native == cases[choice]['native']
                row.update(vector=vector, cooldown=cd)
        elapsed = time.perf_counter() - start
        audio = []
        for row in rows:
            row['env'].close(); audio.extend(row['env'].audio)
        return {'parallel_H32': parallel, 'seconds': elapsed, 'actual_decisions': decisions,
            'H32_requests': long_requests, 'all_actual576_equal': True, 'all_native_finals_equal': True, 'audio': audio}


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    record = json.loads((args.query / 'verification.json').read_text())
    assert sha256(args.query / 'trace.npz') == record['trace_sha256']
    source = Path(record['source']); row = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'episode.json') == record['source_record_sha256']
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in ('features', 'action', 'mask', 'frame', 'stage')}
    with np.load(args.query / 'trace.npz', allow_pickle=False) as data:
        features, actions, lengths = [data[k].copy() for k in ('features', 'action', 'lengths')]
    assert len(args.choices) >= 2 and len(set(args.choices)) == len(args.choices) and all(0 <= c < 37 for c in args.choices)
    results = []
    with CampaignLogicEnv(BINARY, '/root/v400-data/game', args.out / 'parent') as parent:
        state, vector, previous, cd = restore(parent, row, arrays, record['source_index'])
        assert all(np.array_equal(vector, features[c, 0]) for c in args.choices)
        engine = AttachedBranches(parent); frozen_hash, frozen_state = engine.hash(), parent.state(); template = engine.park()
        for repeat in range(args.repeats):
            for parallel in ((False, True) if repeat % 2 == 0 else (True, False)):
                folder = args.out / f'repeat-{repeat}-parallel-{int(parallel)}'
                result = group(parent, template, folder, args.choices, previous, cd,
                    features, actions, lengths, record['cases'], parallel)
                assert engine.hash() == frozen_hash and parent.state() == frozen_state
                results.append(result)
                print('actual serial/parallel H32', repeat, parallel, result['seconds'], result['actual_decisions'], flush=True)
        parent.close()
        audio = parent.audio
    serial = float(np.median([r['seconds'] for r in results if not r['parallel_H32']]))
    parallel = float(np.median([r['seconds'] for r in results if r['parallel_H32']]))
    save_json(args.out / 'verification.json', {'source_query': str(args.query), 'source_query_sha256': sha256(args.query / 'verification.json'),
        'binary_sha256': sha256(BINARY), 'choices': args.choices, 'repeats': args.repeats, 'groups': results,
        'serial_median_seconds': serial, 'parallel_median_seconds': parallel, 'measured_speed_ratio': serial / parallel,
        'all_actual576_and_native_finals_equal': True, 'parent_unchanged': True, 'audio': audio,
        'scope': 'native2f step plus same zero-advance H32; scheduling benchmark on selected real96f branches under current machine load; not full-training throughput or capability',
        'goal_complete': False})
    print('actual parallel H32 scheduling ratio', serial / parallel, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('query', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--choices', type=int, nargs='+', default=[0, 5, 11, 17, 23, 35])
    p.add_argument('--repeats', type=int, default=3)
    main(p.parse_args())
