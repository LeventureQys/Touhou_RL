"""Re-measure all fixed-current teacher labels with the deployed eight-frame hold."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v1095_private_fork_probe import restore
from tools.rl import v1194_reactive_full_teacher as teacher
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_SHA
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def replay(source, episode, arrays, index, branches):
    for number, arm in enumerate(branches):
        with PhaseLogicEnv(BINARY, GAME, source/f'replay-{number}') as env:
            state, x, _, cooldown = restore(env, episode, arrays, index)
            for action, expected in zip(arm['actions'], arm['observations']):
                assert np.array_equal(x, expected)
                state, x, cooldown, _, status = env.fast_step(action, action_mask(action), cooldown, teacher.RECIPE, 2)
            assert status == arm['status']
            fields = ('deaths','lives_remaining','bombs_remaining','player_state')
            assert all(state[name] == arm['state'][name] for name in fields)


def examine(seed, source, entries, out, *, stage=7):
    torch.set_num_threads(1)
    episode = read(source/'episode.json')
    assert episode['seed'] == seed and episode['normal_cleared']
    assert sha256(source/'trajectory.npz') == episode['trajectory_sha256']
    with np.load(source/'trajectory.npz', allow_pickle=False) as data:
        arrays = {k: data[k] for k in ('features','frame','mask','action','stage')}
    model = torch.jit.load(str(REFERENCE)).eval()
    rows = []
    for order, (index, action, base_fatal, hold_fatal) in enumerate(entries):
        target = out/f'index-{index}'
        with PhaseLogicEnv(teacher.BINARY, GAME, target/'parent') as env:
            state, x, previous, cooldown = restore(env, episode, arrays, index)
            assert state['stage'] == stage and state['bombs_remaining'] == 0
            with torch.inference_mode():
                prior = int(model(torch.from_numpy(x))[0].argmax())
            assert stage == 5 or prior == action
            park = AttachedBranches(env)
            before, full_state = park.hash(), env.state()
            template = park.park()
            defer, hold8 = teacher.query(env, template, target/'first-eight', [None,action], previous, cooldown, model, 48, 4)
            hold32, = teacher.query(env, template, target/'first-32', [action], previous, cooldown, model, 48, 16)
            assert [defer['fatal_at'],hold32['fatal_at']] == [base_fatal,hold_fatal]
            assert defer['actions'][0] == prior and hold8['actions'][0] == hold32['actions'][0] == action
            assert hold8['actions'][:4] == hold32['actions'][:4] == [action]*4
            assert park.hash() == before and env.state() == full_state
        if order == 0:
            replay(target, episode, arrays, index, (defer,hold8,hold32))
        configs = sorted(target.glob('*/game/th08.cfg')) + sorted(target.glob('parent/game/fork-private-*/th08.cfg'))
        for cfg in configs:
            value = decode(cfg)
            assert all(value.get(key) == 0 for key in FIELDS), cfg
        np.savez_compressed(target/'native_paths.npz', features=arrays['features'][index], defer=defer['actions'],
                            hold8=hold8['actions'], hold32=hold32['actions'])
        row = {'seed': seed, 'source_index': index, 'defer_first_fatal_decision': defer['fatal_at'],
               'hold8_first_fatal_decision': hold8['fatal_at'], 'hold32_first_fatal_decision': hold32['fatal_at'],
               'hold8_differs_from_dynamic': hold8['actions'] != defer['actions'], 'independent_replays': 3 if order == 0 else 0,
               'private_audio_configs_muted': len(configs), 'path_sha256': sha256(target/'native_paths.npz')}
        save_json(target/'verification.json', row)
        rows.append(row)
    print('native hold duration', seed, len(rows), flush=True)
    return rows


def main(args):
    identity()
    assert sha256(teacher.BINARY) == FORK_SHA
    proof = read(args.examples/'verification.json')
    protected = set(read(args.fit/'plan.json')['protected_never_gradient'])
    stage=5 if args.stage5 else 7
    seeds = read(args.examples/'plan.json')['seeds'] if args.stage5 else proof['seeds']
    assert proof['training_only'] and set(seeds).isdisjoint(protected)
    file = args.examples/'local_actions.npz'
    assert sha256(file) == proof['data_sha256']
    torch.set_num_threads(1)
    model = torch.jit.load(str(REFERENCE)).eval()
    tasks = {}
    with np.load(file, allow_pickle=False) as z:
        x, chosen, roots, indices = (z[name] for name in ('features','teacher_selected_action','seed','source_index'))
        best = canonical_prior(model, x).argmax(-1)
        if args.stage5:
            held=(chosen>=0)&(x[:,3]==0)&(z['stage']==5)
            expected=proof.get('actual_committed_zero_Bomb_actions',proof['actual_committed_actions'])
        else:
            held = (chosen == best) & (chosen % 2 == 0) & (x[:,3] == 0)
            expected=proof['teacher_selected_hold_current_Phi']
        assert int(held.sum()) == expected
        acts, scores = z['physical_action'], z['native_first_fatal_step']
        for seed in seeds:
            shard = read(args.examples/'shards'/f'teacher-{seed}'/'verification.json')
            source = Path(shard['source'])
            assert sha256(source/'episode.json') == shard['source_record_sha256']
            tasks[seed] = (source, [(int(indices[i]), int(chosen[i]), int(scores[i,0]), int(scores[i,acts[i] == chosen[i]][0]))
                                  for i in np.flatnonzero(held & (roots == seed))])
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out/Path(__file__).name)
    save_json(args.out/'plan.json', {'training_only': True, 'seeds': seeds, 'source_sha256': sha256(__file__),
              'source_label_sha256': sha256(file), 'Phi_sha256': sha256(REFERENCE), 'fork_sha256': FORK_SHA,
              'native_audit_binary_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy', 'real_horizon_frames': 96, 'stage':stage,
              'hold_frames': [8,32], 'scope': 'exact original inputs, fixed first move then Phi; measurements are local'})
    rows = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(examine, seed, *task, args.out/f'seed-{seed}',stage=stage) for seed,task in tasks.items()]
        for done in as_completed(futures):
            rows.extend(done.result())
            save_json(args.out/'progress.json', {'audited_origins': len(rows)})
    assert len(rows) == expected
    result = {'training_only': True, 'actual_origins': len(rows), 'actual_native_branches': 3*len(rows), 'gradient_updates': 0,
              'independent_native_replays': sum(r['independent_replays'] for r in rows),
              'private_audio_configs_muted': sum(r['private_audio_configs_muted'] for r in rows),
              'hold8_short_rescues': sum(r['defer_first_fatal_decision'] < 16 <= r['hold8_first_fatal_decision'] for r in rows),
              'hold32_short_rescues': sum(r['defer_first_fatal_decision'] < 16 <= r['hold32_first_fatal_decision'] for r in rows)}
    save_json(args.out/'verification.json', {**result, 'rows': sorted(rows,key=lambda row:(row['seed'],row['source_index']))})
    print('native fixed action duration complete', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('examples','fit','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--stage5',action='store_true')
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
