"""Collect action-specific native hit labels at stage-five training origins."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1103_fork_teacher import BINARY as FORK_BINARY
from tools.rl.v1371_onpolicy_option_counterfactuals import ForkCampaignEnv
from tools.rl.v1433_reused_parent_query_probe import restore_incremental
from tools.rl.v1508_early_stage_paired_endings import prior_actions, restore
from tools.rl.v1509_early_stage_paired_audit import reference
from tools.rl.v1541_west8_trigger_endings import GAME, identity
from tools.rl.v1565_stage5_mixed_action_evaluation import physical_choice
from tools.rl.v1572_stage5_timing_contrasts import baseline
from tools.rl.v1575_stage5_terminal_policy_fit import ARMS
from tools.rl.v1588_stage5_native_hit_forecast import native_hit_distances
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import require_muted, sha256

HORIZON = 16
FORK_SHA = 'd4442316daa99e8fb67e5eb530d906ca864300bc092849100a55512b6d87c14f'


def read(path):
    return json.loads(path.read_text())


def choose_sources(source):
    plan, outcome = (read(source / name) for name in ('plan.json', 'verification.json'))
    assert outcome['training_only'] and len(outcome['scores']) == len(plan['cases']) == 12
    entries = []
    for case in plan['cases']:
        _, _, d = baseline(case)
        assert 37400 <= case['seed'] < 37432
        _, hits = native_hit_distances(d['features'], d['stage'])
        section = np.flatnonzero(d['stage'] == 5)
        live = lambda i: section[0] + 1 < i <= section[-1] - HORIZON and d['features'][i, 8] > .5
        current = case['first_proposal']['source_index']
        assert live(current)
        near_hit = next((int(h)-7 for h in hits if live(int(h)-7)), None)
        entries.append({**case, 'selected_indices': sorted(set([current] + ([near_hit] if near_hit is not None else [])))})
    return entries


def query_options(vector, ref, previous):
    assert vector[165] > .5 and vector[8] > .5
    can_bomb = vector[3] > 0. and vector[393] == 0. and ref % 2 == previous % 2 == 0
    return {'Phi': None, **{name: physical_choice(i, ref, vector) for i, name in enumerate(ARMS)
        if i and (i != 4 or can_bomb)}}


def new_hit(before, after):
    return before['player_state'] in (0, 3) and after['player_state'] == 2


def run_children(parent, folder, origin, vector, previous, cd, options, model):
    attached = AttachedBranches(parent)
    initial_hash = attached.hash()
    assert parent.state() == origin
    debug = parent.client.debug()
    assert debug['threads'] == '1' and debug['subthread'] == debug['setupState'] == '0', debug
    template = attached.park()
    active = []
    with ExitStack() as context:
        for arm, forced in options.items():
            child = context.enter_context(ForkCampaignEnv(parent, template, folder / arm))
            native, obs, _ = child.observe(previous, cd, RECIPE)
            assert native == origin and np.array_equal(obs, vector) and child.data != parent.data
            active.append({'arm': arm, 'forced': forced, 'env': child, 'state': native, 'x': obs, 'cd': cd, 'first_hit': None,
                'trace': [], 'actions': [], 'player_states': [], 'deaths': [], 'bombs': []})
        assert len({s['env'].data for s in active}) == len(active)
        with torch.inference_mode():
            for i in range(HORIZON):
                phi = prior_actions(model, np.stack([s['x'] for s in active]))
                tickets = []
                for s, a in zip(active, phi):
                    inp = s['forced'] if s['forced'] is not None and i < 4 else int(a)
                    s['trace'].append(s['x'].copy())
                    s['actions'].append(inp)
                    tickets.append(s['env'].submit_fast_step(inp, action_mask(inp), s['cd'], RECIPE, 2))
                for s, ticket in zip(active, tickets):
                    state, x, cooldown, info, status = s['env'].receive_fast_step(ticket)
                    assert not info['terminated'] and state['stage'] == 5 and status['practice'] == status['retries'] == 0
                    if s['first_hit'] is None and new_hit(s['state'], state):
                        s['first_hit'] = 2 * (i + 1)
                    s['player_states'].append(state['player_state'])
                    s['deaths'].append(state['deaths'])
                    s['bombs'].append(state['bombs_remaining'])
                    s.update(state=state, x=x, cd=cooldown, status=status)
        for s in active:
            env = s.pop('env')
            env.close()
            s['audio'] = env.audio
    assert parent.state() == origin and attached.hash() == initial_hash
    return active


def replay(out, episode, data, index, expected):
    with CampaignLogicEnv(BINARY, GAME, out) as env:
        state, vector, cd, status = restore(env, episode, data, index)
        for i, forced in enumerate(expected['actions']):
            assert np.array_equal(vector, expected['trace'][i])
            state, vector, cd, _, status = env.fast_step(forced, action_mask(forced), cd, RECIPE, 2)
            assert state['player_state'] == expected['player_states'][i] and state['deaths'] == expected['deaths'][i]
            assert state['bombs_remaining'] == expected['bombs'][i]
        assert np.array_equal(vector, expected['x']) and status == expected['status']
        assert all(v == expected['state'][k] for k, v in state.items() if k != 'stage_generation')
        env.close()
        return env.audio


def collect(job):
    case, out = job
    assert sha256(FORK_BINARY) == FORK_SHA
    source, record, data = baseline(case)
    model = reference()
    rows = []
    with CampaignLogicEnv(FORK_BINARY, GAME, out / 'parent') as parent:
        last = None
        for index in case['selected_indices']:
            if last is None:
                state, vector, cd, _ = restore(parent, record, data, index)
                previous = int(data['action'][index-1])
            else:
                state, vector, previous, cd = restore_incremental(parent, record, data, index, last)
            last = index
            folder = out / f'row-{index}'
            folder.mkdir()
            options = query_options(vector, int(data['action'][index]), previous)
            alternatives = run_children(parent, folder, state, vector, previous, cd, options, model)
            assert np.array_equal(alternatives[0]['trace'], data['features'][index:index + HORIZON])
            assert np.array_equal(alternatives[0]['actions'], data['action'][index:index + HORIZON])
            assert np.array_equal(alternatives[0]['x'], data['features'][index + HORIZON])
            hit = alternatives[0]['first_hit']
            first = case['first_proposal']
            traces = folder / 'short_branches.npz'
            np.savez_compressed(traces, observations=[s['trace'] for s in alternatives], actions=[s['actions'] for s in alternatives],
                player_states=[s['player_states'] for s in alternatives], deaths=[s['deaths'] for s in alternatives],
                bombs=[s['bombs'] for s in alternatives], initial_observation=vector)
            by_arm = []
            for r in alternatives:
                replayed = r['arm'] == 'Phi' or (index == first['source_index'] and r['arm'] == first['arm'])
                replayed = replayed or (r['first_hit'] is None) != (hit is None)
                ordinary = replay(folder / f"ordinary-{r['arm']}", record, data, index, r) if replayed else None
                by_arm.append({'arm': r['arm'], 'forced_action': r['forced'], 'first_hit_frames': r['first_hit'],
                    'ordinary_replay_audio': ordinary, 'fork_audio': r['audio']})
            row = {'seed': case['seed'], 'index': index, 'frame': state['frame'], 'native_branches': by_arm,
                'trace': str(traces), 'trace_sha256': sha256(traces), 'parent_origin_unchanged': True,
                'source': str(source), 'source_record_sha256': case['record_sha256'], 'source_trajectory_sha256': case['trajectory_sha256'],
                'prior_action': int(data['action'][index]), 'previous_action': previous, 'source_Phi_clear': case['normal_cleared'],
                'at_original_first_proposal': index == first['source_index'], 'parent_cfg': require_muted(parent.data)}
            save_json(folder / 'verification.json', row)
            rows.append(row)
    print('stage5 action-specific hit labels', case['seed'], len(rows), flush=True)
    return rows


def main(source, out):
    identity()
    assert sha256(FORK_BINARY) == FORK_SHA
    cases = choose_sources(source)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'cases': cases, 'commitment_frames': 8, 'total_followup_frames': 2*HORIZON,
        'Phi_sha256': sha256(REFERENCE), 'ordinary_binary_sha256': sha256(BINARY), 'fork_binary_sha256': FORK_SHA,
        'training_only': True, 'SDL_AUDIODRIVER': 'dummy', 'source_sha256': sha256(__file__),
        'source_proof_sha256': sha256(source / 'verification.json'),
        'ordinary_replays': 'dynamic Phi, the original chosen action at its origin, and all binary hit disagreements'})
    jobs = [(case, out / f"seed-{case['seed']}") for case in cases]
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        for records in pool.map(collect, jobs):
            rows.extend(records)
            save_json(out / 'progress.json', {'verified_origins': len(rows), 'train_roots': len({r['seed'] for r in rows})})
    native_branches = sum(len(r['native_branches']) for r in rows)
    repl = sum(b['ordinary_replay_audio'] is not None for r in rows for b in r['native_branches'])
    induced = [r for r in rows if r['native_branches'][0]['first_hit_frames'] is None
        and any(b['first_hit_frames'] is not None for b in r['native_branches'][1:])]
    avoidable = [r for r in rows if r['native_branches'][0]['first_hit_frames'] is not None
        and any(b['first_hit_frames'] is None for b in r['native_branches'][1:])]
    report = {'true_native_origins': len(rows), 'actual_native_branches': native_branches, 'ordinary_native_replays': repl,
        'physical_decisions_excluding_replays': HORIZON * native_branches, 'origins_with_action_induced_hit': len(induced),
        'origins_with_avoidable_Phi_hit': len(avoidable), 'induced_seeds_and_rows': [(r['seed'],r['index']) for r in induced],
        'training_only': True, 'new_optimizer_updates': 0}
    save_json(out / 'verification.json', {**report, 'rows': rows})
    print('stage5 action-specific risk probe verified', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.source, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
