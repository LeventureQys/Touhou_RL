"""Fill the actual last-life state gap with37 native held32/Phi96 alternatives."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1371_onpolicy_option_counterfactuals import ForkCampaignEnv, independent_case
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY as ACTOR_BINARY, RECIPE
from tools.rl.v1103_fork_teacher import BINARY as FORK_BINARY
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v1411_lastlife_risk_diagnostic import scope
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.logic import sha256

PHI = Path('.tmp_v1347_temporal_option_training_20261201/baseline.ts')
NATURAL = Path('.tmp_v1395_phi_training_reference_20261201')
FIT_ROOTS = (36740, 36747, 36748, 36749)
HELDOUT_ROOTS = (36753, 36755)


def select_indices(row, d, limit):
    x = d['features']
    eligible = np.flatnonzero(scope(x) & d['option_decision'].astype(bool))
    eligible = eligible[eligible >= 2]
    assert len(eligible)
    dying = np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
    bombs = np.r_[x[1:, 3] * 8, row['final_state']['bombs_remaining']]
    fatal = ((((x[:, 8] > .5) | (x[:, 11] > .5)) & dying & (bombs == 0)) | (d['native_deaths_delta'] > 0))
    critical = set()
    for event in np.flatnonzero(fatal):
        for lead in (1, 4, 8, 16, 32, 47):
            candidates = eligible[(eligible <= event - lead) & (eligible >= event - 64)]
            if len(candidates):
                critical.add(int(candidates[-1]))
    critical = sorted(critical)
    cap = max(1, limit // 2)
    if len(critical) > cap:
        critical = [critical[j] for j in np.linspace(0, len(critical) - 1, cap).astype(int)]
    selected = set(critical)
    for i in eligible[np.linspace(0, len(eligible) - 1, min(len(eligible), limit * 2)).astype(int)]:
        if len(selected) >= limit:
            break
        selected.add(int(i))
    return sorted(selected)


def probe_group(parent, template, output, choices, previous, cooldown, model, initial_vector, horizon):
    rows = []
    with ExitStack() as stack:
        for choice in choices:
            env = stack.enter_context(ForkCampaignEnv(parent, template, output / f'option-{choice:02d}'))
            state, vector, _ = env.observe(previous, cooldown, RECIPE)
            assert np.array_equal(vector, initial_vector)
            rows.append({'env': env, 'option_id': choice, 'state': state, 'vector': vector, 'cooldown': cooldown,
                'initial_deaths': state['deaths'], 'initial_bombs': state['bombs_remaining'], 'fatal_at': horizon + 1,
                'remaining': 0, 'option': 0, 'held': -1, 'features': [], 'actions': [], 'deaths_after': [],
                'bombs_after': [], 'status': env.status(), 'done': False, 'cost': 0., 'audio': env.audio})
        with torch.inference_mode():
            for step in range(horizon):
                active = [row for row in rows if not row['done']]
                if not active:
                    break
                tickets = []
                for row in active:
                    vector = torch.from_numpy(row['vector'])
                    prior = model.reference(vector[:522])[0]
                    reference_action = int(prior.argmax())
                    eligible = risk_active(row['state'])
                    if not eligible:
                        row.update(remaining=0, option=0, held=-1)
                    if eligible and row['remaining'] == 0:
                        option = row['option_id'] if step == 0 else 0
                        shoot = reference_action // 2 % 2
                        row.update(option=option, remaining=16 if step == 0 and option != 0 else 1, held=-1 if option == 0 else ((option - 1) // 2) * 4 + shoot * 2 + (option - 1) % 2)
                    action = reference_action if row['option'] == 0 else row['held']
                    row['actions'].append(action)
                    row['features'].append(row['vector'].copy())
                    if step < 16:
                        row['cost'] -= float(prior.log_softmax(-1)[action])
                    tickets.append(row['env'].submit_fast_step(action, action_mask(action), row['cooldown'], RECIPE, 2))
                for row, ticket in zip(active, tickets):
                    before = row['state']
                    state, vector, cd, info, status = row['env'].receive_fast_step(ticket)
                    fatal = (before['player_state'] in (0, 3) and state['player_state'] == 2 and state['bombs_remaining'] <= 0) or state['deaths'] > row['initial_deaths']
                    if fatal:
                        row['fatal_at'] = min(row['fatal_at'], step)
                    row['deaths_after'].append(state['deaths'])
                    row['bombs_after'].append(state['bombs_remaining'])
                    row.update(state=state, vector=vector, cooldown=cd, status=status, remaining=max(0, row['remaining'] - 1),
                        done=info['terminated'] or status['supervisor'] == 9 or bool(status['retry_menu']))
        for row in rows:
            won = cleared(row['status'], [0, 1, 2, 4, 5, 7])
            row['score'] = [-int(won), row['state']['deaths'] - row['initial_deaths'], int(row['fatal_at'] <= horizon),
                -row['fatal_at'], max(0, row['initial_bombs'] - row['state']['bombs_remaining']), row['cost']]
            row['env'].close()
            row['audio'] = row['env'].audio
            row.pop('env')
    return rows


def collect_query(source, row, arrays, index, model, output, horizon):
    output.mkdir(exist_ok=False)
    with CampaignLogicEnv(FORK_BINARY, '/root/v400-data/game', output / 'parent') as parent:
        state, vector, previous, cooldown = restore(parent, row, arrays, index)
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
        independent = [independent_case(row, arrays, index, results[choice], output / f'independent-{choice:02d}') for choice in checked]
        assert engine.hash() == frozen_hash and parent.state() == frozen_state
        parent.close()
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
            'parent_hash_unchanged': True, 'independent_cases': independent, 'parent_audio': parent.audio,
            'cases': [{'option': r['option_id'], 'score': r['score'], 'decisions': len(r['actions']),
                'final_state': r['state'], 'native': r['status'], 'audio': r['audio']} for r in results],
            'scope': 'actual fixed32f with deployed scope-exit cancellation, then originalPhi until96f; option0 is dynamicPhi every2f; training counterfactuals, not completeNormal capability'}
        save_json(output / 'verification.json', record)
        return vector, scores, record


def collect_source(job):
    seed, limit, out = job
    torch.set_num_threads(1)
    model = torch.jit.load(str(PHI)).eval()
    assert not model.learned_enabled
    source = NATURAL / f'campaign-{seed}'
    row = json.loads((source / 'episode.json').read_text())
    assert row['checkpoint_sha256'] == sha256(PHI)
    assert row['natural_start'] and row['warm_prefix'] is None and row['mode'] == 'student'
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage', 'option', 'option_decision', 'native_deaths_delta')}
    rows = []
    for index in select_indices(row, arrays, limit):
        folder = out / 'queries' / f'seed-{seed}-row-{index}'
        x, score, record = collect_query(source, row, arrays, index, model, folder, 48)
        assert scope(x[None])[0]
        rows.append({'features': x, 'scores': score, 'record': {**record,
            'split': 'fit' if seed in FIT_ROOTS else 'heldout_training_roots',
            'verification': str(folder / 'verification.json'), 'verification_sha256': sha256(folder / 'verification.json')}})
        print('lastlife real37 held32 query', seed, index, len(rows), flush=True)
    return rows


def main(args):
    assert 2 <= args.queries_per_seed <= 24 and 1 <= args.workers <= 2
    assert len(set(args.seeds)) == len(args.seeds) and set(args.seeds).issubset(set(FIT_ROOTS + HELDOUT_ROOTS))
    args.out.mkdir(exist_ok=False)
    (args.out / 'queries').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    closure_paths = ('tools/rl/v1412_lastlife_counterfactuals.py', 'tools/rl/v1371_onpolicy_option_counterfactuals.py',
        'tools/rl/v1095_private_fork_probe.py', 'tools/rl/v1411_lastlife_risk_diagnostic.py',
        'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py',
        'touhou_rl/training_arena/fork_logic.py', 'touhou_rl/training_arena/campaign_logic.py')
    closure = {p: sha256(Path(p)) for p in closure_paths}
    save_json(args.out / 'plan.json', {'seeds': args.seeds, 'fit_roots': list(FIT_ROOTS), 'heldout_roots': list(HELDOUT_ROOTS),
        'Phi_checkpoint_sha256': sha256(PHI), 'fork_binary_sha256': sha256(FORK_BINARY),
        'actor_binary_sha256': sha256(ACTOR_BINARY), 'runtime_source_sha256': closure,
        'commitment_frames': 32, 'native_step_frames': 2, 'horizon_frames': 96, 'workers': args.workers,
        'queries_per_seed': args.queries_per_seed, 'all37_retained': True,
        'selection': 'lastlife6B zeroBomb mobile; half critical before actual fatal events, remaining ordinary states; fit and heldout fixed before labels',
        'audio': 'each private valid60byte cfg four fields0, dummy, startup/close guarded; fork children private configs and audited',
        'internal16_development_final_used': False, 'goal_complete': False})
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for group in pool.map(collect_source, [(seed, args.queries_per_seed, args.out) for seed in args.seeds]):
            rows.extend(group)
            save_json(args.out / 'progress.json', {'completed_states': len(rows), 'native_outcomes': len(rows) * 37})
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    x = np.stack([r['features'] for r in rows]); scores = np.stack([r['scores'] for r in rows])
    np.savez_compressed(args.out / 'counterfactuals.npz', features=x, native_scores=scores,
        roots=np.array([r['record']['seed'] for r in rows]))
    save_json(args.out / 'manifest.json', {'rows': len(rows), 'option_outcomes': len(rows) * 37,
        'counterfactuals_sha256': sha256(args.out / 'counterfactuals.npz'), 'features': 576,
        'queries': [r['record'] for r in rows], 'fit_roots': list(FIT_ROOTS), 'heldout_roots': list(HELDOUT_ROOTS),
        'original576_all_equal': True, 'original_dynamicPhi_full96_prefix_equal': True,
        'parent_hashes_all_unchanged': True, 'two_independent_current576_replays_per_query': True,
        'scope': 'real fixed32 scope-cancel plus originalPhi to96 risk labels; not fullNormal capability', 'goal_complete': False})
    print('lastlife held32 real data complete', len(rows), 'states', len(rows) * 37, 'outcomes', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--queries-per-seed', type=int, default=12)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
