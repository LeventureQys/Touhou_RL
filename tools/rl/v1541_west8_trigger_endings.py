"""Run prespecified West8 contrasts from exact natural training prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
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
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1508_early_stage_paired_endings import finish, initialize, prior_actions
from tools.rl.v1509_early_stage_paired_audit import audit
from tools.rl.v1540_west8_trigger_survey import AUDIT, MODELS, PROTOCOL
from touhou_rl.training_arena.logic import sha256

ACTOR_SHA = 'e941a00379c4cb784afdd3337a8505208221bf49a454c3f1b65e82f2c3c8e3c9'
PHI_SHA = 'e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
GAME = Path('/root/v400-data/game')
GAME_HASHES = {
    'th08.dat': '9d7edf43b8ddd347cbb641836f6b5050745dd936f688daebbf9382ca557043bb',
    'thbgm.dat': '2c2ef05f9ff6f43f752dae5da519a2477372c3f8875b7b44996a8f69fdad4d89',
    'score.dat': '147a7ef57e8082050bc691c634378065563f2e9e9ae6c128f1bb7c0ab23aa1c9',
    'modern-files.txt': 'e2b3ffb132030b46ada9b1df210c44768415a2d08543b95b8005be59398dd27d',
}


def identity():
    assert sha256(BINARY) == ACTOR_SHA and sha256(REFERENCE) == PHI_SHA
    assert all(sha256(GAME / name) == expected for name, expected in GAME_HASHES.items())


def start(folder, job, head):
    source = Path(job['source'])
    row = json.loads((source / 'episode.json').read_text())
    proof = json.loads((AUDIT / source.name / 'verification.json').read_text())
    assert row['seed'] == job['seed'] and row['normal_cleared'] == job['normal_cleared']
    assert row['binary_sha256'] == ACTOR_SHA and row['recipe'] == asdict(RECIPE)
    assert sha256(source / 'episode.json') == job['source_record_sha256'] == proof['source_record_sha256']
    assert sha256(source / 'trajectory.npz') == job['source_trajectory_sha256'] == row['trajectory_sha256']
    assert proof['all_actual72_inputs_equal'] and proof['native_events_and_terminal_reward_equal']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        data = {k: z[k].copy() for k in ('features', 'action', 'mask', 'frame', 'stage')}
    at = job['index']
    assert data['frame'][at - 1] == job['frame'] and data['stage'][at] == 4
    original = int(data['action'][at])
    forced = (original // 36 * 9 + 7) * 4 + original % 4
    with torch.inference_mode():
        x = torch.from_numpy(data['features'][at])
        logits = head.reference(x[:522])[0]
        assert int(logits.argmax()) == original and bool(head.predict(x, logits)[2])
    slot = initialize((folder, row, data, at, 'west8', forced))
    assert slot['state']['stage'] == 4 and slot['state']['player_state'] == 0
    slot.update(source=source, row=row, index=at)
    return slot


def collect(out, jobs, model, heads):
    slots, records = [], []
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(start, out / f"seed-{j['seed']}", j, heads[j['head']]) for j in jobs]
            errors = []
            for future in futures:
                try:
                    slots.append(future.result())
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        active = list(slots)
        with torch.inference_mode():
            while active:
                following = []
                for s in active:
                    status = s['status']
                    if (s['count'] + s['index']) % 32 == 0 and (status['supervisor'] == 9 or status['retry_menu']):
                        records.append(finish(s, s['source'], s['row'], s['index'], 'terminal'))
                    else:
                        assert s['env'].frames < 180000, 'no label at frame cap'
                        following.append(s)
                active = following
                if not active:
                    break
                vectors = np.stack([s['vector'] for s in active])
                refs = prior_actions(model, vectors)
                actions = [s['forced'] if s['count'] < 4 else int(r) for s, r in zip(active, refs)]
                tickets = [s['env'].submit_fast_step(a, action_mask(a), s['cooldown'], RECIPE, 2)
                           for s, a in zip(active, actions)]
                following = []
                for s, r, a, ticket in zip(active, refs, actions, tickets):
                    state, vector, cd, info, status = s['env'].receive_fast_step(ticket)
                    at, before = s['count'], s['state']
                    assert at >= 4 or before['stage'] == 4
                    values = {'features': s['vector'], 'action': a, 'mask': action_mask(a),
                        'frame': s['env'].frames, 'stage': int(before['stage']), 'reference_action': int(r),
                        'forced_steps_before': max(0, 4 - at), 'reward': 0.,
                        'native_deaths_delta': max(0., state['deaths'] - before['deaths']),
                        'native_bombs_spent': max(0., before['bombs_remaining'] - state['bombs_remaining'])}
                    for k, value in values.items():
                        s['arrays'][k][at] = value
                    s.update(state=state, vector=vector, cooldown=cd, status=status, count=at + 1)
                    if status['stage'] != s['visited'][-1]:
                        s['visited'].append(status['stage'])
                        s['events'].append({'event': 'stage_enter', 'frame': s['env'].frames,
                            'state': dict(state), 'native': dict(status)})
                    if info['terminated']:
                        records.append(finish(s, s['source'], s['row'], s['index'], 'engine_exit'))
                    else:
                        following.append(s)
                active = following
        return records
    finally:
        for s in slots:
            if s['env'].client is not None:
                s['env'].close()


def execute(survey, out):
    identity()
    survey_proof = json.loads((survey / 'verification.json').read_text())
    plan = json.loads((survey / 'branch_plan.json').read_text())
    survey_plan = json.loads((survey / 'plan.json').read_text())
    assert sha256(survey / 'branch_plan.json') == survey_proof['branch_plan_sha256']
    assert sha256(survey / 'plan.json') == plan['survey_plan_sha256']
    assert sha256(PROTOCOL) == survey_plan['protocol_sha256']
    assert all(sha256(path) == survey_plan['model_sha256'][name] for name, path in MODELS.items())
    jobs = plan['jobs']
    seeds = [j['seed'] for j in jobs]
    assert 0 < len(seeds) == len(set(seeds)) <= 24
    assert set(seeds).issubset(set(range(37000, 37112)) - set(survey_plan['selection_roots_excluded']))
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'survey': str(survey), 'branch_plan_sha256': survey_proof['branch_plan_sha256'],
        'source_sha256': sha256(__file__), 'game_sha256': GAME_HASHES, 'binary_sha256': ACTOR_SHA,
        'Phi_sha256': PHI_SHA, 'SDL_AUDIODRIVER': 'dummy', 'jobs': jobs,
        'comparison': 'same actual audited Phi prefix, West8 only, real ending under frozen Phi',
        'audit': 'all physical inputs; native full576 for changed endings and at least one branch per batch'})
    model = torch.jit.load(str(REFERENCE)).eval()
    heads = {n: torch.jit.load(str(p)).eval() for n, p in MODELS.items()}
    checks = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        for begin in range(0, len(jobs), 8):
            batch = jobs[begin:begin + 8]
            records = {r['seed']: r for r in collect(out, batch, model, heads)}
            work = []
            for j, job in enumerate(batch):
                seed = job['seed']
                changed = records[seed]['normal_cleared'] != job['normal_cleared']
                work.append((str(out / f'seed-{seed}'), str(out / f'audit-{seed}'), changed or j == 0))
            checks.extend(pool.map(audit, work))
            save_json(out / 'progress.json', {'completed_branches': len(checks), 'actual_controls': sum(r['decisions'] for r in checks),
                'rescues': [r['seed'] for r in checks if r['normal_cleared'] and not r['original_clear']],
                'regressions': [r['seed'] for r in checks if r['original_clear'] and not r['normal_cleared']]})
    identity()
    assert len(checks) == len(jobs) and all(c['all_NN_actions_masks_memory_rewards_equal'] for c in checks)
    progress = json.loads((out / 'progress.json').read_text())
    save_json(out / 'verification.json', {**progress, 'checks': checks, 'native_full576_replays': sum(c['native_full576_replayed'] for c in checks),
        'all_outcomes_retained': True, 'all_changed_endings_replayed': all(c['native_full576_replayed'] for c in checks
            if c['normal_cleared'] != c['original_clear']), 'new_updates': 0, 'goal_complete': False})
    print('actual branches checked', progress, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    try:
        if args.out.exists():
            raise FileExistsError(args.out)
        execute(args.survey, args.out)
    except Exception as error:
        if args.out.is_dir() and not (args.out / 'verification.json').exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
