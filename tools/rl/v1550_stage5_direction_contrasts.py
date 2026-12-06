"""Measure North8 and West8 at new stage-five origins against frozen Phi."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1548_stage5_paired_pilot import audited_source
from touhou_rl.training_arena.logic import sha256
from touhou_rl.v400.teacher.motion import MOVES

ARMS = {'north8': MOVES.index((0, -1)), 'west8': MOVES.index((-1, 0))}
PREVIOUS_ROOTS = (37000, 37001, 37002, 37003, 37011, 37029, 37036, 37073)


def choose(fit):
    protocol = json.loads((fit / 'protocol.json').read_text())
    survey = Path(protocol['survey']) / 'verification.json'
    assert sha256(survey) == protocol['survey_sha256']
    surveyed = json.loads(survey.read_text())['rows']
    protected = set(protocol['selection_roots_never_gradient'] + protocol['fresh_validation_roots'])
    available = [r for r in surveyed if r['seed'] not in protected | set(PREVIOUS_ROOTS)]
    plan = []
    for won in (True, False):
        rows = sorted((r for r in available if r['normal_cleared'] == won), key=lambda r: r['seed'])
        for block in np.array_split(np.arange(len(rows)), 8):
            first = len(block) // 2
            for j in np.r_[block[first:], block[:first]]:
                row = rows[j]
                proof = Path(f'.tmp_v1422_phi_cohort_audit_20261201/campaign-{row["seed"]}/verification.json')
                check = json.loads(proof.read_text())
                assert sha256(proof) == row['audit_sha256']
                assert check['all_actual72_inputs_equal'] and check['native_events_and_terminal_reward_equal']
                ready = audited_source(row)
                if ready is not None:
                    source, original, data, index = ready
                    assert original['seed'] == row['seed'] and original['normal_cleared'] == won
                    plan.append({**row, 'index': index, 'frame': int(data['frame'][index - 1]),
                        'baseline_action': int(data['action'][index])})
                    break
            else:
                raise RuntimeError('no eligible natural origin in one of the fixed seed strata')
    assert len(plan) == len({r['seed'] for r in plan}) == 16
    return plan, sorted(protected)


def start(job):
    folder, info, arm, source, original, data = job
    index = info['index']
    ref = info['baseline_action']
    action = (ref // 36 * 9 + ARMS[arm]) * 4 + ref % 4
    slot = initialize((folder, original, data, index, arm, action))
    if slot['state']['stage'] != 5 or slot['state']['player_state'] != 0:
        slot['env'].close()
        raise RuntimeError('stage-five origin must be a live PS0 state')
    slot.update(source=source, original=original, index=index)
    return slot


def collect(out, group, reference):
    jobs = []
    for info in group:
        source, original, data, index = audited_source(info)
        assert index == info['index'] and data['frame'][index - 1] == info['frame']
        seed_out = out / f"seed-{info['seed']}"
        seed_out.mkdir()
        for arm in ARMS:
            jobs.append((seed_out / arm, info, arm, source, original, data))
    slots, terminals = [], []
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(start, job) for job in jobs]
            errors = []
            for f in futures:
                try:
                    slots.append(f.result())
                except Exception as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        for left, right in zip(slots[::2], slots[1::2]):
            assert left['origin_state'] == right['origin_state'] and left['origin_status'] == right['origin_status']
        active = slots[:]
        with torch.inference_mode():
            while active:
                continuing = []
                for s in active:
                    status = s['status']
                    if (s['count'] + s['index']) % 32 == 0 and (status['supervisor'] == 9 or status['retry_menu']):
                        terminals.append(finish(s, s['source'], s['original'], s['index'], 'native_terminal'))
                    else:
                        assert s['env'].frames < 180000, 'no outcome can be asserted at frame cap'
                        continuing.append(s)
                active = continuing
                if not active:
                    break
                refs = prior_actions(reference, np.stack([s['vector'] for s in active]))
                actions = [s['forced'] if s['count'] < 4 else int(ref) for s, ref in zip(active, refs)]
                tickets = [s['env'].submit_fast_step(a, action_mask(a), s['cooldown'], RECIPE, 2)
                    for s, a in zip(active, actions)]
                continuing = []
                for s, a, ref, ticket in zip(active, actions, refs, tickets):
                    state, vector, cd, result, status = s['env'].receive_fast_step(ticket)
                    at, before = s['count'], s['state']
                    assert at >= 4 or before['stage'] == 5
                    values = {'features': s['vector'], 'action': a, 'mask': action_mask(a), 'frame': s['env'].frames,
                        'stage': before['stage'], 'reference_action': int(ref), 'forced_steps_before': max(0, 4 - at),
                        'native_deaths_delta': max(0., state['deaths'] - before['deaths']),
                        'native_bombs_spent': max(0., before['bombs_remaining'] - state['bombs_remaining']), 'reward': 0.}
                    for name, value in values.items():
                        s['arrays'][name][at] = value
                    s.update(state=state, vector=vector, cooldown=cd, status=status, count=at + 1)
                    if status['stage'] != s['visited'][-1]:
                        s['visited'].append(status['stage'])
                        s['events'].append({'event': 'stage_enter', 'frame': s['env'].frames,
                            'state': dict(state), 'native': dict(status)})
                    if result['terminated']:
                        terminals.append(finish(s, s['source'], s['original'], s['index'], 'engine_exit'))
                    else:
                        continuing.append(s)
                active = continuing
        return terminals
    finally:
        for s in slots:
            if s['env'].client is not None:
                s['env'].close()


def execute(fit, out):
    identity()
    plan, protected = choose(fit)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    deps = [Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1548_stage5_paired_pilot.py',
        'tools/rl/v1508_early_stage_paired_endings.py', 'tools/rl/v1509_early_stage_paired_audit.py',
        'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/campaign_logic.py']
    closure = {f: sha256(f) for f in deps}
    save_json(out / 'plan.json', {'roots': plan, 'arms': ARMS, 'fit_protocol_sha256': sha256(fit / 'protocol.json'),
        'protected_roots': protected, 'previous_stage5_roots': PREVIOUS_ROOTS, 'source_sha256': closure,
        'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy',
        'comparison': 'one8-frame correction then frozen Phi vs separately audited natural Phi; preserve focus and switches',
        'selection': 'equal seed-rank strata, balanced Phi win/loss, same first-hit origin rule as the two pilots'})
    print('stage5 paired roots fixed', [j['seed'] for j in plan], flush=True)
    model = torch.jit.load(str(REFERENCE)).eval()
    checks = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        for offset in range(0, len(plan), 4):
            assert all(sha256(k) == v for k, v in closure.items())
            group = plan[offset:offset + 4]
            rows = {(r['seed'], r['arm']): r for r in collect(out, group, model)}
            jobs = []
            for i, info in enumerate(group):
                seed = info['seed']
                for arm in ARMS:
                    row = rows[seed, arm]
                    replay = i == 0 or row['normal_cleared'] != info['normal_cleared']
                    jobs.append((str(out / f'seed-{seed}' / arm), str(out / f'audit-{seed}-{arm}'), replay))
            batch = list(pool.map(audit, jobs))
            for left, right in zip(batch[::2], batch[1::2]):
                assert left['origin_state'] == right['origin_state'] and left['origin_native'] == right['origin_native']
            checks.extend(batch)
            save_json(out / 'progress.json', {'audited_branches': len(checks), 'actual_controls': sum(c['decisions'] for c in checks)})
    identity()
    assert len(checks) == 32 and all(x['all_NN_actions_masks_memory_rewards_equal'] for x in checks)
    assert all(x['native_full576_replayed'] for x in checks if x['normal_cleared'] != x['original_clear'])
    totals = {arm: {'rescues': [r['seed'] for r in checks if r['arm'] == arm and r['normal_cleared'] and not r['original_clear']],
        'regressions': [r['seed'] for r in checks if r['arm'] == arm and r['original_clear'] and not r['normal_cleared']]}
        for arm in ARMS}
    save_json(out / 'verification.json', {'checks': checks, 'original_roots': len(plan), 'actual_new_branches': len(checks),
        'all_changed_endings_replayed': True, 'actual_controls': sum(c['decisions'] for c in checks),
        'native_replays': sum(c['native_full576_replayed'] for c in checks), 'directions': totals,
        'plan_sha256': sha256(out / 'plan.json'), 'new_gradient_updates': 0, 'goal_complete': False})
    print('stage5 independent contrast result', totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    assert not args.out.exists()
    try:
        execute(args.fit, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
