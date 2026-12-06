"""Cold holdout test and independent decoder audit of exactly one learned4B correction."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1254_campaign_fast_rollouts import initialize
from tools.rl.v1508_early_stage_paired_endings import prior_actions
from tools.rl.v1533_diverse_gate import WestGate as PhaseWestGate
from tools.rl.v1513_west8_local_gate import WestGate as SmallWestGate
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

CHECKPOINT = Path('.tmp_v1513_west8_local_gate_20261202/policy.ts')
TRAINING = Path('.tmp_v1513_west8_local_gate_20261202')
DATA = Path('.tmp_v1532_diverse_measured_pairs_20261202')


def verify_training():
    proof = json.loads((TRAINING / 'verification.json').read_text())
    assert proof['checkpoint_sha256'] == sha256(CHECKPOINT) and proof['actual_supervised_updates'] >= 500
    assert proof['initial_actor_updates'] == 2000 and proof['training_guard_passed']
    model_source = 'tools/rl/v1533_diverse_gate.py' if 'mask_phase' in proof else 'tools/rl/v1513_west8_local_gate.py'
    assert proof['class_source_sha256'] == sha256(Path(model_source))
    assert proof['source_sha256'] == sha256(Path('tools/rl/v1537_retention_constrained_gate.py'))
    assert proof['source_proof_sha256'] == sha256(DATA / 'verification.json')
    assert proof['source_npz_sha256'] == sha256(DATA / 'measured_pairs.npz')
    saved = torch.load(TRAINING / 'last.pt', map_location='cpu', weights_only=False)
    assert sha256(TRAINING / 'last.pt') == proof['training_state_sha256']
    counts = [int(x['step']) for x in saved['optimizer_state']['state'].values()]
    assert len(counts) == 4 and all(x == proof['cumulative_actor_updates'] for x in counts)
    eager = PhaseWestGate(use_phase=not proof['mask_phase']).eval() if 'mask_phase' in proof else SmallWestGate().eval()
    eager.centres = torch.empty_like(saved['model_state']['centres'])
    eager.load_state_dict(saved['model_state'])
    exported = torch.jit.load(str(CHECKPOINT)).eval()
    original = torch.jit.load(str(REFERENCE)).eval()
    assert all(torch.equal(v, eager.reference.state_dict()[k]) for k, v in original.state_dict().items())
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in eager.state_dict().items())
    with np.load(DATA / 'measured_pairs.npz', allow_pickle=False) as z:
        x = torch.from_numpy(z['features'].copy())
        train = torch.from_numpy(np.isin(z['seed'], proof['gradient_roots']))
        delta = torch.from_numpy(z['delta'].copy())
    protocol = json.loads(Path('.tmp_v1530_diverse_refinement_protocol_20261202/protocol.json').read_text())
    assert int(train.sum()) == proof['train_points'] and set(proof['gradient_roots']) == set(protocol['old_gradient_roots'] + protocol['new_gradient_allowed_roots'])
    with torch.inference_mode():
        prior = torch.stack([original(row[:522])[0] for row in x])
        raw = eager.context(x, prior)
        assert torch.equal(raw[train].mean(0), eager.mean)
        assert torch.equal(raw[train].std(0).clamp_min(.05), eager.scale)
        normalized = eager.normalized(x, prior)
        assert torch.equal(normalized[train & (delta == 1)], eager.centres)
        for row in x:
            assert all(torch.equal(a, b) for a, b in zip(eager(row), exported(row)))
    cache_path = Path('.tmp_v1536_winning_context_probe_20261202/phase_winning_support.npz')
    assert sha256(cache_path) == proof['retention_cache_sha256']
    with np.load(cache_path, allow_pickle=False) as z:
        anchors = torch.from_numpy(z['normalized_context'].copy())
    with torch.inference_mode():
        assert float(exported.head(anchors).softmax(-1)[:, 2].max()) <= .75
    return {'retention_partial_upper_bound_rechecked': True, 'all_Adam_steps': counts, 'all_frozen_reference_tensors_equal': True,
        'all_export_tensors_equal': True, 'gradient_only_mean_scale_positive_centres_reconstructed': True,
        'all_actual_inputs_eager_JIT_equal': len(x), 'training_proof_sha256': sha256(TRAINING / 'verification.json')}


def finish(s):
    won = cleared(s['status'], s['visited'])
    arrays = {k: v[:s['count']] for k, v in s['arrays'].items()}
    arrays['reward'][:] = 0
    arrays['reward'][-1] = float(won)
    s['env'].close()
    np.savez_compressed(s['folder'] / 'trajectory.npz', **arrays)
    row = {'seed': s['seed'], 'normal_cleared': won, 'natural_start': True, 'warm_prefix': None,
        'continues': False, 'frames': s['env'].frames, 'decisions': s['count'],
        'reset_state': s['reset'], 'reset_hash': s['reset_hash'], 'final_state': s['state'],
        'final_native_status': s['status'], 'visited_stages': s['visited'], 'events': s['events'],
        'checkpoint_sha256': sha256(CHECKPOINT), 'reference_sha256': sha256(REFERENCE),
        'binary_sha256': sha256(BINARY), 'recipe': asdict(RECIPE), 'audio': s['env'].audio,
        'trajectory_sha256': sha256(s['folder'] / 'trajectory.npz'), 'actual_interventions': int(s['used']),
        'rule': 'at most once4B PS0, learned current-state gate, West8 then Phi, cancel hold on stage exit',
        'physical_actions': 72, 'decision_frames': 2, 'goal_complete': False}
    save_json(s['folder'] / 'episode.json', row)
    print('West8 cold ending', s['seed'], won, 'interventions', int(s['used']), flush=True)
    return row


def collect(out, seeds, model):
    jobs = [(BINARY, '/root/v400-data/game', out / f'campaign-{seed}', seed, RECIPE, 180000, 151400 + seed, CampaignLogicEnv) for seed in seeds]
    slots = []
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            errors = []
            for future in [pool.submit(initialize, x) for x in jobs]:
                try:
                    s = future.result()
                    n = len(s['arrays']['action'])
                    s['arrays'].update({k: np.empty(n, np.int64) for k in ('reference_action', 'gate_decision', 'trigger', 'used_before', 'remaining_before')})
                    s.update(used=False, remaining=0, held=-1)
                    slots.append(s)
                except BaseException as e:
                    errors.append(e)
            if errors:
                raise errors[0]
        records, active = [], list(slots)
        with torch.inference_mode():
            while active:
                continuing = []
                for s in active:
                    if s['count'] % 32 == 0 and (s['status']['supervisor'] == 9 or s['status']['retry_menu']):
                        records.append(finish(s))
                    else:
                        assert s['env'].frames < 180000, 'no full-ending label at frame cap'
                        continuing.append(s)
                active = continuing
                if not active:
                    break
                x = np.stack([s['vector'] for s in active])
                refs = prior_actions(model.reference, x)
                actions, decision_flags, triggers, before_used, before_remaining = [], [], [], [], []
                for s, ref in zip(active, refs):
                    if s['state']['stage'] != 4:
                        s['remaining'] = 0
                    before_used.append(int(s['used']))
                    choose = not s['used'] and s['state']['stage'] == 4 and s['state']['player_state'] == 0
                    trigger = False
                    if choose:
                        xx = torch.from_numpy(s['vector'])
                        prior = model.reference(xx[:522])[0]
                        trigger = bool(model.predict(xx, prior)[2])
                        if trigger:
                            s.update(used=True, remaining=4, held=(int(ref) // 36 * 9 + 7) * 4 + int(ref) % 4)
                    actions.append(s['held'] if s['remaining'] else int(ref))
                    before_remaining.append(s['remaining'])
                    decision_flags.append(int(choose))
                    triggers.append(int(trigger))
                tickets = [s['env'].submit_fast_step(a, action_mask(a), s['cooldown'], RECIPE, 2) for s, a in zip(active, actions)]
                following = []
                for j, (s, a, ticket) in enumerate(zip(active, actions, tickets)):
                    state, vector, cd, info, status = s['env'].receive_fast_step(ticket)
                    before = s['state']
                    values = {'features': s['vector'], 'action': a, 'mask': action_mask(a), 'frame': s['env'].frames,
                        'stage': int(before['stage']), 'reference_action': int(refs[j]), 'teacher': -1,
                        'log_prob': 0., 'value': 0., 'reward': 0., 'stochastic': 0,
                        'native_deaths_delta': max(0., state['deaths'] - before['deaths']),
                        'native_bombs_spent': max(0., before['bombs_remaining'] - state['bombs_remaining']),
                        'native_stage_change': int(state['stage'] != before['stage']),
                        'gate_decision': decision_flags[j], 'trigger': triggers[j], 'used_before': before_used[j],
                        'remaining_before': before_remaining[j]}
                    for k, value in values.items():
                        s['arrays'][k][s['count']] = value
                    s.update(state=state, vector=vector, cooldown=cd, status=status, count=s['count'] + 1,
                        remaining=max(0, s['remaining'] - 1))
                    if status['stage'] != s['visited'][-1]:
                        s['visited'].append(status['stage'])
                        s['events'].append({'event': 'stage_enter', 'frame': s['env'].frames, 'state': dict(state), 'native': dict(status)})
                    if info['terminated']:
                        records.append(finish(s))
                    else:
                        following.append(s)
                active = following
        return records
    finally:
        for s in slots:
            if s['env'].client is not None:
                s['env'].close()


def audit(job):
    global CHECKPOINT
    source, out, replay = Path(job[0]), Path(job[1]), job[2]
    CHECKPOINT = Path(job[3])
    out.mkdir()
    row = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    assert row['checkpoint_sha256'] == sha256(CHECKPOINT)
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert row['natural_start'] and row['warm_prefix'] is None and not row['continues']
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert all(all(a[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for a in row['audio'])
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    torch.set_num_threads(1)
    model = torch.jit.load(str(CHECKPOINT)).eval()
    refs = []
    with torch.inference_mode():
        for block in np.array_split(d['features'], max(1, (len(d['features']) + 255) // 256)):
            refs.append(prior_actions(model.reference, block))
        refs = np.concatenate(refs)
        assert np.array_equal(refs, d['reference_action'])
        used, remaining, held, triggers = False, 0, -1, []
        for i, (x, ref) in enumerate(zip(d['features'], refs)):
            if d['stage'][i] != 4:
                remaining = 0
            assert d['used_before'][i] == int(used)
            choose = not used and d['stage'][i] == 4 and x[8] > .5
            assert d['gate_decision'][i] == int(choose)
            trigger = False
            if choose:
                xx = torch.from_numpy(x)
                prior = model.reference(xx[:522])[0]
                trigger = bool(model.predict(xx, prior)[2])
                if trigger:
                    used, remaining, held = True, 4, (int(ref) // 36 * 9 + 7) * 4 + int(ref) % 4
                    triggers.append(i)
            assert d['trigger'][i] == int(trigger) and d['remaining_before'][i] == remaining
            action = held if remaining else int(ref)
            assert d['action'][i] == action and d['mask'][i] == action_mask(action)
            remaining = max(0, remaining - 1)
    assert len(triggers) <= 1 and int(used) == row['actual_interventions']
    assert np.array_equal(d['action'][d['stage'] != 4], refs[d['stage'] != 4])
    final, x = row['final_state'], d['features']
    assert np.allclose(d['native_deaths_delta'], np.maximum(0., np.r_[x[1:, 5] * 4, final['deaths']] - x[:, 5] * 4), atol=1e-6, rtol=0)
    assert np.allclose(d['native_bombs_spent'], np.maximum(0., x[:, 3] * 8 - np.r_[x[1:, 3] * 8, final['bombs_remaining']]), atol=1e-6, rtol=0)
    rewards = np.zeros(len(x), np.float32)
    rewards[-1] = float(row['normal_cleared'])
    assert np.array_equal(rewards, d['reward']) and np.all(np.diff(np.r_[0, d['frame']]) == 2)
    development = row['seed'] in json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    if development:
        complete = json.loads(Path('.tmp_v1011_masked_full_audit_20261130/verification.json').read_text())
        old_proof = next(x for x in complete['episodes'] if x['seed'] == row['seed'])
        old_source = Path(old_proof['source'])
        old = json.loads((old_source / 'episode.json').read_text())
        assert old_proof['record_sha256'] == sha256(old_source / 'episode.json')
        assert old_proof['native_flags_valid'] and old_proof['reward_recomputed']
        assert complete['checkpoint_sha256'] == old['checkpoint_sha256'] == sha256(REFERENCE)
    else:
        old_source = Path(f'.tmp_v1414_phi_training_cohort_20261201/natural/campaign-{row["seed"]}')
        old = json.loads((old_source / 'episode.json').read_text())
        old_proof = json.loads(Path(f'.tmp_v1422_phi_cohort_audit_20261201/campaign-{row["seed"]}/verification.json').read_text())
        assert old_proof['source_record_sha256'] == sha256(old_source / 'episode.json')
        assert old_proof['all_actual72_inputs_equal'] and old['binary_sha256'] == row['binary_sha256']
    assert old['reset_state'] == row['reset_state'] and old['reset_hash'] == row['reset_hash']
    assert sha256(old_source / 'trajectory.npz') == old['trajectory_sha256']
    assert old['recipe'] == row['recipe']
    divergence = None
    with np.load(old_source / 'trajectory.npz', allow_pickle=False) as z:
        n = min(len(d['action']), len(z['action']))
        changed = np.flatnonzero(d['action'][:n] != z['action'][:n])
        if len(changed):
            divergence = int(changed[0])
            assert np.array_equal(d['features'][:divergence + 1, :z['features'].shape[1]], z['features'][:divergence + 1])
        else:
            assert np.array_equal(d['features'][:, :z['features'].shape[1]], z['features'])
            assert final == old['final_state'] and row['final_native_status'] == old['final_native_status']
    result = {'source': str(source), 'episode_sha256': sha256(source / 'episode.json'),
        'seed': row['seed'], 'candidate_clear': row['normal_cleared'], 'Phi_clear': old['normal_cleared'],
        'controls': len(x), 'actual_interventions': int(used), 'trigger_indices': triggers,
        'first_physical_divergence': divergence, 'actual_actions_memory_rewards_checked': True,
        'all_other_stages_and6B_frozen_Phi': True, 'native_full576_replay': False}
    if replay:
        with CampaignLogicEnv(BINARY, '/root/v400-data/game', out / 'engine') as env:
            assert env.reset(row['seed']) == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
            state, vector, _ = env.observe(2, 0, RECIPE)
            cd = 0
            for i in range(len(x)):
                assert np.array_equal(vector, x[i]), (i, 'cold native576 replay')
                state, vector, cd, _, status = env.fast_step(int(d['action'][i]), int(d['mask'][i]), cd, RECIPE, 2)
            assert state == final and status == row['final_native_status']
            env.close()
            result.update(native_full576_replay=True, native_full_final_equal=True, replay_audio=env.audio)
    save_json(out / 'verification.json', result)
    print('West8 cold actual controls audited', row['seed'], row['normal_cleared'], flush=True)
    return result


def main(args):
    global TRAINING, CHECKPOINT
    TRAINING = args.training
    CHECKPOINT = TRAINING / 'policy.ts'
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    panel_roots = args.seeds if args.seeds is not None else (json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'] if args.purpose == 'development' else list(range(37112, 37128)))
    if args.purpose == 'training_selection':
        protocol = json.loads(Path('.tmp_v1530_diverse_refinement_protocol_20261202/protocol.json').read_text())
        assert panel_roots == sorted(protocol['old_selection_roots_never_gradient'] + protocol['new_selection_roots_never_gradient'])
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'waiting_plan.json', {'checkpoint': str(CHECKPOINT), 'seeds': panel_roots, 'purpose': args.purpose,
        'meaning': 'fixed predeclared cold panel; no gradients or final allocation'})
    deadline = time.monotonic() + 3600
    while not (TRAINING / 'verification.json').exists():
        if (TRAINING / 'execution_failure.json').exists():
            raise RuntimeError((TRAINING / 'execution_failure.json').read_text())
        if time.monotonic() > deadline:
            raise TimeoutError('actual audited training required')
        time.sleep(5)
    training_check = verify_training()
    save_json(args.out / 'independent_training_verification.json', training_check)
    model = torch.jit.load(str(CHECKPOINT)).eval()
    identity = sha256(CHECKPOINT)
    roots = panel_roots
    sources = ['tools/rl/v1538_retention_gate_selection.py', 'tools/rl/v1533_diverse_gate.py', 'tools/rl/v1537_retention_constrained_gate.py', 'tools/rl/v1536_winning_context_probe.py', 'tools/rl/v1513_west8_local_gate.py',
        'tools/rl/v1508_early_stage_paired_endings.py', 'tools/rl/v1254_campaign_fast_rollouts.py',
        'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/campaign_logic.py']
    closure = {k: sha256(Path(k)) for k in sources}
    save_json(args.out / 'plan.json', {'checkpoint_sha256': identity, 'seeds': roots, 'source_sha256': closure,
        'never_gradients': True, 'natural_start': True, 'new_final_allocation': False, 'new_gradient_updates': 0})
    records = []
    for start in range(0, len(roots), 8):
        assert sha256(CHECKPOINT) == identity and all(sha256(Path(k)) == h for k, h in closure.items())
        records.extend(collect(args.out / 'campaigns', roots[start:start + 8], model))
        save_json(args.out / 'progress.json', {'completed': len(records), 'clears': sum(x['normal_cleared'] for x in records)})
    save_json(args.out / 'native_results.json', {'episodes': records})
    (args.out / 'audit').mkdir()
    jobs = [(str(args.out / 'campaigns' / f'campaign-{seed}'), str(args.out / 'audit' / f'campaign-{seed}'), seed == roots[0], str(CHECKPOINT)) for seed in roots]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(audit, jobs))
    assert all(sha256(Path(k)) == h for k, h in closure.items())
    result = {'checkpoint_sha256': identity, 'actual_cold_games': len(roots), 'purpose': args.purpose,
        'candidate_clears': sum(x['candidate_clear'] for x in checks), 'Phi_clears': sum(x['Phi_clear'] for x in checks),
        'rescued_roots': [x['seed'] for x in checks if x['candidate_clear'] and not x['Phi_clear']],
        'regressed_roots': [x['seed'] for x in checks if x['Phi_clear'] and not x['candidate_clear']],
        'actual_interventions': sum(x['actual_interventions'] for x in checks),
        'actual_controls': sum(x['controls'] for x in checks), 'all_actual_controls_audited': True,
        'qualification_ready': args.purpose == 'development' and sum(x['candidate_clear'] for x in checks) >= 30,
        'one_complete_cold_native576_replay': True, 'audits': checks,
        'new_final_allocation': False, 'goal_complete': False}
    save_json(args.out / 'verification.json', result)
    print('one causal correction complete cold panel', json.dumps({k: v for k, v in result.items() if k != 'audits'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--purpose', choices=['development', 'holdout', 'training_selection'], default='development')
    parser.add_argument('--seeds', nargs='+', type=int)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
