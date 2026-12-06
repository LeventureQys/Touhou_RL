"""Original61/64 acceptance for a frozen once-only4B West8 current-state gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v1525_actual_trigger_development as runner
from tools.rl.v1470_group_macro_acceptance import required_sources as prior_sources
from tools.rl.v1508_early_stage_paired_endings import prior_actions
from tools.rl.v938_full_campaign_hashes import main as full_hashes
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import reserve_panel
CHECKPOINT = Path('.tmp_v1523_actual_trigger_gate_20261202/policy.ts')


def sources():
    return sorted(set(prior_sources() + ['tools/rl/v1526_once_correction_acceptance.py',
        'tools/rl/v1525_actual_trigger_development.py', 'tools/rl/v1523_actual_trigger_gate.py',
        'tools/rl/v1513_west8_local_gate.py', 'tools/rl/v1508_early_stage_paired_endings.py']))


def freeze_config(checkpoint, game, reference, output):
    checkpoint, game, reference, output = map(Path, (checkpoint, game, reference, output))
    assert game.resolve() == Path('/root/v400-data/game').resolve()
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint)).eval()
    original = torch.jit.load(str(REFERENCE)).eval()
    assert not model.use_phase and model.mean.numel() == 211 and model.head.state_dict()['0.weight'].shape == (16, 211)
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in original.state_dict().items())
    config = {'backend': 'native576-once4B-West8-v1', 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
        'binary': str(BINARY), 'binary_sha256': sha256(BINARY), 'game': str(game), 'draw_reference': str(reference),
        'draw_reference_sha256': sha256(reference), 'Phi_sha256': sha256(REFERENCE),
        'game_assets': {k: sha256(game / k) for k in ('th08.dat', 'thbgm.dat', 'score.dat', 'modern-files.txt')},
        'source_sha256': {k: sha256(ROOT / k) for k in sources()}, 'recipe': asdict(RECIPE),
        'decision_frames': 2, 'forced_frames': 8, 'maximum_interventions': 1,
        'gate': {'P_rescue_min': .8, 'P_harm_max': .05, 'support_MSE_max': .05},
        'decoder': 'once4B PS0 West8 with current Phi focus/shoot/Bomb; cancel on stage exit; Phi elsewhere and all6B',
        'runtime': {'torch': str(torch.__version__), 'numpy': str(np.__version__), 'threads': 1},
        'criterion': 'full natural32 development>=30 with all actual actions; fresh2x32 total>=61 each>=30, all actions, two draw traces',
        'qualification_not_proven_by_freezing': True}
    assert not output.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, config)
    return config


def frozen(config):
    assert config['backend'] == 'native576-once4B-West8-v1'
    assert Path(config['game']).resolve() == Path('/root/v400-data/game').resolve()
    assert config['binary'] == str(BINARY) and config['Phi_sha256'] == sha256(REFERENCE)
    assert config['binary_sha256'] == sha256(BINARY) and config['checkpoint_sha256'] == sha256(Path(config['checkpoint']))
    assert config['draw_reference_sha256'] == sha256(Path(config['draw_reference']))
    assert config['recipe'] == asdict(RECIPE) and config['decision_frames'] == 2 and config['forced_frames'] == 8
    assert config['maximum_interventions'] == 1
    assert config['gate'] == {'P_rescue_min': .8, 'P_harm_max': .05, 'support_MSE_max': .05}
    assert config['runtime'] == {'torch': str(torch.__version__), 'numpy': str(np.__version__), 'threads': 1}
    assert set(config['source_sha256']) == set(sources())
    assert all(sha256(ROOT / k) == v for k, v in config['source_sha256'].items())
    assert all(sha256(Path(config['game']) / k) == v for k, v in config['game_assets'].items())


def natural(row, config):
    expected = {'stage': 0, 'lives_remaining': 2., 'bombs_remaining': 3., 'deaths': 0., 'player_power': 0.,
        'difficulty': 1, 'character': 0, 'shot_type': 0}
    assert all(row['reset_state'][k] == v for k, v in expected.items())
    assert row['natural_start'] and row['warm_prefix'] is None and not row['continues']
    assert row['checkpoint_sha256'] == config['checkpoint_sha256'] and row['binary_sha256'] == config['binary_sha256']
    assert row['reference_sha256'] == config['Phi_sha256'] and row['recipe'] == config['recipe']
    assert row['decision_frames'] == 2 and row['physical_actions'] == 72 and row['actual_interventions'] <= 1
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert all(all(a[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for a in row['audio'])


def qualification(config, directory):
    proof = json.loads((directory / 'verification.json').read_text())
    if proof.get('purpose') != 'development' or not proof.get('qualification_ready'):
        return None
    assert proof['actual_cold_games'] == 32 and proof['candidate_clears'] >= 30
    assert proof['checkpoint_sha256'] == config['checkpoint_sha256']
    assert proof['all_actual_controls_audited'] and proof['one_complete_cold_native576_replay']
    expected = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    actual, clears = [], []
    assert len(proof['audits']) == 32
    for check in proof['audits']:
        source = Path(check['source'])
        row = json.loads((source / 'episode.json').read_text())
        assert check['episode_sha256'] == sha256(source / 'episode.json')
        assert row['trajectory_sha256'] == sha256(source / 'trajectory.npz')
        assert check['actual_actions_memory_rewards_checked'] and check['all_other_stages_and6B_frozen_Phi']
        assert check['candidate_clear'] == row['normal_cleared']
        assert check['actual_interventions'] == row['actual_interventions']
        natural(row, config)
        actual.append(row['seed']); clears.append(row['normal_cleared'])
    assert len(set(actual)) == 32 and set(actual) == set(expected) and sum(clears) == proof['candidate_clears']
    assert any(x.get('native_full576_replay') and x.get('native_full_final_equal') for x in proof['audits'])
    plan = json.loads((directory / 'plan.json').read_text())
    assert all(config['source_sha256'].get(k) == v for k, v in plan['source_sha256'].items())
    return proof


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
    result = {'source': str(source), 'episode_sha256': sha256(source / 'episode.json'),
        'seed': row['seed'], 'candidate_clear': row['normal_cleared'],
        'controls': len(x), 'actual_interventions': int(used), 'trigger_indices': triggers,
        'actual_actions_memory_rewards_checked': True,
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
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    frozen(config)
    proof = qualification(config, args.development_audit)
    if proof is None:
        print('unqualified: no output run or final panel allocated', flush=True)
        return 2
    previous = set()
    for p in args.registry.glob('panel-*.json'):
        previous.update(json.loads(p.read_text())['seeds'])
    args.out.mkdir(exist_ok=False)
    shutil.copy2(args.config, args.out / 'frozen_config.json')
    for key in config['source_sha256']:
        target = args.out / 'sources' / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / key, target)
    checkpoint = Path(config['checkpoint'])
    allocation = reserve_panel(args.registry, checkpoint, config['checkpoint_sha256'], config['binary_sha256'])
    roots = allocation['seeds']
    assert len(roots) == len(set(roots)) == 64 and not set(roots) & previous
    assert min(roots) >= 38000
    save_json(args.out / 'plan.json', {'allocation': allocation, 'development_proof_sha256': sha256(args.development_audit / 'verification.json'),
        'all_allocated_roots_retired_even_if_unrun': True, 'same_frozen_policy': True, 'goal_complete': False})
    model = torch.jit.load(str(checkpoint)).eval()
    runner.CHECKPOINT = checkpoint
    (args.out / 'audit').mkdir()
    episodes, checks, wins, losses = [], [], [0, 0], [0, 0]
    try:
        for begin in range(0, 64, 8):
            frozen(config)
            panel = begin // 32
            rows = runner.collect(args.out / 'episodes', roots[begin:begin + 8], model)
            for row in rows:
                natural(row, config)
            episodes.extend(rows)
            jobs = [(str(args.out / 'episodes' / f'campaign-{r["seed"]}'), str(args.out / 'audit' / f'campaign-{r["seed"]}'), False, str(checkpoint)) for r in rows]
            with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
                current = list(pool.map(audit, jobs))
            checks.extend(current)
            wins[panel] += sum(r['normal_cleared'] for r in rows)
            losses[panel] += sum(not r['normal_cleared'] for r in rows)
            save_json(args.out / f'actions-{begin:02d}.json', {'checks': current})
            save_json(args.out / 'progress.json', {'observed': len(episodes), 'wins': wins, 'losses': losses})
            print('actual frozen once4B final', len(episodes), wins, losses, flush=True)
            if sum(losses) > 3 or max(losses) > 2:
                break
        passed = len(episodes) == 64 and sum(wins) >= 61 and min(wins) >= 30
        result = {'checkpoint_sha256': config['checkpoint_sha256'], 'allocation': allocation, 'episodes': episodes,
            'wins': wins, 'losses': losses, 'observed': len(episodes), 'criterion_passed': passed,
            'passed': False, 'goal_complete': False, 'unrun_but_retired': roots[len(episodes):]}
        save_json(args.out / 'independent_actions.json', {'checks': checks, 'actual_controls': sum(c['controls'] for c in checks),
            'all_actual_inputs_memory_native_rewards_audited': True})
        save_json(args.out / 'results.json', result)
        if not passed:
            return 0
        selected = [args.out / 'episodes' / f'campaign-{r["seed"]}' for r in episodes if r['normal_cleared']][:2]
        full_hashes(SimpleNamespace(binary=BINARY, reference=Path(config['draw_reference']), game=Path(config['game']),
            out=args.out / 'full_hashes', sources=selected))
        hashes = json.loads((args.out / 'full_hashes/verification.json').read_text())
        assert len(hashes['cases']) == 2 and hashes['all_frame_hashes_equal']
        assert all(c['per_frame_hash_mismatches'] == 0 and c['native_final_status']['cleared'] == 1 and c['native_final_status']['supervisor'] == 9 for c in hashes['cases'])
        frozen(config)
        result.update(passed=True, action_audit_sha256=sha256(args.out / 'independent_actions.json'),
            full_hash_audit_sha256=sha256(args.out / 'full_hashes/verification.json'))
        save_json(args.out / 'results.json', result)
        return 0
    except BaseException as error:
        save_json(args.out / 'technical_failure.json', {'error': repr(error), 'all_allocated_roots_retired': roots,
            'passed': False, 'goal_complete': False})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'development-audit', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--registry', type=Path, default=Path('.tmp_v955_acceptance_registry_20261130'))
    sys.exit(main(p.parse_args()))
