"""Original finalNormal criteria for a frozen grouped37-option96f policy.

Uses the shared immutable acceptance registry. Option decisions, decoder
memory, every actual72-key input and two complete draw-reference traces are
required; an offline proxy or internal16 panel never allocates final seeds.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1453_group_macro_campaigns import batch_campaigns
from tools.rl.v1454_group_macro_audit import audit
from tools.rl.v938_full_campaign_hashes import main as verify_full_hashes
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import reserve_panel


def required_sources():
    names = ['tools/rl/v1470_group_macro_acceptance.py', 'tools/rl/v1453_group_macro_campaigns.py',
        'tools/rl/v1463_onpolicy_actor_panel.py', 'tools/rl/v1461_onpolicy_soft_actor_ppo.py', 'tools/rl/v1462_onpolicy_soft_actor_audit.py', 'tools/rl/v1467_mc_value_actor_ppo.py', 'tools/rl/v1468_mc_value_actor_audit.py', 'tools/rl/v1445_soft_risk_actor.py', 'tools/rl/v1437_macro_native_alignment.py',
        'tools/rl/v1254_campaign_fast_rollouts.py', 'tools/rl/v1454_group_macro_audit.py',
        'tools/rl/v1346_temporal_option_policy.py', 'tools/rl/v1361_confident_temporal_options.py',
        'tools/rl/v938_full_campaign_hashes.py', 'tools/rl/v1058_terminal_branch_teacher.py',
        'tools/rl/v985_fast_campaign.py', 'tools/rl/v1095_private_fork_probe.py',
        'tools/rl/v904_logic_learning.py', 'tools/rl/v912_normal_campaign.py',
        'tools/rl/v400_make_cfg.py', 'tools/rl/v431_audio_cfg_audit.py',
        'touhou_rl/v400/labels/state.py', 'touhou_rl/spec.py',
        'configs/normal/stability_protocol.json', 'configs/normal/stability_expanded_protocol.json']
    # Explicit packages only. Include native transport, encoders, mask and
    # geometry dependencies without scanning the repository or training data.
    for folder in ('touhou_rl/training_arena', 'touhou_rl/v400/gym', 'touhou_rl/v400/teacher'):
        names.extend(path.relative_to(ROOT).as_posix() for path in (ROOT / folder).glob('*.py'))
    return sorted(set(names))


def freeze_config(checkpoint, game, reference, output):
    checkpoint, game, reference, output = map(Path, (checkpoint, game, reference, output))
    assert game.resolve() == Path('/root/v400-data/game').resolve()
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    assert model.input_features == 576 and model.option_count == 37 and model.commitment_steps == 16 and model.baseline_steps == 1
    assert model.uses_custom_lasers and model.motion_delay_frames == 1
    config = {'backend': 'native576-campaign-group96-v1', 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
        'binary': str(BINARY), 'binary_sha256': sha256(BINARY), 'game': str(game), 'draw_reference': str(reference),
        'draw_reference_sha256': sha256(reference), 'reference_checkpoint': str(REFERENCE), 'reference_checkpoint_sha256': sha256(REFERENCE),
        'game_assets': {name: sha256(game / name) for name in ('th08.dat', 'thbgm.dat', 'score.dat', 'modern-files.txt')},
        'source_sha256': {name: sha256(ROOT / name) for name in required_sources()},
        'recipe': asdict(RECIPE), 'cap': 180000, 'decision_frames': 2, 'commitment_frames': 96, 'constant_frames': 32, 'backup_frames': 64, 'baseline_frames': 2, 'decision_temperature': .2, 'greedy_rule': 'Phi_vs_sum36_then_direction_mode',
        'decoder': '0=dynamicPhi2f; nonzero fixed32 then dynamicPhi64; scope exit cancels fixed input only; per-instance memory reset0; Phi vs sum36 at frozen0.2 then direction mode',
        'runtime': {'torch': str(torch.__version__), 'numpy': str(np.__version__), 'inference_threads': 1},
        'qualification': 'complete cold32 development>=30, all actual controls/memory/rewards audited',
        'final': 'same frozen policy, fresh2x32 >=61 and each>=30; all actual actions and2 full draw reference traces',
        'scope': 'frozen inference identity only; this file allocates no final seed and proves no qualification', 'goal_complete': False}
    assert not output.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, config)
    return config


def assert_frozen(config, game, reference):
    assert config['backend'] == 'native576-campaign-group96-v1'
    assert Path(config['binary']).resolve() == BINARY.resolve()
    assert Path(config['game']).resolve() == game.resolve() == Path('/root/v400-data/game').resolve()
    assert sha256(Path(config['checkpoint'])) == config['checkpoint_sha256']
    assert sha256(BINARY) == config['binary_sha256']
    assert sha256(reference) == config['draw_reference_sha256']
    assert sha256(REFERENCE) == config['reference_checkpoint_sha256']
    assert config['recipe'] == asdict(RECIPE) and config['decision_frames'] == 2 and config['commitment_frames'] == 96
    assert config['constant_frames'] == 32 and config['backup_frames'] == 64 and config['baseline_frames'] == 2
    assert config['decision_temperature'] == .2 and config['greedy_rule'] == 'Phi_vs_sum36_then_direction_mode'
    assert config['runtime'] == {'torch': str(torch.__version__), 'numpy': str(np.__version__), 'inference_threads': 1}
    assert set(config['source_sha256']) == set(required_sources())
    assert all(sha256(ROOT / name) == digest for name, digest in config['source_sha256'].items())
    assert set(config['game_assets']) == {'th08.dat', 'thbgm.dat', 'score.dat', 'modern-files.txt'}
    assert all(sha256(game / name) == digest for name, digest in config['game_assets'].items())


def natural_start(row):
    expected = {'stage': 0, 'lives_remaining': 2., 'bombs_remaining': 3., 'deaths': 0., 'player_power': 0., 'difficulty': 1, 'character': 0, 'shot_type': 0}
    assert all(row['reset_state'][key] == value for key, value in expected.items())
    assert row['natural_start'] and row['warm_prefix'] is None and row['start_stage'] == 0
    assert row['mode'] == 'student' and row['stochastic_decisions'] == 0 and not row['continues']
    assert row['physical_actions'] == 72 and row['policy_options'] == 37
    assert row['decision_frames'] == 2 and row['commitment_frames'] == 96
    assert row['constant_frames'] == 32 and row['backup_frames'] == 64 and row['baseline_frames'] == 2
    assert row['decision_temperature'] == .2 and row['greedy_rule'] == 'Phi_vs_sum36_then_direction_mode'
    assert row['observation_encoder'] == CampaignLogicEnv.encoder_label and row['observation_features'] == 576
    assert row['final_native_status']['retries'] == row['final_native_status']['practice'] == 0
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert all(all(cfg[key] == 0 for key in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for cfg in row['audio'])


def qualification(config, directory):
    proof = json.loads((directory / 'verification.json').read_text())
    if proof.get('purpose') != 'development' or not proof.get('qualification_ready'):
        print('final seeds not allocated: a complete independently audited development30/32 is required', flush=True)
        return None
    assert proof['checkpoint_sha256'] == config['checkpoint_sha256']
    assert proof['all_actual_inputs_memory_native_rewards_audited'] and proof['runtime_source_closure_unchanged']
    assert proof['one_full576_native_replay']
    protocol = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    rows = proof['episodes']
    assert len(rows) == 32 and proof['summary']['campaigns'] == 32
    outcomes, seeds = [], []
    for row in rows:
        source = Path(row['source'])
        assert sha256(source / 'episode.json') == row['source_record_sha256']
        record = json.loads((source / 'episode.json').read_text())
        assert record['checkpoint_sha256'] == config['checkpoint_sha256']
        assert record['binary_sha256'] == config['binary_sha256'] and record['recipe'] == config['recipe']
        assert sha256(source / 'trajectory.npz') == record['trajectory_sha256']
        assert row['exact_sampling_draws'] == 0 and row['all_actual72_inputs_equal'] and row['all_option_memory_equal']
        assert row['native_events_and_terminal_reward_equal'] and row['normal_cleared'] == record['normal_cleared']
        assert row['decisions'] == record['decisions']
        natural_start(record)
        seeds.append(record['seed'])
        outcomes.append(record['normal_cleared'])
    assert len(set(seeds)) == 32 and set(seeds) == set(protocol['development_roots'])
    assert sum(outcomes) == proof['summary']['normal_clears'] >= 30
    plan = json.loads((directory / 'plan.json').read_text())
    assert all(config['source_sha256'].get(name) == digest for name, digest in plan['runtime_source_sha256'].items())
    return proof


def audit_one(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]))


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    config = json.loads(args.config.read_text())
    assert_frozen(config, args.game, args.reference)
    proof = qualification(config, args.development_audit)
    if proof is None:
        return 2
    checkpoint = Path(config['checkpoint'])
    old_seeds = set()
    for path in args.registry.glob('panel-*.json'):
        old_seeds.update(json.loads(path.read_text())['seeds'])
    # Nothing above this point creates a run, claims a panel or reveals seeds.
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.config, args.out / 'frozen_config.json')
    for relative in config['source_sha256']:
        target = args.out / 'sources' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    allocation = reserve_panel(args.registry, checkpoint, config['checkpoint_sha256'], config['binary_sha256'])
    seeds = allocation['seeds']
    assert len(seeds) == len(set(seeds)) == 64 and not set(seeds) & old_seeds
    assert min(seeds) >= 38000
    assert not set(seeds) & set(json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'])
    save_json(args.out / 'plan.json', {'allocation': allocation, 'frozen_config_sha256': sha256(args.config),
        'development_proof_sha256': sha256(args.development_audit / 'verification.json'),
        'final': 'same frozen policy fresh64 >=61 and each32 >=30; natural team0 Normal Ending; all controls/memory audit plus2 full draw traces',
        'all_allocated_seeds_remain_retired': True, 'goal_complete': False})
    episodes, checks, batches, losses = [], [], [0, 0], [0, 0]
    (args.out / 'audit').mkdir()
    try:
        for begin in range(0, 64, args.batch):
            assert_frozen(config, args.game, args.reference)
            end = min(begin + args.batch, 32 if begin < 32 else 64)
            panel = begin // 32
            rows = batch_campaigns(args.out / 'episodes', seeds[begin:end], checkpoint, mode='student', temperature=.2, cap=config['cap'])
            for row in rows:
                natural_start(row)
            episodes.extend(rows)
            jobs = [(str(args.out / 'episodes' / f"campaign-{row['seed']}"), str(checkpoint), str(args.out / 'audit' / f"campaign-{row['seed']}")) for row in rows]
            with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
                current_checks = list(pool.map(audit_one, jobs))
            checks.extend(current_checks)
            batches[panel] += sum(row['normal_cleared'] for row in rows)
            losses[panel] += sum(not row['normal_cleared'] for row in rows)
            save_json(args.out / f'audit_batch_{begin:02d}.json', {'episodes': current_checks})
            save_json(args.out / 'progress.json', {'observed': len(episodes), 'batch_clears': batches, 'losses': losses})
            print('actual37-option final panel', len(episodes), 'clears', batches, 'losses', losses, flush=True)
            if sum(losses) > 3 or max(losses) > 2:
                break
        assert_frozen(config, args.game, args.reference)
        passed = len(episodes) == 64 and sum(batches) >= 61 and min(batches) >= 30
        result = {'checkpoint_sha256': config['checkpoint_sha256'], 'allocation': allocation, 'episodes': episodes,
            'batch_clears': batches, 'losses': losses, 'observed': len(episodes), 'criterion_passed': passed,
            'passed': False, 'goal_complete': False, 'unrun_but_retired_seeds': seeds[len(episodes):],
            'status': 'awaiting_draw_reference' if passed else 'failed', 'scope': 'actual complete natural Normal; fixed37-option policy and deterministic grouped96f decoder'}
        save_json(args.out / 'independent_actions.json', {'checkpoint_sha256': config['checkpoint_sha256'], 'episodes': checks,
            'actual_physical_decisions': sum(row['decisions'] for row in checks),
            'all_actual_inputs_memory_native_events_terminal_rewards_audited': True})
        save_json(args.out / 'results.json', result)
        if not passed:
            return 0
        successful = [args.out / 'episodes' / f"campaign-{row['seed']}" for row in episodes if row['normal_cleared']]
        verify_full_hashes(SimpleNamespace(binary=BINARY, reference=args.reference, game=args.game,
            out=args.out / 'full_hashes', sources=successful[:2]))
        hashes = json.loads((args.out / 'full_hashes/verification.json').read_text())
        assert len(hashes['cases']) == 2 and hashes['all_frame_hashes_equal']
        assert all(row['per_frame_hash_mismatches'] == 0 and row['native_final_status']['cleared'] == 1 and row['native_final_status']['supervisor'] == 9 for row in hashes['cases'])
        assert_frozen(config, args.game, args.reference)
        result.update(passed=True, status='passed_independently_verified',
            action_audit_sha256=sha256(args.out / 'independent_actions.json'),
            full_hash_audit_sha256=sha256(args.out / 'full_hashes/verification.json'))
        save_json(args.out / 'results.json', result)
        print('frozen37-option completeNormal final verified', batches, '/64', flush=True)
        return 0
    except BaseException:
        save_json(args.out / 'technical_failure.json', {'error': traceback.format_exc(), 'episodes': episodes,
            'passed': False, 'goal_complete': False, 'all_allocated_seeds_retired': seeds})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'game', 'reference', 'development-audit', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--registry', type=Path, default=Path('.tmp_v955_acceptance_registry_20261130'))
    p.add_argument('--batch', type=int, choices=(1, 2, 4, 8), default=8)
    sys.exit(main(p.parse_args()))
