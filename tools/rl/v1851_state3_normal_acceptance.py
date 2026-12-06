"""Apply the existing full-Normal acceptance protocol to a frozen 37-option policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v938_full_campaign_hashes import main as verify_frame_hashes
from tools.rl.v1010_native_acceptance import natural_start, required_sources
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, GAME_HASHES, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1724_stage5_handoff_screen import registry
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS, reserve_panel

DRAW_REFERENCE = Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')
DRAW_SHA256 = '249cf84b2a71e53a851e411f2976f6533e542f389b06de8928189d2b3eb9e68d'
REPLAY_FLAGS = ('all_actual72_inputs_equal', 'all_option_memory_equal', 'all_replayed576_equal',
                'native_final_equal', 'native_events_and_terminal_reward_equal', 'all_state3_clocks_audited',
                'all_stage5_progress_audited', 'all_state3_followup_decisions_audited')


def episode_record(source, seed, policy_hash):
    episode = read(source / 'episode.json')
    natural_start(episode)
    assert episode['seed'] == seed and episode['checkpoint_sha256'] == policy_hash
    assert episode['binary_sha256'] == sha256(BINARY) and episode['reference_sha256'] == sha256(REFERENCE)
    assert episode['natural_start'] and episode['end'] != 'frame_cap'
    assert episode['observation_features'] == 576 and episode['policy_options'] == 37 and episode['uses_state3_followup']
    assert sha256(source / 'trajectory.npz') == episode['trajectory_sha256']
    assert episode['normal_cleared'] == cleared(episode['final_native_status'], episode['visited_stages'])
    return episode


def verified_actions(proof, episode, digest, episode_sha):
    assert proof['checkpoint_sha256'] == digest and proof['source_record_sha256'] == episode_sha
    assert all(proof[flag] for flag in REPLAY_FLAGS)
    assert proof['decisions'] == episode['decisions']
    assert proof['normal_cleared'] == episode['normal_cleared']


def final_audit(source, destination, seed, checkpoint, checksum):
    episode = episode_record(source, seed, checksum)
    proof = audit(source, checkpoint, destination, replay=True)
    episode_sha = sha256(source / 'episode.json')
    verified_actions(proof, episode, checksum, episode_sha)
    with np.load(source / 'trajectory.npz', allow_pickle=False) as trace:
        changed = (trace['action'] != trace['reference_action']) | (trace['option'] > 0)
        assert np.all(trace['stage'][changed] == 5)
    for config in (source / 'game/th08.cfg', destination / 'engine/game/th08.cfg'):
        audio = decode(config) or {}
        assert all(audio.get(field) == 0 for field in FIELDS), config
    return {'seed': seed, 'normal_cleared': episode['normal_cleared'], 'actual_controls': proof['decisions'],
            'source': str(source), 'episode_sha256': episode_sha, 'trajectory_sha256': episode['trajectory_sha256'],
            'audit_sha256': sha256(destination / 'verification.json'), 'private_audio_configs_muted': 2}


def development_qualification(args, checkpoint, checksum, plan):
    qualification = read(args.development / 'verification.json')
    development_roots = read(PROTOCOL)['development_roots']
    rows = qualification['rows']
    assert [row['seed'] for row in rows] == plan['seeds'] == development_roots
    assert len(rows) == qualification['actual_native_full_replays'] == 32
    assert checksum == qualification['checkpoint_sha256'] == plan['checkpoint_sha256']
    assert Path(plan['checkpoint']) == checkpoint
    assert plan['protocol_sha256'] == sha256(PROTOCOL)
    assert plan['binary_sha256'] == sha256(BINARY) and plan['Phi_sha256'] == sha256(REFERENCE)
    assert plan['fit_proof_sha256'] == sha256(args.fit / 'verification.json')
    assert plan['screen_proof_sha256'] == sha256(args.screen / 'verification.json')
    for name, value in plan['source_sha256'].items():
        archive = args.development / Path(name).name
        assert sha256(archive) == value
        if archive.name in ('v1349_temporal_option_audit.py', 'v1352_temporal_option_campaigns.py'):
            assert sha256(ROOT / name) == value
    wins = sum(row['normal_cleared'] for row in rows)
    assert qualification['candidate_clears'] == wins and qualification['development_qualification_passed'] == (wins >= 30)
    if wins >= 30:
        for row in rows:
            seed = row['seed']
            source = args.development / 'campaigns' / f'campaign-{seed}'
            assert source == Path(row['source']) and row['complete_independent_native_replay']
            episode = episode_record(source, seed, checksum)
            assert sha256(source / 'episode.json') == row['episode_sha256']
            assert episode['trajectory_sha256'] == row['trajectory_sha256']
            proof_file = args.development / 'audit' / f'campaign-{seed}' / 'verification.json'
            assert sha256(proof_file) == row['audit_sha256']
            verified_actions(read(proof_file), episode, checksum, row['episode_sha256'])
            assert row['normal_cleared'] == episode['normal_cleared']
    return wins


def main(args):
    identity()
    assert sha256(args.draw_reference) == DRAW_SHA256
    plan = read(args.development / 'plan.json')
    assert plan['chosen_arm'] == 'followup' and plan['required_native_clears'] == 30
    checkpoint = args.fit / 'followup.ts'
    checksum = sha256(checkpoint)
    fit = read(args.fit / 'verification.json')
    fitted_plan = read(args.fit / 'plan.json')
    screen = read(args.screen / 'verification.json')
    screen_plan = read(args.screen / 'comparison_plan.json')
    assert fit['frozen_Phi'] and checksum == fit['models']['followup']['checkpoint_sha256']
    assert checksum == screen_plan['checkpoint_sha256']['followup']
    assert screen['actual_audited_games'] == screen['actual_full_native_replays'] == 2 * len(screen_plan['seeds'])
    assert screen['models']['followup']['qualified_for_formal_development']
    registered = registry()
    assert registered == plan['registered_final_panels'] == screen_plan['final_registry_snapshot']
    if development_qualification(args, checkpoint, checksum, plan) < 30:
        print('final panel not allocated; development qualification below 30/32', flush=True)
        return 2
    paths = set(required_sources('native576-campaign-v1')) | {
        Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1349_temporal_option_audit.py',
        'tools/rl/v1352_temporal_option_campaigns.py', 'tools/rl/v1254_campaign_fast_rollouts.py',
        'tools/rl/v1058_terminal_branch_teacher.py', 'tools/rl/v1652_repeated_early_option_cold_audit.py',
        'tools/rl/v1541_west8_trigger_endings.py', 'tools/rl/v1729_stage5_handoff_formal.py',
    }
    sources = {name: sha256(ROOT / name) for name in sorted(paths)}
    binary_hash = sha256(BINARY)
    args.out.mkdir(exist_ok=False)
    (args.out / 'audit').mkdir()
    for name in sources:
        target = args.out / 'sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    assert registry() == registered
    allocation = reserve_panel(REGISTRY, checkpoint, checksum, binary_hash)
    seeds = allocation['seeds']
    reviewed = set(plan['seeds']) | set(screen_plan['seeds']) | set(fitted_plan['fitted_roots'])
    assert len(seeds) == len(set(seeds)) == 64 and set(seeds).isdisjoint(reviewed | EXPOSED_NON_FINAL_SEEDS)
    save_json(args.out / 'plan.json', {'allocation': allocation, 'source_sha256': sources,
              'development_proof_sha256': sha256(args.development / 'verification.json'),
              'checkpoint_sha256': checksum, 'binary_sha256': binary_hash, 'game_assets': GAME_HASHES,
              'draw_reference_sha256': DRAW_SHA256, 'SDL_AUDIODRIVER': 'dummy'})
    rows, wins, losses = [], [0, 0], [0, 0]
    result = {'batch_clears': wins, 'batch_losses': losses, 'rows': rows, 'passed': False,
              'goal_complete': False, 'allocated_roots_retired_after_use': seeds}
    try:
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=2, mp_context=context) as players, ProcessPoolExecutor(max_workers=6, mp_context=context) as reviewers:
            for i in range(0, len(seeds), 8):
                assert sha256(checkpoint) == checksum and sha256(BINARY) == binary_hash
                batch = seeds[i:i + 8]
                campaigns = args.out / 'campaigns'
                runners = [players.submit(roll, campaigns, batch[j:j + 4], checkpoint) for j in (0, 4)]
                assert [r['seed'] for job in runners for r in job.result()] == batch
                pending = [reviewers.submit(final_audit, campaigns / f'campaign-{seed}',
                            args.out / 'audit' / f'campaign-{seed}', seed, checkpoint, checksum) for seed in batch]
                verified = [job.result() for job in pending]
                rows.extend(verified)
                panel = i // 32
                wins[panel] += sum(row['normal_cleared'] for row in verified)
                losses[panel] += sum(not row['normal_cleared'] for row in verified)
                save_json(args.out / 'progress.json', {**result, 'actual_episodes': len(rows)})
                print('final audited results', len(rows), wins, losses, flush=True)
                if sum(losses) > 3 or max(losses) > 2:
                    break
        passed = len(rows) == 64 and sum(wins) >= 61 and min(wins) >= 30
        if passed:
            draws = [Path(row['source']) for row in rows if row['normal_cleared']][:2]
            verify_frame_hashes(SimpleNamespace(binary=BINARY, reference=args.draw_reference,
                                 game=GAME, out=args.out / 'full_hashes', sources=draws))
            proof = args.out / 'full_hashes' / 'verification.json'
            draw_proof = read(proof)
            assert len(draw_proof['cases']) == 2 and draw_proof['all_frame_hashes_equal']
            assert draw_proof['binary_sha256'] == binary_hash and draw_proof['draw_reference_sha256'] == DRAW_SHA256
            assert all(case['audio'] and all(item['muted'] for item in case['audio']) for case in draw_proof['cases'])
            result['full_hash_audit_sha256'] = sha256(proof)
        identity()
        assert sha256(checkpoint) == checksum and sha256(args.draw_reference) == DRAW_SHA256
        assert all(sha256(ROOT / name) == value for name, value in sources.items())
        result.update(passed=passed, goal_complete=passed, status='passed_independently_verified' if passed else 'failed')
    except BaseException as error:
        result.update(status='technical_failure', error=repr(error))
        save_json(args.out / 'verification.json', {**result, 'actual_episodes': len(rows)})
        raise
    save_json(args.out / 'verification.json', {**result, 'actual_episodes': len(rows)})
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('development', 'fit', 'screen', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--draw-reference', type=Path, default=DRAW_REFERENCE)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    sys.exit(main(parser.parse_args()))
