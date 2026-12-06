"""Independently audit full-ending temporal-option teacher suffixes and real prefixes."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256


def audit(source, checkpoint, out, reference_source=None, replay=False, start_stages=(7,)):
    out.mkdir(exist_ok=False)
    row = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    assert sha256(checkpoint) == row['checkpoint_sha256']
    assert row['physical_actions'] == 72 and row['policy_options'] == 37 and row['commitment_frames'] == 8
    assert not row['natural_start'] and row['warm_prefix'] is not None and not row['continues']
    assert row['full_ending_teacher'] and row['mode'] == 'counterfactual_teacher' and row['start_stage'] in start_stages
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert all(all(cfg[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for cfg in row['audio'])
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        d = {k: data[k].copy() for k in data.files}
    x = d['features']
    n = len(x)
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint)).eval()
    original = torch.jit.load(str(REFERENCE)).eval()
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in original.state_dict().items())
    prior_parts = []
    with torch.inference_mode():
        for chunk in torch.from_numpy(x).split(256):
            logits = original(chunk[:, :522])[0]
            top = logits.topk(2, -1).values
            for j in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
                logits[j] = original(chunk[j, :522])[0]
            prior_parts.append(logits.argmax(-1).numpy())
    reference_actions = np.concatenate(prior_parts)
    assert np.array_equal(reference_actions, d['reference_action'])
    early = ((x[:, 164] > .5) | (x[:, 165] > .5)) & (x[:, 8] > .5)
    late = (x[:, 167] > .5) & ((x[:, 8] > .5) | (x[:, 11] > .5))
    eligible = (x[:, 3] == 0) & (early | late)
    generator = torch.Generator().manual_seed(row['sampling_rng_seed'])
    remaining, held, option, boundaries, draws = 0, -1, 0, 0, 0
    log_error = 0.
    with torch.inference_mode():
        for i in range(n):
            if not eligible[i]:
                remaining, held, option = 0, -1, 0
            choose = bool(eligible[i] and remaining == 0)
            assert bool(d['option_decision'][i]) == choose, (i, 'boundary')
            sampled = choose and row['mode'] == 'sample'
            assert bool(d['stochastic'][i]) == sampled
            if choose:
                logits, _ = model(torch.from_numpy(x[i]))
                option = int(row['forced_option']) if i == 0 else int(logits.argmax())
                if sampled:
                    scaled = logits / row['sampling_temperature']
                    option = int(torch.multinomial(scaled.softmax(-1), 1, generator=generator))
                    log_error = max(log_error, abs(float(scaled.log_softmax(-1)[option]) - float(d['log_prob'][i])))
                    draws += 1
                remaining = 4
                shoot = reference_actions[i] // 2 % 2
                held = -1 if option == 0 else ((option - 1) // 2) * 4 + shoot * 2 + (option - 1) % 2
                boundaries += 1
            action = int(reference_actions[i]) if option == 0 else held
            assert int(d['option'][i]) == option and int(d['remaining_before'][i]) == remaining, (i, 'decoder memory')
            assert int(d['action'][i]) == action and int(d['mask'][i]) == action_mask(action), (i, 'physical control')
            if not sampled:
                assert d['log_prob'][i] == 0.
            remaining = max(0, remaining - 1)
    assert log_error < 1e-4
    final = row['final_state']
    died = np.maximum(0., np.r_[x[1:, 5] * 4, final['deaths']] - x[:, 5] * 4)
    spent = np.maximum(0., x[:, 3] * 8 - np.r_[x[1:, 3] * 8, final['bombs_remaining']])
    changed = np.r_[d['stage'][1:], final['stage']] != d['stage']
    assert np.allclose(d['native_deaths_delta'], died, rtol=0, atol=1e-6)
    assert np.allclose(d['native_bombs_spent'], spent, rtol=0, atol=1e-6)
    assert np.array_equal(d['native_stage_change'], changed)
    assert np.all(np.diff(np.r_[row['warm_prefix']['frames'], d['frame']]) == 2)
    expected_reward = np.zeros(n, np.float32)
    expected_reward[-1] = float(row['normal_cleared'])
    assert np.array_equal(d['reward'], expected_reward) and row['return'] == float(row['normal_cleared'])
    result = {'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'), 'checkpoint_sha256': sha256(checkpoint),
        'decisions': n, 'option_boundaries': boundaries, 'exact_sampling_draws': draws, 'max_log_probability_error': log_error,
        'all_actual72_inputs_equal': True, 'all_option_memory_equal': True, 'native_events_and_terminal_reward_equal': True,
        'normal_cleared': row['normal_cleared'], 'goal_complete': False, 'forced_option': row['forced_option'], 'scope': 'fullEnding conditional teacher suffix and actual natural input history, not final acceptance'}
    if reference_source is not None:
        old = json.loads((reference_source / 'episode.json').read_text())
        assert old['checkpoint_sha256'] == sha256(REFERENCE) and old['seed'] == row['seed']
        assert sha256(reference_source / 'trajectory.npz') == old['trajectory_sha256']
        with np.load(reference_source / 'trajectory.npz', allow_pickle=False) as data:
            for key in ('action', 'mask', 'frame', 'stage'):
                assert np.array_equal(d[key], data[key]), key
            assert np.array_equal(x[:, :522], data['features'][:, :522])
        assert row['reset_state'] == old['reset_state'] and row['reset_hash'] == old['reset_hash']
        assert final == old['final_state'] and row['final_native_status'] == old['final_native_status']
        result.update(original_Phi_complete_trace_equal=True, original_source=str(reference_source), original_record_sha256=sha256(reference_source / 'episode.json'))
    if replay:
        with CampaignLogicEnv(BINARY, '/root/v400-data/game', out / 'engine') as env:
            prefix = row['warm_prefix']
            source_folder = Path(prefix['source'])
            assert sha256(source_folder / 'episode.json') == prefix['source_record_sha256']
            source_row = json.loads((source_folder / 'episode.json').read_text())
            assert sha256(source_folder / 'trajectory.npz') == prefix['source_trajectory_sha256']
            with np.load(source_folder / 'trajectory.npz', allow_pickle=False) as native_source:
                if prefix.get('off_boundary_origin', False):
                    assert not native_source['option_decision'][prefix['source_decisions']]
                arrays = {key: native_source[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage')}
            state, vector, previous, cooldown = restore(env, source_row, arrays, prefix['source_decisions'])
            assert state['stage'] == row['start_stage']
            for i in range(n):
                assert np.array_equal(vector, x[i]), (i, 'independent native replay576')
                state, vector, cooldown, info, status = env.fast_step(int(d['action'][i]), int(d['mask'][i]), cooldown, RECIPE, 2)
            assert state == final and status == row['final_native_status']
            env.close()
            result.update(all_replayed576_equal=True, native_final_equal=True, replay_audio=env.audio)
    save_json(out / 'verification.json', result)
    print('37-option independent audit passed', json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'checkpoint', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--reference-source', type=Path)
    p.add_argument('--replay', action='store_true')
    args = p.parse_args()
    audit(args.source, args.checkpoint, args.out, args.reference_source, args.replay)
