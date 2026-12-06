"""Independent option boundary, decoder-memory, actual-input and native audit."""
import argparse
import json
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
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256


def audit(source, checkpoint, out, reference_source=None, replay=False, *, late_defer_frames=8, fixed_current_frames=8):
    out.mkdir(exist_ok=False)
    row = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    assert sha256(checkpoint) == row['checkpoint_sha256']
    assert row['physical_actions'] == 72 and row['policy_options'] == 37 and row['commitment_frames'] == 8
    assert late_defer_frames in (2, 8) and row.get('late_defer_frames', 8) == late_defer_frames
    assert fixed_current_frames in (8,32) and row.get('fixed_current_frames', 8) == fixed_current_frames
    assert row['natural_start'] and row['warm_prefix'] is None and not row['continues']
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert all(all(cfg[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for cfg in row['audio'])
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        d = {k: data[k].copy() for k in data.files}
    x = d['features']
    n = len(x)
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint)).eval()
    clocks = tuple(getattr(model,'stage5_state3_ages',[]))
    assert clocks==tuple(row.get('stage5_state3_ages',[]))
    assert bool(clocks)==('state3_age' in d)
    limit = int(getattr(model,'state3_max_commits',1))
    assert limit==row.get('state3_max_commits',1) and limit in (1,2)
    assert limit==1 or len(clocks)>=limit
    history = int(getattr(model,'state3_history_steps',0))
    assert history==row.get('state3_history_steps',0) and bool(history)==('stage5_elapsed_decisions' in d)
    followup = bool(getattr(model,'uses_state3_followup',False))
    assert followup==row.get('uses_state3_followup',False) and (not followup or (history and limit==2))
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
    state3 = (x[:,165]>.5)&(x[:,11]>.5)&(x[:,8]<.5)&(x[:,3]==0)
    generator = torch.Generator().manual_seed(row['sampling_rng_seed'])
    remaining, held, option, boundaries, draws = 0, -1, 0, 0, 0
    log_error = 0.
    age, queries, commits = -1,0,0
    seen = set()
    held_in_state3 = False
    elapsed = -1
    with torch.inference_mode():
        for i in range(n):
            if history:
                elapsed = elapsed+1 if x[i,165]>.5 else -1
                assert elapsed==d['stage5_elapsed_decisions'][i], (i,'observable stage progress')
            valid = bool(eligible[i])
            timed_query = False
            if clocks:
                assert row['mode']=='student'
                age = age + 1 if state3[i] else -1
                assert age==d['state3_age'][i], (i,'observed state-3 clock')
                if state3[i]:
                    timed_query = age in clocks and age not in seen and commits<limit
                    valid = timed_query or held_in_state3
                    if not held_in_state3:
                        remaining = 0
                elif held_in_state3:
                    remaining, held, option = 0,-1,0
                    held_in_state3 = False
            if not valid:
                remaining, held, option = 0, -1, 0
            choose = bool(valid and remaining == 0)
            assert bool(d['option_decision'][i]) == choose, (i, 'boundary')
            sampled = choose and row['mode'] == 'sample'
            assert bool(d['stochastic'][i]) == sampled
            if choose:
                vector = torch.from_numpy(x[i])
                if timed_query:
                    seen.add(age)
                    queries += 1
                    prior = original(vector[:522])[0]
                    if history:
                        previous = torch.from_numpy(x[i-min(history,elapsed)])
                        if followup and commits:
                            logits, _ = model.state3_followup_logits(vector,prior,age,elapsed,previous)
                        else:
                            logits, _ = model.state3_context_logits(vector,prior,age,elapsed,previous)
                    else:
                        logits, _ = model.state3_logits(vector,prior,age)
                else:
                    logits, _ = model(vector)
                option = int(logits.argmax())
                if sampled:
                    scaled = logits / row['sampling_temperature']
                    option = int(torch.multinomial(scaled.softmax(-1), 1, generator=generator))
                    log_error = max(log_error, abs(float(scaled.log_softmax(-1)[option]) - float(d['log_prob'][i])))
                    draws += 1
                remaining = 1 if late_defer_frames == 2 and late[i] and option == 0 else 4
                if timed_query:
                    assert option==0 or option%2==1
                    remaining = 4 if option else 1
                    held_in_state3 = option>0
                    commits += int(held_in_state3)
                shoot = reference_actions[i] // 2 % 2
                held = -1 if option == 0 else ((option - 1) // 2) * 4 + shoot * 2 + (option - 1) % 2
                if late[i] and option % 2 and held == reference_actions[i]:
                    remaining = fixed_current_frames // 2
                boundaries += 1
            action = int(reference_actions[i]) if option == 0 else held
            assert int(d['option'][i]) == option and int(d['remaining_before'][i]) == remaining, (i, 'decoder memory')
            assert int(d['action'][i]) == action and int(d['mask'][i]) == action_mask(action), (i, 'physical control')
            if not sampled:
                assert d['log_prob'][i] == 0.
            remaining = max(0, remaining - 1)
            held_in_state3 = held_in_state3 and remaining>0
    assert log_error < 1e-4
    final = row['final_state']
    died = np.maximum(0., np.r_[x[1:, 5] * 4, final['deaths']] - x[:, 5] * 4)
    spent = np.maximum(0., x[:, 3] * 8 - np.r_[x[1:, 3] * 8, final['bombs_remaining']])
    changed = np.r_[d['stage'][1:], final['stage']] != d['stage']
    assert np.allclose(d['native_deaths_delta'], died, rtol=0, atol=1e-6)
    assert np.allclose(d['native_bombs_spent'], spent, rtol=0, atol=1e-6)
    assert np.array_equal(d['native_stage_change'], changed)
    assert np.all(np.diff(np.r_[0, d['frame']]) == 2)
    expected_reward = np.zeros(n, np.float32)
    expected_reward[-1] = float(row['normal_cleared'])
    assert np.array_equal(d['reward'], expected_reward) and row['return'] == float(row['normal_cleared'])
    result = {'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'), 'checkpoint_sha256': sha256(checkpoint),
        'decisions': n, 'option_boundaries': boundaries, 'exact_sampling_draws': draws, 'max_log_probability_error': log_error,
        'all_actual72_inputs_equal': True, 'all_option_memory_equal': True, 'native_events_and_terminal_reward_equal': True,
        'normal_cleared': row['normal_cleared'], 'goal_complete': False}
    if clocks:
        assert commits<=limit and queries<=len(clocks)
        result.update(stage5_state3_ages=list(clocks), all_state3_clocks_audited=True,
                      state3_queries=queries,state3_commits=commits)
        if limit != 1:
            result['state3_max_commits'] = limit
    if history:
        result.update(state3_history_steps=history,all_stage5_progress_audited=True)
    if followup:
        result['all_state3_followup_decisions_audited'] = True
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
            assert env.reset(row['seed']) == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
            cooldown = 0
            state, vector, _ = env.observe(2, cooldown, RECIPE)
            for i in range(n):
                assert np.array_equal(vector, x[i]), (i, 'independent native replay576')
                state, vector, cooldown, info, status = env.fast_step(int(d['action'][i]), int(d['mask'][i]), cooldown, RECIPE, 2)
            assert state == final and status == row['final_native_status']
            env.close()
            result.update(all_replayed576_equal=True, native_final_equal=True, replay_audio=env.audio)
    if late_defer_frames == 2:
        result['late_defer_frames'] = late_defer_frames
    if fixed_current_frames == 32:
        result['fixed_current_frames'] = fixed_current_frames
    save_json(out / 'verification.json', result)
    print('37-option independent audit passed', json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'checkpoint', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--reference-source', type=Path)
    p.add_argument('--replay', action='store_true')
    p.add_argument('--late-defer-frames', type=int, choices=(2, 8), default=8)
    p.add_argument('--fixed-current-frames', type=int, choices=(8, 32), default=8)
    args = p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    audit(args.source, args.checkpoint, args.out, args.reference_source, args.replay,
          late_defer_frames=args.late_defer_frames, fixed_current_frames=args.fixed_current_frames)
