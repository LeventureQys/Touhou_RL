"""Prime the actual stage7 observation origin before replaying deterministic native prefixes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1095_private_fork_probe import RECIPE as RESTORE_RECIPE
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE
from tools.rl.v904_logic_learning import action_mask, save_json
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.logic import sha256


def restore_stage_primed(env, row, arrays, index):
    reset = env.reset(row['seed'])
    assert reset == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
    entry = int(np.flatnonzero(arrays['stage'] == 7)[0])
    assert 2 <= entry < index - 1
    # sequence tracks every frame, while the cold control reader tracks every
    # two frames. Stop BEFORE the first stage7 crossing, then perform the
    # original two-frame input so its observer-relative RNG origin is anchored
    # at exactly the original cold observation. No game-state write is used.
    masks = np.repeat(arrays['mask'][:entry - 1], 2).astype(np.uint16)
    env.sequence(masks)
    cooldown = round(float(arrays['features'][entry - 1, 393]) * 32)
    env.observe(int(arrays['action'][entry - 2]), cooldown, RECIPE)
    state, vector, cooldown, _, status = env.fast_step(int(arrays['action'][entry - 1]), int(arrays['mask'][entry - 1]), cooldown, RECIPE, 2)
    event = next(e for e in row['events'] if e['event'] == 'stage_enter' and e['state']['stage'] == 7)
    assert env.frames == event['frame'] and state == event['state'] and status == event['native']
    assert np.array_equal(vector, arrays['features'][entry])
    masks = np.repeat(arrays['mask'][entry:index], 2).astype(np.uint16)
    assert len(masks) >= 4
    env.sequence(masks[:-2])
    cooldown = round(float(arrays['features'][index - 1, 393]) * 32)
    env.observe(int(arrays['action'][index - 2]), cooldown, RECIPE)
    env.fast_step(int(arrays['action'][index - 1]), int(arrays['mask'][index - 1]), cooldown, RECIPE, 2)
    previous = int(arrays['action'][index - 1])
    cooldown = round(float(arrays['features'][index, 393]) * 32)
    state, vector, _ = env.observe(previous, cooldown, RECIPE)
    assert np.array_equal(vector, arrays['features'][index])
    return state, vector, previous, cooldown


def one(source, checkpoint, out):
    out.mkdir()
    row = json.loads((source / 'episode.json').read_text())
    assert row['checkpoint_sha256'] == sha256(checkpoint) and row['mode'] == 'sample'
    assert row['sampling_temperature'] == row['decision_temperature'] == .2
    assert row['recipe'] == asdict(RECIPE) == asdict(RESTORE_RECIPE)
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as file:
        keys = ('features', 'action', 'mask', 'frame', 'stage', 'option', 'option_decision',
                'stochastic', 'remaining_before', 'fixed_remaining_before', 'log_prob', 'value')
        d = {key: file[key].copy() for key in keys}
    x = d['features']
    active = (x[:, 167] > .5) & (x[:, 3] == 0) & ((x[:, 8] > .5) | (x[:, 11] > .5))
    index = int(np.flatnonzero(active)[0]); assert index >= 2
    assert d['option_decision'][index] and not active[:index].any()
    assert not d['option'][:index].any() and not d['fixed_remaining_before'][:index].any()
    assert np.array_equal(d['stochastic'][:index], d['option_decision'][:index])
    model = torch.jit.load(str(checkpoint)).eval()
    onehot = torch.zeros(37); onehot[0] = 1.
    actual_generator = torch.Generator().manual_seed(row['sampling_rng_seed'])
    shortcut_generator = torch.Generator().manual_seed(row['sampling_rng_seed'])
    past = np.flatnonzero(d['stochastic'][:index])
    with torch.inference_mode():
        for i in past:
            logits, _ = model(torch.from_numpy(x[i]))
            probability = (logits / .2).softmax(-1)
            assert torch.equal(probability, onehot)
            assert int(torch.multinomial(probability, 1, generator=actual_generator)) == 0
            assert int(torch.multinomial(onehot, 1, generator=shortcut_generator)) == 0
    assert torch.equal(actual_generator.get_state(), shortcut_generator.get_state())
    np.save(out / 'prefix_policy_rng_state.npy', shortcut_generator.get_state().numpy())
    started = time.perf_counter()
    with CampaignLogicEnv(BINARY, '/root/v400-data/game', out / 'engine') as env:
        state, vector, _, cooldown = restore_stage_primed(env, row, d, index)
        prefix_seconds = time.perf_counter() - started
        assert np.array_equal(vector, x[index])
        remaining = fixed = 0; held = -1; option = 0; draws = 0
        started_suffix = time.perf_counter()
        with torch.inference_mode():
            for i in range(index, len(x)):
                assert np.array_equal(vector, x[i]), (row['seed'], i, 'actual current576')
                if not risk_active(state):
                    fixed, held = 0, -1
                if remaining == 0:
                    option, fixed, held = 0, 0, -1
                choose = risk_active(state) and remaining == 0
                assert choose == bool(d['option_decision'][i])
                prior, _ = model.reference(torch.from_numpy(vector[:522]))
                reference_action = int(prior.argmax())
                if choose:
                    logits, value = model.option_logits(torch.from_numpy(vector), prior)
                    scaled = logits / .2
                    option = int(torch.multinomial(scaled.softmax(-1), 1, generator=shortcut_generator))
                    assert abs(float(scaled.log_softmax(-1)[option]) - float(d['log_prob'][i])) < 1e-4
                    assert np.float32(value) == d['value'][i]
                    remaining = model.baseline_steps if option == 0 else 48
                    fixed = 0 if option == 0 else model.commitment_steps
                    held = -1 if option == 0 else ((option - 1) // 2) * 4 + (reference_action // 2 % 2) * 2 + (option - 1) % 2
                    draws += 1
                action = reference_action if fixed == 0 else held
                assert option == d['option'][i] and remaining == d['remaining_before'][i] and fixed == d['fixed_remaining_before'][i]
                assert action == d['action'][i] and action_mask(action) == d['mask'][i]
                state, vector, cooldown, info, status = env.fast_step(action, action_mask(action), cooldown, RECIPE, 2)
                remaining, fixed = max(0, remaining - 1), max(0, fixed - 1)
                if i % 4096 == 0:
                    print('native prefix suffix actual controls matched', row['seed'], i - index, flush=True)
        suffix_seconds = time.perf_counter() - started_suffix
        save_json(out / 'final_comparison.json', {'actual_state': state, 'expected_state': row['final_state'],
            'state_differences': {key: {'actual': value, 'expected': row['final_state'].get(key)} for key, value in state.items()
                                  if value != row['final_state'].get(key)},
            'actual_status': status, 'expected_status': row['final_native_status'],
            'actual_frames': env.frames, 'expected_frames': row['frames'],
            'all_suffix_inputs_features_options_memory_RNG_equal': True, 'goal_complete': False})
        assert state == row['final_state'] and status == row['final_native_status'] and env.frames == row['frames']
        env.close()
        audio = env.audio
    return {'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
        'source_trajectory_sha256': row['trajectory_sha256'], 'seed': row['seed'],
        'prefix_actual_input_controls': index, 'prefix_actual_frames': int(d['frame'][index - 1]),
        'prefix_fallback_RNG_draws': len(past), 'exact_prefix_RNG_state_equal': True,
        'first_active576_exact': True, 'stage7_entry_all25_and_native_status_exact': True, 'stage_observation_origin_primed_without_state_write': True, 'matched_actual_suffix_controls': len(x) - index,
        'matched_actual_suffix_RNG_draws': draws, 'all_actual_suffix_features_options_memory_inputs_values_logp_equal': True,
        'native_final_state_and_status_equal': True, 'prefix_restore_seconds': prefix_seconds,
        'suffix_neural_reproduction_seconds': suffix_seconds, 'audio': audio,
        'new_independent_training_games': 0, 'actual_gradient_updates': 0,
        'scope': 'two bounded known actual cold trajectories replayed from their natural inputs; no resource/state edit, no throughput or new policy capability claim'}


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    collection = Path('.tmp_v1483_group_return_collection_20261201')
    meta = json.loads((collection / 'manifest.json').read_text())
    assert meta['all_complete_actual_source_controls_audited'] and meta['actual_games'] == 32
    checkpoint = Path(meta['checkpoint'])
    cases = [one(collection / 'replica-00/sampling' / f'campaign-{seed}', checkpoint, args.out / f'case-{seed}') for seed in (37000, 37003)]
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(checkpoint), 'binary_sha256': sha256(BINARY),
        'source_collection_manifest_sha256': sha256(collection / 'manifest.json'), 'cases': cases,
        'goal_complete': False, 'training_sampler_not_yet_integrated': True,
        'meaning': 'actual prefix/RNG/neural suffix fidelity probe; final acceptance remains full cold start'})
    print('deterministic native prefix and neural RNG suffix matched', json.dumps(cases), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
