"""Compare continuous repairs from stage 5 and 6B on an audited one-life training loss."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl import v1194_reactive_full_teacher as teacher
from tools.rl import v1119_mpc_full_hashes as drawn
from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v938_full_campaign_hashes import replay
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_SHA
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1692_low_resource_full_choice_sweep import SEED
from touhou_rl.training_arena.logic import sha256


def run(stage, src, out, allow_repair_bomb=True, seed=SEED, *, repair_until_stage=None):
    source = read(src / 'episode.json')
    teacher.main(argparse.Namespace(seed=seed, prefix_source=src, prefix_stage=stage, out=out,
                                   horizon=48, forced_steps=16, max_queries=100000,
                                   allow_repair_bomb=allow_repair_bomb,repair_until_stage=repair_until_stage))
    episode = read(out / 'episode.json')
    prefix = read(out / 'matched-prefix.json')
    cut = prefix['controls_before_6B' if stage == 7 else 'controls_before_takeover']
    terminal = episode['final_native_status']
    assert episode['end'] in ('normal_clear', 'native_failure') and terminal['practice'] == terminal['retries'] == 0
    assert episode['reset_state'] == source['reset_state'] and episode['reset_hash'] == source['reset_hash']
    assert episode['checkpoint_sha256'] == sha256(REFERENCE)
    assert prefix['all_earlier_522_inputs_and_masks_equal'] and prefix['source_episode_sha256'] == sha256(src / 'episode.json')
    assert sha256(out / 'trajectory.npz') == episode['trajectory_sha256']
    with np.load(out / 'trajectory.npz', allow_pickle=False) as actual, np.load(src / 'trajectory.npz', allow_pickle=False) as base:
        for field in ('action', 'frame', 'mask', 'stage'):
            assert np.array_equal(actual[field][:cut], base[field][:cut]), field
        assert np.array_equal(actual['features'][:cut+1], base['features'][:cut+1, :522])
        assert actual['stage'][cut] == stage and not actual['teacher_corrected'][:cut].any()
        first_6b = np.flatnonzero(actual['stage'] == 7)
        entry = actual['features'][first_6b[0], [2, 3]] * [4, 8] if len(first_6b) else None
        inputs = np.repeat(actual['mask'], np.diff(np.r_[0, actual['frame']])).astype(np.uint16)
        launches = actual['teacher_corrected'].astype(bool) & ((actual['action'] % 2) != 0)
        corrected_bomb_controls = int(launches.sum())
        assert allow_repair_bomb or corrected_bomb_controls == 0
    assert len(inputs) == episode['frames']
    review = out / 'independent-audit'
    if episode['normal_cleared']:
        drawn.main(argparse.Namespace(source=out, out=review))
        assert read(review / 'verification.json')['all_per_frame_hashes_equal']
    else:
        review.mkdir()
        np.save(review / 'actual_full_inputs.npy', inputs)
        reference = replay(BINARY, GAME, review / 'engine-0', seed, inputs)
        assert reference['frames'] == len(inputs) and reference['status'] == terminal
        differences = {k: [episode['final_state'][k], v] for k, v in reference['state'].items() if episode['final_state'][k] != v}
        assert set(differences).issubset({'stage_generation'}), differences
        save_json(review / 'verification.json', {'frames': reference['frames'], 'native_final_status': reference['status'],
                  'trace_sha256': reference['trace_sha256'], 'capture_origin_differences': differences, 'audio': reference['audio']})
    configs = [out / 'parent/game/th08.cfg', *out.glob('parent/game/fork-private-*/th08.cfg'),
               *review.glob('engine-*/game/th08.cfg')]
    assert len(configs) >= 2
    for config in configs:
        fields = decode(config)
        assert all(fields.get(field) == 0 for field in FIELDS), config
    return {'seed': seed, 'takeover_stage': stage, 'native_clear': episode['normal_cleared'], 'actual_frames': len(inputs),
            'matched_natural_controls': cut, '6B_entry_lives_Bomb': entry.tolist() if entry is not None else None,
            'teacher_corrections': episode['corrections'], 'private_audio_configs_muted': len(configs),
            'teacher_corrected_bomb_controls': corrected_bomb_controls,
            'episode_sha256': sha256(out / 'episode.json'), 'replay_sha256': sha256(review / 'verification.json')}


def main(args):
    identity()
    assert sha256(teacher.BINARY) == FORK_SHA
    cohort = read(args.cohort / 'plan.json')
    student = read(args.student / 'verification.json')
    sweep = read(args.sweep / 'verification.json')
    assert cohort['training_only'] and student['training_only'] and sweep['training_only']
    assert SEED in cohort['seeds'] and SEED not in read(args.fit / 'plan.json')['protected_never_gradient']
    assert sweep['seed'] == SEED and sweep['actual_all_ending_labels'] == 18 and not sweep['actual_winning_options']
    verified = next(row for row in student['rows'] if row['seed'] == SEED)
    assert verified['exact_unforced_natural_replay'] and not verified['native_clear'] and not verified['Phi_cleared']
    src = Path(verified['source'])
    assert sha256(src / 'episode.json') == verified['source_record_sha256']
    assert sha256(src / 'trajectory.npz') == verified['trajectory_sha256']
    out = args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'training_only': True, 'seed': SEED, 'source': str(src),
              'source_episode_sha256': verified['source_record_sha256'], 'source_trajectory_sha256': verified['trajectory_sha256'],
              'source_sweep_proof_sha256': sha256(args.sweep / 'verification.json'), 'takeover_stages': [5, 7],
              'ordinary_sha256': sha256(BINARY), 'fork_sha256': FORK_SHA, 'Phi_sha256': sha256(REFERENCE),
              'source_implementation_sha256': sha256(__file__), 'teacher_implementation_sha256': sha256(teacher.__file__),
              'SDL_AUDIODRIVER': 'dummy', 'scope': 'training teacher, identical natural prefix before each independently scheduled takeover'})
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = [pool.submit(run, stage, src, out / f'takeover-{stage}') for stage in (5, 7)]
        for done in as_completed(tasks):
            rows.append(done.result())
            save_json(out / 'progress.json', {'audited_arms': len(rows)})
    assert next(row for row in rows if row['takeover_stage'] == 7)['6B_entry_lives_Bomb'] == [1, 2]
    result = {'training_only': True, 'actual_arms': len(rows), 'gradient_updates': 0,
              'teacher_clears': sum(row['native_clear'] for row in rows),
              'private_audio_configs_muted': sum(row['private_audio_configs_muted'] for row in rows),
              'rows': sorted(rows, key=lambda row: row['takeover_stage'])}
    save_json(out / 'verification.json', result)
    print('low-stock natural teacher comparison', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'student', 'sweep', 'fit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
