"""Search 6B repairs while retaining the source's exact natural route through stage 5."""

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
from touhou_rl.training_arena.logic import sha256


def run(seed, base, out):
    episode = read(base / 'episode.json')
    teacher.main(argparse.Namespace(seed=seed, prefix_source=base, out=out, horizon=48, forced_steps=16, max_queries=100000))
    row = read(out / 'episode.json')
    prefix = read(out / 'matched-prefix.json')
    assert prefix['source_episode_sha256'] == sha256(base / 'episode.json') and prefix['all_earlier_522_inputs_and_masks_equal']
    assert row['end'] in ('normal_clear', 'native_failure') and row['checkpoint_sha256'] == sha256(REFERENCE)
    assert row['reset_state'] == episode['reset_state'] and row['reset_hash'] == episode['reset_hash']
    assert sha256(out / 'trajectory.npz') == row['trajectory_sha256']
    n = prefix['controls_before_6B']
    with np.load(out / 'trajectory.npz', allow_pickle=False) as result, np.load(base / 'trajectory.npz', allow_pickle=False) as original:
        for key in ('action', 'mask', 'frame', 'stage'):
            assert np.array_equal(result[key][:n], original[key][:n])
        assert not result['teacher_corrected'][:n].any()
        assert np.array_equal(result['features'][n], original['features'][n, :522])
        assert result['stage'][n] == 7 and result['frame'][n-1] == prefix['entry_frame']
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        inputs = np.repeat(result['mask'], np.diff(np.r_[0, result['frame']])).astype(np.uint16)
    assert len(inputs) == row['frames']
    audit = out / 'independent-audit'
    if row['normal_cleared']:
        drawn.main(argparse.Namespace(source=out, out=audit))
        assert read(audit / 'verification.json')['all_per_frame_hashes_equal']
    else:
        audit.mkdir()
        np.save(audit / 'actual_full_inputs.npy', inputs)
        actual = replay(BINARY, GAME, audit / 'engine-0', seed, inputs)
        assert actual['frames'] == row['frames'] and actual['status'] == row['final_native_status']
        assert all(row['final_state'][k] == v for k, v in actual['state'].items() if k != 'stage_generation')
        save_json(audit / 'verification.json', {'frames': actual['frames'], 'native_final_status': actual['status'],
            'trace_sha256': actual['trace_sha256'], 'audio': actual['audio']})
    configs = [out / 'parent/game/th08.cfg', *out.glob('parent/game/fork-private-*/th08.cfg'),
               *out.glob('independent-audit/engine-*/game/th08.cfg')]
    for path in configs:
        audio = decode(path)
        assert all(audio.get(k) == 0 for k in FIELDS), str(path)
    return {'seed': seed, 'source': str(base), 'source_normal_cleared': episode['normal_cleared'],
        'teacher_normal_cleared': row['normal_cleared'], 'same_6B_entry': True, 'entry_lives': prefix['entry_lives'],
        'entry_Bomb': prefix['entry_bombs'], 'matched_earlier_controls': n, 'actual_frames': row['frames'],
        'corrections': row['corrections'], 'private_audio_configs_muted': len(configs),
        'episode_sha256': sha256(out / 'episode.json'), 'replay_sha256': sha256(audit / 'verification.json')}


def main(args):
    identity()
    assert sha256(teacher.BINARY) == FORK_SHA
    assert all(read(p/'verification.json')['training_only'] for p in (args.cohort, args.student))
    selected = [(37701, args.cohort, 'record_sha256'), (37726, args.student, 'source_record_sha256')]
    excluded = set(read(args.labels/'plan.json')['excluded_roots']) | set(range(38200, 38208))
    sources = {}
    for seed, parent, record_key in selected:
        assert seed not in excluded
        case = next(r for r in read(parent/'verification.json')['rows'] if r['seed'] == seed)
        source = Path(case['source'])
        assert not case['normal_cleared'] and sha256(source/'episode.json') == case[record_key]
        assert sha256(source/'trajectory.npz') == case['trajectory_sha256']
        sources[seed] = source
    args.out.mkdir(exist_ok=False)
    files = (Path(__file__), Path(teacher.__file__), Path(drawn.__file__))
    for file in files:
        shutil.copy2(file, args.out/file.name)
    save_json(args.out/'plan.json', {'training_only': True, 'SDL_AUDIODRIVER': 'dummy',
        'sources': {s: {'episode': str(p/'episode.json'), 'sha256': sha256(p/'episode.json')} for s,p in sources.items()},
        'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
        'Phi_sha256': sha256(REFERENCE), 'ordinary_sha256': sha256(BINARY), 'fork_binary_sha256': FORK_SHA,
        'scope': 'verified actual prefix from natural opening; fork-teacher repairs start only in 6B'})
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        for done in as_completed([pool.submit(run,s,p,args.out/f'seed-{s}') for s,p in sources.items()]):
            rows.append(done.result())
            save_json(args.out/'progress.json', {'audited_roots': len(rows)})
    result = {'training_only': True, 'gradient_updates': 0, 'actual_roots': len(rows),
        'actual_teacher_clears': sum(r['teacher_normal_cleared'] for r in rows),
        'prefix_and_native_replay_passed': all(r['same_6B_entry'] for r in rows),
        'actual_frames': sum(r['actual_frames'] for r in rows),
        'private_audio_configs_muted': sum(r['private_audio_configs_muted'] for r in rows)}
    save_json(args.out/'verification.json', {**result, 'rows': sorted(rows,key=lambda r:r['seed'])})
    print('matched 6B teacher', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','student','labels','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
