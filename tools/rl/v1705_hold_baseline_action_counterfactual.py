"""Measure holding Phi's current physical action versus recomputing it every step."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import PHI
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256

SEED = 38607


def measure(out, source, episode, idx, act, checkpoint):
    held = 1 + (act // 4) * 2
    assert act % 2 == 0
    with np.load(source / 'trajectory.npz', allow_pickle=False) as arrays:
        data = {name: arrays[name] for name in ('features','action','mask','frame','stage','option','option_decision')}
    assert not data['option_decision'][idx]
    results = batch_campaigns(out, [SEED, SEED], checkpoint, source, episode, data, idx, [0, held], allow_off_boundary_origin=True)
    rows = []
    for landed in results:
        option = landed['forced_option']
        folder = out / f'option-{option:02d}' / f'campaign-{SEED}'
        review = out / f'audit-{option:02d}'
        verification = audit(folder, checkpoint, review, replay=True)
        assert landed['end'] != 'frame_cap' and landed['warm_prefix']['off_boundary_origin']
        assert verification['all_replayed576_equal'] and verification['native_final_equal']
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as trace:
            assert np.array_equal(trace['features'][0], data['features'][idx])
            first = trace['action'][:4].tolist()
            assert first[0] == act
            if option == held:
                assert first == [act] * 4
            rows.append({'option': option, 'first_four_controls': first, 'first_window_deaths': float(trace['native_deaths_delta'][:4].sum()),
                         'native_clear': verification['normal_cleared'], 'actual_controls': verification['decisions'],
                         'audit_sha256': sha256(review / 'verification.json')})
        for cfg in (folder/'game/th08.cfg', review/'engine/game/th08.cfg'):
            audio = decode(cfg)
            assert all(audio.get(key) == 0 for key in FIELDS), cfg
    assert rows[0]['first_four_controls'] != rows[1]['first_four_controls']
    return rows


def main(args):
    identity()
    cohort = read(args.cohort / 'verification.json')
    timing = read(args.timing / 'verification.json')
    gap = read(args.gap / 'verification.json')
    assert cohort['training_only'] and timing['training_only'] and gap['training_only']
    assert SEED in read(args.cohort / 'plan.json')['seeds'] and SEED not in read(args.fit / 'plan.json')['protected_never_gradient']
    row = next(row for row in gap['rows'] if row['seed'] == SEED)
    origin = next(row for row in timing['rows'] if row['seed'] == SEED)
    assert row['teacher_holds_current_Phi_action'] and row['commit_frame'] == origin['first_physical_difference_commit_frame']
    case = next(row for row in cohort['rows'] if row['seed'] == SEED)
    source = Path(case['source'])
    assert sha256(source/'episode.json') == case['record_sha256'] and sha256(source/'trajectory.npz') == case['trajectory_sha256']
    idx = origin['first_physical_difference_commit_index']
    action = row['Phi_physical_action_at_commit']
    checkpoints = {'Phi': PHI, 'student': args.fit/'local_risk.ts'}
    assert sha256(checkpoints['student']) == read(args.fit/'verification.json')['models']['local_risk']['checkpoint_sha256']
    args.out.mkdir(exist_ok=False)
    files = (Path(__file__), ROOT/'tools/rl/v1377_fullending_option_teacher.py', ROOT/'tools/rl/v1378_fullending_teacher_audit.py')
    for path in files:
        shutil.copy2(path, args.out/path.name)
    save_json(args.out/'plan.json', {'training_only': True, 'seed': SEED, 'matched_source_index': idx, 'matched_source_frame': row['commit_frame'],
              'binary_sha256': sha256(BINARY), 'fixed_first_physical_action': action, 'forced_options': [0, 1+(action//4)*2],
              'same_source_episode_sha256': case['record_sha256'], 'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
              'checkpoints': {name: sha256(path) for name,path in checkpoints.items()},
              'scope': 'force first choice only on exact native prefix; compare complete suffix under same frozen continuation', 'SDL_AUDIODRIVER': 'dummy'})
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {name: pool.submit(measure, args.out/name, source, read(source/'episode.json'), idx, action, path) for name,path in checkpoints.items()}
        rows = {name: job.result() for name,job in jobs.items()}
    result = {'training_only': True, 'gradient_updates': 0, 'actual_full_endings': sum(map(len, rows.values())),
              'private_audio_configs_muted': 2*sum(map(len, rows.values())), 'rows': rows}
    save_json(args.out/'verification.json', result)
    print('same action hold contrast', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','timing','gap','fit','out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
