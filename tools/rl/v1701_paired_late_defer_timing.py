"""Compare two decision clocks with the same frozen state-only checkpoint."""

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
from tools.rl.v1352_temporal_option_campaigns import batch_campaigns
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1674_late_teacher_screen import check
from tools.rl.v1697_expanded_final_stage_teacher_fit import NEW_TEACHER_ROOTS
from touhou_rl.training_arena.logic import sha256

WIN_ANCHORS = (38610, 38611, 38615)
CASES = (*NEW_TEACHER_ROOTS, *WIN_ANCHORS)
CLOCKS = {'standard': 8, 'fast_defer': 2}


def compare(out, seed):
    paths = [out / name / f'campaign-{seed}' / 'trajectory.npz' for name in CLOCKS]
    with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
        a_actions, b_actions = a['action'], b['action']
        width = min(len(a_actions), len(b_actions))
        diff = np.flatnonzero(a_actions[:width] != b_actions[:width])
        frame = None
        if len(diff):
            i = int(diff[0])
            assert a['stage'][i] == b['stage'][i] == 7 and np.array_equal(a['features'][i], b['features'][i])
            frame = int(a['frame'][i]) - 2
        else:
            assert len(a_actions) == len(b_actions)
        return {'seed': seed, 'first_different_control_arrival_frame': frame,
                '6B_decision_boundaries': {name: int((data['option_decision'].astype(bool) & (data['stage'] == 7)).sum())
                                           for name, data in zip(CLOCKS, (a, b))}}


def main(args):
    identity()
    plan = read(args.fit / 'plan.json')
    fit = read(args.fit / 'verification.json')
    timing = read(args.timing / 'verification.json')
    cohort = read(args.cohort / 'verification.json')
    assert fit['training_only'] and fit['frozen_Phi'] and cohort['training_only'] and timing['training_only']
    assert timing['first_repairs_missed_by_current_clock'] == 2
    path = args.fit / 'local_risk.ts'
    checkpoint = sha256(path)
    assert checkpoint == fit['models']['local_risk']['checkpoint_sha256']
    assert set(NEW_TEACHER_ROOTS).issubset(plan['fitted_roots']) and set(CASES).isdisjoint(plan['protected_never_gradient'])
    assert set(CASES).issubset(read(args.cohort / 'plan.json')['seeds'])
    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    sources = {r['seed']: r for r in cohort['rows'] if r['seed'] in CASES}
    assert set(sources) == set(CASES) and {r['seed'] for r in sources.values() if r['normal_cleared']} == set(WIN_ANCHORS)
    for row in sources.values():
        src = Path(row['source'])
        assert sha256(src / 'episode.json') == row['record_sha256']
        assert sha256(src / 'trajectory.npz') == row['trajectory_sha256']

    out = args.out
    out.mkdir(exist_ok=False)
    (out / 'audit').mkdir()
    files = [Path(__file__), ROOT / 'tools/rl/v1349_temporal_option_audit.py', ROOT / 'tools/rl/v1352_temporal_option_campaigns.py',
             ROOT / 'tools/rl/v1674_late_teacher_screen.py']
    for file in files:
        shutil.copy2(file, out / file.name)
    save_json(out / 'plan.json', {'training_only': True, 'seeds': CASES, 'clocks': CLOCKS, 'intervention_hold_frames': 8,
              'checkpoint_sha256': checkpoint, 'frozen_fit_proof_sha256': sha256(args.fit / 'verification.json'),
              'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY), 'registered_final_panels': registry,
              'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
              'teacher_timing_proof_sha256': sha256(args.timing / 'verification.json'),
              'cohort_proof_sha256': sha256(args.cohort / 'verification.json'), 'SDL_AUDIODRIVER': 'dummy'})
    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=4, mp_context=ctx) as reviewers:
        for batch in (CASES[:3], CASES[3:]):
            assert sha256(path) == checkpoint
            tasks = [runners.submit(batch_campaigns, out / name, batch, path, late_defer_frames=clock) for name, clock in CLOCKS.items()]
            assert all({r['seed'] for r in task.result()} == set(batch) for task in tasks)
            reviews = [reviewers.submit(check, out, name, seed, path, True, Path(sources[seed]['source']), late_defer_frames=clock)
                       for seed in batch for name, clock in CLOCKS.items()]
            rows.extend(task.result() for task in reviews)
            save_json(out / 'progress.json', {'audited_games': len(rows)})
    wins = {name: {r['seed'] for r in rows if r['policy'] == name and r['native_clear']} for name in CLOCKS}
    cfgs = [*out.glob('*/campaign-*/game/th08.cfg'), *out.glob('audit/*/engine/game/th08.cfg')]
    assert len(cfgs) == 2 * len(rows) and all(r['full_native_replay'] for r in rows)
    for cfg in cfgs:
        values = decode(cfg)
        assert all(values.get(key) == 0 for key in FIELDS), cfg
    assert registry == {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    result = {'training_only': True, 'gradient_updates': 0, 'actual_games': len(rows), 'actual_controls': sum(r['controls'] for r in rows),
              'actual_full_native_replays': len(rows), 'private_audio_configs_muted': len(cfgs),
              'clears': {name: len(won) for name, won in wins.items()}, 'rescues_vs_standard': sorted(wins['fast_defer'] - wins['standard']),
              'regressions_vs_standard': sorted(wins['standard'] - wins['fast_defer']), 'pairs': [compare(out, s) for s in CASES]}
    save_json(out / 'verification.json', {**result, 'rows': rows})
    print('paired native timing', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'timing', 'cohort', 'out'):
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
