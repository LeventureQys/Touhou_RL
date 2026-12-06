"""Collect full natural on-policy training paths for the fixed-action student."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1352_temporal_option_campaigns import batch_campaigns
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1674_late_teacher_screen import check
from touhou_rl.training_arena.logic import sha256

LOSSES = (38906,38907,38911,38912)


def select(rows):
    by_seed = {row['seed']: row for row in rows}
    pool = {s for s,row in by_seed.items() if row['normal_cleared']}
    pairs = []
    for loss in LOSSES:
        lives, bombs = by_seed[loss]['entry_lives_Bomb']
        assert not by_seed[loss]['normal_cleared']
        win = min(pool, key=lambda s:(abs(by_seed[s]['entry_lives_Bomb'][0]-lives),
                                      abs(by_seed[s]['entry_lives_Bomb'][1]-bombs),s))
        pairs.append((loss,win))
        pool.remove(win)
    return by_seed, pairs


def main(args):
    identity()
    ref = read(args.cohort/'verification.json')
    plan = read(args.fit/'plan.json')
    fit = read(args.fit/'verification.json')
    assert ref['training_only'] and ref['actual_audited_games'] == 16 and ref['all_reached_6B']
    assert read(args.cohort/'plan.json')['seeds'] == list(range(38900,38916))
    assert fit['training_only'] and fit['frozen_Phi'] and fit['models']['include_current']['saved_mode'] == 1
    path = args.fit/'include_current.ts'
    checkpoint = sha256(path)
    assert checkpoint == fit['models']['include_current']['checkpoint_sha256']
    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    by_seed, pairs = select(ref['rows'])
    roots = tuple(s for pair in pairs for s in pair)
    assert len(set(roots)) == 8 and set(roots).isdisjoint(plan['protected_never_gradient'])
    duration = args.fixed_current_frames
    comparison = args.comparison
    if duration == 32:
        prior = read(comparison/'plan.json')
        original = read(comparison/'verification.json')
        measured = read(args.duration/'verification.json')
        assert original['training_only'] and original['actual_full_native_replays'] == 8
        assert prior['checkpoint_sha256'] == checkpoint and prior['seeds'] == list(roots)
        assert prior.get('fixed_current_frames',8) == 8
        assert measured['actual_origins'] == 81 and measured['hold32_short_rescues'] > measured['hold8_short_rescues']
        original_wins = {r['seed'] for r in original['rows'] if r['native_clear']}
    for seed in roots:
        refdir = Path(by_seed[seed]['source'])
        assert sha256(refdir/'episode.json') == by_seed[seed]['record_sha256']
        assert sha256(refdir/'trajectory.npz') == by_seed[seed]['trajectory_sha256']

    out = args.out
    out.mkdir(exist_ok=False)
    (out/'audit').mkdir()
    files = (Path(__file__), ROOT/'tools/rl/v1352_temporal_option_campaigns.py', ROOT/'tools/rl/v1349_temporal_option_audit.py',
             ROOT/'tools/rl/v1674_late_teacher_screen.py')
    for file in files:
        shutil.copy2(file, out/file.name)
    save_json(out/'plan.json', {'training_only': True, 'seeds': roots, 'matched_loss_and_win': pairs,
              'checkpoint_sha256': checkpoint, 'fit_proof_sha256': sha256(args.fit/'verification.json'),
              'cohort_proof_sha256': sha256(args.cohort/'verification.json'), 'source_sha256': sha256(__file__),
              'runtime_source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
              'Phi_sha256': sha256(REFERENCE), 'ordinary_binary_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy',
              'registered_final_panels': registry, 'fixed_current_frames': duration,
              'paired_8_frame_proof_sha256': sha256(comparison/'verification.json') if comparison else None,
              'native_duration_proof_sha256': sha256(args.duration/'verification.json') if args.duration else None,
              'scope': 'training only; four known teacher-rescuable losses and four resource-nearest Phi wins'})
    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=4, mp_context=ctx) as reviewers:
        jobs = [runners.submit(batch_campaigns, out/'student', roots[i:i+4], path, fixed_current_frames=duration) for i in (0,4)]
        assert {r['seed'] for job in jobs for r in job.result()} == set(roots)
        audits = [reviewers.submit(check, out, 'student', seed, path, True, Path(by_seed[seed]['source']),
                                   fixed_current_frames=duration) for seed in roots]
        for result in audits:
            row = result.result()
            seed = row['seed']
            trace = out/'student'/f'campaign-{seed}'
            row.update(source=str(trace), source_record_sha256=sha256(trace/'episode.json'),
                       trajectory_sha256=sha256(trace/'trajectory.npz'), Phi_cleared=by_seed[seed]['normal_cleared'])
            rows.append(row)
            save_json(out/'progress.json', {'audited_games': len(rows)})
    assert registry == {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    configs = [*out.glob('student/campaign-*/game/th08.cfg'), *out.glob('audit/*/engine/game/th08.cfg')]
    assert len(configs) == 2*len(rows) == 16
    for cfg in configs:
        values = decode(cfg)
        assert all(values.get(key) == 0 for key in FIELDS), cfg
    result = {'training_only': True, 'actual_games': len(rows), 'actual_full_native_replays': len(rows),
              'actual_controls': sum(row['controls'] for row in rows), 'Phi_clears': 4,
              'student_clears': sum(row['native_clear'] for row in rows), 'gradient_updates': 0,
              'fixed_current_action_starts': sum(row['fixed_current_action_starts'] for row in rows),
              'rescues': [r['seed'] for r in rows if not r['Phi_cleared'] and r['native_clear']],
              'regressions': [r['seed'] for r in rows if r['Phi_cleared'] and not r['native_clear']], 'private_audio_configs_muted': len(configs)}
    if duration == 32:
        wins = {r['seed'] for r in rows if r['native_clear']}
        result.update(fixed_current_frames=duration, wins_with_8_frames=len(original_wins),
                      rescues_vs_8_frames=sorted(wins-original_wins), regressions_vs_8_frames=sorted(original_wins-wins))
    save_json(out/'verification.json', {**result, 'rows': rows})
    print('on-policy fixed-current training paths', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','cohort','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--fixed-current-frames', type=int, choices=(8,32), default=8)
    parser.add_argument('--comparison', type=Path)
    parser.add_argument('--duration', type=Path)
    args = parser.parse_args()
    if args.fixed_current_frames == 32 and (args.comparison is None or args.duration is None):
        parser.error('32-frame comparison requires --comparison and --duration')
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
