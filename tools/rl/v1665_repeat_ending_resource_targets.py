"""Export native 6B entry and final outcomes for matched on-policy branches."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def evaluate(folder, arms, expected_checkpoint):
    for arm in arms:
        source = Path(arm['source'])
        episode = source / 'episode.json'
        trace = source / 'trajectory.npz'
        forward = folder / f"audit-{arm['option']:02d}" / 'verification.json'
        assert sha256(episode) == arm['episode_sha256'] and sha256(forward) == arm['independent_replay_sha256']
        record = read(episode)
        proof = read(forward)
        assert record['checkpoint_sha256'] == expected_checkpoint and sha256(trace) == record['trajectory_sha256']
        assert proof['all_replayed576_equal'] and proof['native_final_equal']
        assert record['normal_cleared'] == proof['normal_cleared'] == arm['normal_cleared']
        with np.load(trace, allow_pickle=False) as data:
            index = np.flatnonzero(data['stage'] == 7)
            if len(index):
                feat = data['features'][index[0]]
                life, bomb, deaths = int(feat[2] * 4), int(feat[3] * 8), int(feat[5] * 4)
            else:
                life = bomb = deaths = -1
        yield {'option': arm['option'], 'normal_cleared': arm['normal_cleared'], 'reached_6B': len(index) > 0,
               'entry_lives': life, 'entry_bombs': bomb, 'entry_deaths': deaths,
               'audited_controls': proof['decisions'], 'exact_source_suffix': arm['exact_source_suffix'],
               'episode_sha256': arm['episode_sha256'], 'native_replay_sha256': arm['independent_replay_sha256']}


def check_audio(run, proof):
    patterns = ('short/seed-*/parent/game/th08.cfg', 'short/seed-*/parent/game/fork-private-*/th08.cfg',
                'short/seed-*/audit-*/game/th08.cfg', 'endings/seed-*/option-*/campaign-*/game/th08.cfg',
                'endings/seed-*/audit-*/engine/game/th08.cfg')
    paths = {path for pattern in patterns for path in run.glob(pattern)}
    expected = (proof['native_short_origins'] + proof['native_short_branches'] + proof['native_short_replays']
                + 2 * proof['actual_replayed_ending_arms'])
    assert len(paths) >= expected, (len(paths), expected)
    for path in paths:
        audio = decode(path)
        assert all(audio.get(field) == 0 for field in FIELDS), str(path)
    return len(paths)


def main(args):
    parent = args.fit / 'terminal.ts'
    model_sha = sha256(parent)
    fit_plan = read(args.fit / 'plan.json')
    protected = set(fit_plan['protected_never_gradient']) | set(range(37900, 37908))
    origins = {}
    for directory in args.student:
        truth = directory / 'verification.json'
        proof = read(truth)
        assert proof['training_only'] and proof['actual_roots'] == proof['native_full_replays']
        assert read(directory / 'plan.json')['checkpoint_sha256'] == model_sha
        for row in proof['rows']:
            seed = row['seed']
            assert seed not in origins and seed not in protected
            audit = directory / 'audit' / f'student-{seed}' / 'verification.json'
            assert sha256(audit) == row['proof_sha256'] and read(audit)['all_replayed576_equal']
            origins[seed] = row
    assert len(origins) == 12
    file_rows, reports, seen = [], [], set()
    audio = None
    for directory in args.endings:
        proof = read(directory / 'verification.json')
        plan = read(directory / 'plan.json')
        assert plan['training_only'] and proof['training_only'] and plan['checkpoint_sha256'] == model_sha
        assert proof['actual_origins'] == proof['exact_unchanged_full_suffixes']
        if 'ending_rows' in proof:
            audio = check_audio(directory, proof)
        for row in proof.get('ending_rows', proof.get('rows', [])):
            seed, index = row['seed'], row['branch_index']
            assert (seed, index) not in seen and seed in origins
            seen.add((seed, index))
            native = origins[seed]
            trajectory = Path(native['source']) / 'trajectory.npz'
            assert sha256(trajectory) == native['trajectory_sha256']
            with np.load(trajectory, allow_pickle=False) as data:
                feature = data['features'][index].copy()
                assert data['option_decision'][index] and int(data['option'][index]) == row['actual_student_option']
                assert int(data['stage'][index]) == row['stage'] and row['stage'] in (4, 5)
            arms = list(evaluate(Path(row['arms'][0]['source']).parents[1], row['arms'], model_sha))
            defer = next(arm for arm in arms if arm['option'] == 0)
            current = next(arm for arm in arms if arm['exact_source_suffix'])
            assert current['option'] == row['actual_student_option'] and current['normal_cleared'] == native['normal_cleared']
            for arm in arms:
                file_rows.append((feature, seed, index, row['stage'], arm['option'], arm['reached_6B'],
                                  arm['entry_lives'], arm['entry_bombs'], arm['entry_deaths'], arm['normal_cleared']))
            reports.append({'seed': seed, 'decision': index, 'stage': row['stage'], 'arms': arms,
                'defer_changes_win': defer['normal_cleared'] != current['normal_cleared'],
                'has_different_terminal_outcomes': len({arm['normal_cleared'] for arm in arms}) > 1,
                'has_different_6B_resources': len({(arm['entry_lives'], arm['entry_bombs']) for arm in arms}) > 1})
    assert len(seen) == 16 and audio
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_only': True, 'parent_sha256': model_sha, 'fitted_seeds': [],
        'source_sha256': sha256(__file__), 'student_proof_sha256': {str(p): sha256(p/'verification.json') for p in args.student},
        'branch_proof_sha256': {str(p): sha256(p/'verification.json') for p in args.endings},
        'excluded_roots': sorted(protected), 'no_future_state_as_input': True,
        'output_targets': 'native 6B reached, lives and Bomb at entry, and final Normal clear as separate targets'})
    data_path = args.out / 'ending_targets.npz'
    keys = ('features', 'seed', 'decision', 'stage', 'option', 'reached_6B', 'entry_lives', 'entry_bombs', 'entry_deaths', 'normal_cleared')
    np.savez_compressed(data_path, **{key: np.asarray(values) for key, values in zip(keys, zip(*file_rows))})
    result = {'training_only': True, 'gradient_updates': 0, 'actual_origins': len(seen), 'actual_roots': len(origins),
        'actual_audited_arms': len(file_rows), 'origins_with_different_ending': sum(row['has_different_terminal_outcomes'] for row in reports),
        'origins_where_defer_changes_win': sum(row['defer_changes_win'] for row in reports),
        'origins_with_different_6B_resources': sum(row['has_different_6B_resources'] for row in reports),
        'new_private_configs_muted': audio, 'dataset_sha256': sha256(data_path)}
    save_json(args.out / 'verification.json', {**result, 'rows': sorted(reports, key=lambda row: (row['seed'], row['decision']))})
    print('audited branch resource targets', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--student', nargs=2, type=Path, required=True)
    parser.add_argument('--endings', nargs=3, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    main(args)
