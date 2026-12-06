"""Extract causal inputs and actual Phi first-hit timing on training roots."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def timing(info):
    source = Path(info['source'])
    assert info['record_sha256'] == sha256(source / 'episode.json')
    assert info['trajectory_sha256'] == sha256(source / 'trajectory.npz')
    proof = Path(f'.tmp_v1422_phi_cohort_audit_20261201/{source.name}/verification.json')
    assert info['audit_sha256'] == sha256(proof)
    record = json.loads((source / 'episode.json').read_text())
    assert record['normal_cleared'] == info['normal_cleared'] and record['natural_start']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        x, stage, action = z['features'], z['stage'], z['action']
        assert not z['option'].any() and np.array_equal(action, z['reference_action'])
    section = np.flatnonzero(stage == 5)
    if not len(section):
        return {'seed': info['seed'], 'original_clear': info['normal_cleared'], 'reached5': False,
            'source_record_sha256': info['record_sha256']}, None
    entry = int(section[0])
    eligible = section[x[section, 8] > .5]
    alive_to_hit = (stage == 5) & ((x[:, 8] > .5) | (x[:, 11] > .5))
    alive_to_hit &= np.r_[x[1:, 10] > .5, record['final_state']['player_state'] == 2]
    hits = np.flatnonzero(alive_to_hit)
    hit = int(hits[0]) if len(hits) else None
    # The positive labels describe an observed event under Phi. The saved
    # current feature vector and elapsed stage time are available online.
    on_time = (eligible >= hit - 10) & (eligible <= hit - 6) if hit is not None else np.zeros(len(eligible), bool)
    positives = eligible[on_time]
    others = eligible[~on_time]
    sampled = others[np.linspace(0, len(others) - 1, min(128, len(others)), dtype=int)] if len(others) else others
    around = others[np.abs(others - (hit - 8)) <= 32] if hit is not None else others[:0]
    keep = np.unique(np.r_[positives, sampled, around])
    # Track uninterrupted early-stage opportunities; rows after the first
    # actual hit remain negatives for this first-correction timing target.
    arrays = {'features': x[keep], 'Phi_action': action[keep], 'age_frames': (keep - entry) * 2,
        'source_decision_index': keep, 'first_hit_window': np.isin(keep, positives),
        'seed': np.full(len(keep), info['seed'], np.int64)}
    row = {'seed': info['seed'], 'original_clear': info['normal_cleared'], 'reached5': True,
        'source_record_sha256': info['record_sha256'], 'entry_index': entry, 'native_first_hit_index': hit,
        'nominal_origin_stage_age_frames': (hit - 8 - entry) * 2 if hit is not None else None,
        'eligible_observations': len(eligible), 'measured_positive_window_rows': len(positives), 'stored_rows': len(keep)}
    return row, arrays


def main(fit, out):
    protocol = json.loads((fit / 'protocol.json').read_text())
    survey = Path(protocol['survey']) / 'verification.json'
    assert protocol['survey_sha256'] == sha256(survey)
    rows = json.loads(survey.read_text())['rows']
    protected = set(protocol['selection_roots_never_gradient'] + protocol['fresh_validation_roots'])
    train = [r for r in rows if r['seed'] not in protected]
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'roots': [r['seed'] for r in train], 'protected_not_loaded': sorted(protected),
        'stage': 5, 'proposal': 'learn first-hit timing separately from measured full-ending directional evidence',
        'target': 'actual first alive-to-hit under frozen Phi at lead 6–10 two-frame decisions, PS0 inputs only',
        'selection': 'all positives and up to128 uniformly spaced negative rows plus local near misses per seed',
        'source_sha256': sha256(__file__), 'no_new_game_launch': True, 'no_new_gradients': True})
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        items = list(pool.map(timing, train))
    data = [a for _, a in items if a is not None]
    meta = [r for r, _ in items]
    stacked = {key: np.concatenate([a[key] for a in data]) for key in data[0]}
    assert set(stacked['seed']).isdisjoint(protected)
    assert stacked['features'].shape == (len(stacked['seed']), 576)
    dataset = out / 'observed_timing.npz'
    np.savez_compressed(dataset, **stacked)
    ages = np.array([r['nominal_origin_stage_age_frames'] for r in meta if r.get('nominal_origin_stage_age_frames') is not None])
    assert len(ages) > 0
    freq = {str(int(age)): int((ages == age).sum()) for age in np.unique(ages)}
    report = {'source_roots': len(meta), 'roots_with_native_first_hit': len(ages),
        'timing_observations': len(stacked['seed']), 'positive_6_10_step_rows': int(stacked['first_hit_window'].sum()),
        'nominal_origins_before_stage_entry': int((ages < 0).sum()),
        'stage_age_frames_p10_median_p90': np.quantile(ages, [.1, .5, .9]).tolist(),
        'five_most_common_stage_ages': sorted(freq.items(), key=lambda item: (-item[1], int(item[0])))[:5],
        'data_sha256': sha256(dataset), 'rows': meta, 'protected_roots_never_loaded': True,
        'factual_timing_target_only': True, 'new_supervised_updates': 0, 'new_game_rollouts': 0, 'goal_complete': False}
    save_json(out / 'verification.json', report)
    print({k: v for k, v in report.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.fit, args.out)
