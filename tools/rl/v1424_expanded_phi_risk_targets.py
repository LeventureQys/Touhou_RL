"""Reconstruct actual Phi survival labels from the fully audited128 training games."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1411_lastlife_risk_diagnostic import scope
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1422_phi_cohort_audit import COHORT, CHECKPOINT
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

AUDIT = Path('.tmp_v1422_phi_cohort_audit_20261201')


def extract(seed, reference):
    folder = COHORT / 'natural' / f'campaign-{seed}'
    row = json.loads((folder / 'episode.json').read_text())
    proof_path = AUDIT / f'campaign-{seed}' / 'verification.json'
    proof = json.loads(proof_path.read_text())
    assert proof['source_record_sha256'] == sha256(folder / 'episode.json')
    assert proof['all_actual72_inputs_equal'] and proof['native_events_and_terminal_reward_equal']
    assert row['checkpoint_sha256'] == sha256(CHECKPOINT)
    assert row['natural_start'] and row['mode'] == 'student' and row['warm_prefix'] is None
    assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as d:
        x, action, death = d['features'].copy(), d['action'].copy(), d['native_deaths_delta'].copy()
    indices = np.flatnonzero(scope(x))
    metadata = {'seed': seed, 'source': str(folder), 'source_record_sha256': sha256(folder / 'episode.json'),
        'source_trajectory_sha256': row['trajectory_sha256'], 'source_audit_sha256': sha256(proof_path), 'rows': len(indices)}
    if not len(indices):
        return None, metadata
    after_dying = np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
    bombs_after = np.r_[x[1:, 3] * 8, row['final_state']['bombs_remaining']]
    fatal = ((((x[:, 8] > .5) | (x[:, 11] > .5)) & after_dying & (bombs_after == 0)) | (death > 0))
    cumulative = np.r_[0, np.cumsum(fatal, dtype=np.int64)]
    y = np.full((len(indices), 3), -1., np.float32)
    for k, horizon in enumerate((4, 16, 48)):
        end = np.minimum(indices + horizon, len(x))
        occurred = cumulative[end] - cumulative[indices] > 0
        known = occurred | (end == indices + horizon) | row['normal_cleared']
        y[known, k] = (~occurred[known]).astype(np.float32)
    assert (y >= 0).all(), 'censored rows must not become fabricated safe labels'
    selected = x[indices]
    pp = canonical_prior(reference, selected)
    assert np.array_equal(pp.argmax(-1), action[indices])
    metadata.update(unsafe8_32_96=(y == 0).sum(0).tolist())
    return (selected, pp, y, np.full(len(indices), seed, np.int64), indices), metadata


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    proof = json.loads((AUDIT / 'verification.json').read_text())
    assert proof['all_actual_controls_memory_native_rewards_equal'] and proof['two_full576_native_replays']
    assert proof['actual_controls_checked'] == 8175269
    cohort = json.loads((COHORT / 'cohort.json').read_text())
    assert cohort['split_defined_before_any_episode']
    assert cohort['fit_roots'] == list(range(37000, 37112)) and cohort['heldout_training_roots'] == list(range(37112, 37128))
    reference = torch.jit.load(str(REFERENCE)).eval()
    parts, sources = [], []
    for seed in cohort['fit_roots'] + cohort['heldout_training_roots']:
        arrays, metadata = extract(seed, reference)
        sources.append(metadata)
        if arrays is not None:
            parts.append(arrays)
        save_json(args.out / 'progress.json', {'sources_processed': len(sources), 'rows': sum(r['rows'] for r in sources)})
    x, pp, y, roots, indices = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    assert set(roots[roots >= 37112]).issubset(set(cohort['heldout_training_roots']))
    assert (roots < 37112).any() and (roots >= 37112).any()
    np.savez_compressed(args.out / 'observed_targets.npz', features=x, prior=pp, targets=y, roots=roots, source_indices=indices)
    save_json(args.out / 'manifest.json', {'rows': len(x), 'fit_rows': int((roots < 37112).sum()),
        'heldout_rows': int((roots >= 37112).sum()), 'features': 576,
        'fit_roots': cohort['fit_roots'], 'heldout_roots': cohort['heldout_training_roots'],
        'actual_present_roots': sorted(set(roots.tolist())), 'sources': sources,
        'observed_targets_sha256': sha256(args.out / 'observed_targets.npz'),
        'cohort_sha256': sha256(COHORT / 'cohort.json'), 'all_control_cohort_audit_sha256': sha256(AUDIT / 'verification.json'),
        'unsafe8_32_96_fit': (y[roots < 37112] == 0).sum(0).tolist(),
        'unsafe8_32_96_heldout': (y[roots >= 37112] == 0).sum(0).tolist(),
        'scope': 'only actual Phi8/32/96 future outcomes, no untested alternative labels; not new policy performance',
        'internal16_development_final_used': False, 'goal_complete': False})
    print('expanded actualPhi risk targets', len(x), 'states', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
