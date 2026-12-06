"""Run the selected on-policy stage-five correction on all 32 development roots."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1552_stage5_natural_evaluation import audit, collect, verify
from touhou_rl.training_arena.logic import sha256

BASELINE = Path('.tmp_v1011_masked_full_audit_20261130/verification.json')
PROTOCOL = Path('configs/normal/stability_expanded_protocol.json')
REGISTRY = Path('.tmp_v955_acceptance_registry_20261130')


def choose(fit):
    products = {}
    for arm in ('onpolicy', 'near_harm_veto'):
        run = fit / f'{arm}-selection'
        result = json.loads((run / 'verification.json').read_text())
        match = json.loads((run / 'matched_training_proof.json').read_text())
        assert result['all_controls_audited'] and result['all_changed_endings_replayed'] and result['actual_cold_games'] == 14
        assert match['both_models_all_tensors_equal'] and match['verified_no_heldout_roots_in_support']
        assert match['natural_panel_sha256'] == sha256(run / 'verification.json')
        assert result['checkpoint_sha256'] == match['policy_sha256'] == sha256(fit / arm / 'policy.ts')
        products[arm] = result
    plain, guarded = products['onpolicy'], products['near_harm_veto']
    assert [r['seed'] for r in plain['audits']] == [r['seed'] for r in guarded['audits']]
    assert plain['candidate_clears'] == guarded['candidate_clears'] > plain['Phi_clears']
    assert not plain['regressions'] and not guarded['regressions']
    for a, b in zip(plain['audits'], guarded['audits']):
        assert a['seed'] == b['seed'] and a['Phi_clear'] == b['Phi_clear']
        assert a['active_direction'] == b['active_direction'] and a['trigger_index'] == b['trigger_index']
        assert a['candidate_clear'] == b['candidate_clear'] and a['first_physical_divergence'] == b['first_physical_divergence']
        row_a, row_b = (Path(r['source']) / 'episode.json' for r in (a, b))
        assert a['episode_sha256'] == sha256(row_a) and b['episode_sha256'] == sha256(row_b)
        da, db = (json.loads(row.read_text()) for row in (row_a, row_b))
        assert da['trajectory_sha256'] == db['trajectory_sha256']
    return 'onpolicy'


def main(fit, out):
    identity()
    arm = choose(fit)
    model, checkpoint, plan = verify(fit, arm)
    frozen = sha256(checkpoint)
    roots = json.loads(PROTOCOL.read_text())['development_roots']
    assert len(roots) == len(set(roots)) == 32
    assert set(roots).isdisjoint(plan['gradient_roots'] + plan['selection_roots_never_gradient'] + plan['fresh_validation_roots'])
    baseline = json.loads(BASELINE.read_text())
    assert baseline['checkpoint_sha256'] == sha256(REFERENCE)
    by_seed = {e['seed']: e for e in baseline['episodes']}
    assert set(by_seed) == set(roots) and sum(e['normal_cleared'] for e in by_seed.values()) == 26
    for seed in roots:
        row = by_seed[seed]
        source = Path(row['source'])
        assert row['native_flags_valid'] and row['reward_recomputed'] and row['record_sha256'] == sha256(source / 'episode.json')
    manifests = [str(PROTOCOL), 'tools/rl/v1552_stage5_natural_evaluation.py', 'tools/rl/v1558_stage5_onpolicy_fit.py',
        'tools/rl/v1559_stage5_onpolicy_evaluation.py', Path(__file__).relative_to(ROOT).as_posix(),
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py']
    sources = {s: sha256(s) for s in manifests}
    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    shutil.copy2('tools/rl/v1552_stage5_natural_evaluation.py', out / 'v1552_stage5_natural_evaluation.py')
    (out / 'audit').mkdir()
    save_json(out / 'plan.json', {'chosen_variant': arm, 'reason': 'two selectors have identical recorded trajectories; simpler decoder',
        'seeds': roots, 'source_sha256': sources, 'baseline_audit_sha256': sha256(BASELINE), 'checkpoint_sha256': frozen,
        'selection_sha256': sha256(fit / f'{arm}-selection' / 'verification.json'), 'SDL_AUDIODRIVER': 'dummy',
        'qualification': 'natural32 candidate>=30 with all audited actions and cold native replay',
        'paired_archive_observation_width': 522, 'candidate_online_observation_width': 576,
        'final_registry_untouched': True, 'all_development_roots_never_gradient': True})
    checks = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as audits:
        for off in range(0, len(roots), 8):
            assert all(sha256(k) == v for k, v in sources.items()) and sha256(checkpoint) == frozen
            group = roots[off:off + 8]
            results = {r['seed']: r for r in collect(out / 'campaigns', group, checkpoint, model)}
            jobs = []
            for seed in group:
                archive = by_seed[seed]
                replay = seed == roots[0] or results[seed]['normal_cleared'] != archive['normal_cleared']
                jobs.append((out / 'campaigns' / f'campaign-{seed}', out / 'audit' / f'campaign-{seed}',
                    Path(archive['source']), checkpoint, replay, archive))
            checks.extend(audits.map(audit, jobs))
            save_json(out / 'progress.json', {'complete_audited': len(checks), 'candidate_clears': sum(r['candidate_clear'] for r in checks),
                'Phi_clears': sum(r['Phi_clear'] for r in checks)})
    identity()
    assert {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')} == registry
    assert [r['seed'] for r in checks] == roots and all(r['all_controls_decoder_resources_outcomes_equal'] for r in checks)
    assert checks[0]['native_full576_replay'] and all(r['native_full576_replay'] for r in checks if r['candidate_clear'] != r['Phi_clear'])
    wins = sum(r['candidate_clear'] for r in checks)
    result = {'actual_cold_games': len(checks), 'candidate_clears': wins, 'Phi_clears': sum(r['Phi_clear'] for r in checks),
        'rescues': [r['seed'] for r in checks if r['candidate_clear'] and not r['Phi_clear']],
        'regressions': [r['seed'] for r in checks if r['Phi_clear'] and not r['candidate_clear']],
        'actual_controls': sum(r['controls'] for r in checks), 'checkpoint_sha256': frozen,
        'all_actual_controls_and_terminal_results_audited': True, 'all_changed_endings_replayed': True,
        'native_replays': sum(r['native_full576_replay'] for r in checks),
        'development_qualification_passed': wins >= 30, 'final_seeds_allocated': False, 'goal_complete': False}
    save_json(out / 'verification.json', {**result, 'audits': checks})
    print('stage5 formal development complete', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    assert not args.out.exists()
    try:
        main(args.fit, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
