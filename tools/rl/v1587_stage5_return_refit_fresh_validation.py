"""Compare the frozen refit and Phi on a fresh, protected natural-start cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1453_group_macro_campaigns import batch_campaigns
from tools.rl.v1454_group_macro_audit import audit as audit_Phi
from tools.rl.v1539_retention_new_validation import PHI, PROTOCOL as PREVIOUS_VALIDATION
from tools.rl.v1541_west8_trigger_endings import GAME_HASHES, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1565_stage5_mixed_action_evaluation import audit, collect
from tools.rl.v1575_stage5_terminal_policy_fit import ARMS
from touhou_rl.training_arena.logic import sha256

SEEDS = list(range(37500, 37532))
OUT = Path('.tmp_v1587_stage5_return_refit_fresh_validation_20261202')


def read(path):
    return json.loads(path.read_text())


def audit_pair(job):
    out, seed, checkpoint, replay = job
    name = f'campaign-{seed}'
    original = out / 'Phi' / name
    check = audit_Phi(original, PHI, out / 'audit' / f'Phi-{seed}', replay=replay)
    assert check['all_actual72_inputs_equal'] and check['all_option_memory_equal'] and check['native_events_and_terminal_reward_equal']
    candidate = audit((out / 'candidate' / name, out / 'audit' / f'candidate-{seed}', original, checkpoint, replay),
        option_names=ARMS, initial_stage5_steps=2, hold_requires_bomb=False)
    assert candidate['all_actions_masks_resources_and_endings_audited'] and candidate['Phi_clear'] == check['normal_cleared']
    if replay:
        assert candidate['native_replayed'] and check['all_replayed576_equal']
    return {'candidate': candidate, 'Phi': check}


def main(fit, screen, *, out=OUT, seeds=SEEDS, prior_reservations=(), launcher=None):
    identity()
    seeds = list(seeds)
    assert len(seeds) == len(set(seeds)) == 32
    plan, fit_proof = (read(fit / name) for name in ('plan.json', 'verification.json'))
    screened = read(screen / 'verification.json')
    checkpoint = fit / 'policy.ts'
    checkpoint_sha, phi_sha = sha256(checkpoint), sha256(PHI)
    assert checkpoint_sha == fit_proof['checkpoint_sha256'] == screened['checkpoint_sha256']
    assert sha256(fit / 'plan.json') == fit_proof['plan_sha256'] and tuple(plan['action_order']) == ARMS
    assert screened['candidate_clears'] > screened['Phi_clears'] and not screened['regressions']
    assert screened['selection_worlds'] == 14 and screened['native_suffix_replays'] == screened['new_native_suffixes']
    models = [torch.jit.load(str(p)).eval() for p in (checkpoint, PHI, REFERENCE)]
    model, wrapper, original = models
    assert not wrapper.enabled
    for k, t in original.state_dict().items():
        assert torch.equal(t, wrapper.reference.state_dict()[k]) and torch.equal(t, model.reference.state_dict()[k])
    occupied = set(plan['training_roots'] + plan['heldout_roots'] + read(PROTOCOL)['development_roots'])
    occupied.update(range(37400, 37432))
    occupied.update(read(PREVIOUS_VALIDATION / 'protocol.json')['new_validation_roots_never_gradient_or_model_selection'])
    prior_proofs = {}
    for reservation in prior_reservations:
        older = read(reservation)
        assert older['reservation_valid_if_interrupted'] and older['not_final_acceptance']
        occupied.update(older['seeds'])
        prior_proofs[str(reservation)] = sha256(reservation)
    panels = sorted(REGISTRY.glob('panel-*.json'))
    registry = {p.name: sha256(p) for p in panels}
    assert list(registry) == ['panel-000.json']
    for panel in panels:
        occupied.update(read(panel)['seeds'])
    assert set(seeds).isdisjoint(occupied)
    out.mkdir(exist_ok=False)
    (out / 'audit').mkdir()
    shutil.copy2(__file__, out / Path(__file__).name)
    paths = (Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1565_stage5_mixed_action_evaluation.py',
        'tools/rl/v1453_group_macro_campaigns.py', 'tools/rl/v1454_group_macro_audit.py',
        'tools/rl/v1254_campaign_fast_rollouts.py', 'tools/rl/v1508_early_stage_paired_endings.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')
    if launcher is not None:
        relative = Path(launcher).resolve().relative_to(ROOT).as_posix()
        paths += (relative,)
        shutil.copy2(launcher, out / Path(launcher).name)
    locked = {p: sha256(p) for p in paths}
    save_json(out / 'plan.json', {'seeds': seeds, 'role': 'one fresh paired validation only, permanently excluded from gradients and candidate selection',
        'reservation_valid_if_interrupted': True, 'not_final_acceptance': True, 'no_warm_prefixes': True,
        'checkpoint_sha256': checkpoint_sha, 'Phi_wrapper_sha256': phi_sha, 'Phi_sha256': sha256(REFERENCE),
        'selection_proof_sha256': sha256(screen / 'verification.json'), 'binary_sha256': sha256(BINARY),
        'game_sha256': GAME_HASHES, 'source_sha256': locked, 'SDL_AUDIODRIVER': 'dummy',
        'final_registry_snapshot': registry, 'prior_reservation_sha256': prior_proofs})
    checked = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as auditors:
        for offset in range(0, len(seeds), 8):
            assert sha256(PHI) == phi_sha and sha256(checkpoint) == checkpoint_sha
            assert all(sha256(k) == h for k, h in locked.items())
            batch = seeds[offset:offset + 8]
            with ThreadPoolExecutor(max_workers=2) as engines:
                first = engines.submit(collect, out / 'candidate', batch, checkpoint, model, ARMS, 2)
                second = engines.submit(batch_campaigns, out / 'Phi', batch, PHI, 'student', .2)
                candidate, baseline = ({r['seed']: r for r in g.result()} for g in (first, second))
            tasks = [(out, seed, checkpoint, seed == seeds[0] or
                candidate[seed]['normal_cleared'] != baseline[seed]['normal_cleared']) for seed in batch]
            checked.extend(auditors.map(audit_pair, tasks))
            save_json(out / 'progress.json', {'audited_fresh_pairs': len(checked),
                'candidate_clears': sum(r['candidate']['candidate_clear'] for r in checked),
                'Phi_clears': sum(r['candidate']['Phi_clear'] for r in checked)})
    assert [r['candidate']['seed'] for r in checked] == seeds
    assert {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')} == registry
    rows = [r['candidate'] for r in checked]
    result = {'actual_fresh_pairs': len(rows), 'candidate_clears': sum(r['candidate_clear'] for r in rows),
        'Phi_clears': sum(r['Phi_clear'] for r in rows), 'checkpoint_sha256': checkpoint_sha,
        'rescues': [r['seed'] for r in rows if r['candidate_clear'] and not r['Phi_clear']],
        'regressions': [r['seed'] for r in rows if r['Phi_clear'] and not r['candidate_clear']],
        'actual_paired_controls': sum(r['candidate']['controls'] + r['Phi']['decisions'] for r in checked),
        'native_full576_replay_pairs': sum(r['native_replayed'] for r in rows),
        'all_actual_pair_controls_audited': True, 'final_registry_unchanged': True}
    save_json(out / 'verification.json', {**result, 'checks': checked})
    print('fresh paired terminal refit validation verified', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--screen', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not OUT.exists()
    try:
        main(args.fit, args.screen)
    except Exception as error:
        if OUT.is_dir():
            save_json(OUT / 'execution_failure.json', {'error': repr(error)})
        raise
