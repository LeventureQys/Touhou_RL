"""Freeze the stage-five selection winner, then run the untouched paired validation."""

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
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1453_group_macro_campaigns import batch_campaigns
from tools.rl.v1454_group_macro_audit import audit as audit_phi
from tools.rl.v1470_group_macro_acceptance import required_sources
from tools.rl.v1539_retention_new_validation import PHI, PROTOCOL
from tools.rl.v1541_west8_trigger_endings import GAME_HASHES, identity
from tools.rl.v1552_stage5_natural_evaluation import audit, collect, verify
from touhou_rl.training_arena.logic import sha256

SELECTION_FILE = 'selected_candidate.json'


def select(fit):
    p = json.loads((fit / 'plan.json').read_text())
    evidence = []
    for arm in ('terminal', 'bounded'):
        file = fit / f'{arm}-selection' / 'verification.json'
        d = json.loads(file.read_text())
        assert d['all_controls_audited'] and d['all_changed_endings_replayed']
        assert d['checkpoint_sha256'] == sha256(fit / arm / 'policy.ts')
        assert [v['seed'] for v in d['audits']] == p['selection_roots_never_gradient']
        for ep in d['audits']:
            assert ep['all_controls_decoder_resources_outcomes_equal'] and ep['episode_sha256'] == sha256(Path(ep['source']) / 'episode.json')
        evidence.append({**{k: v for k, v in d.items() if k != 'audits'}, 'arm': arm, 'proof_sha256': sha256(file)})
    eligible = [r for r in evidence if r['candidate_clears'] > r['Phi_clears'] and not r['regressions']]
    picked = max(eligible or evidence,
        key=lambda r: (r['candidate_clears'] - r['Phi_clears'], -len(r['regressions']), -r['actual_interventions']))
    pass_gate = bool(eligible)
    record = {'selected': picked, 'all': evidence, 'proceed_fresh_validation': pass_gate,
        'selection_plan_sha256': sha256(fit / 'plan.json'), 'goal_complete': False}
    path = fit / SELECTION_FILE
    with path.open('x') as f:
        json.dump(record, f, indent=2)
    print('stage5 selection', picked['arm'], picked['candidate_clears'], '/', picked['actual_cold_games'],
        'Phi', picked['Phi_clears'], 'fresh eligibility', pass_gate, flush=True)


def check(job):
    candidate, original, here, phi_proof, checkpoint, replay = job
    phi = audit_phi(original, PHI, phi_proof, replay=replay)
    assert phi['all_actual72_inputs_equal'] and phi['native_events_and_terminal_reward_equal'] and phi['all_option_memory_equal']
    action = audit((candidate, here, original, checkpoint, replay))
    assert action['all_controls_decoder_resources_outcomes_equal'] and action['all_other_stages_frozen_Phi']
    return {'candidate': action, 'comparison': phi}


def fresh(fit, out):
    selection = fit / SELECTION_FILE
    evidence = json.loads(selection.read_text())
    if not evidence['proceed_fresh_validation']:
        print('selection ineligible; untouched group preserved', flush=True)
        return 2
    identity()
    assert evidence['selection_plan_sha256'] == sha256(fit / 'plan.json')
    choice = evidence['selected']
    assert choice['candidate_clears'] > choice['Phi_clears'] and not choice['regressions']
    assert choice['proof_sha256'] == sha256(fit / f"{choice['arm']}-selection" / 'verification.json')
    model, checkpoint, p = verify(fit, choice['arm'])
    checkpoint_sha = sha256(checkpoint)
    assert choice['checkpoint_sha256'] == checkpoint_sha
    reference = torch.jit.load(str(REFERENCE)).eval()
    disabled = torch.jit.load(str(PHI)).eval()
    assert not disabled.enabled and all(torch.equal(v, disabled.reference.state_dict()[k]) for k, v in reference.state_dict().items())
    phi_sha = sha256(PHI)
    old = json.loads((PROTOCOL / 'protocol.json').read_text())
    seeds = p['fresh_validation_roots']
    assert seeds == old['new_validation_roots_never_gradient_or_model_selection'] == list(range(37200, 37232))
    assert not set(seeds) & set(p['gradient_roots'] + p['selection_roots_never_gradient'])
    extra = ('tools/rl/v1551_stage5_direction_learning.py', 'tools/rl/v1552_stage5_natural_evaluation.py',
        'tools/rl/v1555_stage5_fresh_validation.py', 'tools/rl/v1508_early_stage_paired_endings.py')
    closure = {f: sha256(f) for f in sorted(set(required_sources()) | set(extra))}
    registry = Path('.tmp_v955_acceptance_registry_20261130')
    original_registry = {f.name: sha256(f) for f in registry.iterdir() if f.is_file()}
    claim = PROTOCOL / 'new_validation_claim.json'
    assert not claim.exists(), 'each planned validation seed can be opened only once'
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    plan = {'seeds': seeds, 'selected_checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_sha,
        'baseline_sha256': phi_sha, 'selection_sha256': sha256(selection), 'source_sha256': closure,
        'private_SDL_AUDIODRIVER': 'dummy', 'game_sha256': GAME_HASHES, 'frozen_before_any_validation_outcome': True,
        'validation_only_never_gradients': True, 'not_final_acceptance': True}
    save_json(out / 'plan.json', plan)
    with claim.open('x') as f:
        json.dump({'all_reserved_even_if_interrupted': True, 'roots': seeds, 'run': str(out),
            'plan_sha256': sha256(out / 'plan.json'), 'checkpoint_sha256': checkpoint_sha}, f, indent=2)
    (out / 'audit').mkdir()
    checks = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as audits:
        for off in range(0, len(seeds), 8):
            assert sha256(PHI) == phi_sha and sha256(checkpoint) == checkpoint_sha
            assert all(sha256(k) == v for k, v in closure.items())
            group = seeds[off:off + 8]
            with ThreadPoolExecutor(max_workers=2) as engines:
                student_results = engines.submit(collect, out / 'candidate', group, checkpoint, model)
                original_results = engines.submit(batch_campaigns, out / 'Phi', group, PHI, 'student', .2)
                a = {r['seed']: r for r in student_results.result()}
                b = {r['seed']: r for r in original_results.result()}
            tasks = []
            for seed in group:
                armed = seed == seeds[0] or a[seed]['normal_cleared'] != b[seed]['normal_cleared']
                tasks.append((out / 'candidate' / f'campaign-{seed}', out / 'Phi' / f'campaign-{seed}',
                    out / 'audit' / f'candidate-{seed}', out / 'audit' / f'Phi-{seed}', checkpoint, armed))
            checks.extend(audits.map(check, tasks))
            save_json(out / 'progress.json', {'audited_pairs': len(checks), 'candidate_clears': sum(c['candidate']['candidate_clear'] for c in checks),
                'Phi_clears': sum(c['candidate']['Phi_clear'] for c in checks)})
    identity()
    assert sha256(checkpoint) == checkpoint_sha
    assert {f.name: sha256(f) for f in registry.iterdir() if f.is_file()} == original_registry
    actual = [r['candidate'] for r in checks]
    assert [r['seed'] for r in actual] == seeds
    assert all(a['native_full576_replay'] and b['comparison']['all_replayed576_equal'] for a, b in zip(actual, checks)
        if a['seed'] == seeds[0] or a['candidate_clear'] != a['Phi_clear'])
    result = {'checkpoint_sha256': checkpoint_sha, 'actual_fresh_pairs': len(checks),
        'candidate_clears': sum(r['candidate_clear'] for r in actual), 'Phi_clears': sum(r['Phi_clear'] for r in actual),
        'rescues': [r['seed'] for r in actual if r['candidate_clear'] and not r['Phi_clear']],
        'regressions': [r['seed'] for r in actual if r['Phi_clear'] and not r['candidate_clear']],
        'all_actual64_natural_controls_and_endings_audited': True, 'all_changed_endings_full576_replayed': True,
        'final_registry_unchanged': True, 'checks': checks, 'goal_complete': False}
    save_json(out / 'verification.json', result)
    print('frozen stage5 validation', {k: v for k, v in result.items() if k != 'checks'}, flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('select', 'fresh'))
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    if args.phase == 'select':
        select(args.fit)
    else:
        assert args.out is not None and not args.out.exists()
        try:
            status = fresh(args.fit, args.out)
        except Exception as error:
            if args.out.is_dir():
                save_json(args.out / 'execution_failure.json', {'error': repr(error)})
            raise
        raise SystemExit(status)
