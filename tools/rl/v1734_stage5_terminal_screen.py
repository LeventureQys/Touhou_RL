"""Run locked zero-Bomb stage-five candidates against an independently fixed Phi panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import PHI, roll
from tools.rl.v1660_repeat_audio_registry_audit import EXPECTED_PANEL
from tools.rl.v1724_stage5_handoff_screen import compare, registry
from tools.rl.v1732_stage5_timed_endings import SCREEN
from tools.rl.v1741_stage5_state3_capture import SCREEN as STATE3_SCREEN
from tools.rl.v1754_state3_movement_sweep import SCREEN as RESOURCE_SCREEN
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import (
    EXPOSED_NON_FINAL_SEEDS, EXPANDED_FOLLOWUP_SCREEN, FOLLOWUP_SCREENS,
    FOLLOWUP_TRANSFER_SCREEN, FRESH_FOLLOWUP_SCREEN, WIDE_FOLLOWUP_TRAINING,
)

ARMS = ('terminal','retained')
TRANSFER_TRAINING_CLEARS = 27
TRANSFER_TRAINING_BASELINE = ROOT / '.tmp_v1862_state3_wide_training_cohort_20261202/verification.json'


def start(out, parent_fit, seeds):
    identity()
    parent = read(parent_fit/'plan.json')
    assert set(seeds).issubset(EXPOSED_NON_FINAL_SEEDS)
    assert set(seeds).isdisjoint(parent['protected_never_gradient']+parent['fitted_roots'])
    panel = registry()
    assert panel == parent['registered_final_panels'] == {'panel-000.json':EXPECTED_PANEL}
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    spec = {'seeds':list(seeds),'Phi_sha256':sha256(REFERENCE),'reference_wrapper_sha256':sha256(PHI),
            'binary_sha256':sha256(BINARY),'parent_fit_plan_sha256':sha256(parent_fit/'plan.json'),
            'final_registry_snapshot':panel,'SDL_AUDIODRIVER':'dummy','permanently_no_gradient':True,
            'source_sha256':sha256(__file__),'not_final_acceptance':True}
    save_json(out/'plan.json',spec)
    return spec


def followup_lock(fit, diagnostic, reference, seeds):
    return {'checkpoint_sha256': sha256(fit/'followup.ts'), 'fit_proof_sha256': sha256(fit/'verification.json'),
            'training_diagnostic_sha256': sha256(diagnostic/'verification.json'),
            'reference_plan_sha256': sha256(reference/'plan.json'), 'seeds': list(seeds)}


def check_transfer_diagnostic(fit, diagnostic):
    training = read(fit/'verification.json')
    plan = read(fit/'plan.json')
    run = read(diagnostic/'plan.json')
    evidence = read(diagnostic/'verification.json')
    assert training['training_only'] and training['frozen_Phi'] and training['actual_gradient_updates'] > 0
    assert plan['registered_final_panels'] == registry()
    assert set(FOLLOWUP_TRANSFER_SCREEN).isdisjoint(plan['fitted_roots'])
    assert run['training_only'] and evidence['training_only'] and run['arm'] == 'followup'
    actor = sha256(fit/'followup.ts')
    assert actor == training['models']['followup']['checkpoint_sha256'] == run['checkpoint_sha256']
    assert run['fit_proof_sha256'] == sha256(fit/'verification.json')
    assert run['binary_sha256'] == sha256(BINARY) and run['reference_sha256'] == sha256(REFERENCE)
    assert run['SDL_AUDIODRIVER'] == 'dummy'
    assert run['seeds'] == list(WIDE_FOLLOWUP_TRAINING)
    assert run['cohort_proof_sha256'] == sha256(TRANSFER_TRAINING_BASELINE)
    baseline = read(TRANSFER_TRAINING_BASELINE)
    assert baseline['training_only'] and baseline['all_actions_are_frozen_reference']
    assert [row['seed'] for row in baseline['rows']] == run['seeds']
    assert evidence['Phi_clear'] == sum(row['normal_cleared'] for row in baseline['rows'])
    assert evidence['actual_native_full_replays'] == len(WIDE_FOLLOWUP_TRAINING)
    rows = evidence['rows']
    assert [row['seed'] for row in rows] == run['seeds']
    assert evidence['actual_clear'] == sum(row['normal_cleared'] for row in rows)
    assert evidence['actual_clear'] >= TRANSFER_TRAINING_CLEARS and evidence['actual_clear'] > evidence['Phi_clear']
    for row in rows:
        source = Path(row['source'])
        audit = diagnostic/'audit'/f"followup-{row['seed']}"/'verification.json'
        assert source == diagnostic/'followup'/f"campaign-{row['seed']}"
        assert row['policy'] == 'followup' and row['native_replayed'] and row['private_audio_configs_muted'] == 2
        assert sha256(source/'episode.json') == row['episode_sha256'] and sha256(audit) == row['proof_sha256']
        checked = read(audit)
        assert checked['all_replayed576_equal'] and checked['native_final_equal']
        assert checked['normal_cleared'] == row['normal_cleared']


def reference_panel(parent_fit,out,seeds=SCREEN, *, lock_fit=None, lock_diagnostic=None):
    if seeds == FOLLOWUP_TRANSFER_SCREEN:
        check_transfer_diagnostic(lock_fit, lock_diagnostic)
    spec = start(out,parent_fit,seeds)
    if lock_fit is not None:
        lock = followup_lock(lock_fit, lock_diagnostic, out, seeds)
        assert lock['checkpoint_sha256'] == read(lock_fit/'verification.json')['models']['followup']['checkpoint_sha256']
        assert lock['checkpoint_sha256'] == read(lock_diagnostic/'plan.json')['checkpoint_sha256']
        save_json(out/'locked_candidate.json', lock)
    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=3,mp_context=ctx) as pool:
        jobs = [pool.submit(roll,out/'Phi',list(seeds[i:i+4]),PHI) for i in range(0,len(seeds),4)]
        for job in jobs:
            rows.extend(job.result())
            save_json(out/'progress.json',{'actual_natural_games':len(rows)})
    assert [r['seed'] for r in rows]==list(seeds) and registry()==spec['final_registry_snapshot']
    assert all(r['checkpoint_sha256']==spec['reference_wrapper_sha256'] for r in rows)
    save_json(out/'verification.json',{'actual_natural_games':len(rows),'model_sha256':spec['reference_wrapper_sha256'],
        'episode_sha256':{str(r['seed']):sha256(out/'Phi'/f"campaign-{r['seed']}"/'episode.json') for r in rows},
        'used_only_in_locked_screen':True})
    print('locked Phi reference rollouts',len(rows),flush=True)


def screen(parent_fit,fit,phi,out,seeds=SCREEN,arms=ARMS,diagnostic=None):
    spec = start(out,parent_fit,seeds)
    training = read(fit/'verification.json')
    plan = read(fit/'plan.json')
    ref_plan = read(phi/'plan.json')
    ref_result = read(phi/'verification.json')
    assert ref_result['actual_natural_games']==len(seeds)
    assert all(spec[k]==ref_plan[k] for k in ('seeds','Phi_sha256','reference_wrapper_sha256',
                                              'binary_sha256','parent_fit_plan_sha256','final_registry_snapshot'))
    assert training['training_only'] and training['frozen_Phi'] and training['actual_gradient_updates']>0
    followup = arms == ('followup',)
    fresh_followup = followup and seeds in FOLLOWUP_SCREENS
    if seeds == RESOURCE_SCREEN and not followup:
        assert any(training['models'][name]['qualified_for_fresh_screen'] for name in arms)
    assert plan['registered_final_panels']==spec['final_registry_snapshot']
    assert set(seeds).isdisjoint(plan['fitted_roots'])
    if not fresh_followup:
        assert plan['locked_screen_seeds']==list(seeds) and set(seeds).issubset(plan['protected_never_gradient'])
    runtime = {name:sha256(ROOT/name) for name in ('tools/rl/v1352_temporal_option_campaigns.py',
                                                   'tools/rl/v1349_temporal_option_audit.py',
                                                   'tools/rl/v1724_stage5_handoff_screen.py')}
    if plan.get('state3_ages'):
        assert all(plan['source_sha256'][name]==digest for name,digest in runtime.items() if name in plan['source_sha256'])
    policies = {'Phi':PHI,**{name:fit/f'{name}.ts' for name in arms}}
    hashes = {name:sha256(path) for name,path in policies.items()}
    assert hashes['Phi']==ref_result['model_sha256'] and all(hashes[n]==training['models'][n]['checkpoint_sha256'] for n in arms)
    if followup:
        developmental = read(diagnostic/'plan.json')
        evidence = read(diagnostic/'verification.json')
        assert developmental['training_only'] and evidence['training_only']
        assert developmental['checkpoint_sha256'] == hashes['followup']
        assert developmental['fit_proof_sha256'] == sha256(fit/'verification.json')
        if seeds == FOLLOWUP_TRANSFER_SCREEN:
            check_transfer_diagnostic(fit, diagnostic)
        else:
            diagnostic_seeds = list(range(38602, 38611) if fresh_followup else range(39600, 39616))
            assert evidence['actual_native_full_replays'] == len(evidence['rows']) == len(diagnostic_seeds)
            assert [r['seed'] for r in evidence['rows']] == diagnostic_seeds and all(r['native_replayed'] for r in evidence['rows'])
            assert evidence['actual_clear'] == sum(r['normal_cleared'] for r in evidence['rows']) > evidence['Phi_clear']
            if fresh_followup:
                unseen = set(diagnostic_seeds) - set(plan['fitted_roots'])
                assert len(unseen) >= 8 and evidence['rescues'] and set(evidence['rescues']).issubset(unseen)
                assert not evidence['regressions']
        spec['training_diagnostic_sha256'] = sha256(diagnostic/'verification.json')
        if fresh_followup:
            lock = phi/'locked_candidate.json'
            assert read(lock) == followup_lock(fit, diagnostic, phi, seeds)
            spec['fresh_followup_screen'] = True
            spec['candidate_lock_sha256'] = sha256(lock)
    for name in runtime:
        shutil.copy2(ROOT/name,out/Path(name).name)
    save_json(out/'comparison_plan.json',{**spec,'checkpoint_sha256':hashes,'fit_proof_sha256':sha256(fit/'verification.json'),
              'baseline_rollout_sha256':sha256(phi/'verification.json'),'runtime_sha256':runtime,
              'screen_rule':'at least one rescued Phi loss and zero regressions'})
    (out/'audit').mkdir()
    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=5,mp_context=ctx) as audit_pool:
        for i in range(0,len(seeds),4):
            batch = list(seeds[i:i+4])
            expected = {}
            for seed in batch:
                ep = phi/'Phi'/f'campaign-{seed}'/'episode.json'
                assert sha256(ep)==ref_result['episode_sha256'][str(seed)]
                expected[seed] = read(ep)['normal_cleared']
            assert all(sha256(p)==hashes[n] for n,p in policies.items())
            futures = {n:runners.submit(roll,out/n,batch,policies[n]) for n in arms}
            won = {'Phi':expected,**{n:{r['seed']:r['normal_cleared'] for r in job.result()} for n,job in futures.items()}}
            assert all(set(v)==set(batch) for v in won.values())
            jobs = []
            for name,path in policies.items():
                root = phi if name=='Phi' else out
                for seed in batch:
                    changed = won[name][seed]!=expected[seed]
                    phi_changed = name=='Phi' and any(won[n][seed]!=expected[seed] for n in arms)
                    replay = followup or seed==seeds[0] or changed or phi_changed
                    jobs.append(audit_pool.submit(compare,out,root,name,seed,path,replay,phi_root=phi))
            rows.extend(f.result() for f in jobs)
            save_json(out/'progress.json',{'actual_audited_games':len(rows)})
    assert len(rows)==len(seeds)*len(policies) and registry()==spec['final_registry_snapshot']
    baseline = {r['seed']:r['normal_cleared'] for r in rows if r['policy']=='Phi'}
    models = {}
    for name in policies:
        group = [r for r in rows if r['policy']==name]
        assert [r['seed'] for r in group]==list(seeds)
        rescues = [r['seed'] for r in group if r['normal_cleared'] and not baseline[r['seed']]]
        regressions = [r['seed'] for r in group if baseline[r['seed']] and not r['normal_cleared']]
        models[name] = {'clears':sum(r['normal_cleared'] for r in group), 'rescues':rescues, 'regressions':regressions,
            'option_starts':sum(r['option_starts'] for r in group), 'physical_changes':sum(r['actual_changed_controls'] for r in group),
            'state3_queries':sum(r['state3_queries'] for r in group),
            'state3_commit_ages':[a for r in group for a in r['state3_commit_ages']],
            'qualified_for_formal_development':bool(rescues and not regressions)}
    save_json(out/'verification.json',{'actual_audited_games':len(rows),'models':models,
        'actual_controls':sum(r['decisions'] for r in rows),'checked_6B_controls':sum(r['checked_6B_controls'] for r in rows),
        'actual_full_native_replays':sum(r['native_replayed'] for r in rows),
        'private_audio_configs_muted':sum(r['private_audio_configs_muted'] for r in rows),
        'not_final_acceptance':True,'final_registry_unchanged':True,'rows':rows})
    print('matched terminal screening',models,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--phi', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--state3-screen', action='store_true')
    mode.add_argument('--resource-screen', action='store_true')
    mode.add_argument('--followup-screen', action='store_true')
    mode.add_argument('--fresh-followup-screen', action='store_true')
    mode.add_argument('--expanded-followup-screen', action='store_true')
    mode.add_argument('--transfer-followup-screen', action='store_true')
    parser.add_argument('--diagnostic', type=Path)
    parser.add_argument('--lock-fit', type=Path)
    parser.add_argument('--lock-diagnostic', type=Path)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists() and bool(args.fit)==bool(args.phi)
    seeds = STATE3_SCREEN if args.state3_screen else SCREEN
    arms = ('observed','timed') if args.state3_screen else ARMS
    if args.resource_screen:
        seeds, arms = RESOURCE_SCREEN, ('relative','resource_guard')
    if args.followup_screen:
        seeds, arms = RESOURCE_SCREEN, ('followup',)
    if args.fresh_followup_screen:
        seeds, arms = FRESH_FOLLOWUP_SCREEN, ('followup',)
    if args.expanded_followup_screen:
        seeds, arms = EXPANDED_FOLLOWUP_SCREEN, ('followup',)
    if args.transfer_followup_screen:
        seeds, arms = FOLLOWUP_TRANSFER_SCREEN, ('followup',)
    assert bool(args.diagnostic) == bool(args.fit and arms == ('followup',))
    assert bool(args.lock_fit) == bool(args.lock_diagnostic)
    assert not args.lock_fit or (args.fit is None and seeds in FOLLOWUP_SCREENS)
    assert not ((args.expanded_followup_screen or args.transfer_followup_screen) and args.fit is None) or args.lock_fit
    try:
        if args.fit is None:
            reference_panel(args.parent_fit,args.out,seeds,lock_fit=args.lock_fit,lock_diagnostic=args.lock_diagnostic)
        else:
            screen(args.parent_fit,args.fit,args.phi,args.out,seeds,arms,args.diagnostic)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
