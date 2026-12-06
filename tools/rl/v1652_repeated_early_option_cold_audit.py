"""Run the two fixed repeated-repair options and Phi from fresh natural starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v1352_temporal_option_campaigns import batch_campaigns
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256

PHI=Path('.tmp_v1347_temporal_option_training_20261201/baseline.ts')


def roll(out,seeds,checkpoint):
    return batch_campaigns(out,seeds,checkpoint,'student',1.)


def verify(out,name,seed,policy,replay):
    source=out/name/f'campaign-{seed}'
    full=audit(source,policy,out/'audit'/f'{name}-{seed}',replay=replay)
    assert full['all_actual72_inputs_equal'] and full['all_option_memory_equal'] and full['native_events_and_terminal_reward_equal']
    if replay:
        assert full['all_replayed576_equal'] and full['native_final_equal']
    with np.load(source/'trajectory.npz',allow_pickle=False) as q:
        opt,starts,stage,act,prior=(q[k] for k in ('option','option_decision','stage','action','reference_action'))
    intervention=opt>0
    assert not np.any(intervention & (opt%2==0))
    assert not np.any(intervention & starts & ~np.isin(stage,[4,5]))
    assert not (name=='Phi' and intervention.any())
    assert not np.any((act!=prior)&~intervention)
    return {'seed':seed,'policy':name,'proof_sha256':sha256(out/'audit'/f'{name}-{seed}'/'verification.json'),
        'decisions':full['decisions'],'native_replayed':replay,'normal_cleared':full['normal_cleared'],
        'option_starts':int((intervention&starts).sum()), 'actual_changed_controls':int((act!=prior).sum()),
        '6B_changed_controls':int(((act!=prior)&(stage==7)).sum())}


def main(fit,out):
    identity(); torch.set_num_threads(1)
    f=read(fit/'verification.json'); p=read(fit/'plan.json')
    assert f['training_only'] and f['frozen_Phi'] and f['actual_gradient_updates']==3600
    seeds=p['fresh_independent_roots_no_gradient_or_selection']
    assert seeds==list(range(37800,37808)) and set(seeds).isdisjoint(p['fitted_seeds'])
    old=read(Path('.tmp_v1633_new_natural_training_cohort_20261202/plan.json'))
    assert set(seeds).isdisjoint(old['seeds']+old['known_seeds_excluded_from_allocation'])
    previous=[Path('.tmp_v1587_stage5_return_refit_fresh_validation_20261202/plan.json'),
              Path('.tmp_v1611_stage5_measured_terminal_fresh_validation_20261202/plan.json')]
    assert all(set(seeds).isdisjoint(read(v)['seeds']) for v in previous)
    registry={file.name:sha256(file) for file in REGISTRY.glob('panel-*.json')}
    assert set(registry)=={'panel-000.json'} and set(seeds).isdisjoint(read(REGISTRY/'panel-000.json')['seeds'])
    policies={'Phi':PHI,**{name:fit/f'{name}.ts' for name in ('imitation','terminal')}}
    hashes={name:sha256(file) for name,file in policies.items()}
    assert all(hashes[n]==f['models'][n]['checkpoint_sha256'] for n in ('imitation','terminal'))
    out.mkdir(exist_ok=False); (out/'audit').mkdir()
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'seeds':seeds,'reservation_valid_if_interrupted':True,'not_final_acceptance':True,
        'role':'one-time fresh comparison; permanently exclude all these seeds and results from gradients and candidate selection',
        'checkpoint_sha256':hashes,'fit_plan_sha256':sha256(fit/'plan.json'),'model_training_sha256':sha256(fit/'verification.json'),
        'Phi_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy','final_registry_snapshot':registry,
        'source_sha256':{x:sha256(x) for x in ('tools/rl/v1652_repeated_early_option_cold_audit.py',
            'tools/rl/v1352_temporal_option_campaigns.py','tools/rl/v1349_temporal_option_audit.py')},
        'fixed_models_no_recalibration':True,'execution':'three fixed policies, eight natural starts each, exactly eight-frame options'})
    results=[]; ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=3,mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=4,mp_context=ctx) as auditors:
        for i in (0,4):
            batch=seeds[i:i+4]
            assert all(sha256(file)==hashes[n] for n,file in policies.items())
            fired={n:runners.submit(roll,out/n,batch,policy) for n,policy in policies.items()}
            episodes={n:{r['seed']:r for r in future.result()} for n,future in fired.items()}
            assert all(set(r)==set(batch) for r in episodes.values())
            jobs=[]
            for n,policy in policies.items():
                for seed in batch:
                    different=episodes[n][seed]['normal_cleared']!=episodes['Phi'][seed]['normal_cleared']
                    opposite=any(episodes[k][seed]['normal_cleared']!=episodes[n][seed]['normal_cleared'] for k in policies)
                    replay=seed==seeds[0] or different or (n=='Phi' and opposite)
                    jobs.append(auditors.submit(verify,out,n,seed,policy,replay))
            results.extend(future.result() for future in jobs)
            save_json(out/'progress.json',{'audited_games':len(results),'clears':{n:sum(r['normal_cleared'] for r in results if r['policy']==n) for n in policies}})
    assert registry=={file.name:sha256(file) for file in REGISTRY.glob('panel-*.json')}
    baseline={r['seed']:r['normal_cleared'] for r in results if r['policy']=='Phi'}
    assert len(results)==24 and set(baseline)==set(seeds)
    by_model={}
    for n in policies:
        rows=[r for r in results if r['policy']==n]
        by_model[n]={'clears':sum(r['normal_cleared'] for r in rows),'actual_option_starts':sum(r['option_starts'] for r in rows),
            '6B_changed_controls':sum(r['6B_changed_controls'] for r in rows),
            'rescues':[r['seed'] for r in rows if r['normal_cleared'] and not baseline[r['seed']]],
            'regressions':[r['seed'] for r in rows if baseline[r['seed']] and not r['normal_cleared']]}
    save_json(out/'verification.json',{'actual_audited_games':len(results),'fresh_paired_seeds':len(seeds),'actual_controls':sum(r['decisions'] for r in results),
        'full_native_replays':sum(r['native_replayed'] for r in results),'models':by_model,'rows':results,'gradient_updates':0,
        'not_final_acceptance':True,'final_registry_unchanged':True})
    print('cold early repeat policies',by_model,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.fit,a.out)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
