"""Measure full native endings from causal first timing alerts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1565_stage5_mixed_action_evaluation import physical_choice
from tools.rl.v1627_early_forecast_first_proposal_endings import trial
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256

HEAD='timed_geometry8'


def propose(row,model,threshold):
    source=Path(row['source']); ep=read(source/'episode.json')
    assert sha256(source/'episode.json')==row['record_sha256'] and sha256(source/'trajectory.npz')==row['trajectory_sha256']
    assert ep['seed']==row['seed'] and ep['natural_start'] and ep['warm_prefix'] is None and not ep['continues']
    with np.load(source/'trajectory.npz',allow_pickle=False) as f:
        x,stage,act,frame=(f[k] for k in ('features','stage','action','frame'))
        assert np.array_equal(act,f['reference_action']) and not f['option'].any()
    indices=np.arange(len(stage))
    begin=np.flatnonzero(np.r_[True,stage[1:]!=stage[:-1]])
    previous_entry=np.repeat(begin,np.diff(np.r_[begin,len(stage)]))
    allowed=(indices-previous_entry>=2)&np.isin(stage,[4,5])&(x[:,8]>.5)&(x[:,3]==0)&(act%2==0)
    picked=None
    with torch.inference_mode():
        candidates=np.flatnonzero(allowed)
        for batch in np.array_split(candidates,max(1,len(candidates)//512)):
            obs=torch.from_numpy(x[batch]); prior=torch.from_numpy(act[batch])
            score=model(obs,prior).sigmoid()[:,1]
            for i in torch.nonzero((score-threshold).abs()<1.e-5).flatten().tolist():
                score[i]=model(obs[i],prior[i]).sigmoid()[1]
            alerts=torch.nonzero(score>=threshold).flatten()
            if len(alerts):
                j=int(alerts[0]); i=int(batch[j]); ref=int(act[i]); arm=physical_choice(5,ref,x[i])
                picked={'index':i,'stage':int(stage[i]),'native_frame':int(frame[i-1]),'prior_action':ref,
                    'action':arm,'timing_probability':float(score[j])}
                break
    if picked is not None:
        i=picked['index']
        assert stage[i+4]==stage[i], 'causal candidate needs a four-decision stage-boundary replay'
    return {'seed':row['seed'],'Phi_clear':ep['normal_cleared'],'source':str(source),'source_record_sha256':row['record_sha256'],
        'trajectory_sha256':row['trajectory_sha256'],'first_proposal':picked}


def main(a):
    identity(); torch.set_num_threads(2)
    lock, fit=(read(a.fit/x) for x in ('plan.json','verification.json'))
    file=a.fit/'forecast.ts'
    assert lock['training_only'] and fit['training_only'] and sha256(file)==fit['checkpoint_sha256']
    assert lock['fixed_deployment_budget']==.002 and lock['Phi_sha256']==sha256(REFERENCE)
    threshold=fit['native_forecast']['learned']['0.002']['train']['threshold']
    assert threshold==fit['native_forecast']['learned']['0.002']['held']['threshold']
    cohort=read(a.cohort/'verification.json'); allocated=read(a.cohort/'plan.json')
    assert lock['source_audits'][str(a.cohort/'verification.json')]==sha256(a.cohort/'verification.json')
    assert cohort['training_only'] and allocated['disjoint_from_development_validation_and_final']
    seeds=lock['held_training_diagnostic_roots']
    assert seeds==list(range(37708,37724)) and set(seeds).isdisjoint(lock['train_roots']+lock['protected_never_gradient'])
    selected=[r for r in cohort['rows'] if r['seed'] in seeds]
    assert [r['seed'] for r in selected]==seeds and all(r['all_physical_actions_equal_reference'] for r in selected)
    model=torch.jit.load(str(file),map_location='cpu').eval()
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'weights_sha256':fit['checkpoint_sha256'],'source_sha256':sha256(__file__),
        'threshold':threshold,'seeds':seeds,'scope':'first causal .002-budget timing trigger, choose geometry action for eight frames then Phi',
        'no_ground_truth_hit_or_end_label_in_proposal':True,'Phi_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),
        'already_measured_training_arms_sha256':sha256(a.support/'verification.json'),'SDL_AUDIODRIVER':'dummy'})
    proposals=[propose(r,model,threshold) for r in selected]
    save_json(a.out/'first_proposals.json',{'causal_eligibility':True,'rows':proposals})
    known={(r['seed'],m['first_proposal']['index'],m['first_proposal']['action']):m
        for r in read(a.support/'verification.json')['rows'] for m in r['actual_arms']}
    rows=[]; pending=[]
    for r in proposals:
        p=r['first_proposal']
        m=known.get((r['seed'],p['index'],p['action'])) if p is not None else None
        if m is not None:
            proof=Path(m['path'])/'audit'/'verification.json'
            assert sha256(proof)==m['audit_sha256'] and read(proof)['native_full576_replayed']
            rows.append({'seed':r['seed'],'Phi_clear':r['Phi_clear'],'policies':{HEAD:m},'actual_arms':[],'exact_reused_arm':True})
        elif p is None:
            rows.append({'seed':r['seed'],'Phi_clear':r['Phi_clear'],'policies':{HEAD:{'normal_cleared':r['Phi_clear']}},'actual_arms':[]})
        else:
            pending.append(r)
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(trial,a.out,r,[(HEAD,r['first_proposal'])]) for r in pending]):
            rows.append(f.result())
            save_json(a.out/'progress.json',{'measured_roots':len(rows),'rows':rows})
    rows.sort(key=lambda r:r['seed'])
    assert [r['seed'] for r in rows]==seeds
    result={'training_only':True,'actual_roots':len(rows),'Phi_clears':sum(r['Phi_clear'] for r in rows),
        'frozen_timing_policy_clears':sum(r['policies'][HEAD]['normal_cleared'] for r in rows),
        'causal_interventions':sum(r['first_proposal'] is not None for r in proposals),'new_native_replays':sum(len(r['actual_arms']) for r in rows),
        'exact_reused_arms':sum(r.get('exact_reused_arm',False) for r in rows),'actual_controls':sum(m['controls'] for r in rows for m in r['actual_arms']),
        'rescues':[r['seed'] for r in rows if not r['Phi_clear'] and r['policies'][HEAD]['normal_cleared']],
        'regressions':[r['seed'] for r in rows if r['Phi_clear'] and not r['policies'][HEAD]['normal_cleared']], 'gradient_updates':0,'rows':rows}
    save_json(a.out/'verification.json',result)
    print('causal timing native endings',{k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','cohort','support','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
