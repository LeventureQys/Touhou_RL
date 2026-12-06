"""Apply frozen terminal-credit gates to newly measured physical actions."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import REFERENCE
from tools.rl.v1636_early_terminal_credit_fit import proposal_scores, read, summarize
from touhou_rl.training_arena.logic import sha256


def measured_rows(observations,native):
    roots={r['seed'] for r in observations['rows']}
    natural={r['seed']:r for r in native['rows'] if r['seed'] in roots}
    data=[]
    for case in observations['rows']:
        reference=natural[case['seed']]; source=Path(reference['source'])
        assert reference['all_physical_actions_equal_reference'] and case['Phi_clear']==reference['normal_cleared']
        assert sha256(source/'episode.json')==reference['record_sha256'] and sha256(source/'trajectory.npz')==reference['trajectory_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as f:
            x,act,frame,stage=(f[k] for k in ('features','action','frame','stage'))
        for arm in case['actual_arms']:
            p=arm['first_proposal']; idx,a=p['index'],p['action']; folder=Path(arm['path'])
            proof=folder/'audit'/'verification.json'; branch=folder/'physical8'/'episode.json'
            assert sha256(proof)==arm['audit_sha256']
            r=read(proof); ep=read(branch)
            assert r['native_full576_replayed'] and r['all_NN_actions_masks_memory_rewards_equal']
            assert sha256(branch)==r['episode_sha256'] and r['normal_cleared']==ep['normal_cleared']==arm['normal_cleared']
            assert ep['source_record_sha256']==reference['record_sha256'] and ep['initial_forced_frames']==8
            assert p['native_frame']==frame[idx-1]==ep['origin_frame'] and p['prior_action']==act[idx]
            assert p['stage']==stage[idx] and ep['source_index']==idx and ep['forced_action']==a
            data.append((case['seed'],idx,a,x[idx].copy(),act[idx],int(case['Phi_clear']),int(r['normal_cleared'])))
    names=('seed','origin','action','features','prior','phi','ending')
    d={k:np.stack([r[i] for r in data]) for i,k in enumerate(names)}
    assert len({tuple(r[:3]) for r in data})==len(data)
    return d


def apply(fit,cohort,measured,out):
    torch.set_num_threads(1)
    fp, fv=(read(fit/x) for x in ('plan.json','verification.json'))
    locked, observations=(read(measured/x) for x in ('plan.json','verification.json'))
    allocated, native=(read(cohort/x) for x in ('plan.json','verification.json'))
    assert fp['training_only'] and fv['training_only'] and fv['frozen_Phi']
    assert sha256(fit/'targets.npz')==fv['dataset_sha256']==fp['dataset_sha256']
    assert fp['fixed_penalties']==[1.,2.] and fp['fixed_minimum_gain']==.05
    assert fp['Phi_sha256']==allocated['reference_sha256']==sha256(REFERENCE)
    assert locked['training_only'] and observations['training_only'] and allocated['disjoint_from_development_validation_and_final']
    assert sha256(cohort/'plan.json')==locked['cohort_plan_sha256']
    roots={r['seed'] for r in observations['rows']}
    assert roots.issubset(allocated['seeds']) and roots.isdisjoint(fp['training_roots']+fp['protected_never_gradient'])
    d=measured_rows(observations,native)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    locked_models={n:r['checkpoint_sha256'] for n,r in fv['models'].items()}
    save_json(out/'plan.json',{'training_only_roots':sorted(roots),'not_in_fitted_heads':True,'fit_plan_sha256':sha256(fit/'plan.json'),
        'measured_group_sha256':sha256(measured/'verification.json'),'fixed_model_sha256':locked_models,
        'scope':'measure already audited branches only; no fitting or threshold selection on this run'})
    target=np.stack((d['ending']>d['phi'],d['ending']<d['phi']),axis=-1)
    cases={r['seed']:r for r in observations['rows']}
    results={}
    for name,expected in locked_models.items():
        p=fit/f'{name}.ts'; assert sha256(p)==expected
        m=torch.jit.load(str(p),map_location='cpu').eval()
        scores=proposal_scores(m,d)
        assert np.isfinite(scores).all() and (scores>=0).all() and (scores.sum(-1)<=1.+1.e-6).all()
        results[name]={'brier_rescue_harm':np.square(scores-target).mean(0).tolist(),
            'penalties':{str(h):summarize(d,scores,cases,h) for h in fp['fixed_penalties']}}
        np.save(out/f'{name}_scores.npy',scores)
    report={'training_only':True,'actual_measured_root_groups':len(roots),'actual_replayed_arms':len(d['seed']),
        'actual_changed_winners':int(target.sum()),'Phi_clears':sum(r['Phi_clear'] for r in cases.values()),
        'frozen_models':results,'gradient_updates':0,'final_acceptance_ran':False}
    save_json(out/'verification.json',report)
    print('frozen terminal-credit gates on fresh training support',
        {name:{k:(v['gated_clears'],v['accepted']) for k,v in r['penalties'].items()} for name,r in results.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','cohort','measured','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    assert not args.out.exists()
    try:
        apply(args.fit,args.cohort,args.measured,args.out)
    except Exception as e:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(e)})
        raise
