"""Fit matched early action heads on the two measured execution durations."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1149_dual_collision_policy import DualCollisionHead
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1623_early_resource_forecast_ablation import inputs, metrics, read
from touhou_rl.training_arena.logic import sha256

STEPS=300
SEEDS=(37408,37409,37419,37428)


def load_exact(archives,runs):
    features={}
    for path in archives:
        data=path/'local_actions.npz'
        proof=read(path/'verification.json')
        assert proof['training_only'] and sha256(data)==proof['data_sha256']
        with np.load(data,allow_pickle=False) as archive:
            x, physical, risks=(archive[k] for k in ('features','physical_action','native_first_fatal_step'))
            for i,key in enumerate(zip(archive['seed'].tolist(),archive['source_index'].tolist())):
                assert key not in features
                features[key]=(x[i],physical[i],risks[i])
    index={}
    for run in runs:
        proof=read(run/'verification.json'); assert proof['training_only']
        for row in proof['rows']:
            s,i=row['seed'],row['index']; key=(s,i)
            assert key not in index and s in SEEDS and row['stage'] in (4,5)
            x, actions, old=features[key]
            path=run/f'seed-{s}-index-{i}'/'comparison.npz'
            assert sha256(path)==row['trace_sha256'] and row['parent_unchanged']
            assert row['independently_replayed_arm_indices'][0]==0
            with np.load(path,allow_pickle=False) as arrays:
                assert np.array_equal(x[:522],arrays['initial']) and actions.tolist()==row['physical_action']
                assert np.array_equal(actions,arrays['physical_actions']) and old.tolist()==row['fatal_held32']
                new=arrays['fatal_held8_then_phi']
                assert new.tolist()==row['fatal_held8_then_phi'] and new[0]==old[0]<16
            slots=np.flatnonzero((actions>=0)&(actions%2==0))
            scores=np.full((2,72),-1,np.float32)
            scores[:,actions[slots]]=np.stack((old[slots],new[slots]))<16
            index[key]=(x,scores)
    assert len(index)==36 and set(s for s,i in index)==set(SEEDS)
    numbered=sorted(index)
    return np.array([s for s,i in numbered]),np.stack([index[k][0] for k in numbered]),np.stack([index[k][1] for k in numbered])


def main(a):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    old, _, old_roots, protected=inputs(a.history,a.prior,a.data)
    assert set(SEEDS).isdisjoint(protected+old_roots)
    seeds,x,y=load_exact((a.data,a.expansion_data),(a.pilot,a.expansion))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    phi=torch.jit.load(str(REFERENCE),map_location='cpu').eval().to(device)
    fit=read(a.historical_fit/'verification.json'); historical=next(r for r in fit['runs'] if r['train_new_seed'] is None)
    checkpoint=a.historical_fit/'head-historical.pt'
    assert sha256(checkpoint)==historical['head_sha256']
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert weights['training_seed'] is None and weights['steps']==600
    initial=weights['head']
    x=torch.from_numpy(x).to(device); y=torch.from_numpy(y).to(device)
    old_x=torch.from_numpy(old[1][0]).to(device); old_y=torch.from_numpy(old[1][1]).to(device)
    with torch.no_grad():
        px=phi(x[:,:522])[0]; po=phi(old_x[:,:522])[0]
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    proof_paths=[p/'verification.json' for p in (a.data,a.expansion_data,a.pilot,a.expansion,a.historical_fit)]
    save_json(a.out/'plan.json',{'sources':{str(p):sha256(p) for p in proof_paths},'historical_head_sha256':sha256(checkpoint),
        'Phi_sha256':sha256(REFERENCE),'frozen_layers':'only macro output MLP trained',
        'local_training_roots':list(SEEDS),'origins_by_seed':{str(s):int(np.sum(seeds==s)) for s in SEEDS},
        'protected_never_gradient':protected,'steps_per_arm':STEPS,'actual_8frames_heldout':True,
        'device':str(device),'training_only':True})
    reports=[]
    for held in SEEDS:
        train=torch.from_numpy(np.flatnonzero(seeds!=held)).to(device)
        test=torch.from_numpy(np.flatnonzero(seeds==held)).to(device)
        actual=(x[test],y[test,1],torch.ones(len(test),device=device),px[test])
        for mode,label in enumerate(('held32','eight_then_Phi')):
            net=DualCollisionHead(phi.directions.detach().cpu().clone()).to(device)
            net.load_state_dict(initial,strict=True)
            for name,param in net.named_parameters():
                param.requires_grad_(name.startswith('macro.'))
            before=metrics(net,actual)
            opt=torch.optim.AdamW(net.macro.parameters(),lr=.0002,weight_decay=.001)
            rng=torch.Generator(device=device).manual_seed(1630+held)
            for _ in range(STEPS):
                sel=train[torch.randint(len(train),(24,),device=device,generator=rng)]
                hist=torch.randint(len(old_x),(32,),device=device,generator=rng)
                targ=y[sel,mode]; stale=old_y[hist]
                pred, _=net(x[sel],px[sel]); anchor,_=net(old_x[hist],po[hist])
                m=targ>=0; m0=stale>=0
                loss=F.binary_cross_entropy_with_logits(pred[m],targ[m])+.25*F.binary_cross_entropy_with_logits(anchor[m0],stale[m0])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            after=metrics(net,actual)
            trained={k:v.detach().cpu() for k,v in net.state_dict().items()}
            assert all(torch.equal(trained[k],v) for k,v in initial.items() if not k.startswith('macro.'))
            assert any(not torch.equal(trained[k],v) for k,v in initial.items())
            assert all(int(v['step'])==STEPS for v in opt.state.values())
            assert abs(after['dynamic_positive_bce']-before['dynamic_positive_bce'])<1e-7
            path=a.out/f'head-{held}-{label}.pt'
            torch.save({'weights':trained,'held':held,'steps':STEPS,'label':label},path)
            row={'held_seed':held,'training_label':label,'before':before,'after':after,'optimizer_steps':STEPS,'head_sha256':sha256(path)}
            reports.append(row)
            save_json(a.out/'progress.json',{'rows':reports})
            print('measured duration ablation',held,label,after,flush=True)
    save_json(a.out/'verification.json',{'training_only':True,'actual_gradient_updates':sum(r['optimizer_steps'] for r in reports),
        'heldout_training_roots':list(SEEDS),'actual_replay_origins':len(seeds),'tested_after_fit_only':True,'rows':reports})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('history','prior','historical-fit','data','expansion-data','pilot','expansion','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
