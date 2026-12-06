"""Fit matched 6B terminal preferences with a measured resource auxiliary ablation."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE,identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1651_repeated_early_option_fit import checked_export
from tools.rl.v1680_late_terminal_veto_fit import LateOutcomeModel,LateTerminalPolicy,records
from tools.rl.v1684_late_horizon_outcome_audit import measurement
from touhou_rl.training_arena.logic import sha256

STEPS=800
SCREEN=tuple(range(38700,38708))


class HorizonOutcome(nn.Module):
    def __init__(self):
        super().__init__()
        self.featurizer=LateOutcomeModel().requires_grad_(False)
        self.net=nn.Sequential(nn.Linear(31,16),nn.Tanh(),nn.Linear(16,5))
        self.register_buffer('center',torch.zeros(31))
        self.register_buffer('scale',torch.ones(31))

    def predict_all(self,x,base,alternative,confidence):
        z=self.featurizer.context(x,base,alternative,confidence)
        return self.net(((z-self.center)/self.scale).clamp(-4.,4.))

    def forward(self,x,base,alternative,confidence):
        return self.predict_all(x,base,alternative,confidence)[...,:3]


def horizon_fields(delta):
    values=[0.,0.]
    masks=[False,False]
    if '96' in delta:
        values[0]=float(np.clip(delta['96'][0],-1.,1.)); masks[0]=True
    if '256' in delta:
        values[1]=float(np.clip(delta['256'][1],-1.,1.)); masks[1]=True
    return values,masks


def arm_input(arm,expected,seed,decision):
    src=Path(arm['source'])
    native=read(src/'episode.json')
    assert sha256(src/'episode.json')==arm['episode_sha256'] and native['checkpoint_sha256']==expected
    assert native['seed']==seed and native['warm_prefix']['source_decisions']==decision
    assert native['forced_option']==arm['option'] and native['normal_cleared']==arm['normal_cleared']
    path=src/'trajectory.npz'
    assert sha256(path)==native['trajectory_sha256']
    with np.load(path,allow_pickle=False) as f:
        x=f['features'][0].copy()
    return x,measurement(arm),native['warm_prefix']['frames']


def collect_new(folder,expected,protected,first,expanded=None):
    data=read(folder/'verification.json'); plan=read(folder/'plan.json')
    assert data['training_only'] and plan['training_only'] and plan['checkpoint_sha256']==expected
    if first:
        assert data['actual_pairs']==16 and data['full_native_replays']==32
    else:
        assert plan['later_only'] and data['actual_origins']==16
    expansion=None
    if expanded is not None:
        plan_more=read(expanded/'plan.json'); proof_more=read(expanded/'verification.json')
        assert not first and plan_more['training_only'] and proof_more['training_only']
        assert plan_more['checkpoint_sha256']==expected
        expansion=proof_more['row']
        source=folder/'endings'/f"seed-{expansion['seed']}-index-{expansion['branch_index']}"/'verification.json'
        assert sha256(source)==plan_more['reused_ending_proof_sha256']
    rows=[]
    for row in data['rows']:
        seed=row['seed']
        assert seed not in protected and 38600<=seed<38616
        if first:
            index,current=row['first_proposal']
            arms=[{**a,'independent_replay_sha256':a['audit_sha256']} for a in row['arms']]
        else:
            index,current=row['branch_index'],row['actual_student_option']
            arms=row['arms']
            if expansion is not None and (seed,index)==(expansion['seed'],expansion['branch_index']):
                assert all(arm in expansion['arms'] for arm in arms)
                assert expansion['actual_student_option']==current
                arms=expansion['arms']
        defer=next(a for a in arms if a['option']==0)
        x,base,frame=arm_input(defer,expected,seed,index)
        for arm in arms:
            option=arm['option']
            if option==0:
                continue
            features,other,other_frame=arm_input(arm,expected,seed,index)
            assert other_frame==frame and np.array_equal(x,features)
            measured={str(h):[base[h][0]-other[h][0],other[h][1]-base[h][1],other[h][2]-base[h][2]]
                      for h in base if h in other}
            delta=int(arm['normal_cleared'])-int(defer['normal_cleared'])
            rows.append((seed,index,option,x,delta,option==current,*horizon_fields(measured)))
    return rows


def data_for(args,parent,protected,expected):
    old=records(args,parent,protected)
    x,_,_,_,_,label,seeds,indices,opts,current=old
    horizons=read(args.horizons/'verification.json')
    assert horizons['source_sha256']==sha256(args.branches/'verification.json') and horizons['training_only']
    key=lambda seed,index,option:(int(seed),int(index),int(option))
    table={key(r['seed'],r['index'],r['option']):r for r in horizons['rows']}
    rows=[]
    for features,y,seed,index,option,own in zip(x,label,seeds,indices,opts,current):
        row=table.get(key(seed,index,option))
        assert row is None or row['end_delta']==int(y-1)
        delta=row['early_differences_deaths_saved_lives_Bomb'] if row else {}
        rows.append((seed,index,option,features,int(y-1),own,*horizon_fields(delta)))
    rows+=collect_new(args.first,expected,protected,True)
    rows+=collect_new(args.later,expected,protected,False,args.expanded)
    assert len(rows)==len({key(*row[:3]) for row in rows})
    roots,idx,choice,x,delta,own,supply,valid=map(np.asarray,zip(*rows))
    assert x.shape==(len(rows),576) and set(roots).isdisjoint(protected)
    p=canonical_prior(parent.reference,x)
    with torch.inference_mode():
        logits=parent.option_logits(torch.from_numpy(x),torch.from_numpy(p))[0].numpy()
    base=p.argmax(-1); alternative=((choice-1)//2)*4+((base//2)%2)*2
    assert (choice%2==1).all() and (alternative!=base).all()
    assert np.array_equal(logits.argmax(-1)[own],choice[own])
    score=logits[np.arange(len(rows)),choice]
    assert (score>-9999).all()
    return {'x':x,'prior':p,'base':base,'alternative':alternative,'score':score,'normal':delta+1,
        'root':roots,'index':idx,'option':choice,'actual_parent_option':own,'resource':supply.astype(np.float32),'horizon_valid':valid}


def train(data,use,resource):
    torch.manual_seed(1689)
    net=HorizonOutcome().eval()
    feed=[torch.from_numpy(data[k][use]) for k in ('x','base','alternative','score')]
    labels=torch.from_numpy(data['normal'][use])
    horizon=torch.from_numpy(data['resource'][use]); valid=torch.from_numpy(data['horizon_valid'][use])
    counts=Counter(data['root'][use].tolist())
    weights=torch.tensor([1./counts[s] for s in data['root'][use].tolist()])
    end_weight=weights*torch.where(labels==1,.60,torch.where(labels==0,1.5,1.))
    with torch.no_grad():
        z=net.featurizer.context(*feed)
        net.center.copy_(z.mean(0)); net.scale.copy_(z.std(0).clamp_min(.08))
    optimizer=torch.optim.AdamW(net.net.parameters(),lr=.002,weight_decay=.10)
    for _ in range(STEPS):
        outputs=net.predict_all(*feed)
        ending=(F.cross_entropy(outputs[:,:3],labels,reduction='none')*end_weight).sum()/end_weight.sum()
        loss=ending
        if resource:
            physical=F.smooth_l1_loss(outputs[:,3:].tanh(),horizon,reduction='none',beta=.35)
            weights_aux=valid*weights[:,None]
            loss=ending+.6*(physical*weights_aux).sum()/weights_aux.sum().clamp_min(.01)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    assert all(int(r['step'])==STEPS for r in optimizer.state.values())
    return net


def main(args):
    identity(); torch.set_num_threads(1)
    prior=read(args.prior/'plan.json')
    path=args.base/'local_risk.ts'; checksum=sha256(path)
    assert checksum==prior['parent_sha256']==read(args.base/'verification.json')['models']['local_risk']['checkpoint_sha256']
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected=set(prior['protected_never_gradient'])|set(SCREEN)
    protected.update(s for n in registry for s in read(REGISTRY/n)['seeds'])
    parent=torch.jit.load(str(path)).eval()
    data=data_for(args,parent,protected,checksum)
    roots=sorted(set(data['root']))
    splits=[np.isin(data['root'],roots[i::4]) for i in range(4)]
    assert np.all(sum(splits)==1) and all(x.any() for x in splits)
    fitted=set(prior['fitted_roots'])|set(map(int,roots))
    assert fitted.isdisjoint(protected)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    proven=[args.branches,args.first,args.later,args.horizons,args.contrast]
    if args.expanded is not None:
        proven.append(args.expanded)
    save_json(args.out/'plan.json',{'training_only':True,'protected_never_gradient':sorted(protected),'locked_screen_seeds':SCREEN,
        'fitted_roots':sorted(fitted),'parent_sha256':checksum,'Phi_sha256':sha256(REFERENCE),
        'source_sha256':sha256(__file__),'fold_root_sets':[sorted(set(map(int,data['root'][test]))) for test in splits],
        'proofs':{str(p):sha256(p/'verification.json') for p in proven},
        'auxiliary_targets':'counterfactual deaths saved at 96f and lives difference at 256f; only where both real branches still run',
        'frozen_decision_rule':'both variants use the same top-three rerank rule'})
    results={}
    y=data['normal']; changed=y!=1
    aux_valid=data['horizon_valid']
    for name,aux in (('terminal',False),('horizon',True)):
        prob=np.zeros((len(y),3),np.float32); supplies=np.zeros((len(y),2),np.float32)
        for test in splits:
            net=train(data,~test,aux)
            with torch.inference_mode():
                predicted=net.predict_all(*(torch.from_numpy(data[key][test]) for key in ('x','base','alternative','score')))
                prob[test]=predicted[:,:3].softmax(-1).numpy(); supplies[test]=predicted[:,3:].tanh().numpy()
        final=train(data,np.ones(len(y),bool),aux)
        policy=LateTerminalPolicy(parent,final,'rerank').eval()
        export=checked_export(policy,args.out,name,data['x'],data['prior'])
        advantage=prob[:,2]-1.5*prob[:,0]
        agreement=np.sign(advantage)==y-1
        errors=np.abs(supplies-data['resource'])
        row={'checkpoint_sha256':sha256(export),'actual_gradient_updates':5*STEPS,
            'held_direction_correct':int(agreement[changed].sum()),
            'held_parent_direction_correct':int(agreement[changed&data['actual_parent_option']].sum()),
            'held_resource_MAE':[float(errors[:,i][aux_valid[:,i]].mean()) for i in range(2)]}
        print(name,row,flush=True)
        results[name]=row
        np.save(args.out/f'{name}_out_of_fold.npy',np.column_stack((prob,supplies)))
    np.savez_compressed(args.out/'audited_targets.npz',**data)
    assert registry=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    report={'training_only':True,'frozen_Phi':True,'actual_gradient_updates':10*STEPS,'actual_terminal_comparisons':len(y),
        'changed_outcomes':int(changed.sum()),'changed_parent_proposals':int((changed&data['actual_parent_option']).sum()),
        'observed_harm':int((y==0).sum()),'observed_rescue':int((y==2).sum()),'auxiliary_counts':aux_valid.sum(0).tolist(),
        'target_sha256':sha256(args.out/'audited_targets.npz'),'models':results}
    save_json(args.out/'verification.json',report)
    print('measured auxiliary fit complete',report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','prior','branches','contrast','timing','horizons','first','later','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--expanded',type=Path)
    args=parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
