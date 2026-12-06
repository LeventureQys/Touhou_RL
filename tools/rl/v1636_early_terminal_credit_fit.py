"""Fit causal gates on verified win/loss changes from physical early interventions."""

import argparse
from collections import Counter
import json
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
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from touhou_rl.training_arena.logic import sha256
from touhou_rl.v400.teacher.motion import MOVES

STEPS=600


def read(p):
    return json.loads(p.read_text())


class TerminalReturnGate(nn.Module):
    def __init__(self,conditional:bool):
        super().__init__()
        self.conditional=conditional
        self.register_buffer('directions',torch.tensor(MOVES,dtype=torch.float32))
        self.register_buffer('mean',torch.zeros(28))
        self.register_buffer('scale',torch.ones(28))
        self.linear=nn.Linear(28,3)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    @torch.jit.export
    def context(self,x,prior,alt):
        geometry=x[...,339:393].unflatten(-1,(18,3))
        farther=x[...,522:576].unflatten(-1,(18,3))
        pa=(prior//4)[...,None,None].expand_as(geometry[...,:1,:])
        aa=(alt//4)[...,None,None].expand_as(pa)
        before=geometry.gather(-2,pa).squeeze(-2)
        after=geometry.gather(-2,aa).squeeze(-2)
        before_far=farther.gather(-2,pa).squeeze(-2)
        after_far=farther.gather(-2,aa).squeeze(-2)
        move=self.directions[(alt//4)%9]-self.directions[(prior//4)%9]
        flags=torch.stack(((prior//36)>0,(alt//36)>0,(x[...,164]>.5),(x[...,165]>.5)),dim=-1).to(x.dtype)
        physical=torch.cat((x[...,:6],x[...,13:16],x[...,393:394]),dim=-1)
        return torch.cat((physical,move,flags,before,after-before,before_far,after_far-before_far),dim=-1).clamp(-4.,4.)

    def logits(self,x,prior,alt):
        context=((self.context(x,prior,alt)-self.mean)/self.scale).clamp(-5.,5.)
        return self.linear(context)

    def forward(self,x,prior,alt):
        raw=self.logits(x,prior,alt)
        if self.conditional:
            p=raw.sigmoid()
            rescue=(1-p[...,0])*p[...,1]
            harm=p[...,0]*p[...,2]
        else:
            p=raw.softmax(-1)
            rescue=p[...,2]
            harm=p[...,0]
        return torch.stack((rescue,harm),dim=-1)


def assemble(history,runs,cohort):
    old=read(history/'verification.json'); archive=history/'action_risk.npz'
    assert old['training_only'] and sha256(archive)==old['data_sha256']
    exclude=set(old['protected_roots'])|set(read(PROTOCOL)['development_roots'])
    exclude |= set(range(37200,37232))|set(range(37500,37532))|set(range(37600,37632))
    exclude |= {s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds']}
    data={}; measurements=[]
    with np.load(archive,allow_pickle=False) as f:
        x,seed,idx,phys,prior,delta,phi=[f[k] for k in ('features','seed','origin_index','action','reference','clear_delta','phi_clear')]
        take=np.isfinite(delta)&(phys>=0)&(phys!=prior)&(phys%2==0)&(prior%2==0)
        take &= ((phys//2)%2==(prior//2)%2)&(x[:,3]==0)&(x[:,8]>.5)&(x[:,165]>.5)
        for r in np.flatnonzero(take):
            data[(int(seed[r]),int(idx[r]),int(phys[r]))]=(x[r],int(prior[r]),int(phi[r]),int(phi[r])+int(delta[r]))
    old_rows=len(data)
    assert old_rows==64
    natural=read(cohort/'verification.json')
    assert natural['actual_audited_games']==32 and all(r['all_physical_actions_equal_reference'] for r in natural['rows'])
    sources={r['seed']:r for r in natural['rows']}
    for run in runs:
        proof=read(run/'verification.json')
        assert proof['training_only']
        for case in proof['rows']:
            s=case['seed']; reference=sources[s]; original=Path(reference['source'])
            assert case['Phi_clear']==reference['normal_cleared']
            assert sha256(original/'episode.json')==reference['record_sha256']
            assert sha256(original/'trajectory.npz')==reference['trajectory_sha256']
            with np.load(original/'trajectory.npz',allow_pickle=False) as tr:
                feats,act,frames,stage=(tr[k] for k in ('features','action','frame','stage'))
            for r in case['actual_arms']:
                p=r['first_proposal']; ix,chosen=p['index'],p['action']; key=(s,ix,chosen)
                folder=Path(r['path']); path=folder/'audit'/'verification.json'
                assert sha256(path)==r['audit_sha256']
                audited=read(path); branch=folder/'physical8'/'episode.json'; ep=read(branch)
                assert sha256(branch)==audited['episode_sha256']
                assert audited['native_full576_replayed'] and audited['all_NN_actions_masks_memory_rewards_equal']
                assert ep['source_record_sha256']==reference['record_sha256'] and ep['source_trajectory_sha256']==reference['trajectory_sha256']
                assert ep['source_index']==ix and ep['origin_frame']==frames[ix-1]==p['native_frame'] and ep['forced_action']==chosen
                assert ep['initial_forced_frames']==8 and ep['normal_cleared']==r['normal_cleared']==audited['normal_cleared']
                assert stage[ix]==p['stage'] and stage[ix] in (4,5) and act[ix]==p['prior_action']
                assert feats[ix,3]==0 and feats[ix,8]>.5 and chosen%2==0 and chosen//2%2==act[ix]//2%2
                current=(feats[ix].copy(),int(act[ix]),int(case['Phi_clear']),int(r['normal_cleared']))
                if key in data:
                    assert np.array_equal(data[key][0],current[0]) and data[key][1:]==current[1:]
                data[key]=current
                measurements.append({'key':list(key),'audit_sha256':r['audit_sha256'],'source_sha256':reference['record_sha256']})
    assert len(measurements)==len({tuple(r['key']) for r in measurements})==39
    keys=sorted(data)
    seed,origin,action=np.array(keys).T
    assert set(seed.tolist()).isdisjoint(exclude)
    assert all(37000<=s<37112 or 37400<=s<37432 for s in seed)
    vectors=np.stack([data[k][0] for k in keys])
    previous,phi,ending=np.array([data[k][1:] for k in keys]).T
    assert np.isin(phi,[0,1]).all() and np.isin(ending,[0,1]).all()
    return dict(seed=seed,origin=origin,action=action,features=vectors,prior=previous,phi=phi,ending=ending), measurements, sorted(exclude)


def perform(net, d, train):
    x,prior,alt=(torch.from_numpy(d[k][train]) for k in ('features','prior','action'))
    original=torch.from_numpy(d['phi'][train]).float()
    outcome=torch.from_numpy(d['ending'][train]).float()
    f=Counter(d['seed'][train].tolist())
    weight=torch.tensor([1/f[s] for s in d['seed'][train].tolist()])
    with torch.no_grad():
        z=net.context(x,prior,alt)
        net.mean.copy_(z.mean(0)); net.scale.copy_(z.std(0).clamp_min(.08))
    optimizer=torch.optim.AdamW(net.linear.parameters(),lr=.006,weight_decay=.08)
    for _ in range(STEPS):
        raw=net.logits(x,prior,alt)
        if net.conditional:
            forecast=F.binary_cross_entropy_with_logits(raw[:,0],original,reduction='none')
            rescue=F.binary_cross_entropy_with_logits(raw[:,1],outcome,reduction='none')
            harm=F.binary_cross_entropy_with_logits(raw[:,2],1-outcome,reduction='none')
            loss=((forecast+rescue*(1-original)+harm*original)*weight).sum()/weight.sum()
        else:
            goal=(outcome-original+1).long()
            loss=(F.cross_entropy(raw,goal,reduction='none')*weight).sum()/weight.sum()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    assert all(int(r['step'])==STEPS for r in optimizer.state.values())
    return float(loss.detach())


def proposal_scores(net,d):
    with torch.inference_mode():
        return net(*(torch.from_numpy(d[k]) for k in ('features','prior','action'))).numpy()


def summarize(d, scores, proposals, penalty):
    ids={(s,i,a):j for j,(s,i,a) in enumerate(zip(d['seed'],d['origin'],d['action']))}
    votes=[]
    for seed,case in sorted(proposals.items()):
        before=case['Phi_clear']; allowed=[]
        for arm in case['actual_arms']:
            choice=arm['first_proposal']; i,a=choice['index'],choice['action']; j=ids[seed,i,a]
            rescue,harm=map(float,scores[j]); gain=rescue-penalty*harm
            if gain>.05:
                allowed.append((i,-gain,a,j))
        kept=sorted(allowed)[0] if allowed else None
        won=before if kept is None else bool(d['ending'][kept[-1]])
        votes.append({'seed':seed,'Phi_clear':before,'gated_clear':won,'proposal':None if kept is None else [kept[0],kept[2]],
            'expected_gain':None if kept is None else -kept[1]})
    return {'actual_measured_seed_groups':len(votes),'Phi_clears':sum(r['Phi_clear'] for r in votes),
        'gated_clears':sum(r['gated_clear'] for r in votes),'accepted':sum(r['proposal'] is not None for r in votes),
        'rescues':[r['seed'] for r in votes if not r['Phi_clear'] and r['gated_clear']],
        'regressions':[r['seed'] for r in votes if r['Phi_clear'] and not r['gated_clear']], 'rows':votes}


def main(a):
    identity()
    torch.set_num_threads(1)
    d,measurements,excluded=assemble(a.history,a.measured,a.cohort)
    proposals={r['seed']:r for run in a.measured for r in read(run/'verification.json')['rows']}
    assert len(proposals)==27
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    archive=a.out/'targets.npz'; np.savez_compressed(archive,**d)
    save_json(a.out/'plan.json',{'training_only':True,'protected_never_gradient':excluded,'actual_known_labels':len(d['seed']),
        'training_roots':sorted(set(d['seed'].tolist())),'actual_early_proposal_roots':sorted(proposals),'dataset_sha256':sha256(archive),
        'Phi_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),'source_sha256':sha256(__file__),
        'proof_sha256':{str(p/'verification.json'):sha256(p/'verification.json') for p in (a.history,a.cohort,*a.measured)},
        'eight_frame_actions':measurements,'fixed_penalties':[1.,2.],'fixed_minimum_gain':.05,'fold':'seed mod 4; never fit a held seed',
        'semantics':'at most once per exact causal proposal provider; earliest acceptable measured alternative after rejecting prior events'})
    groups=d['seed']%4
    results={}
    trained=0
    for name,conditional in (('categorical',False),('conditional',True)):
        scores=np.full((len(groups),2),np.nan,np.float32); losses=[]
        for fold in range(4):
            train=groups!=fold
            assert set(d['seed'][train]).isdisjoint(d['seed'][~train])
            model=TerminalReturnGate(conditional)
            losses.append(perform(model,d,train)); trained+=STEPS
            scores[~train]=proposal_scores(model,{k:v[~train] for k,v in d.items()})
        assert np.isfinite(scores).all()
        model=TerminalReturnGate(conditional)
        full_loss=perform(model,d,np.ones(len(groups),bool)); trained+=STEPS
        evaluation={str(p):summarize(d,scores,proposals,p) for p in (1.,2.)}
        f=a.out/f'{name}.ts'; exported=torch.jit.script(model.eval()); exported.save(str(f))
        assert np.allclose(proposal_scores(model,d),proposal_scores(torch.jit.load(str(f)).eval(),d),rtol=0,atol=1.e-7)
        results[name]={'fold_loss':losses,'final_loss':full_loss,'checkpoint_sha256':sha256(f),'out_of_fold_real_outcomes':evaluation}
        np.save(a.out/f'{name}_out_of_fold_scores.npy',scores)
        print('terminal credit for early interventions',name,{k:{m:v[m] for m in ('rescues','regressions','gated_clears','accepted')} for k,v in evaluation.items()},flush=True)
    save_json(a.out/'verification.json',{'training_only':True,'actual_gradient_updates':trained,'actual_action_labels':len(d['seed']),
        'physical_winner_changes':int((d['ending']!=d['phi']).sum()),'frozen_Phi':True,'dataset_sha256':sha256(archive),'models':results})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('history','cohort','out'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--measured',type=Path,nargs=2,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
