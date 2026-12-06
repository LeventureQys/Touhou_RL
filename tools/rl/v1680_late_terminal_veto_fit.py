"""Learn when a frozen student's proposed 6B move helps or hurts its whole ending."""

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
from tools.rl.v1149_dual_collision_policy import phase_ids
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE,identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import TerminalReturnGate,read
from tools.rl.v1651_repeated_early_option_fit import checked_export
from touhou_rl.training_arena.logic import sha256

STEPS=800
SCREEN=tuple(range(38500,38508))


class LateOutcomeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.physical=TerminalReturnGate(False).requires_grad_(False)
        self.net=nn.Sequential(nn.Linear(31,12),nn.Tanh(),nn.Linear(12,3))
        self.register_buffer('center',torch.zeros(31))
        self.register_buffer('scale',torch.ones(31))

    def context(self,x,prior,alternative,margin):
        phase=phase_ids(x).to(x.dtype)/512.
        time=x[...,16].clamp(0.,1.)
        suffix=torch.stack((phase,time,margin.clamp(-4.,4.)),dim=-1)
        return torch.cat((self.physical.context(x,prior,alternative),suffix),dim=-1)

    def forward(self,x,prior,alternative,margin):
        z=self.context(x,prior,alternative,margin)
        return self.net(((z-self.center)/self.scale).clamp(-4.,4.))


class LateTerminalPolicy(nn.Module):
    def __init__(self,parent,outcome,mode):
        super().__init__()
        self.input_features=576
        self.option_count=37
        self.commitment_steps=4
        self.uses_custom_lasers=True
        self.motion_delay_frames=1
        self.reference=parent.reference
        self.proposer=parent.head
        self.parent_margin=float(parent.intervention_margin)
        self.requires_grad_(False)
        self.outcome=outcome
        self.selective=mode=='selective'
        self.rerank=mode=='rerank'
        self.register_buffer('moves',torch.arange(18))

    @torch.jit.export
    def parent_options(self,x,prior):
        allowed=(x[...,167]>.5)&((x[...,8]>.5)|(x[...,11]>.5))&(x[...,3]==0)
        chosen=prior.argmax(-1)
        physical=self.moves*4+((chosen//2)%2).unsqueeze(-1)*2
        raw,gate=self.proposer(x,prior)
        logits=(raw.gather(-1,physical)+gate.unsqueeze(-1)-.75).masked_fill((physical==chosen.unsqueeze(-1))|~allowed.unsqueeze(-1),-1.e4)
        slots=torch.stack((logits,torch.full_like(logits,-1.e4)),dim=-1).flatten(-2)
        return torch.cat((torch.zeros_like(prior[...,:1]),slots-self.parent_margin),dim=-1)

    def gain(self,x,base,alternate,confidence):
        prediction=self.outcome(x,base,alternate,confidence).softmax(-1)
        return prediction[...,2]-1.5*prediction[...,0]

    def best_alternative(self,x,base,parent,defer):
        margin,move=parent[...,1::2].topk(3,dim=-1)
        alternative=move*4+((base//2)%2).unsqueeze(-1)*2
        features=x.unsqueeze(-2)+torch.zeros_like(margin).unsqueeze(-1)
        repeated=base.unsqueeze(-1)+torch.zeros_like(move)
        predicted=self.gain(features,repeated,alternative,margin)
        allowed=(margin>=-.25)&(predicted>.24)
        value,rank=predicted.masked_fill(~allowed,-1.e4).max(-1)
        best=move.gather(-1,rank.unsqueeze(-1)).squeeze(-1)*2+1
        slot=torch.where(value>.24,best,torch.full_like(best,2))
        return defer.scatter(-1,slot.unsqueeze(-1),value.unsqueeze(-1))

    @torch.jit.export
    def option_logits(self,x,prior):
        base=torch.zeros_like(prior[...,:1])
        defer=torch.cat((base,torch.full_like(prior[...,1:37],-1.e4)),dim=-1)
        potential=(x[...,167]>.5)&((x[...,8]>.5)|(x[...,11]>.5))&(x[...,3]==0)
        if not bool(potential.any()):
            return defer,base.squeeze(-1)
        parent=self.parent_options(x,prior)
        current=prior.argmax(-1)
        if self.rerank:
            return self.best_alternative(x,current,parent,defer),base.squeeze(-1)
        confidence,option=parent.max(-1)
        intended=((option-1)//2)*4+((current//2)%2)*2
        alternate=torch.where(option>0,intended,current)
        advantage=self.gain(x,current,alternate,confidence)
        keep=advantage>.12 if self.selective else advantage>=-.12
        return torch.where((keep&(option>0)).unsqueeze(-1),parent,defer),base.squeeze(-1)

    def forward(self,x):
        prior=self.reference(x[...,:522])[0]
        return self.option_logits(x,prior)


def records(args,parent,exclude):
    result=read(args.branches/'verification.json')
    spec=read(args.branches/'plan.json')
    assert result['training_only'] and spec['training_only'] and spec['checkpoint_sha256']==sha256(args.base/'local_risk.ts')
    assert result['actual_origins']==len(result['rows']) and result['actual_complete_replays']==sum(len(row['arms']) for row in result['rows'])
    observed=[]
    for row in result['rows']:
        seed,index=row['seed'],row['branch_index']
        assert seed not in exclude and row['stage']==7
        short=args.branches/'short'/f'seed-{seed}-index-{index}'
        proof=read(short/'verification.json')
        assert proof['original_prefix96_exact'] and proof['parent_state_and_hash_unchanged']
        trace=short/'trace.npz'
        assert sha256(trace)==proof['trace_sha256']
        with np.load(trace,allow_pickle=False) as d:
            state=d['initial_features'].copy()
        baseline=next(arm for arm in row['arms'] if arm['option']==0)
        current=next(arm for arm in row['arms'] if arm['exact_source_suffix'])
        assert current['normal_cleared']==row['source_student_clear'] and current['option']==row['actual_student_option']
        for arm in row['arms']:
            if arm['option']==0:
                continue
            episode=Path(arm['source'])/'episode.json'
            native=episode.parents[2]/f"audit-{arm['option']:02d}"/'verification.json'
            assert sha256(episode)==arm['episode_sha256'] and sha256(native)==arm['independent_replay_sha256']
            review=read(native)
            assert review['all_replayed576_equal'] and review['native_final_equal']
            delta=int(arm['normal_cleared'])-int(baseline['normal_cleared'])
            observed.append((seed,index,arm['option'],state,delta,arm['option']==current['option']))
    contrast=read(args.contrast/'verification.json')
    timing=read(args.timing/'verification.json')
    assert contrast['training_only'] and timing['training_only'] and 37726 not in exclude
    reject=next(r for r in contrast['rows'] if r['policy']=='local_risk' and r['test']=='skip_first')
    already=next(r for r in timing['rows'] if r['policy']=='local_risk' and r['seed']==37726)
    assert reject['normal_cleared'] and not already['native_clear'] and already['same_as_original_until_first_physical_change']
    assert reject['start_frame']==already['student_first_physical_change_frame'] and reject['first_option_in_test']==0
    folder=args.contrast/'local_risk-skip_first'
    episode=folder/'option-00'/'campaign-37726'
    assert sha256(episode/'episode.json')==reject['record_sha256'] and sha256(folder/'audit'/'verification.json')==reject['independent_audit_sha256']
    trace=episode/'trajectory.npz'; assert sha256(trace)==read(episode/'episode.json')['trajectory_sha256']
    with np.load(trace,allow_pickle=False) as d:
        state=d['features'][0].copy()
    observed.append((37726,reject['exact_original_prefix_controls'],reject['trained_first_option'],state,-1,True))
    roots,index,options=[np.asarray([row[k] for row in observed]) for k in range(3)]
    x=np.stack([row[3] for row in observed]); y=np.array([row[4]+1 for row in observed]); current=np.array([row[5] for row in observed])
    p=canonical_prior(parent.reference,x)
    with torch.inference_mode():
        logits=parent.option_logits(torch.from_numpy(x),torch.from_numpy(p))[0].numpy()
    base=p.argmax(-1); physical=((options-1)//2)*4+((base//2)%2)*2
    assert np.array_equal(logits.argmax(-1)[current],options[current])
    assert (physical!=base).all() and (logits[np.arange(len(logits)),options]>-9999).all()
    return x,p,base,physical,logits[np.arange(len(logits)),options],y,roots,index,options,current


def fit(data,use):
    x,_,base,physical,confidence,y,roots,*_=data
    inputs=[torch.from_numpy(v[use]) for v in (x,base,physical,confidence)]
    choices=torch.from_numpy(y[use]); counts=Counter(roots[use].tolist())
    weight=torch.tensor([1./counts[r] for r in roots[use].tolist()])
    weight=weight*torch.where(choices==1,.60,torch.where(choices==0,1.5,1.0))
    torch.manual_seed(1680)
    model=LateOutcomeModel().eval()
    with torch.no_grad():
        z=model.context(*inputs)
        model.center.copy_(z.mean(0)); model.scale.copy_(z.std(0).clamp_min(.08))
    optimizer=torch.optim.AdamW(model.net.parameters(),lr=.002,weight_decay=.12)
    for _ in range(STEPS):
        logits=model(*inputs)
        loss=(F.cross_entropy(logits,choices,reduction='none')*weight).sum()/weight.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert all(int(r['step'])==STEPS for r in optimizer.state.values())
    return model


def scores(model,data,test):
    with torch.inference_mode():
        return model(*(torch.from_numpy(data[i][test]) for i in (0,2,3,4))).softmax(-1).numpy()


def main(args):
    identity(); torch.set_num_threads(1)
    plan=read(args.base/'plan.json'); initial=read(args.base/'verification.json')
    parent_path=args.base/'local_risk.ts'
    assert sha256(parent_path)==initial['models']['local_risk']['checkpoint_sha256'] and initial['frozen_Phi']
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected=set(plan['protected_never_gradient'])|set(SCREEN)
    protected.update(s for name in registry for s in read(REGISTRY/name)['seeds'])
    parent=torch.jit.load(str(parent_path)).eval()
    data=records(args,parent,protected)
    x,p,_,_,_,y,roots,index,options,current=data
    hold=[np.isin(roots,sorted(set(roots))[i::3]) for i in range(3)]
    assert np.all(sum(hold)==1) and all(test.any() for test in hold)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'protected_never_gradient':sorted(protected),
        'locked_screen_seeds':SCREEN,'fitted_roots':sorted(set(map(int,roots))|set(plan['fitted_roots'])),
        'whole_seed_splits':[sorted(set(map(int,roots[test]))) for test in hold],'parent_sha256':sha256(parent_path),
        'Phi_sha256':sha256(REFERENCE),'source_sha256':sha256(__file__),
        'source_proofs':{str(root):sha256(root/'verification.json') for root in (args.branches,args.contrast,args.timing)},
        'rule':'veto below -.12, accept only above .12, or rerank the top three moves with parent margin >= -.25 and gain > .24; harm weight 1.5'})
    held=np.zeros((len(x),3),np.float32)
    for test in hold:
        held[test]=scores(fit(data,~test),data,test)
    final=fit(data,np.ones(len(x),dtype=bool))
    output={}
    for mode in ('veto','selective','rerank'):
        policy=LateTerminalPolicy(parent,final,mode).eval()
        with torch.inference_mode():
            xx,pp=torch.from_numpy(x),torch.from_numpy(p)
            assert torch.equal(policy.parent_options(xx,pp).argmax(-1),parent.option_logits(xx,pp)[0].argmax(-1))
        path=checked_export(policy,args.out,mode,x,p)
        output[mode]={'checkpoint_sha256':sha256(path)}
    delta=held[:,2]-1.5*held[:,0]
    valid=y!=1
    advantage=np.sign(delta)==(y-1)
    assert registry=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    summary={'training_only':True,'frozen_Phi':True,'actual_gradient_updates':4*STEPS,'legal_terminal_comparisons':len(x),
        'actual_harm_labels':int((y==0).sum()),'actual_benefit_labels':int((y==2).sum()),
        'held_direction_correct':int(advantage[valid].sum()),'held_direction_total':int(valid.sum()),
        'held_parent_action_direction_correct':int(advantage[valid&current].sum()),'held_parent_action_changes':int((valid&current).sum()),'models':output}
    save_json(args.out/'verification.json',{**summary,'held_rows':[
        {'seed':int(s),'index':int(i),'option':int(o),'actual_delta':int(t-1),'held_score':float(d),'actual_parent_choice':bool(c)}
        for s,i,o,t,d,c in zip(roots,index,options,y,delta,current)]})
    print('late terminal veto fit',summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','branches','contrast','timing','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
