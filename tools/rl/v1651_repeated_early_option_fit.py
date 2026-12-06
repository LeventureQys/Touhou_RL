"""Distill repeated eight-frame repairs, with a paired terminal-credit ablation."""

import argparse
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
from tools.rl.v1149_dual_collision_policy import DualCollisionHead
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256

STEPS=1800
TEACHER_DIAGNOSTIC=(37430,37720)
FRESH=tuple(range(37800,37808))


class EarlyRepeatPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_features=576
        self.option_count=37
        self.commitment_steps=4
        self.uses_custom_lasers=True
        self.motion_delay_frames=1
        self.hold_current_mode=0
        self.reference=torch.jit.load(str(REFERENCE),map_location='cpu').eval()
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.head=DualCollisionHead(self.reference.directions.detach().clone())
        self.register_buffer('moves',torch.arange(18))

    @torch.jit.export
    def allowed(self,x):
        return ((x[...,164]>.5)|(x[...,165]>.5))&(x[...,8]>.5)&(x[...,3]==0)

    def options(self,x,prior):
        best=prior.argmax(-1)
        shoot=(best//2)%2
        physical=self.moves*4+shoot.unsqueeze(-1)*2
        same=physical==best.unsqueeze(-1)
        legal=self.allowed(x).unsqueeze(-1).expand_as(same)
        if self.hold_current_mode==0:
            legal=legal&~same
        elif self.hold_current_mode==2:
            legal=legal&same
        raw,gate=self.head(x,prior)
        score=(raw.gather(-1,physical)+gate.unsqueeze(-1)-.75).masked_fill(~legal,-1.e4)
        slots=torch.stack((score,torch.full_like(score,-1.e4)),dim=-1).flatten(-2)
        return torch.cat((torch.zeros_like(slots[...,:1]),slots),dim=-1)

    @torch.jit.export
    def option_logits(self,x,prior):
        if bool(self.allowed(x).any()):
            return self.options(x,prior),torch.zeros_like(prior[...,0])
        default=torch.cat((torch.zeros_like(prior[...,:1]),torch.full_like(prior[...,1:37],-1.e4)),dim=-1)
        return default,torch.zeros_like(prior[...,0])

    def forward(self,x):
        prior=self.reference(x[...,:522])[0]
        return self.option_logits(x,prior)


def teacher_rows(inputs,source):
    features=[]; actions=[]; seeds=[]; provenance={}
    for p in inputs:
        proof=read(p/'verification.json'); file=p/'local_actions.npz'
        assert proof['training_only'] and sha256(file)==proof['data_sha256']
        with np.load(file,allow_pickle=False) as d:
            x,s,c,st=(d[k] for k in ('features','seed','teacher_selected_action','stage'))
            assert set(s.tolist())==set(proof['seeds']) and np.isin(s,list(source)).all()
            mask=np.isin(st,[4,5])&(x[:,8]>.5)&(x[:,3]==0)
            features.append(x[mask]); actions.append(c[mask]); seeds.append(s[mask]); provenance[str(file)]=proof['data_sha256']
    return np.concatenate(features),np.concatenate(actions),np.concatenate(seeds),provenance


def anchors(cohorts,protected):
    result=[]; source_roots=[]; sources={}; identities=[]
    rng=np.random.default_rng(1651)
    for cohort in cohorts:
        plan=read(cohort/'plan.json'); path=cohort/'verification.json'; audit=read(path)
        assert plan['disjoint_from_development_validation_and_final'] and audit['actual_audited_games']==32
        assert set(plan['seeds']).isdisjoint(sources)
        sources.update({r['seed']:r for r in audit['rows']})
        identities.append({'path':str(path),'sha256':sha256(path)})
        for row in audit['rows']:
            seed=row['seed']
            if seed in protected or not row['normal_cleared']:
                continue
            assert row['all_physical_actions_equal_reference']
            file=Path(row['source'])/'trajectory.npz'; assert sha256(file)==row['trajectory_sha256']
            with np.load(file,allow_pickle=False) as f:
                x,st,action=(f[k] for k in ('features','stage','action'))
                assert not f['option'].any() and np.array_equal(action,f['reference_action'])
            hit=np.flatnonzero((x[:-1,8]>.5)&(x[1:,10]>.5)&(x[1:,3]==0))
            changes=np.r_[0,np.cumsum(np.isin(np.arange(len(st)),hit))]
            ix=np.flatnonzero(np.isin(st,[4,5])&(x[:,8]>.5)&(x[:,3]==0)&(action%2==0))
            ix=ix[ix+16<len(st)]
            safe=ix[(st[ix]==st[ix+16])&(changes[ix+16]==changes[ix])]
            assert len(safe)>48
            narrow=x[safe,339+(action[safe]//4)*3]
            caution=safe[np.argsort(narrow,kind='stable')[:24]]
            random=rng.choice(np.setdiff1d(safe,caution),24,replace=False)
            result.append(x[np.r_[caution,random]])
            source_roots.extend([seed]*48)
    return np.concatenate(result),np.array(source_roots),sources,identities


def measured_returns(folder,protected):
    archive=folder/'targets.npz'; proof=read(folder/'verification.json'); plan=read(folder/'plan.json')
    assert proof['training_only'] and plan['training_only'] and sha256(archive)==proof['dataset_sha256']==plan['dataset_sha256']
    assert plan['Phi_sha256']==sha256(REFERENCE)
    with np.load(archive,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    s=data['seed']; a=data['action']; r=data['prior']; x=data['features']
    legal=~np.isin(s,list(protected))&(a>=0)&(a!=r)&(a%2==0)&(a//2%2==r//2%2)&(x[:,3]==0)&(x[:,8]>.5)
    legal &= (x[:,164]>.5)|(x[:,165]>.5)
    return {k:v[legal] for k,v in data.items()},proof['dataset_sha256']


def checked_export(model,out,name,t,pp):
    f=out/f'{name}.ts'; cpu=model.eval().cpu(); script=torch.jit.script(cpu); script.save(str(f))
    loaded=torch.jit.load(str(f)).eval()
    with torch.inference_mode():
        x=torch.from_numpy(t); p=torch.from_numpy(pp)
        actual=loaded.option_logits(x,p)[0]
        expected=cpu.option_logits(x,p)[0]
        np.testing.assert_allclose(actual.numpy(),expected.numpy(),rtol=0,atol=2.e-6)
        assert torch.equal(actual.argmax(-1),expected.argmax(-1))
        for i in np.linspace(0,len(t)-1,min(32,len(t)),dtype=int):
            logged=loaded(x[i])[0]
            assert int(logged.argmax())==int(actual[i].argmax())
    assert all(torch.equal(v,loaded.reference.state_dict()[k]) for k,v in cpu.reference.state_dict().items())
    return f


def main(a):
    identity(); torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False
    protected=set(read(PROTOCOL)['development_roots'])|set(range(37112,37128))|set(range(37200,37232))|set(range(37500,37532))|set(range(37600,37632))
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected|={s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds']}
    shield=protected|set(FRESH)|set(TEACHER_DIAGNOSTIC)
    anchor,as_,rows,anchor_proof=anchors(a.cohorts,shield)
    t,tc,ts,t_proof=teacher_rows(a.teachers,rows)
    data,return_sha=measured_returns(a.returns,shield)
    phi=torch.jit.load(str(REFERENCE)).eval()
    ap=canonical_prior(phi,anchor); tp=canonical_prior(phi,t); rp=canonical_prior(phi,data['features'])
    assert np.array_equal(rp.argmax(-1),data['prior'])
    that=tp.argmax(-1)
    legal=(tc<0)|((tc%2==0)&(tc!=that)&(tc//2%2==that//2%2))
    t,tc,ts,tp=(x[legal] for x in (t,tc,ts,tp))
    target=np.where(tc<0,0,1+(tc//4)*2).astype(np.int64)
    hold=np.isin(ts,TEACHER_DIAGNOSTIC); train=~hold
    actual_fitting=set(ts[train].tolist())|set(as_.tolist())|set(data['seed'].tolist())
    assert shield.isdisjoint(actual_fitting) and int(hold.sum())>40 and int(train.sum())>110
    head_file=a.initial/'head-historical.pt'; previous=read(a.initial/'verification.json')
    initial=next(r for r in previous['runs'] if r['train_new_seed'] is None)
    assert sha256(head_file)==initial['head_sha256']
    base=torch.load(head_file,map_location='cpu',weights_only=True)
    assert base['training_seed'] is None and base['steps']==600
    initial_plan=read(a.initial/'plan.json')
    assert base['plan_sha256']==sha256(a.initial/'plan.json')
    assert set(initial_plan['historical_training_roots']).isdisjoint(shield)
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'training_only':True,'Phi_sha256':sha256(REFERENCE),'teacher_data_sha256':t_proof,
        'winner_anchor_sources':anchor_proof,'return_data_sha256':return_sha,'initial_head_sha256':sha256(head_file),
        'fitted_seeds':sorted(actual_fitting|set(initial_plan['historical_training_roots'])),'teacher_diagnostic_roots':TEACHER_DIAGNOSTIC,
        'fresh_independent_roots_no_gradient_or_selection':FRESH,'protected_never_gradient':sorted(shield),
        'teacher_fit':int(train.sum()),'teacher_withheld':int(hold.sum()),'winner_anchors':len(anchor),'real_terminal_arms':len(rp),
        'steps_per_arm':STEPS,'actual_action_decoder':'v1352 8-frame options; change direction or focus only in 4B/5 when live and zero Bomb',
        'fixed_intervention_margin':.75,'fixed_veto_weight':2.,'source_sha256':sha256(__file__)})
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    to=lambda x:torch.from_numpy(x).to(device)
    af,av=to(anchor),to(ap)
    tx,tv,ty=to(t[train]),to(tp[train]),to(target[train])
    bx,bv=to(data['features']),to(rp)
    bi=to(1+(data['action']//4)*2).long()
    delta=to(data['ending']-data['phi'])
    results={}
    for name,credit in (('imitation',False),('terminal',True)):
        torch.manual_seed(1651)
        model=EarlyRepeatPolicy()
        model.head.load_state_dict(base['head'],strict=True)
        for layer in (model.head.macro[-1],model.head.adaptive[-1]):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        model.to(device).eval()
        opt=torch.optim.AdamW(model.head.parameters(),lr=.00015,weight_decay=.007)
        generator=torch.Generator(device=device).manual_seed(1651)
        metrics=[]
        for step in range(1,STEPS+1):
            y=torch.randint(len(tx),(112,),device=device,generator=generator)
            c=torch.randint(len(af),(112,),device=device,generator=generator)
            e=torch.randint(len(bx),(96,),device=device,generator=generator)
            imitation=F.cross_entropy(model.options(tx[y],tv[y]),ty[y])
            safe=F.softplus(model.options(af[c],av[c])[:,1:].max(-1).values).mean()
            loss=imitation+.7*safe
            if credit:
                score=model.options(bx[e],bv[e]).gather(-1,bi[e,None]).flatten()
                d=delta[e]; multiplier=torch.where(d<0,2.,torch.where(d==0,.35,1.))
                loss=loss+(F.binary_cross_entropy_with_logits(score,(d>0).float(),reduction='none')*multiplier).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(),2.); opt.step()
            if step%600==0:
                metrics.append(float(loss.detach()))
                print(name,'repeated option updates',step,metrics[-1],flush=True)
        assert all(int(v['step'])==STEPS for v in opt.state.values())
        file=checked_export(model,a.out,name,t[hold],tp[hold])
        assert all(torch.equal(v,phi.state_dict()[k]) for k,v in model.reference.state_dict().items())
        with torch.inference_mode():
            pred=model.option_logits(torch.from_numpy(t[hold]),torch.from_numpy(tp[hold]))[0].argmax(-1).numpy()
        result={'actual_optimizer_steps':STEPS,'checkpoint_sha256':sha256(file),'whole_seed_teacher_holdout':int(hold.sum()),
            'held_correct_option':int((pred==target[hold]).sum()),'held_actual_teacher_moves':int((target[hold]>0).sum()),
            'held_proposed_moves':int((pred>0).sum()),'loss_checkpoints':metrics}
        results[name]=result
    assert registry=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    save_json(a.out/'verification.json',{'training_only':True,'actual_gradient_updates':sum(v['actual_optimizer_steps'] for v in results.values()),
        'models':results,'frozen_Phi':True,'new_complete_games_in_fit':0,'held_roots_never_gradient':list(TEACHER_DIAGNOSTIC+FRESH)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohorts',type=Path,nargs=2,required=True)
    p.add_argument('--teachers',type=Path,nargs=4,required=True)
    for n in ('returns','initial','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    try:
        main(a)
    except Exception as error:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(error)})
        raise
