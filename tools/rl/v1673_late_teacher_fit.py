"""Distill verified 6B repairs while preserving the original actor and early route."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1651_repeated_early_option_fit import EarlyRepeatPolicy, checked_export
from tools.rl.v1667_resource_gate_screen import TRANSFER_SCREEN
from touhou_rl.training_arena.logic import sha256

STEPS = 700
MATCHED = (37701,37726)
EVALUATION = tuple(range(38400,38408))


class LateTeacherPolicy(EarlyRepeatPolicy):
    def __init__(self):
        super().__init__()
        self.intervention_margin=0.

    @torch.jit.export
    def allowed(self,x):
        return (x[...,167]>.5)&((x[...,8]>.5)|(x[...,11]>.5))&(x[...,3]==0)

    @torch.jit.export
    def option_logits(self,x,prior):
        defer=torch.zeros_like(prior[...,:1])
        if not bool(self.allowed(x).any()):
            return torch.cat((defer,torch.full_like(prior[...,1:37],-1.e4)),dim=-1),defer.squeeze(-1)
        scores=self.options(x,prior)
        return torch.cat((defer,scores[...,1:]-self.intervention_margin),dim=-1),defer.squeeze(-1)


def verified_teachers(inputs, protection, phi, *, hold_current_mode=0):
    assert hold_current_mode in (0,1,2)
    observed=[]
    evidence={}
    for folder in inputs:
        path=folder/'local_actions.npz'
        proof=read(folder/'verification.json')
        assert proof['training_only'] and sha256(path)==proof['data_sha256']
        with np.load(path,allow_pickle=False) as source:
            chosen=(source['stage']==7)&(source['features'][:,3]==0)&((source['features'][:,8]>.5)|(source['features'][:,11]>.5))
            chosen &= ~np.isin(source['seed'], sorted(protection))
            observed.append({key: source[key][chosen] for key in ('features','seed','teacher_selected_action','physical_action','native_first_fatal_step')})
        evidence[str(path)]=proof['data_sha256']
    data={key:np.concatenate([rows[key] for rows in observed]) for key in observed[0]}
    roots=data['seed']; x=data['features']; selected=data['teacher_selected_action']
    prior=canonical_prior(phi,x)
    base=prior.argmax(-1)
    actions=data['physical_action']
    assert (actions[:,0]==-1).all() and np.all(actions[:,1::2]==(np.arange(18)*4)+(base//2%2)[:,None]*2)
    permitted_move=(selected%2==0)&(selected//2%2==base//2%2)
    if hold_current_mode==0:
        permitted_move &= selected!=base
    elif hold_current_mode==2:
        permitted_move &= selected==base
    legal=(selected<0)|permitted_move
    expected=np.where(selected<0,0,1+(selected//4)*2).astype(np.int64)
    fatal=data['native_first_fatal_step']
    assert (fatal[:,0]<16).all()
    assert set(roots[legal]).isdisjoint(protection)
    if hold_current_mode!=2:
        assert set(MATCHED).issubset(roots[legal])
    return x[legal],prior[legal],expected[legal],roots[legal],(fatal[legal]>=16).astype(np.float32),evidence


def safe_6B_anchors(cohorts, protected):
    features=[]
    seeds=[]
    checksums={}
    rng=np.random.default_rng(1673)
    for cohort in cohorts:
        summary=cohort/'verification.json'
        proof=read(summary)
        assert read(cohort/'plan.json')['disjoint_from_development_validation_and_final']
        assert proof['actual_audited_games']==32
        checksums[str(summary)]=sha256(summary)
        for row in proof['rows']:
            if not row['normal_cleared'] or row['seed'] in protected:
                continue
            file=Path(row['source'])/'trajectory.npz'
            assert sha256(file)==row['trajectory_sha256'] and row['all_physical_actions_equal_reference']
            with np.load(file,allow_pickle=False) as source:
                x,stage,action=(source[key] for key in ('features','stage','action'))
                states=(stage==7)&(x[:,3]==0)&((x[:,8]>.5)|(x[:,11]>.5))
                fatal=np.r_[((x[:-1,8]>.5)|(x[:-1,11]>.5))&(x[1:,10]>.5)&(x[1:,3]==0),False]
                danger=np.r_[0,np.cumsum(fatal|(source['native_deaths_delta']>0))]
            legal=np.flatnonzero(states)
            legal=legal[legal+16<len(stage)]
            safe=legal[(danger[legal+16]==danger[legal])&(stage[legal+16]==7)]
            if len(safe)<64:
                continue
            margin=x[safe,339+(action[safe]//4)*3]
            hard=safe[np.argsort(margin,kind='stable')[:32]]
            cut=np.r_[hard,rng.choice(np.setdiff1d(safe,hard),32,replace=False)]
            features.append(x[cut]); seeds.extend([row['seed']]*len(cut))
    assert features and set(seeds).isdisjoint(protected)
    return np.concatenate(features),seeds,checksums


def train(initial_head, inputs, use, safe, safe_logits, rank, *, hold_current_mode=0):
    assert hold_current_mode in (0,1,2)
    torch.manual_seed(1673)
    model=LateTeacherPolicy().eval()
    model.hold_current_mode=hold_current_mode
    model.head.load_state_dict(initial_head,strict=True)
    for layer in (model.head.macro[-1],model.head.adaptive[-1]):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    x,phi,target,_,outcome=inputs
    f,p,t,y=[torch.from_numpy(array[use]).to(device) for array in (x,phi,target,outcome)]
    a,b=[torch.from_numpy(array).to(device) for array in (safe,safe_logits)]
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.00015,weight_decay=.007)
    rng=torch.Generator(device=device).manual_seed(1673)
    for _ in range(STEPS):
        i=torch.randint(len(f),(96,),device=device,generator=rng)
        j=torch.randint(len(a),(96,),device=device,generator=rng)
        score=model.options(f[i],p[i]); anchor=model.options(a[j],b[j])
        loss=F.cross_entropy(score,t[i])+.8*F.softplus(anchor[:,1:].max(-1).values).mean()
        if rank:
            changed=score[:,1::2]
            legal=changed>-9999
            pointwise=F.binary_cross_entropy_with_logits(changed,y[i,1::2],reduction='none')
            loss=loss+.45*(pointwise*legal).sum()/legal.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(),2.)
        optimizer.step()
    assert all(int(r['step'])==STEPS for r in optimizer.state.values())
    model=model.cpu()
    with torch.inference_mode():
        scores=model.options(torch.from_numpy(safe),torch.from_numpy(safe_logits))[:,1:].max(-1).values.numpy()
    model.intervention_margin=float(max(0.,np.quantile(scores,.995)))
    return model


def main(args):
    identity(); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    parent_path=args.parent/'terminal.ts'
    assert sha256(parent_path)==read(args.parent/'verification.json')['models']['terminal']['checkpoint_sha256']
    parent=torch.jit.load(str(parent_path)).eval()
    proof=read(args.protection/'plan.json')
    protected=set(proof['protected_never_gradient'])|set(TRANSFER_SCREEN)|set(EVALUATION)
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected.update(s for name in registry for s in read(REGISTRY/name)['seeds'])
    historical_plan=read(args.initial/'plan.json')
    historical_roots=set(historical_plan['historical_training_roots'])
    assert historical_roots.isdisjoint(protected|set(MATCHED))
    initial=args.initial/'head-historical.pt'
    expected=next(r for r in read(args.initial/'verification.json')['runs'] if r['train_new_seed'] is None)
    assert sha256(initial)==expected['head_sha256']==read(args.parent/'plan.json')['initial_head_sha256']
    historical=torch.load(initial,map_location='cpu',weights_only=True)
    assert historical['training_seed'] is None and historical['plan_sha256']==sha256(args.initial/'plan.json')
    x,prior,teacher,roots,outcome,evidence=verified_teachers(args.teachers,protected,parent.reference)
    data=(x,prior,teacher,roots,outcome)
    safe,anchor_seeds,anchor_checks=safe_6B_anchors(args.cohorts,protected|set(MATCHED))
    safe_logits=canonical_prior(parent.reference,safe)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'protected_never_gradient':sorted(protected),
        'holdout_folds':MATCHED,'locked_training_screen_seeds':EVALUATION,'teacher_evidence':evidence,'anchor_sources':anchor_checks,
        'fitted_roots':sorted(set(map(int,roots))|set(anchor_seeds)|historical_roots),
        'parent_sha256':sha256(parent_path),'Phi_sha256':sha256(REFERENCE),'updates_per_fit':STEPS,'source_sha256':sha256(__file__),
        'initial_head_sha256':sha256(initial),
        'intervention_scope':'6B mobile zero Bomb, preserve shooting and use verified 8-frame decoder',
        'anchor_calibration':'0.995 quantile of known winning 6B source states with no fatal in 32f'})
    models={}
    for name,rank in (('imitation',False),('local_risk',True)):
        diagnostics=[]
        for seed in MATCHED:
            held=roots==seed
            model=train(historical['head'],data,~held,safe,safe_logits,rank)
            with torch.inference_mode():
                prediction=model.option_logits(torch.from_numpy(x[held]),torch.from_numpy(prior[held]))[0].argmax(-1).numpy()
            diagnostics.append({'root':seed,'held_rows':int(held.sum()),'correct_teacher_action':int((prediction==teacher[held]).sum()),
                                'actual_predicted_interventions':int((prediction>0).sum()),'true_teacher_interventions':int((teacher[held]>0).sum())})
        model=train(historical['head'],data,np.ones(len(x),bool),safe,safe_logits,rank)
        export=checked_export(model,args.out,name,x,prior)
        for key,value in model.reference.state_dict().items():
            assert torch.equal(value,parent.reference.state_dict()[key])
        models[name]={'checkpoint_sha256':sha256(export),'actual_gradient_updates':3*STEPS,
                      'whole_root_held_diagnostics':diagnostics,'intervention_margin':model.intervention_margin}
        print(name,models[name],flush=True)
    assert registry=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    save_json(args.out/'verification.json',{'training_only':True,'frozen_Phi':True,'actual_gradient_updates':6*STEPS,
        'actual_fit_teacher_rows':len(x),'actual_fit_anchor_rows':len(safe),'actual_fit_teacher_roots':len(set(roots)),
        'models':models})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','protection','initial','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--teachers',nargs='+',type=Path,required=True)
    parser.add_argument('--cohorts',nargs=2,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
