"""Train stage-five-only online students with measured handoff supervision."""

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
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1651_repeated_early_option_fit import anchors, checked_export
from tools.rl.v1673_late_teacher_fit import LateTeacherPolicy
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS

ROOTS=(38906,38908,38911)
SCREEN=tuple(range(39200,39208))
STEPS=900
UPDATES=2*(len(ROOTS)+1)*STEPS


class StageFiveStudent(LateTeacherPolicy):
    def __init__(self):
        super().__init__()
        self.hold_current_mode=1

    @torch.jit.export
    def allowed(self,x):
        return (x[...,165]>.5)&(x[...,8]>.5)&(x[...,3]==0)


def legal_states(x):
    return (x[:,165]>.5)&(x[:,8]>.5)&(x[:,3]==0)


def physical_decodable(action,phi):
    return (action>=0)&(action%2==0)&(action//2%2==phi//2%2)


def labels(paths,new_data,protected,phi):
    blocks=[]
    for path in (*paths,new_data):
        with np.load(path,allow_pickle=False) as data:
            features,seed,action,index=(data[k] for k in ('features','seed','teacher_selected_action','source_index'))
            use=legal_states(features)&~np.isin(seed,sorted(protected))
            blocks.append((features[use],seed[use],action[use],index[use]))
    x,seed,action,index=(np.concatenate(values) for values in zip(*blocks))
    prior=canonical_prior(phi,x)
    use=(action<0)|physical_decodable(action,prior.argmax(-1))
    option=np.where(action<0,0,1+2*(action//4)).astype(np.int64)
    return {'x':x[use],'p':prior[use],'y':option[use],'s':seed[use],'index':index[use]}


def matched_endings(path,phi,protected,*,resource=False):
    folder=path.parent
    proof=read(folder/'verification.json')
    assert proof['training_only'] and sha256(path)==proof['dataset_sha256']
    assert read(folder/'plan.json')['Phi_sha256']==sha256(REFERENCE)
    with np.load(path,allow_pickle=False) as source:
        x,s,a,base=(source[k] for k in ('features','seed','action','prior'))
        p=canonical_prior(phi,x)
        assert np.array_equal(p.argmax(-1),base)
        mask=legal_states(x)&~np.isin(s,sorted(protected))&physical_decodable(a,base)
        if resource:
            before,after=source['phi_entry_6B'],source['option_entry_6B']
            mask&=(before[:,0]==1)&(after[:,0]==1)
            diff=np.sign(after[:,1]-before[:,1])
        else:
            diff=source['ending']-source['phi']
        return {'x':x[mask],'p':p[mask],'y':1+(a[mask]//4)*2,'s':s[mask],'d':diff[mask]}


def training_step(weights, teacher, safe, safe_p, short, ending, resource, held, measured):
    torch.manual_seed(1723)
    model=StageFiveStudent().eval()
    model.head.load_state_dict(weights,strict=True)
    for layer in (model.head.macro[-1],model.head.adaptive[-1]):
        nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    tensor=lambda a:torch.from_numpy(a).to(device)
    def prepare(data):
        keep=data['s']!=held
        return [tensor(data[k][keep]) for k in ('x','p','y')]
    def measured_set(data):
        x,p,y=prepare(data)
        d=tensor(data['d'][data['s']!=held])
        assert len(d)
        return x,p,y,d
    t,p,y=prepare(teacher)
    a,b=tensor(safe),tensor(safe_p)
    extra=[measured_set(data) for data in (short,ending,resource)] if measured else []
    opt=torch.optim.AdamW(model.head.parameters(),lr=.00015,weight_decay=.007)
    rng=torch.Generator(device=device).manual_seed(1723)
    for _ in range(STEPS):
        i=torch.randint(len(t),(96,),device=device,generator=rng)
        j=torch.randint(len(a),(96,),device=device,generator=rng)
        loss=F.cross_entropy(model.options(t[i],p[i]),y[i])+.8*F.softplus(model.options(a[j],b[j])[:,1:].max(-1).values).mean()
        for scale,(x,prior,option,diff) in zip((.45,.8,.20),extra):
            k=torch.randint(len(x),(48,),device=device,generator=rng)
            score=model.options(x[k],prior[k]).gather(-1,option[k,None]).flatten()
            weight=torch.where(diff[k]<0,1.7,torch.where(diff[k]==0,.35,1.))
            loss=loss+scale*(F.binary_cross_entropy_with_logits(score,(diff[k]>0).float(),reduction='none')*weight).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(),2.)
        opt.step()
    assert all(int(record['step'])==STEPS for record in opt.state.values())
    model=model.cpu()
    with torch.inference_mode():
        maxima=model.options(torch.from_numpy(safe),torch.from_numpy(safe_p))[:,1:].max(-1).values.numpy()
    model.intervention_margin=float(max(0.,np.quantile(maxima,.995)))
    return model


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    baseline=read(args.base/'plan.json')
    protection=read(args.protection/'plan.json')
    registration={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected=set(protection['protected_never_gradient'])|set(baseline['protected_never_gradient'])|set(SCREEN)
    protected.update(read(PROTOCOL)['development_roots'])
    protected.update(s for p in registration for s in read(REGISTRY/p)['seeds'])
    assert set(SCREEN).issubset(EXPOSED_NON_FINAL_SEEDS) and set(ROOTS).isdisjoint(protected)
    previous_teachers={Path(p):h for p,h in baseline['teacher_evidence'].items()}
    previous_cohorts={Path(p):h for p,h in baseline['anchor_sources'].items()}
    assert all(sha256(p)==h for p,h in (previous_teachers|previous_cohorts).items())
    initial=args.initial/'head-historical.pt'
    assert sha256(initial)==baseline['initial_head_sha256']
    historical=torch.load(initial,map_location='cpu',weights_only=True)
    historical_roots=set(read(args.initial/'plan.json')['historical_training_roots'])
    assert historical['plan_sha256']==sha256(args.initial/'plan.json') and historical_roots.isdisjoint(protected|set(ROOTS))
    new_data=args.labels/'local_actions.npz'
    labeled=read(args.labels/'verification.json')
    native=read(args.duration/'verification.json')
    native_plan=read(args.duration/'plan.json')
    assert labeled['training_only'] and native['training_only'] and native_plan['stage']==5
    assert native['actual_origins']==labeled['actual_origins']==31 and native['independent_native_replays']==9
    assert sha256(new_data)==labeled['data_sha256']==native_plan['source_label_sha256']
    phi=torch.jit.load(str(REFERENCE)).eval()
    teacher=labels(tuple(previous_teachers),new_data,protected,phi)
    new=np.isin(teacher['s'],ROOTS)
    assert set(teacher['s'][new])==set(ROOTS)
    checked={(r['seed'],r['source_index']): r for r in native['rows']}
    short={k:v[new] for k,v in teacher.items()}
    short['d']=np.array([int(checked[int(s),int(i)]['hold8_first_fatal_decision']>=16)-int(checked[int(s),int(i)]['defer_first_fatal_decision']>=16)
                         for s,i in zip(short['s'],short['index'])])
    winner,safe_roots,_,anchor_proof=anchors([p.parent for p in previous_cohorts],protected|set(ROOTS))
    use=legal_states(winner)
    safe=winner[use]; safe_p=canonical_prior(phi,safe)
    ending=matched_endings(args.endings/'targets.npz',phi,protected)
    resource=matched_endings(args.resources/'phi_ending_targets.npz',phi,protected,resource=True)
    fitted=historical_roots|set(safe_roots[use].tolist())|set(teacher['s'].tolist())|set(ending['s'].tolist())|set(resource['s'].tolist())
    assert fitted.isdisjoint(protected) and len(safe)>0 and len(ending['s'])>0 and len(resource['s'])>0
    out=args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'protected_never_gradient':sorted(protected),'fitted_roots':sorted(fitted),
              'locked_screen_seeds':SCREEN,'registered_final_panels':registration,'whole_teacher_fold_roots':ROOTS,
              'Phi_sha256':sha256(REFERENCE),'scope':'stage5 live zero Bomb only, 8-frame choices and exact Phi elsewhere',
              'source_sha256':sha256(__file__),'initial_head_sha256':sha256(initial),'previous_teachers':baseline['teacher_evidence'],
              'anchor_sources':anchor_proof,'source_proofs':{str(p):sha256(p/'verification.json') for p in (args.labels,args.duration,args.endings,args.resources)}})
    models={}
    for name,measured in (('imitation',False),('handoff',True)):
        held_rows=[]
        for root in ROOTS:
            fitted_model=training_step(historical['head'],teacher,safe,safe_p,short,ending,resource,root,measured)
            hold=teacher['s']==root
            with torch.inference_mode():
                pred=fitted_model.option_logits(torch.from_numpy(teacher['x'][hold]),torch.from_numpy(teacher['p'][hold]))[0].argmax(-1).numpy()
            held_rows.append({'seed':root,'rows':int(hold.sum()),'matching':int((pred==teacher['y'][hold]).sum()),'active':int((pred>0).sum())})
        model=training_step(historical['head'],teacher,safe,safe_p,short,ending,resource,None,measured)
        assert all(torch.equal(v,phi.state_dict()[k]) for k,v in model.reference.state_dict().items())
        ckpt=checked_export(model,out,name,teacher['x'],teacher['p'])
        models[name]={'checkpoint_sha256':sha256(ckpt),'actual_gradient_updates':(len(ROOTS)+1)*STEPS,
                      'held_by_seed':held_rows,'matched_held_teacher_actions':sum(r['matching'] for r in held_rows),
                      'margin':model.intervention_margin}
        print(name,models[name],flush=True)
    assert registration=={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    save_json(out/'verification.json',{'training_only':True,'frozen_Phi':True,'actual_gradient_updates':UPDATES,
        'teacher_rows':len(teacher['s']),'new_teacher_rows':int(new.sum()),'winner_anchors':len(safe),
        'measured_short_rows':len(short['s']),'measured_short_positive':int((short['d']>0).sum()),
        'measured_terminal_rows':len(ending['s']),'measured_terminal_changed':int((ending['d']!=0).sum()),
        'measured_resource_rows':len(resource['s']),'models':models})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','protection','labels','duration','endings','resources','initial','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
