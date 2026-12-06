"""Measure an early-stage hazard update with each new teacher root excluded in turn."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1149_dual_collision_policy import DualCollisionHead
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from touhou_rl.training_arena.logic import sha256

SEEDS = (37408,37409)
STEPS = 600


def read(path):
    return json.loads(path.read_text())


def early(x):
    return ((x[:,164]>.5)|(x[:,165]>.5)) & (x[:,8]>.5) & (x[:,3]==0)


def inputs(historical, prior, data):
    h = read(historical/'manifest.json')
    locked = read(prior/'plan.json')
    assert sha256(historical/'manifest.json')==locked['data_manifest_sha256']
    assert h['reference_sha256']==locked['reference_sha256']==sha256(REFERENCE)
    roots = {r['seed'] for r in h['baseline_sources']}
    source_macro_manifest=Path('.tmp_v1157_early_collision_panels_20261130/manifest.json')
    assert sha256(source_macro_manifest)==h['macro_manifest_sha256']
    for r in read(source_macro_manifest)['sources']:
        path=Path(r['folder'])/'outcomes.json'
        assert sha256(path)==r['outcomes_sha256']
        roots.add(read(path)['selection']['seed'])
    for r in h['new_teacher_sources']:
        path=Path(r['source'])/'episode.json'
        assert sha256(path)==r['source_record_sha256']
        roots.add(read(path)['seed'])
    assert roots and all(36400<=s<=36627 for s in roots)
    protected=set(read(PROTOCOL)['development_roots']) | set(range(37112,37128))
    protected |= set(range(37200,37232))|set(range(37500,37532))|set(range(37600,37632))
    protected |= {s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds']}
    assert protected.isdisjoint(roots.union(SEEDS)) and roots.isdisjoint(SEEDS)
    original = []
    for name in ('baseline','macros'):
        file=historical/(name+'.npz')
        assert sha256(file)==h[name+'_sha256']
        with np.load(file,allow_pickle=False) as f:
            x=f['features']
            mask=early(x)
            original.append((x[mask],f['unsafe32'][mask]))
    assert (len(original[0][0])>1000 and len(original[1][0])>10)
    d = read(data/'verification.json')
    assert d['training_only'] and tuple(d['seeds'])==SEEDS
    archive=data/'local_actions.npz'
    assert sha256(archive)==d['data_sha256']
    with np.load(archive,allow_pickle=False) as f:
        x=f['features']; idx=early(x) & np.isin(f['stage'],[4,5]); y=(f['native_first_fatal_step'][idx]<16).astype(np.float32)
        seeds=f['seed'][idx]; physical=f['physical_action'][idx]
        assert y[:,0].all() and (physical[:,0]==-1).all()
        labels=np.full((len(y),72),-1,dtype=np.float32)
        labels[np.arange(len(y))[:,None],physical[:,1:]]=y[:,1:]
        new={s:(x[idx][seeds==s],labels[seeds==s],y[seeds==s,0]) for s in SEEDS}
    assert all(len(t[0])>=5 for t in new.values())
    return original,new,sorted(roots),sorted(protected)


def metrics(head, t):
    features, labels, dynamic, prior = t
    with torch.inference_mode():
        macro, baseline=head(features,prior)
        seen=labels>=0
        allowed=seen&(labels==0)
        wanted=seen&(labels==1)
        ranks=macro.unsqueeze(-1)-macro.unsqueeze(-2)
        pairs=wanted.unsqueeze(-1)&allowed.unsqueeze(-2)
        prior_choice=prior.argmax(-1)
        safe=seen&(macro.sigmoid()<.3)
        proceed=(baseline.sigmoid()>.8)&safe.any(-1)
        best=prior.masked_fill(~safe,-torch.inf).argmax(-1)
        selected=labels.gather(-1,best[:,None]).flatten()
        return {'origins':len(features),'measured_macros':int(seen.sum()),'paired_differing_risk_labels':int(pairs.sum()),
            'macro_bce':float(F.binary_cross_entropy_with_logits(macro[seen],labels[seen])),
            'same_origin_unsafe_ranking':float(((ranks>0)+.5*(ranks==0))[pairs].mean()),
            'dynamic_positive_bce':float(F.binary_cross_entropy_with_logits(baseline,dynamic)),
            'same_shoot_as_reference_in_all_measured_arms':bool(torch.all(~seen|((torch.arange(72,device=prior.device)//2%2)==(prior_choice//2%2)[:,None]))),
            'fixed_gate_proposes':int(proceed.sum()),'measured_gate_proposes_safe':int((proceed & (selected==0)).sum()),
            'measured_gate_proposes_unsafe':int((proceed & (selected==1)).sum()),'origins_with_safe_measured_arm':int(allowed.any(-1).sum())}


def main(a):
    identity()
    torch.set_num_threads(2)
    torch.manual_seed(1623)
    torch.backends.cuda.matmul.allow_tf32=False
    old, new, old_roots, protected = inputs(a.history,a.prior,a.data)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base=torch.jit.load(str(REFERENCE),map_location='cpu').eval().to(device)
    state=torch.load(a.prior/'optimizer.pt',map_location='cpu',weights_only=True)
    assert state['steps']==6000 and state['plan_sha256']==sha256(a.prior/'plan.json')
    assert all(torch.equal(v.cpu(),state['model']['base.'+k]) for k,v in base.state_dict().items())
    head_state={k[5:]:v for k,v in state['model'].items() if k.startswith('head.')}
    def package(x,*labels):
        x=torch.from_numpy(x).to(device)
        with torch.no_grad():
            scores=torch.cat([base(rows[:,:522])[0] for rows in x.split(1024)])
        return x,*(torch.from_numpy(y).to(device) for y in labels),scores
    bx,by,bp=package(*old[0]); mx,my,mp=package(*old[1])
    targets={s:package(*new[s]) for s in SEEDS}
    positive=torch.nonzero(by>.5).flatten(); negative=torch.nonzero(by<.5).flatten()
    a.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    save_json(a.out/'plan.json',{'history_manifest_sha256':sha256(a.history/'manifest.json'),
        'new_data_proof_sha256':sha256(a.data/'verification.json'),'original_optimizer_sha256':sha256(a.prior/'optimizer.pt'),
        'Phi_sha256':sha256(REFERENCE),'new_in_scope_origin_counts':{str(k):len(v[0]) for k,v in new.items()},
        'historical_training_roots':old_roots,'historical_zero_bomb_baseline_origins':len(bx),
        'historical_zero_bomb_macro_origins':len(mx),'protected_never_gradient':protected,
        'runs':[{'train_new_seed':train,'evaluate_seed':held} for train,held in ((None,None),(37408,37409),(37409,37408))],
        'steps_per_run':STEPS,'device':str(device),'training_only':True,'new_labels':'actual fatal in first 16 decisions under up to 16 repetitions; online evaluator separate'})
    summaries=[]
    for train_seed in (None,*SEEDS):
        test_seeds=[s for s in SEEDS if s!=train_seed]
        head=DualCollisionHead(base.directions.detach().cpu().clone()).to(device)
        head.load_state_dict(head_state,strict=True)
        before={str(s):metrics(head,targets[s]) for s in test_seeds}
        optimizer=torch.optim.AdamW(head.parameters(),lr=0.0001,weight_decay=0.001)
        gen=torch.Generator(device=device).manual_seed(1623)
        new_gen=torch.Generator(device=device).manual_seed(1624)
        losses=[]
        for step in range(STEPS):
            indexes=torch.cat([p[torch.randint(len(p),(96,),device=device,generator=gen)] for p in (positive,negative)])
            arms=torch.randint(len(mx),(64,),device=device,generator=gen)
            _, baseline=head(bx[indexes],bp[indexes]); macro,_=head(mx[arms],mp[arms])
            observed=my[arms]>=0
            loss=F.binary_cross_entropy_with_logits(baseline,by[indexes])+F.binary_cross_entropy_with_logits(macro[observed],my[arms][observed])
            if train_seed is not None:
                x,y,dynamic,scores=targets[train_seed]
                choose=torch.randint(len(x),(48,),device=device,generator=new_gen)
                macro,base_risk=head(x[choose],scores[choose]); valid=y[choose]>=0
                loss=loss+0.5*(F.binary_cross_entropy_with_logits(macro[valid],y[choose][valid])+F.binary_cross_entropy_with_logits(base_risk,dynamic[choose]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step()
            if (step+1)%200==0:
                losses.append(float(loss.detach()))
        after={str(s):metrics(head,targets[s]) for s in test_seeds}
        updated=head.state_dict()
        assert all(torch.equal(v.cpu(),state['model']['base.'+k]) for k,v in base.state_dict().items())
        assert any(not torch.equal(updated[k].cpu(),v) for k,v in head_state.items())
        assert all(int(v['step'])==STEPS for v in optimizer.state.values())
        file=a.out/f'head-{train_seed or "historical"}.pt'
        torch.save({'head':{k:v.detach().cpu() for k,v in updated.items()},'steps':STEPS,'training_seed':train_seed,
            'plan_sha256':sha256(a.out/'plan.json')},file)
        row={'train_new_seed':train_seed,'measured_other_seeds':test_seeds,'before':before,'after':after,
            'loss_every_200_steps':losses,'updates':STEPS,'head_sha256':sha256(file)}
        summaries.append(row)
        save_json(a.out/'progress.json',{'completed':summaries})
        print('earlier resource forecast fold',train_seed,after,flush=True)
    save_json(a.out/'verification.json',{'training_only':True,'actual_gradient_updates':sum(r['updates'] for r in summaries),
        'source_sha256':sha256(__file__),'frozen_Phi_unchanged':True,'runs':summaries,'native_full_games_in_this_fit':0})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('history','prior','data','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
