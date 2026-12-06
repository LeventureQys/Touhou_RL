"""Fit a paired, action-conditional native hit predictor on audited branches."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256

UPDATES=1000


class ActionHitRisk(nn.Module):
    def __init__(self, forecast):
        super().__init__()
        self.forecast=forecast
        self.register_buffer('mean',torch.zeros(29))
        self.register_buffer('scale',torch.ones(29))
        self.net=nn.Sequential(nn.Linear(29,24),nn.SiLU(),nn.Dropout(.10),nn.Linear(24,1))

    @torch.jit.export
    def context(self, x, prior, macro):
        fixed=macro>=0
        action=torch.where(fixed,macro,prior)
        first=(prior//4).unsqueeze(-1).unsqueeze(-1).expand_as(x[...,339:342].unsqueeze(-2))
        second=(action//4).unsqueeze(-1).unsqueeze(-1).expand_as(first)
        near=x[...,339:393].unflatten(-1,(18,3))
        far=x[...,522:576].unflatten(-1,(18,3))
        a=near.gather(-2,first).squeeze(-2)
        b=near.gather(-2,second).squeeze(-2)
        c=far.gather(-2,first).squeeze(-2)
        d=far.gather(-2,second).squeeze(-2)
        flags=torch.stack((fixed,action==prior,(action%2)>0,((action//2)%2)>0,action//36>0,x[...,3]<=0.),-1).to(x.dtype)
        anchor=self.forecast(x,prior).clamp(-16.,6.)
        return torch.cat((x[...,:8],a,b,c,d,flags,anchor),-1)

    def forward(self,x,prior,macro):
        f=((self.context(x,prior,macro)-self.mean)/self.scale).clamp(-6.,6.)
        return self.net(f).squeeze(-1)

    @torch.jit.export
    def relative_risk(self,x,prior,macro):
        alt=self.forward(x,prior,macro).sigmoid()
        base=self.forward(x,prior,torch.full_like(macro,-1)).sigmoid()
        return alt-base


def read(p):
    return json.loads(p.read_text())


def auc(scores, labels):
    if not labels.any() or labels.all():
        return None
    pair=scores[labels,None]-scores[~labels]
    return float((pair>0).mean()+.5*(pair==0).mean())


def counts(veto, hit, base_hit, delta):
    increases=hit & ~base_hit
    decreases=~hit & base_hit
    return {'measured_alternatives':len(hit),'vetoes':int(veto.sum()),'actual_induced_hits':int(increases.sum()),
        'induced_hits_vetoed':int((veto&increases).sum()),'actual_avoidances':int(decreases.sum()),
        'avoidances_vetoed':int((veto&decreases).sum()),'measured_terminal_rescues':int((delta==1).sum()),
        'measured_terminal_rescues_vetoed':int((veto&(delta==1)).sum()),
        'measured_terminal_regressions':int((delta==-1).sum()),
        'measured_terminal_regressions_vetoed':int((veto&(delta==-1)).sum())}


def fit(data,forecast,out):
    torch.set_num_threads(1)
    torch.manual_seed(1601)
    proof, source, cfg = read(data/'verification.json'),read(forecast/'verification.json'),read(forecast/'plan.json')
    archive,anchor=data/'action_risk.npz',forecast/'hit_forecast.ts'
    assert sha256(archive)==proof['data_sha256'] and sha256(anchor)==source['checkpoint_sha256']
    assert cfg['Phi_sha256']==sha256(REFERENCE)
    with np.load(archive,allow_pickle=False) as z:
        x,prior,arm,seed,index,hit,delta=[z[k] for k in ('features','reference','action','seed','origin_index','hit32','clear_delta')]
    assert len(x)==proof['actual_distinct_arms'] and set(seed.tolist()).isdisjoint(proof['protected_roots'])
    held=set(cfg['hazard_only_eval_roots'])|{int(r) for r in seed if 37000<=r<37112 and r%5==1}
    excluded=np.isin(seed,list(held))
    train=~excluded
    assert set(seed[excluded].tolist()).isdisjoint(cfg['train_roots'])
    base={(r,i):j for j,(r,i,a) in enumerate(zip(seed,index,arm)) if a==-1}
    refs=np.array([base[(r,i)] for r,i in zip(seed,index)])
    assert (seed[refs]==seed).all() and np.all(arm[refs]==-1)
    target=hit.astype(np.float32)
    diff=target-target[refs]
    base_pair=(arm>=0)&train&(diff!=0)
    assert train.any() and excluded.any() and base_pair.any() and (train&hit).any()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'measurement_sha256':sha256(archive),'measurement_proof_sha256':sha256(data/'verification.json'),
        'forecast_sha256':sha256(anchor),'source_sha256':sha256(__file__),'Phi_sha256':sha256(REFERENCE),
        'train_roots':sorted(set(seed[train].tolist())),'risk_only_holdout_roots':sorted(set(seed[excluded].tolist())),
        'protected_roots':proof['protected_roots'],'native_pair_ranking_weight':.4,'actual_updates_planned':UPDATES,
        'validation_thresholds':'90th,95th,99th percentiles of risk difference on action rows with no induced hit in training roots'})
    x,prior,arm_tensor,truth,pair_labels=map(torch.from_numpy,(x,prior,arm,target,diff))
    network=ActionHitRisk(torch.jit.load(str(anchor)).eval())
    with torch.no_grad():
        encoded=network.context(x,prior,arm_tensor)
        raw=encoded[train]
        network.mean.copy_(raw.mean(0))
        network.scale.copy_(raw.std(0).clamp_min(.04))
        z=((encoded-network.mean)/network.scale).clamp(-6.,6.)
    freq=Counter(seed[train].tolist())
    w=torch.tensor([1./freq[r] for r in seed[train].tolist()])
    w=w*torch.where(truth[train]>0.,3.,1.)
    opt=torch.optim.AdamW(network.net.parameters(),lr=.001,weight_decay=.015)
    losses=[]
    for step in range(1,UPDATES+1):
        opt.zero_grad(set_to_none=True)
        logits=network.net(z).squeeze(-1)
        ce=(nn.functional.binary_cross_entropy_with_logits(logits[train],truth[train],reduction='none')*w).sum()/w.sum()
        pair=nn.functional.softplus(-pair_labels[base_pair]*(logits[base_pair]-logits[refs[base_pair]])).mean()
        loss=ce+.4*pair
        loss.backward()
        opt.step()
        if step==1 or step%250==0:
            losses.append({'update':step,'weighted_hit_BCE':float(ce.detach()),'paired_ranking_loss':float(pair.detach())})
    network.eval()
    checkpoint,optimizer=out/'action_hit_risk.ts',out/'optimizer.pt'
    torch.jit.script(network).save(str(checkpoint))
    torch.save(opt.state_dict(),optimizer)
    state=torch.load(optimizer,weights_only=True)
    assert [int(s['step']) for s in state['state'].values()]==[UPDATES]*4
    saved=torch.jit.load(str(checkpoint)).eval()
    assert all(torch.equal(v,saved.state_dict()[k]) for k,v in network.state_dict().items())
    with torch.inference_mode():
        scores=saved(x,prior,arm_tensor).sigmoid().numpy()
        assert np.array_equal(scores,network(x,prior,arm_tensor).sigmoid().numpy())
        relative=saved.relative_risk(x,prior,arm_tensor).numpy()
        assert np.allclose(relative,scores-scores[refs],rtol=0.,atol=2e-6)
    isalt=arm>=0
    measured=excluded&isalt
    unchanged=train&isalt&(~hit|hit[refs])
    original_clearance=x.numpy()[np.arange(len(x)),339+3*(prior.numpy()//4)]
    alternative_clearance=x.numpy()[np.arange(len(x)),339+3*(np.maximum(0,arm)//4)]
    geometry=(original_clearance>0)&(alternative_clearance<0)&(arm%2==0)
    comparison={'geometry_veto':counts(geometry[measured],hit[measured],hit[refs[measured]],delta[measured])}
    for quantile in (.90,.95,.99):
        threshold=float(np.quantile(relative[unchanged],quantile))
        comparison[str(quantile)]={'threshold':threshold,**counts(relative[measured]>=threshold,
            hit[measured],hit[refs[measured]],delta[measured])}
    np.savez_compressed(out/'predictions.npz',seed=seed,index=index,action=arm,heldout=excluded,
        hit=hit,baseline_hit=hit[refs],relative_risk=relative,score=scores,clear_delta=delta)
    result={'checkpoint_sha256':sha256(checkpoint),'plan_sha256':sha256(out/'plan.json'),
        'actual_AdamW_updates':UPDATES,'metric_scope':'distinct native branches on risk-head-only heldout roots',
        'heldout_action_absolute_hit_AUC':auc(scores[measured],hit[measured]),
        'heldout_action_induction_AUC':auc(relative[measured],hit[measured]&~hit[refs[measured]]),
        'actual_training_arms':int(train.sum()),'actual_heldout_arms':int(excluded.sum()),'veto_readout':comparison,
        'loss_samples':losses,'full_campaign_policy_tested':False}
    save_json(out/'verification.json',result)
    print('paired action-hit fit verified',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','forecast','out'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    fit(a.data,a.forecast,a.out)
