"""Use a measured terminal outcome head inside the frozen stage-five scope."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import RECIPE, REFERENCE
from tools.rl.v1565_stage5_mixed_action_evaluation import physical_choice
from tools.rl.v1575_stage5_terminal_policy_fit import ARMS
from touhou_rl.training_arena.logic import sha256


class MeasuredTerminalRerank(nn.Module):
    def __init__(self, base, outcome):
        super().__init__()
        self.base = base
        self.outcome = outcome
        self.reference = base.reference
        self.aim = float(RECIPE.aim)
        self.register_buffer('movement', torch.arange(18))

    @torch.jit.export
    def physical_alternatives(self, obs, ref):
        features = obs[...,339:393].unflatten(-1,(18,3))
        utility = features[...,0]*16 - self.aim*features[...,1]*448 - .12*features[...,2]
        current = (ref//4).unsqueeze(-1)
        focus = ref//36
        other = (self.movement//9 == focus.unsqueeze(-1)) & (self.movement != current)
        geometry = utility.masked_fill(~other,-float('inf')).argmax(-1)
        switch = ref%4
        return torch.stack(((focus*9+1)*4+switch,(focus*9+7)*4+switch,ref,ref|1,geometry*4+switch),-1)

    @torch.jit.export
    def decide(self, obs, prior, previous):
        _, distance, base_choice = self.base.decide(obs,prior,previous)
        ref = prior.argmax(-1)
        choices = self.physical_alternatives(obs,ref)
        vectors = obs.unsqueeze(-2) + torch.zeros_like(choices).unsqueeze(-1).to(obs.dtype)
        candidate = self.outcome(vectors,ref.unsqueeze(-1).expand_as(choices),choices).softmax(-1)
        net_gain = candidate[...,2]-3*candidate[...,0]
        first = base_choice>0
        bomb = first & (obs[...,3]>0.) & (obs[...,393]==0.) & (ref%2==0) & (previous%2==0)
        scope = torch.stack((first,first,first,bomb,first),-1)
        allowed = scope & (distance<=.075) & (net_gain>0.)
        best = net_gain.masked_fill(~allowed,-float('inf')).argmax(-1)+1
        selected = torch.where(allowed.any(-1),best,torch.zeros_like(best))
        return torch.cat((torch.zeros_like(net_gain[...,:1]),net_gain),-1),distance,selected

    def forward(self, obs, previous):
        return self.decide(obs,self.reference(obs[...,:522])[0],previous)


def read(p):
    return json.loads(p.read_text())


def export(refit, fit, upper_risk, forecast, dataset, out):
    torch.set_num_threads(1)
    old_plan, prior, outcome_proof, outcome_plan, depth, anchor, measured = [read(p) for p in (
        refit/'plan.json',refit/'verification.json',fit/'verification.json',fit/'plan.json',
        upper_risk/'plan.json',forecast/'plan.json',dataset/'verification.json')]
    previous, head = refit/'policy.ts',fit/'added_action_risk.ts'
    archive = dataset/'action_risk.npz'
    assert sha256(previous)==prior['checkpoint_sha256'] and sha256(head)==outcome_proof['result']['added_action_risk']['checkpoint_sha256']
    assert sha256(archive)==outcome_plan['inputs_sha256']==measured['data_sha256']
    roots = sorted(set(old_plan['training_roots']+outcome_plan['gradient_roots']+depth['train_roots']+anchor['train_roots']))
    exclusions = sorted(set(old_plan['heldout_roots']+measured['protected_roots']))
    assert set(roots).isdisjoint(exclusions) and set(old_plan['selection_roots_never_gradient']).issubset(exclusions)
    base = torch.jit.load(str(previous)).eval()
    model = MeasuredTerminalRerank(base,torch.jit.load(str(head)).eval()).eval()
    with np.load(archive,allow_pickle=False) as z:
        x,ref,prev = map(torch.from_numpy,(z['features'],z['reference'],z['previous']))
    actual = np.asarray([[physical_choice(i,int(a),f.numpy()) for i in range(1,len(ARMS))] for f,a in zip(x,ref)])
    with torch.inference_mode():
        assert np.array_equal(model.physical_alternatives(x,ref).numpy(),actual)
        logits = torch.stack([base.reference(v[:522])[0] for v in x])
        assert torch.equal(logits.argmax(-1),ref)
        _,_,coarse = base.decide(x,logits,prev)
        _,_,chosen = model.decide(x,logits,prev)
        assert not ((coarse==0) & (chosen>0)).any()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_roots':roots,'heldout_roots':exclusions,
        'selection_roots_never_gradient':old_plan['selection_roots_never_gradient'],
        'Phi_sha256':sha256(REFERENCE),'action_order':ARMS,'source_sha256':sha256(__file__),
        'base_policy_sha256':sha256(previous),'terminal_head_sha256':sha256(head),
        'support_radius':.075,'legal_age_unchanged':True,
        'scope':'only when the existing actor would propose; predicted full-outcome gain chooses or defers supported actions',
        'new_gradient_updates':0})
    target=out/'policy.ts'
    torch.jit.script(model).save(str(target))
    loaded=torch.jit.load(str(target)).eval()
    with torch.inference_mode():
        assert all(torch.equal(a,b) for a,b in zip(loaded.decide(x,logits,prev),model.decide(x,logits,prev)))
        assert np.array_equal(loaded.physical_alternatives(x,ref).numpy(),actual)
    result={'checkpoint_sha256':sha256(target),'plan_sha256':sha256(out/'plan.json'),
        'choices_checked_against_native_decoder':int(x.shape[0])*5,
        'old_proposals_on_measured_rows':int((coarse>0).sum()),'new_proposals_on_measured_rows':int((chosen>0).sum()),
        'changed_choice_on_measured_rows':int(((chosen>0)&(chosen!=coarse)).sum()),'new_gradient_updates':0}
    save_json(out/'verification.json',result)
    print('measured terminal re-rank exported',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('refit','fit','upper-risk','forecast','dataset','out'):
        p.add_argument('--'+key,required=True,type=Path)
    a=p.parse_args()
    export(a.refit,a.fit,a.upper_risk,a.forecast,a.dataset,a.out)
