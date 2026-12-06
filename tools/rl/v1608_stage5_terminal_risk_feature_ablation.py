"""Compare terminal-outcome models with and without predicted action risk."""

import argparse
from collections import Counter, defaultdict
import copy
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
from touhou_rl.training_arena.logic import sha256

STEPS = 700


class TerminalOutcome(nn.Module):
    def __init__(self, risk, use_risk):
        super().__init__()
        self.risk = risk
        self.use_risk = use_risk
        self.register_buffer('mean', torch.zeros(30))
        self.register_buffer('scale', torch.ones(30))
        self.net = nn.Sequential(nn.Linear(30, 24), nn.SiLU(), nn.Dropout(.12), nn.Linear(24, 3))

    @torch.jit.export
    def context(self, x, baseline, action):
        common = self.risk.context(x, baseline, action)
        difficulty_delta = self.risk.relative_risk(x, baseline, action)
        if not self.use_risk:
            difficulty_delta = torch.zeros_like(difficulty_delta)
        return torch.cat((common, difficulty_delta.unsqueeze(-1)), -1)

    def forward(self, x, baseline, action):
        encoded = ((self.context(x, baseline, action) - self.mean) / self.scale).clamp(-6., 6.)
        return self.net(encoded)


def read(p):
    return json.loads(p.read_text())


def decisions(score, truth, groups):
    choices = []
    for ids in groups.values():
        i = max(ids, key=lambda j: score[j])
        choices.append(int(truth[i]) if score[i] > 0 else 0)
    return {'measured_origins': len(choices), 'actual_measured_rescues': choices.count(1),
        'actual_measured_regressions': choices.count(-1), 'actual_measured_net_clears': sum(choices)}


def fit(dataset, risk, out):
    torch.set_num_threads(1)
    torch.manual_seed(1608)
    archive, checkpoint = dataset/'action_risk.npz', risk/'action_hit_risk.ts'
    joined, risk_proof, risk_plan = (read(p) for p in (dataset/'verification.json',risk/'verification.json',risk/'plan.json'))
    assert joined['training_only'] and sha256(archive)==joined['data_sha256']
    assert sha256(checkpoint)==risk_proof['checkpoint_sha256'] and sha256(risk/'plan.json')==risk_proof['plan_sha256']
    with np.load(archive, allow_pickle=False) as z:
        has = np.isfinite(z['clear_delta']) & (z['action']>=0)
        x, seed, index, original, action, observed = [z[k][has] for k in ('features','seed','origin_index','reference','action','clear_delta')]
    assert len(observed)==joined['terminal_labels_for_alternatives'] and np.isin(observed,[-1.,0.,1.]).all()
    exclude = np.isin(seed,risk_plan['risk_only_holdout_roots'])
    train = ~exclude
    assert exclude.any() and train.any()
    assert set(seed.tolist()).isdisjoint(joined['protected_roots'])
    assert set(seed[train].tolist()).isdisjoint(risk_plan['risk_only_holdout_roots'])
    groups = defaultdict(list)
    for j in np.flatnonzero(exclude):
        groups[int(seed[j]),int(index[j])].append(j)
    x, original, action, labels = map(torch.from_numpy,(x,original,action,(observed+1).astype(np.int64)))
    allowed_seed = Counter(seed[train].tolist())
    w = torch.tensor([1./allowed_seed[r] for r in seed[train].tolist()])
    risk_model = torch.jit.load(str(checkpoint)).eval()
    start = copy.deepcopy(TerminalOutcome(risk_model, False).net.state_dict())
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/Path(__file__).name)
    save_json(out/'plan.json',{'inputs_sha256':sha256(archive),'input_proof_sha256':sha256(dataset/'verification.json'),
        'risk_model_sha256':sha256(checkpoint),'source_sha256':sha256(__file__),'actual_labels':int(has.sum()),
        'gradient_roots':sorted(set(seed[train].tolist())),'terminal_only_holdout_roots':sorted(set(seed[exclude].tolist())),
        'protected_roots':joined['protected_roots'],'updates_each':STEPS,'head_targets':'true full-clear delta, unknown omitted',
        'deployment_scope':'offline comparison on observed alternatives only'})
    outcomes={}
    for name,use_risk in (('geometry_context',False),('added_action_risk',True)):
        torch.manual_seed(1608)
        model=TerminalOutcome(risk_model,use_risk)
        model.net.load_state_dict(start)
        with torch.no_grad():
            x_context=model.context(x,original,action)
            model.mean.copy_(x_context[train].mean(0))
            model.scale.copy_(x_context[train].std(0).clamp_min(.05))
            z=((x_context-model.mean)/model.scale).clamp(-6.,6.)
        opt=torch.optim.AdamW(model.net.parameters(), lr=.002, weight_decay=.03)
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True)
            ce=nn.functional.cross_entropy(model.net(z[train]),labels[train],reduction='none')
            (ce*w).sum().div(w.sum()).backward()
            opt.step()
        ck,optim=out/f'{name}.ts',out/f'{name}_optimizer.pt'
        torch.jit.script(model.eval()).save(str(ck))
        torch.save(opt.state_dict(),optim)
        state=torch.load(optim,weights_only=True)
        steps=[int(item['step']) for item in state['state'].values()]
        assert steps==[STEPS]*4
        loaded=torch.jit.load(str(ck)).eval()
        assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items())
        with torch.inference_mode():
            logits=loaded(x,original,action)
            assert torch.equal(logits,model(x,original,action))
            pred=logits.softmax(-1)
        score=(pred[:,2]-3*pred[:,0]).numpy()
        outcomes[name]={'checkpoint_sha256':sha256(ck),'AdamW_steps':steps,
            'holdout_actual_three_class_accuracy':float((pred[exclude].argmax(-1)==labels[exclude]).float().mean()),
            'holdout_actual_CE':float(nn.functional.cross_entropy(logits[exclude],labels[exclude])),
            'holdout_measured_arms':int(exclude.sum()),'holdout_choices':decisions(score,observed,groups)}
    report={'new_optimizer_updates':2*STEPS,'tested_full_campaign_policy':False,'result':outcomes}
    save_json(out/'verification.json',report)
    print('terminal risk feature ablation verified',report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','risk','out'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    fit(a.dataset,a.risk,a.out)
