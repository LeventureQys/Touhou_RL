"""Make only the intervention margin depend on the frozen baseline-loss forecast."""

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
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256


class RiskMargin(nn.Module):
    def __init__(self, base, risk):
        super().__init__()
        self.base = base
        self.risk = risk
        self.reference = base.reference

    @torch.jit.export
    def decide(self, obs, prior, previous):
        scores, support, choice = self.base.decide(obs, prior, previous)
        gain = scores.gather(-1, choice.unsqueeze(-1)).squeeze(-1) - scores[..., 0]
        requirement = 1.5 * (2. - self.risk(obs).sigmoid())
        return scores, support, torch.where(gain >= requirement, choice, torch.zeros_like(choice))

    def forward(self, obs, previous):
        return self.decide(obs, self.reference(obs[..., :522])[0], previous)


def read(path):
    return json.loads(path.read_text())


def export(previous, risk, targets, out):
    torch.set_num_threads(1)
    args = read(previous / 'plan.json')
    actual = read(previous / 'verification.json')
    risk_plan = read(risk / 'plan.json')
    risk_proof = read(risk / 'verification.json')
    info = read(targets / 'verification.json')
    f, risk_f, data = previous / 'policy.ts', risk / 'resource_and_phase.ts', targets / 'measured_terminal_returns.npz'
    assert sha256(f) == actual['checkpoint_sha256'] and sha256(previous / 'plan.json') == actual['plan_sha256']
    assert info['training_only'] and sha256(data) == info['data_sha256']
    assert sha256(risk_f) == risk_proof['results']['resource_and_phase']['policy_sha256']
    roots = sorted(set(args['training_roots'] + risk_plan['train_roots']))
    excluded = sorted(set(args['heldout_roots'] + list(range(37500,37532))))
    assert set(roots).isdisjoint(excluded) and set(args['selection_roots_never_gradient']).issubset(excluded)
    assert risk_plan['Phi_sha256'] == args['Phi_sha256'] == sha256(REFERENCE)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'training_roots': roots, 'heldout_roots': excluded,
        'selection_roots_never_gradient': args['selection_roots_never_gradient'], 'action_order': args['action_order'],
        'Phi_sha256': args['Phi_sha256'], 'source_sha256': sha256(__file__),
        'base_policy_sha256': sha256(f), 'baseline_loss_head_sha256': sha256(risk_f),
        'baseline_loss_plan_sha256': sha256(risk / 'plan.json'), 'observed_data_sha256': sha256(data),
        'one_change': 'existing score margin rises from 1.5 to 1.5 * (2 - frozen baseline loss score)',
        'fresh_validation_used_for_decisions': False, 'new_gradient_updates': 0})
    modules = [torch.jit.load(str(p)).eval() for p in (f, risk_f)]
    model = RiskMargin(*modules).eval()
    checkpoint = out / 'policy.ts'
    torch.jit.script(model).save(str(checkpoint))
    saved = torch.jit.load(str(checkpoint)).eval()
    assert all(torch.equal(v, saved.base.state_dict()[k]) for k, v in modules[0].state_dict().items())
    assert all(torch.equal(v, saved.risk.state_dict()[k]) for k, v in modules[1].state_dict().items())
    with np.load(data, allow_pickle=False) as orig:
        x, delta = [torch.from_numpy(orig[k]) for k in ('features', 'delta')]
    prev = torch.full((len(x),), 2, dtype=torch.long)
    for row in info['added_proposals']:
        prev[row['row']] = row['first_proposal']['previous_action']
    with torch.inference_mode():
        scores, dist, original = modules[0](x, prev)
        s, d, current = saved(x, prev)
        assert torch.equal(dist, d) and torch.equal(scores, s)
        assert ((current == original) | (current == 0)).all()
        assert all(torch.equal(a,b) for a,b in zip(saved(x,prev),model(x,prev)))
    decisions = []
    outcomes = delta.gather(1, (original - 1).clamp_min(0)[:, None]).flatten()
    for name, y in (('original',original),('risk_margin',current)):
        decisions.append({'variant':name,'recorded_interventions':int((y>0).sum()),
            'known_rescues':int(((y>0) & (outcomes==1)).sum()),
            'known_harms':int(((y>0) & (outcomes==-1)).sum()),
            'unmeasured_chosen_arms':int(((y>0) & ~torch.isfinite(outcomes)).sum())})
    result = {'checkpoint_sha256': sha256(checkpoint), 'plan_sha256': sha256(out / 'plan.json'),
        'only_margin_changed': True, 'new_gradient_updates': 0, 'target_diagnostics': decisions}
    save_json(out / 'verification.json', result)
    print('stage5 risk-adaptive margin exported', result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'risk', 'targets', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    a = p.parse_args()
    export(a.previous, a.risk, a.targets, a.out)
