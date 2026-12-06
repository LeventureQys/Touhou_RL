"""Estimate Phi's complete Normal loss risk from current stage-five observations."""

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
from tools.rl.v1572_stage5_timing_contrasts import baseline
from touhou_rl.training_arena.logic import sha256

UPDATES = 800
POINTS = 72


def read(path):
    return json.loads(path.read_text())


def source_rows(cohort, previous, survey):
    new, fit, older = [read(path) for path in (cohort / 'verification.json', previous / 'plan.json', survey / 'verification.json')]
    occupied = set(fit['heldout_roots']) | set(range(37500, 37532))
    assert len(new['rows']) == 32 and [r['seed'] for r in new['rows']] == list(range(37400, 37432))
    old = [{**r, 'audit': f".tmp_v1422_phi_cohort_audit_20261201/campaign-{r['seed']}/verification.json"}
        for r in older['rows'] if r['seed'] in fit['training_roots'] and 37000 <= r['seed'] < 37112]
    added = [{**r, 'audit': str(cohort / 'audit' / f"campaign-{r['seed']}" / 'verification.json'),
        'audit_sha256': r['all_action_audit_sha256']} for r in new['rows']]
    cases = sorted(old + added, key=lambda r: r['seed'])
    roots = {r['seed'] for r in cases}
    assert roots.isdisjoint(occupied) and len(roots) == len(cases)
    return cases


def sample(cases, out):
    x, y, roots, archive = [], [], [], []
    for row in cases:
        src, ep, d = baseline(row)
        eligible = np.flatnonzero((d['stage'] == 5) & (d['features'][:,8] > .5))
        assert len(eligible) >= POINTS and ep['normal_cleared'] == row['normal_cleared']
        chosen = eligible[np.linspace(0, len(eligible)-1, POINTS, dtype=int)]
        x.append(d['features'][chosen])
        y.extend([not row['normal_cleared']] * POINTS)
        roots.extend([row['seed']] * POINTS)
        archive.append({'seed': row['seed'], 'source': str(src), 'source_record_sha256': row['record_sha256'],
            'source_audit_sha256': row['audit_sha256'], 'sample_indices': chosen.tolist()})
    x, y, roots = np.concatenate(x), np.array(y), np.array(roots)
    file = out / 'baseline_return.npz'
    np.savez_compressed(file, features=x, lost=y, seed=roots)
    save_json(out / 'data_proof.json', {'numpy_sha256': sha256(file), 'roots': archive,
        'training_eligible_roots_only': True, 'label': 'real full Normal pass or failure by frozen Phi'})
    return x, y, roots


class BaselineRisk(nn.Module):
    def __init__(self, extra_context):
        super().__init__()
        self.register_buffer('keys', torch.tensor(list(range(2, 8)) + (list(range(13,16)) + list(range(394,522)) if extra_context else [])))
        self.register_buffer('mean', torch.zeros(len(self.keys)))
        self.register_buffer('scale', torch.ones(len(self.keys)))
        self.body = (nn.Sequential(nn.Linear(len(self.keys), 16), nn.Tanh(), nn.Linear(16, 1)) if extra_context
            else nn.Linear(len(self.keys), 1))

    def forward(self, x):
        z = ((x.index_select(-1, self.keys) - self.mean) / self.scale).clamp(-6., 6.)
        return self.body(z).squeeze(-1)


def auc(score, labels):
    dif = score[labels, None] - score[~labels]
    return {'auc': float((dif > 0).mean() + .5*(dif == 0).mean()), 'loss_samples': int(labels.sum()),
        'win_samples': int((~labels).sum())}


def fit(cohort, previous, survey, out):
    torch.set_num_threads(1)
    torch.manual_seed(1592)
    cases = source_rows(cohort, previous, survey)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    x, labels, roots = sample(cases, out)
    eval_roots = [r['seed'] for v in (False, True) for r in [a for a in cases if a['normal_cleared'] == v][3::4]]
    train = ~np.isin(roots, eval_roots)
    assert set(roots[train].tolist()).isdisjoint(eval_roots)
    save_json(out / 'plan.json', {'train_roots': sorted(set(roots[train].tolist())),
        'prognostic_only_holdout_roots': sorted(eval_roots), 'Phi_sha256': sha256(REFERENCE),
        'updates_per_model': UPDATES, 'root_balanced_rows': POINTS, 'source_sha256': sha256(__file__),
        'data_sha256': sha256(out / 'baseline_return.npz'),
        'role': 'measure baseline loss risk before interpreting an action intervention as a rescue'})
    tx, ty = torch.from_numpy(x), torch.from_numpy(labels).float()
    scores, final = {}, {}
    for role in ('resource_only', 'resource_and_phase'):
        model = BaselineRisk(role == 'resource_and_phase')
        with torch.no_grad():
            selected = tx[train].index_select(-1, model.keys)
            model.mean.copy_(selected.mean(0))
            model.scale.copy_(selected.std(0).clamp_min(.05))
        opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
        for _ in range(UPDATES):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(tx[train]), ty[train])
            loss.backward()
            opt.step()
        file = out / f'{role}.ts'
        torch.jit.script(model.eval()).save(str(file))
        state = out / f'{role}_optimizer.pt'
        torch.save(opt.state_dict(), state)
        steps = [int(s['step']) for s in torch.load(state, weights_only=True)['state'].values()]
        assert len(steps) == len(tuple(model.parameters())) and all(s == UPDATES for s in steps)
        with torch.inference_mode():
            saved = torch.jit.load(str(file)).eval()
            p = saved(tx).sigmoid().numpy()
            assert np.array_equal(p, model(tx).sigmoid().numpy())
        scores[role] = p
        eval_rows = p[~train].reshape(-1, POINTS)
        outcome = labels[~train].reshape(-1, POINTS)[:, 0]
        assert np.all(labels[~train].reshape(-1, POINTS) == outcome[:,None])
        final[role] = {'policy_sha256': sha256(file), 'actual_steps': steps, 'holdout_position_AUC': auc(p[~train], labels[~train]),
            'holdout_seed_mean_AUC': auc(eval_rows.mean(1), outcome), 'brier': float(np.square(p[~train] - labels[~train]).mean()),
            'alerts_by_seed': [{'seed': int(seed), 'loss': bool(y), 'mean_forecast': float(row.mean())}
                for seed, row, y in zip(sorted(eval_roots), eval_rows, outcome)]}
    np.savez_compressed(out / 'all_predictions.npz', seed=roots, heldout=~train, actual_loss=labels, **scores)
    report = {'actual_source_roots': len(cases), 'risk_head_gradient_roots': len(set(roots[train].tolist())),
        'risk_head_only_holdout_roots': len(eval_roots), 'actual_policy_changes': 0, 'results': final}
    save_json(out / 'verification.json', report)
    print('stage5 baseline complete return prediction verified', {k: {a:b for a,b in v.items() if a!='alerts_by_seed'} for k,v in final.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','previous','survey','out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    fit(a.cohort, a.previous, a.survey, a.out)
