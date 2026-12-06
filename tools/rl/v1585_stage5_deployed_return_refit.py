"""Refit the frozen reference intervention policy on its measured deployment states."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1575_stage5_terminal_policy_fit import ARMS, TerminalGate
from touhou_rl.training_arena.logic import sha256

STEPS = 600


def read(path):
    return json.loads(path.read_text())


def refit(previous, dataset, out):
    torch.set_num_threads(1)
    torch.manual_seed(1585)
    plan, base = (read(previous / name) for name in ('plan.json', 'verification.json'))
    proof = read(dataset / 'verification.json')
    old_file, new_file = previous / 'measured_terminal_returns.npz', dataset / 'measured_terminal_returns.npz'
    assert base['plan_sha256'] == sha256(previous / 'plan.json')
    assert proof['training_only'] and tuple(proof['action_order']) == ARMS
    assert sha256(old_file) == plan['dataset_sha256'] == proof['source_dataset_sha256']
    assert sha256(new_file) == proof['data_sha256'] and proof['added_measured_actions'] == 24
    checkpoint, training_state = previous / 'policy.ts', previous / 'last.pt'
    assert sha256(checkpoint) == base['checkpoint_sha256'] and sha256(training_state) == base['checkpoint_state_sha256']
    with np.load(new_file, allow_pickle=False) as data:
        x, returns, measured = (torch.from_numpy(data[k]) for k in ('features', 'delta', 'measured_mask'))
        seeds = data['seed'].tolist()
    exclusions = set(proof['heldout_roots'])
    assert set(seeds).isdisjoint(exclusions)
    assert set(plan['selection_roots_never_gradient']).issubset(exclusions)
    assert torch.equal(torch.isfinite(returns), measured) and int(measured.sum()) == proof['known_actions']
    state = torch.load(training_state, map_location='cpu', weights_only=False)
    actor = TerminalGate(len(x)).eval()
    weights = {k: v for k, v in state['model_state'].items() if k not in ('positive_support', 'valid_support')}
    missing, unexpected = actor.load_state_dict(weights, strict=False)
    assert set(missing) == {'positive_support', 'valid_support'} and not unexpected
    frozen = {k: v.clone() for k, v in weights.items() if not k.startswith('head.')}
    with torch.no_grad():
        prior = torch.stack([actor.reference(v[:522])[0] for v in x])
        encoded = actor.normalized(x, prior)
        for i in range(len(ARMS) - 1):
            positives = encoded[measured[:, i] & (returns[:, i] == 1)]
            actor.positive_support[i, :len(positives)] = positives
            actor.valid_support[i, :len(positives)] = True
    ready = torch.cat((torch.ones((len(x), 1), dtype=torch.bool), measured), dim=1)
    delta = torch.nan_to_num(returns)
    reward = (torch.where(delta < 0, 3 * delta, delta) - .08).masked_fill(~measured, 0.)
    values = torch.cat((torch.zeros((len(x), 1)), reward), dim=1)
    frequency = Counter(seeds)
    importance = torch.tensor([1. / frequency[seed] for seed in seeds])
    proposal_rows = [r['row'] for r in proof['added_proposals']]
    importance[proposal_rows] *= 2
    importance /= importance.sum()
    optimizer = torch.optim.Adam(actor.head.parameters(), lr=.0005, weight_decay=.001)
    optimizer.load_state_dict(state['optimizer_state'])
    for group in optimizer.param_groups:
        group['lr'] = .0005
    old_steps = [int(v['step']) for v in optimizer.state.values()]
    assert old_steps == base['Adam_steps']
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'training_roots': sorted(set(seeds)), 'training_origin_seeds': seeds,
        'selection_roots_never_gradient': plan['selection_roots_never_gradient'], 'heldout_roots': sorted(exclusions),
        'action_order': ARMS, 'Phi_sha256': sha256(REFERENCE), 'source_sha256': sha256(__file__),
        'initial_policy_sha256': sha256(checkpoint), 'data_sha256': sha256(new_file), 'dataset_proof_sha256': sha256(dataset / 'verification.json'),
        'actual_proposal_rows_upweighted': proposal_rows, 'new_steps': STEPS,
        'objective': 'masked exact observed terminal return; same decoder and gate; 3x penalty for regressions, 2x row weight on audited first proposals'})
    points = []
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        probabilities = actor.head(encoded).masked_fill(~ready, -float('inf')).softmax(-1)
        assert not probabilities[~ready].any()
        objective = ((probabilities * values).sum(-1) * importance).sum()
        (-objective).backward()
        optimizer.step()
        if step == 1 or step % 150 == 0:
            points.append({'new_update': step, 'expected_penalized_observed_return': float(objective.detach())})
    assert all(torch.equal(v, actor.state_dict()[k]) for k, v in frozen.items())
    last, exported = out / 'last.pt', out / 'policy.ts'
    torch.save({'model_state': actor.state_dict(), 'optimizer_state': optimizer.state_dict()}, last)
    torch.jit.script(actor).save(str(exported))
    saved = torch.load(last, map_location='cpu', weights_only=False)
    compiled = torch.jit.load(str(exported)).eval()
    steps = [int(v['step']) for v in saved['optimizer_state']['state'].values()]
    assert steps == [step + STEPS for step in old_steps]
    assert all(torch.equal(v, saved['model_state'][k]) for k, v in compiled.state_dict().items())
    picked = torch.tensor(proposal_rows)
    prev = torch.tensor([r['first_proposal']['previous_action'] for r in proof['added_proposals']])
    with torch.inference_mode():
        choices = compiled.decide(x[picked], prior[picked], prev)[2]
        assert torch.equal(choices, actor.decide(x[picked], prior[picked], prev)[2])
        measured_returns = returns[picked, (choices - 1).clamp_min(0)]
    result = {'actual_new_updates': STEPS, 'initial_Adam_steps': old_steps, 'Adam_steps': steps,
        'checkpoint_sha256': sha256(exported), 'checkpoint_state_sha256': sha256(last), 'plan_sha256': sha256(out / 'plan.json'),
        'observed_actions': int(measured.sum()), 'unobserved_actions_excluded': int((~measured).sum()),
        'measured_first_origins': len(picked), 'first_origins_chose_known_rescue': int(((choices > 0) & (measured_returns == 1)).sum()),
        'first_origins_chose_known_harm': int(((choices > 0) & (measured_returns == -1)).sum()),
        'first_origins_chose_unmeasured': int(((choices > 0) & ~torch.isfinite(measured_returns)).sum()),
        'reference_and_scale_frozen': True, 'samples': points, 'new_PPO_updates': 0}
    save_json(out / 'verification.json', result)
    print('stage5 measured first-proposal refit verified', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'dataset', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    refit(args.previous, args.dataset, args.out)
