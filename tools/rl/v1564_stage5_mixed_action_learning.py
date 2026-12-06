"""Learn a one-use stage-five policy from measured, partially observed action outcomes."""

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
from tools.rl.v1533_diverse_gate import WestGate
from tools.rl.v1563_stage5_mixed_action_targets import ARMS
from touhou_rl.training_arena.logic import sha256

UPDATES = 2500


class MixedGate(WestGate):
    include_static: bool

    def __init__(self):
        super().__init__(use_phase=True)
        self.include_static = True
        self.head = nn.Sequential(nn.Linear(211, 24), nn.Tanh(), nn.Linear(24, 12))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('positive_support', torch.zeros(4, 1, 211))
        self.register_buffer('valid_support', torch.zeros(4, 1, dtype=torch.bool))

    @torch.jit.export
    def decide(self, obs, prior, previous):
        normal = self.normalized(obs, prior)
        probs = self.head(normal).unflatten(-1, (4, 3)).softmax(-1)
        d2 = (normal[..., None, None, :] - self.positive_support).square().mean(-1)
        d2 = d2.masked_fill(~self.valid_support, float('inf')).amin(-1)
        eligible = (obs[..., 165] > .5) & (obs[..., 8] > .5)
        # Both static arms were measured in this same resource/cooldown scope.
        can_bomb = (obs[..., 3] > 0.) & (obs[..., 393] == 0.)
        can_bomb = can_bomb & ((prior.argmax(-1) % 2) == 0) & ((previous % 2) == 0)
        static = eligible & can_bomb
        if not self.include_static:
            static = torch.zeros_like(eligible)
        available = torch.stack((eligible, eligible, static, static), -1)
        accept = available & (probs[..., 2] >= .75) & (probs[..., 0] <= .1) & (d2 <= .075)
        utility = (probs[..., 2] - 2. * probs[..., 0]).masked_fill(~accept, -float('inf'))
        best = utility.argmax(-1)
        return probs, d2, torch.where(accept.any(-1), best + 1, torch.zeros_like(best))

    def forward(self, obs, previous):
        prior = self.reference(obs[..., :522])[0]
        return self.decide(obs, prior, previous)


def train(dataset, direction, out, resume_export=None):
    torch.manual_seed(1564)
    torch.set_num_threads(1)
    proof = json.loads((dataset / 'verification.json').read_text())
    split = json.loads((direction / 'plan.json').read_text())
    archive = dataset / 'masked_action_targets.npz'
    assert proof['data_sha256'] == sha256(archive) and proof['action_order'] == list(ARMS)
    with np.load(archive, allow_pickle=False) as z:
        x = torch.from_numpy(z['features'])
        target, measured = torch.from_numpy(z['clear_delta']), torch.from_numpy(z['measured_mask'])
        roots = z['seed'].tolist()
    assert x.shape == (56, 576) and measured.shape == target.shape == (56, 4)
    assert torch.equal(measured, torch.isfinite(target)) and int(measured.sum()) == 112
    assert set(roots).isdisjoint(proof['excluded_all_heldout_roots'])
    assert set(roots).isdisjoint(split['selection_roots_never_gradient'] + split['fresh_validation_roots'])
    assert all(37000 <= seed < 37112 for seed in roots)
    measured_labels = target[measured].long() + 1
    measured_pairs = measured[:, 2] & measured[:, 3]
    true_difference = target[measured_pairs, 3] - target[measured_pairs, 2]
    assert int(measured_pairs.sum()) == 16 and torch.isfinite(true_difference).all()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    plan = {'training_roots': sorted(set(roots)), 'training_origin_seeds': roots,
        'selection_roots_never_gradient': split['selection_roots_never_gradient'],
        'excluded_all_heldout_roots': proof['excluded_all_heldout_roots'],
        'data_sha256': sha256(archive), 'data_proof_sha256': sha256(dataset / 'verification.json'),
        'seed': 1564, 'optimizer_updates_planned': UPDATES, 'reference_sha256': sha256(REFERENCE),
        'masked_loss': '112 measured actions only, 1/count weight per arm, class weights harm4 unchanged1 rescue1',
        'paired_auxiliary': '0.5 Huber on 16 measured Bomb-minus-hold terminal differences',
        'decoder': '0 Phi, 1 north8, 2 west8, 3 hold8, 4 bomb8; one choice in stage5 PS0',
        'static_scope': 'original Bomb off, previous Bomb off, stock>0, cooldown0',
        'export_ablation': 'same learned tensors, static arms enabled versus disabled', 'source_sha256': sha256(__file__)}
    if resume_export is not None:
        prior_plan = json.loads((resume_export / 'plan.json').read_text())
        assert prior_plan['data_sha256'] == plan['data_sha256'] and prior_plan['training_origin_seeds'] == roots
        assert prior_plan['source_sha256'] == sha256(resume_export / Path(__file__).name)
        plan['export_recovery'] = {'source': str(resume_export), 'source_plan_sha256': sha256(resume_export / 'plan.json'),
            'source_last_pt_sha256': sha256(resume_export / 'last.pt'), 'new_optimizer_updates': 0}
    save_json(out / 'plan.json', plan)
    model = MixedGate().eval()
    fixed_reference = {k: v.clone() for k, v in model.reference.state_dict().items()}
    with torch.no_grad():
        priors = torch.stack([model.reference(row[:522])[0] for row in x])
        raw = model.context(x, priors)
        model.mean.copy_(raw.mean(0))
        model.scale.copy_(raw.std(0).clamp_min(.05))
        encoded = model.normalized(x, priors)
        model.positive_support = encoded.new_zeros((4, len(x), 211))
        model.valid_support = torch.zeros((4, len(x)), dtype=torch.bool)
        for i in range(4):
            positives = encoded[measured[:, i] & (target[:, i] == 1)]
            model.positive_support[i, :len(positives)] = positives
            model.valid_support[i, :len(positives)] = True
    assert model.valid_support.sum(1).tolist() == [7, 8, 1, 3]
    class_weights = torch.tensor([4., 1., 1.])
    weights = ((1. / measured.sum(0).float()).expand_as(target))[measured] * class_weights[measured_labels]
    points = []
    last = out / 'last.pt'
    if resume_export is None:
        optimizer = torch.optim.Adam(model.head.parameters(), lr=.001, weight_decay=.001)
        for i in range(1, UPDATES + 1):
            optimizer.zero_grad(set_to_none=True)
            logits = model.head(encoded).unflatten(-1, (4, 3))
            ce = nn.functional.cross_entropy(logits[measured], measured_labels, reduction='none')
            empirical = (ce * weights).sum() / weights.sum()
            probs = logits[measured_pairs].softmax(-1)
            expected = probs[..., 2] - probs[..., 0]
            paired = nn.functional.smooth_l1_loss(expected[:, 3] - expected[:, 2], true_difference, beta=.5)
            loss = empirical + .5 * paired
            loss.backward()
            optimizer.step()
            if i % 500 == 0:
                points.append({'step': i, 'measured_outcome_CE': float(empirical.detach()), 'actual_Bomb_pair_Huber': float(paired.detach())})
        torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict()}, last)
    else:
        shutil.copy2(resume_export / 'last.pt', last)
        assert sha256(last) == plan['export_recovery']['source_last_pt_sha256']
    saved = torch.load(last, map_location='cpu', weights_only=False)
    assert all(torch.equal(v, saved['model_state'][k]) for k, v in model.state_dict().items() if not k.startswith('head.'))
    model.load_state_dict(saved['model_state'])
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in fixed_reference.items())
    steps = [int(v['step']) for v in saved['optimizer_state']['state'].values()]
    assert steps == [UPDATES] * 4
    evaluation = {}
    for name, enabled in (('mixed', True), ('motion_mask', False)):
        model.include_static = enabled
        folder = out / name
        folder.mkdir()
        policy = folder / 'policy.ts'
        torch.jit.script(model).save(str(policy))
        loaded = torch.jit.load(str(policy)).eval()
        assert loaded.include_static == enabled
        assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in saved['model_state'].items())
        previous = torch.full((len(x),), 2, dtype=torch.int64)
        with torch.inference_mode():
            for obs, prior, before in zip(x, priors, previous):
                assert all(torch.equal(a, b) for a, b in zip(model.decide(obs, prior, before), loaded.decide(obs, prior, before)))
            chosen = loaded.decide(x, priors, previous)[2]
            quality = target.gather(1, (chosen - 1).clamp_min(0)[:, None]).flatten()
        evaluation[name] = {'checkpoint_sha256': sha256(policy), 'static_enabled': enabled,
            'known_origin_choices': int(((chosen > 0) & torch.isfinite(quality)).sum()),
            'unknown_origin_choices': int(((chosen > 0) & ~torch.isfinite(quality)).sum()),
            'observed_origin_positive_choices': int(((chosen > 0) & (quality == 1)).sum()),
            'observed_origin_negative_choices': int(((chosen > 0) & (quality == -1)).sum()),
            'actual_origin_actions': chosen.tolist()}
    save_json(out / 'verification.json', {'data_sha256': sha256(archive), 'plan_sha256': sha256(out / 'plan.json'),
        'shared_actual_supervised_updates': UPDATES, 'all_Adam_steps': steps, 'equivalent_exported_model_weights': True,
        'training_state_sha256': sha256(last), 'reference_all_tensors_frozen': True,
        'number_outcomes_used': 112, 'unknown_outcomes_excluded': 112, 'real_pair_differences': len(true_difference),
        'loss_samples': points, 'measured_origin_diagnostics': evaluation, 'recovery_new_optimizer_updates': 0 if resume_export else None,
        'new_PPO_updates': 0, 'goal_complete': False})
    print('stage-five measured mixed-action fit', {k: {a: b for a, b in v.items() if a != 'actual_origin_actions'} for k, v in evaluation.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'direction', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--resume-export', type=Path)
    args = parser.parse_args()
    train(args.dataset, args.direction, args.out, args.resume_export)
