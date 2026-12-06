"""Fit direction outcomes with first-proposal experience and test a nearby-harm veto."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1550_stage5_direction_contrasts import ARMS
from tools.rl.v1551_stage5_direction_learning import Stage5Gate, UPDATES, fit_arm
from touhou_rl.training_arena.logic import sha256


class MeasuredRiskGate(Stage5Gate):
    # Search the same outcome model, with an optional check against observed
    # regressions for each direction. Neutral or unlabeled rows never veto.
    veto: bool

    def __init__(self):
        super().__init__()
        self.veto = True
        self.register_buffer('harm_support', torch.zeros(2, 1, 211))
        self.register_buffer('valid_harm', torch.zeros(2, 1, dtype=torch.bool))

    @torch.jit.export
    def predict(self, features, prior):
        x = self.normalized(features, prior)
        probabilities = self.head(x).unflatten(-1, (2, 3)).softmax(-1)
        distance = (x[..., None, None, :] - self.positive_support).square().mean(-1)
        distance = distance.masked_fill(~self.valid_support, float('inf')).amin(-1)
        eligible = ((features[..., 165] > .5) & (features[..., 8] > .5)).unsqueeze(-1)
        take = eligible & (probabilities[..., 2] >= .75) & (probabilities[..., 0] <= .1) & (distance <= .075)
        if self.veto:
            h = (x[..., None, None, :] - self.harm_support).square().mean(-1)
            harm_distance = h.masked_fill(~self.valid_harm, float('inf')).amin(-1)
            take = take & (distance + .005 < harm_distance)
        score = (probabilities[..., 2] - 2. * probabilities[..., 0]).masked_fill(~take, -float('inf'))
        best = score.argmax(-1)
        return probabilities, distance, torch.where(take.any(-1), best + 1, torch.zeros_like(best))


def plan(previous, branch, out):
    original = json.loads((previous / 'plan.json').read_text())
    collected = json.loads((branch / 'plan.json').read_text())
    old = original['gradient_roots']
    new = [r['seed'] for r in collected['cases']]
    assert len(old) == 24 and len(new) == 16 and len(set(old + new)) == 40
    assert set(old + new).isdisjoint(original['selection_roots_never_gradient'] + original['fresh_validation_roots'])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'gradient_roots': old + new, 'prior_roots': old, 'first_proposal_roots': new,
        'selection_roots_never_gradient': original['selection_roots_never_gradient'],
        'fresh_validation_roots': original['fresh_validation_roots'], 'old_training_sha256': sha256(previous / 'verification.json'),
        'new_branch_plan_sha256': sha256(branch / 'plan.json'), 'source_sha256': sha256(__file__),
        'models': ['onpolicy', 'near_harm_veto'], 'actual_shared_updates_planned': UPDATES,
        'objective': 'same paired terminal CE, 40 actual origins, raw outcome classes and no additional reward shaping',
        'matched_compare': 'same trained parameters, identical online gate; second model rejects a direction if a measured harm is closer than its closest rescue plus a prespecified margin',
        'harm_distance_margin': .005, 'observed_neutral_and_unlabeled_do_not_veto': True,
        'protected_fresh_37200_37231_never_read_for_training_or_candidate_choice': True})


def measured(previous, branch, p):
    expected = json.loads((previous / 'verification.json').read_text())
    assert sha256(previous / 'verification.json') == p['old_training_sha256']
    prior = previous / 'measured_pairs.npz'
    assert sha256(prior) == expected['data_sha256']
    with np.load(prior, allow_pickle=False) as data:
        assert data['seed'].tolist() == p['prior_roots']
        x, y = list(data['features']), list(data['delta'])
    b = json.loads((branch / 'verification.json').read_text())
    assert b['plan_sha256'] == sha256(branch / 'plan.json') == p['new_branch_plan_sha256']
    assert b['new_native_branches'] == 32 and b['all_changed_endings_replayed']
    cases = {(r['seed'], r['arm']): r for r in b['checks']}
    assert len(cases) == 32
    for seed in p['first_proposal_roots']:
        pair = [cases[seed, arm] for arm in ARMS]
        assert pair[0]['origin_state'] == pair[1]['origin_state'] and pair[0]['origin_native'] == pair[1]['origin_native']
        vectors, outcome = [], []
        for r in pair:
            folder = Path(r['source'])
            assert r['episode_sha256'] == sha256(folder / 'episode.json') and r['all_NN_actions_masks_memory_rewards_equal']
            assert r['origin_state']['stage'] == 5 and r['origin_state']['player_state'] == 0
            ep = json.loads((folder / 'episode.json').read_text())
            assert sha256(folder / 'trajectory.npz') == ep['trajectory_sha256']
            with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
                vectors.append(data['features'][0])
            outcome.append(int(r['normal_cleared']) - int(r['original_clear']))
        assert np.array_equal(*vectors)
        x.append(vectors[0])
        y.append(outcome)
    return np.stack(x), np.array(y, np.int64)


def alias_groups(encoding, seeds, delta):
    unique, inverse = np.unique(encoding, axis=0, return_inverse=True)
    aliases = []
    for k, row in enumerate(unique):
        at = np.flatnonzero(inverse == k)
        if len(at) < 2:
            continue
        aliases.append({'seeds': [seeds[i] for i in at], 'direction_deltas': delta[at].tolist(),
            'contradictory_delta': bool((delta[at] != delta[at[0]]).any())})
    return aliases


def train(previous, branch, out):
    torch.manual_seed(1551)
    p = json.loads((out / 'plan.json').read_text())
    assert p['source_sha256'] == sha256(__file__)
    features, delta = measured(previous, branch, p)
    store = out / 'measured_pairs.npz'
    np.savez_compressed(store, features=features, delta=delta, seed=np.array(p['gradient_roots']))
    x, labels = torch.from_numpy(features), torch.from_numpy(delta + 1)
    model = MeasuredRiskGate().eval()
    with torch.no_grad():
        priors = torch.stack([model.reference(row[:522])[0] for row in x])
        raw = model.context(x, priors)
        model.mean.copy_(raw.mean(0))
        model.scale.copy_(raw.std(0).clamp_min(.05))
        encoded = model.normalized(x, priors)
        model.positive_support = encoded.new_zeros((2, len(x), 211))
        model.harm_support = torch.zeros_like(model.positive_support)
        model.valid_support = torch.zeros((2, len(x)), dtype=torch.bool)
        model.valid_harm = torch.zeros_like(model.valid_support)
        for arm in range(2):
            good, bad = encoded[labels[:, arm] == 2], encoded[labels[:, arm] == 0]
            model.positive_support[arm, :len(good)] = good
            model.valid_support[arm, :len(good)] = True
            model.harm_support[arm, :len(bad)] = bad
            model.valid_harm[arm, :len(bad)] = True
    model.veto = False
    frozen = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('head.')}
    fit_arm(out / 'onpolicy', model, encoded, labels, None, x, priors, frozen)
    trained = torch.load(out / 'onpolicy/last.pt', weights_only=False, map_location='cpu')
    model.load_state_dict(trained['model_state'])
    model.veto = True
    (out / 'near_harm_veto').mkdir()
    veto_path = out / 'near_harm_veto/policy.ts'
    torch.jit.script(model).save(str(veto_path))
    guard = torch.jit.load(str(veto_path)).eval()
    base = torch.jit.load(str(out / 'onpolicy/policy.ts')).eval()
    assert not base.veto and guard.veto
    assert all(torch.equal(v, guard.state_dict()[k]) for k, v in base.state_dict().items())
    with torch.inference_mode():
        gated = guard.predict(x, priors)[2]
        plain = base.predict(x, priors)[2]
        assert not ((plain == 0) & (gated > 0)).any()
        for state, logits in zip(x, priors):
            assert all(torch.equal(a, b) for a, b in zip(model.predict(state, logits), guard.predict(state, logits)))
    # The existing natural evaluator checks last.pt in each export directory.
    # Both paths refer to the already finished shared update history.
    shutil.copy2(out / 'onpolicy/last.pt', out / 'near_harm_veto/last.pt')
    shared = json.loads((out / 'onpolicy/verification.json').read_text())
    assert sha256(out / 'near_harm_veto/last.pt') == shared['training_state_sha256']
    selected_label = labels.gather(1, (gated - 1).clamp_min(0)[:, None]).flatten()
    save_json(out / 'near_harm_veto/verification.json', {**shared,
        'checkpoint_sha256': sha256(veto_path), 'actual_supervised_updates': 0,
        'shared_supervised_updates': UPDATES, 'decoder_only_variant': True,
        'train_acted': int((gated > 0).sum()),
        'train_selected_rescues': int(((gated > 0) & (selected_label == 2)).sum()),
        'train_selected_regressions': int(((gated > 0) & (selected_label == 0)).sum())})
    proof = {'plan_sha256': sha256(out / 'plan.json'), 'data_sha256': sha256(store),
        'first_proposal_proof_sha256': sha256(branch / 'verification.json'), 'actual_paired_origins': 40,
        'actual_shared_supervised_updates': UPDATES, 'new_PPO_updates': 0,
        'onpolicy_sha256': sha256(out / 'onpolicy/policy.ts'), 'veto_sha256': sha256(veto_path),
        'shared_training_state_sha256': sha256(out / 'onpolicy/last.pt'), 'same_all_model_tensors': True,
        'exact_full576_alias_groups': alias_groups(features, p['gradient_roots'], delta),
        'exact_current_gate_context_alias_groups': alias_groups(encoded.numpy(), p['gradient_roots'], delta),
        'actual_outcomes_per_direction': {name: {str(k): int((delta[:, j] == k).sum()) for k in (-1, 0, 1)} for j, name in enumerate(ARMS)},
        'actual_training_origin_decoder_differences': int((gated != plain).sum()), 'goal_complete': False}
    save_json(out / 'verification.json', proof)
    print('first-trigger expanded direction fitting finished', proof, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'train'))
    for name in ('previous', 'branch', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    (plan if args.phase == 'plan' else train)(args.previous, args.branch, args.out)
