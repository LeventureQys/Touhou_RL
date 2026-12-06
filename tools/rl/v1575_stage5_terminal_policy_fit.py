"""Optimize one stage-five intervention against observed full-campaign return."""

import argparse
from collections import Counter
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
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1533_diverse_gate import WestGate
from touhou_rl.training_arena.logic import sha256

ARMS = ('Phi', 'north8', 'west8', 'hold8', 'bomb8', 'geometry8')
UPDATES = 1800


class TerminalGate(WestGate):
    def __init__(self, origins):
        super().__init__(use_phase=True)
        self.head = nn.Sequential(nn.Linear(211, 24), nn.Tanh(), nn.Linear(24, len(ARMS)))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('positive_support', torch.zeros(5, origins, 211))
        self.register_buffer('valid_support', torch.zeros(5, origins, dtype=torch.bool))

    @torch.jit.export
    def decide(self, obs, prior, previous):
        normal = self.normalized(obs, prior)
        scores = self.head(normal)
        margin = scores[..., 1:] - scores[..., :1]
        distance = (normal[..., None, None, :] - self.positive_support).square().mean(-1)
        distance = distance.masked_fill(~self.valid_support, float('inf')).amin(-1)
        live = (obs[..., 165] > .5) & (obs[..., 8] > .5)
        bombs = live & (obs[..., 3] > 0.) & (obs[..., 393] == 0.)
        bombs = bombs & (prior.argmax(-1) % 2 == 0) & (previous % 2 == 0)
        available = torch.stack((live, live, live, bombs, live), -1)
        accept = available & (margin >= 1.5) & (distance <= .075)
        best = margin.masked_fill(~accept, -float('inf')).argmax(-1)
        return scores, distance, torch.where(accept.any(-1), best + 1, torch.zeros_like(best))

    def forward(self, obs, previous):
        return self.decide(obs, self.reference(obs[..., :522])[0], previous)


def branch_origins(path, case_list, origins_for, expected):
    proof = json.loads((path / 'verification.json').read_text())
    plan = json.loads((path / 'plan.json').read_text())
    assert proof['all_changed_endings_replayed'] and plan['Phi_sha256'] == sha256(REFERENCE)
    assert plan['binary_sha256'] == sha256(BINARY)
    assert all(sha256(p) == h for p, h in plan['source_sha256'].items())
    audits = proof['audits']
    assert len(audits) == expected
    by_origin = {(row['seed'], row['origin_state']['frame'], row['arm']): row for row in audits}
    assert len(by_origin) == expected
    for case in plan[case_list]:
        for origin in origins_for(case):
            labels = np.full(5, np.nan, np.float32)
            original, vector, identities = case['normal_cleared'], None, {}
            for arm, physical in origin['actions'].items():
                row = by_origin.pop((case['seed'], origin['frame'], arm))
                assert row['all_NN_actions_masks_memory_rewards_equal'] and row['original_clear'] == original
                assert row['normal_cleared'] == original or row['native_full576_replayed']
                folder = Path(row['source'])
                episode = json.loads((folder / 'episode.json').read_text())
                assert sha256(folder / 'episode.json') == row['episode_sha256']
                assert episode['source_record_sha256'] == case['record_sha256']
                assert episode['source_trajectory_sha256'] == case['trajectory_sha256']
                assert episode['origin_native'] == row['origin_native'] and episode['origin_state'] == row['origin_state']
                assert episode['source_index'] == origin['source_index'] and episode['forced_action'] == physical
                assert episode['normal_cleared'] == row['normal_cleared']
                trajectory = folder / 'trajectory.npz'
                assert sha256(trajectory) == episode['trajectory_sha256']
                with np.load(trajectory, allow_pickle=False) as data:
                    assert np.all(data['action'][:4] == physical)
                    obs = data['features'][0].copy()
                assert vector is None or np.array_equal(obs, vector)
                vector = obs
                labels[ARMS.index(arm) - 1] = int(row['normal_cleared']) - int(original)
                identities[arm] = row['episode_sha256']
            assert vector is not None and vector[165] > .5 and vector[8] > .5
            yield vector, labels, case['seed'], {'source': str(path), 'seed': case['seed'],
                'frame': origin['frame'], 'episode_sha256': identities, 'physical_actions': origin['actions']}
    assert not by_origin


def fit(base, timing, resources, previous, out):
    torch.set_num_threads(1)
    torch.manual_seed(1575)
    base_proof = json.loads((base / 'verification.json').read_text())
    old_plan = json.loads((previous / 'plan.json').read_text())
    base_file = base / 'masked_action_targets.npz'
    assert base_proof['training_only'] and sha256(base_file) == base_proof['data_sha256'] == old_plan['data_sha256']
    assert base_proof['action_order'] == list(ARMS[1:5])
    with np.load(base_file, allow_pickle=False) as data:
        initial_labels = data['clear_delta']
        x, seeds = list(data['features']), data['seed'].tolist()
        assert np.array_equal(np.isfinite(initial_labels), data['measured_mask'])
    assert len(x) == 68 and np.isfinite(initial_labels).sum() == 146
    labels = list(np.pad(initial_labels, ((0, 0), (0, 1)), constant_values=np.nan))
    provenance = []
    resource_proof = json.loads((resources / 'verification.json').read_text())
    measured_sets = (branch_origins(timing, 'samples', lambda case: case['timings'], 32),
        branch_origins(resources, 'cases', lambda case: [case['origin']], resource_proof['actual_audited_branches']))
    for measurement in measured_sets:
        for obs, actual, seed, evidence in measurement:
            x.append(obs)
            labels.append(actual)
            seeds.append(seed)
            provenance.append(evidence)
    excluded = set(base_proof['excluded_all_heldout_roots'])
    assert excluded == set(old_plan['excluded_all_heldout_roots'])
    assert set(seeds).isdisjoint(excluded | set(old_plan['selection_roots_never_gradient']))
    assert all(37000 <= seed < 37112 or 37400 <= seed < 37432 for seed in seeds)
    features, target = map(np.stack, (x, labels))
    known = np.isfinite(target)
    assert int(known.sum()) == 146 + 32 + resource_proof['actual_audited_branches']
    assert np.isin(target[known], [-1, 0, 1]).all()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    archive = out / 'measured_terminal_returns.npz'
    np.savez_compressed(archive, features=features, delta=target, measured_mask=known, seed=np.array(seeds))
    plan = {'training_roots': sorted(set(seeds)), 'training_origin_seeds': seeds, 'heldout_roots': sorted(excluded),
        'selection_roots_never_gradient': old_plan['selection_roots_never_gradient'],
        'input_proof_sha256': {str(path / 'verification.json'): sha256(path / 'verification.json')
            for path in (base, timing, resources)}, 'new_origins': provenance, 'dataset_sha256': sha256(archive),
        'action_order': ARMS, 'updates_planned': UPDATES, 'Phi_sha256': sha256(REFERENCE), 'source_sha256': sha256(__file__),
        'objective': 'seed-balanced exact expected observed full-campaign delta; harm weighted twice, each intervention costs .08',
        'unobserved': 'excluded from the probability denominator and all reward terms',
        'inference_gate': {'positive_support_max_mean_sq': .075, 'minimum_logit_margin_over_Phi': 1.5}}
    save_json(out / 'plan.json', plan)
    features, changes, measured = map(torch.from_numpy, (features, target, known))
    actor = TerminalGate(len(features)).eval()
    stable = {k: v.clone() for k, v in actor.reference.state_dict().items()}
    with torch.no_grad():
        priors = torch.stack([actor.reference(row[:522])[0] for row in features])
        context = actor.context(features, priors)
        actor.mean.copy_(context.mean(0))
        actor.scale.copy_(context.std(0).clamp_min(.05))
        x = actor.normalized(features, priors)
        for i in range(5):
            positive = x[measured[:, i] & (changes[:, i] == 1)]
            actor.positive_support[i, :len(positive)] = positive
            actor.valid_support[i, :len(positive)] = True
    observed = torch.cat((torch.ones((len(x), 1), dtype=torch.bool), measured), dim=1)
    realized = torch.nan_to_num(changes)
    realized = torch.where(realized < 0, 2 * realized, realized) - .08
    realized = realized.masked_fill(~measured, 0.)
    utility = torch.cat((torch.zeros((len(x), 1)), realized), dim=1)
    origin_count = Counter(seeds)
    weights = torch.tensor([1. / origin_count[s] for s in seeds])
    weights /= weights.sum()
    optimizer = torch.optim.Adam(actor.head.parameters(), lr=.001, weight_decay=.001)
    samples = []
    for step in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        probability = actor.head(x).masked_fill(~observed, -float('inf')).softmax(-1)
        assert not probability[~observed].any()
        objective = ((probability * utility).sum(-1) * weights).sum()
        (-objective).backward()
        optimizer.step()
        if step == 1 or step % 300 == 0:
            samples.append({'update': step, 'expected_observed_penalized_delta': float(objective.detach())})
    checkpoint, state = out / 'policy.ts', out / 'last.pt'
    assert all(torch.equal(v, actor.reference.state_dict()[k]) for k, v in stable.items())
    torch.save({'model_state': actor.state_dict(), 'optimizer_state': optimizer.state_dict()}, state)
    torch.jit.script(actor).save(str(checkpoint))
    saved = torch.load(state, map_location='cpu', weights_only=False)
    loaded = torch.jit.load(str(checkpoint)).eval()
    steps = [int(v['step']) for v in saved['optimizer_state']['state'].values()]
    assert steps == [UPDATES] * 4
    assert all(torch.equal(t, saved['model_state'][k]) for k, t in loaded.state_dict().items())
    with torch.inference_mode():
        previous = torch.full((len(x),), 2, dtype=torch.long)
        before, after = actor.decide(features, priors, previous), loaded.decide(features, priors, previous)
        assert all(torch.equal(a, b) for a, b in zip(before, after))
        choice = after[2]
        outcome = changes.gather(1, (choice - 1).clamp_min(0)[:, None]).flatten()
    result = {'actual_updates': UPDATES, 'Adam_steps': steps, 'observed_actions': int(measured.sum()),
        'unobserved_actions_excluded': int((~measured).sum()), 'observed_Phi_anchors': len(x), 'unique_roots': len(set(seeds)),
        'checkpoint_sha256': sha256(checkpoint), 'checkpoint_state_sha256': sha256(state),
        'plan_sha256': sha256(out / 'plan.json'), 'reference_all_tensors_frozen': True, 'positive_support_sizes': actor.valid_support.sum(1).tolist(),
        'known_rescue_choices': int(((choice > 0) & (outcome == 1)).sum()),
        'known_harm_choices': int(((choice > 0) & (outcome == -1)).sum()),
        'unmeasured_training_choices': int(((choice > 0) & ~torch.isfinite(outcome)).sum()),
        'objective_samples': samples, 'new_PPO_updates': 0}
    save_json(out / 'verification.json', result)
    print('stage5 offline terminal policy fit verified', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'timing', 'resources', 'previous', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        fit(args.base, args.timing, args.resources, args.previous, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
