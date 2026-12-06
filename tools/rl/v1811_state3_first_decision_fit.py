"""Fit the first intervention against paired complete outcomes of a frozen follow-up policy."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1743_stage5_state3_fit import canonical_prior
from tools.rl.v1786_state3_two_clock_controller import TwoClockProbe
from tools.rl.v1804_state3_followup_comparison import load_rows
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import (
    FOLLOWUP_SCREEN_SEEDS, REPLICATION_FOLLOWUP_TRAINING, WIDE_FOLLOWUP_TRAINING,
)

STEPS = 450
MARGINS = (.0, .1, .25, .5, .75, 1.)


def state_features(x, elapsed):
    geometry = x[..., 339:393].reshape(-1, 18, 3)
    return torch.cat((x[..., :8], geometry[..., 8, :], geometry.mean(dim=1),
                      geometry.amax(dim=1), elapsed.reshape(-1, 1).to(x.dtype) / 12000.), dim=-1)


def temporal_features(x, elapsed, previous, prior):
    phase = x[:, 394:490].reshape(-1, 4, 24)
    boss = ((phase[:, :, 0] > .5) & (phase[:, :, 1] > .5)).to(x.dtype)
    interpreter = (phase[:, :, 5:9] * boss.unsqueeze(-1)).sum(dim=1).clamp(-2., 2.)
    current_move = x[:, 363:366]
    earlier_move = previous[:, 363:366]
    move_prior = prior.reshape(-1, 18, 4).amax(-1)
    reference_gap = (move_prior[:, 8:9] - move_prior.amax(-1, keepdim=True)).clamp(-8., 0.) / 4.
    progress = (x[:, :2] - previous[:, :2]).clamp(-2., 2.)
    return torch.cat((state_features(x, elapsed), (current_move - earlier_move).clamp(-2., 2.),
                      progress, interpreter, reference_gap), dim=-1)


class FirstChoice(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer('center', center)
        self.register_buffer('scale', scale)
        self.linear = nn.Linear(len(center), 3)

    def forward(self, x):
        return self.linear((x - self.center) / self.scale)

    def benefit(self, x):
        p = self(x).softmax(-1)
        return p[..., 2] - 2. * p[..., 0]


class GuardedFirstPolicy(TwoClockProbe):
    def __init__(self, first, later, margin, use_temporal_context):
        super().__init__()
        self.stage5_state3_ages = list(later.stage5_state3_ages)
        self.state3_history_steps = later.state3_history_steps
        self.uses_state3_followup = True
        self.first = first
        self.later = later
        self.margin = margin
        self.use_temporal_context = use_temporal_context

    @torch.jit.export
    def state3_context_logits(self, x, prior, age: int, elapsed: int, previous):
        scores = prior.new_full((37,), -1.e4)
        scores[0] = 0.
        if age == 85:
            time = x.new_full((1,), elapsed)
            features = state_features(x.unsqueeze(0), time)
            if self.use_temporal_context:
                features = temporal_features(x.unsqueeze(0), time, previous.unsqueeze(0), prior.unsqueeze(0))
            value = self.first.benefit(features)[0]
            scores[17] = value - self.margin
        return scores, scores[0]

    @torch.jit.export
    def state3_followup_logits(self, x, prior, age: int, elapsed: int, previous):
        return self.later.state3_followup_logits(x, prior, age, elapsed, previous)


def fit(x, target):
    torch.manual_seed(1811)
    model = FirstChoice(x.mean(0), x.std(0, unbiased=False).clamp(min=.1)).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.2)
    for _ in range(STEPS):
        loss = F.cross_entropy(model(x), target) + .08 * model.linear.weight.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert all(int(v['step']) == STEPS for v in optimizer.state.values())
    return model


def paired_examples(phi, candidate, history_steps):
    values = []
    for row in phi['rows']:
        seed = row['seed']
        if seed not in candidate:
            continue
        original = Path(row['source'])
        observed = candidate[seed]
        assert sha256(original / 'episode.json') == row['record_sha256']
        assert sha256(original / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(original / 'trajectory.npz', allow_pickle=False) as a, np.load(Path(observed['source']) / 'trajectory.npz', allow_pickle=False) as b:
            starts = np.flatnonzero(b['option_decision'] & (b['option'] > 0))
            assert len(starts) <= 2
            if not len(starts):
                assert observed['normal_cleared'] == row['normal_cleared']
                assert all(np.array_equal(a[key], b[key]) for key in ('features', 'action', 'mask', 'stage', 'frame'))
                continue
            j = int(starts[0])
            x = a['features'][j].copy()
            assert int(b['state3_age'][j]) == 85 and int(b['option'][j]) == 17
            assert np.array_equal(a['features'][:j + 1], b['features'][:j + 1])
            assert np.array_equal(a['action'][:j], b['action'][:j])
            entry = int(np.flatnonzero(a['stage'] == 5)[0])
            elapsed = j - entry
            assert elapsed == int(b['stage5_elapsed_decisions'][j])
            past = a['features'][max(entry, j - history_steps)].copy()
        effect = int(observed['normal_cleared']) - int(row['normal_cleared'])
        values.append((seed, x, past, elapsed, effect))
    if values:
        return tuple(map(np.stack, zip(*values)))
    return None


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    plan = read(args.fit / 'plan.json')
    assert plan['training_only'] and plan['registered_final_panels'] == panel
    cohort_proofs = {str(p): sha256(p / 'verification.json') for p in args.cohort}
    assert 1 <= len(cohort_proofs) == len(args.cohort) <= 5
    assert all(read(p / 'plan.json')['cohort_proof_sha256'] in cohort_proofs.values() for p in args.candidate)
    candidate, checksum = load_rows(args.candidate, 'followup')
    artifact = args.fit / 'followup.ts'
    assert sha256(artifact) == checksum
    later = torch.jit.load(str(artifact)).eval()
    cohorts = [read(path / 'verification.json') for path in args.cohort]
    assert all(c['training_only'] and c['all_actions_are_frozen_reference'] for c in cohorts)
    expected = set(range(39600, 39616))
    if len(cohorts) >= 2:
        expected.update(range(38900, 38916))
    if len(cohorts) >= 3:
        expected.update(range(38602, 38611))
    if len(cohorts) >= 4:
        expected.update(WIDE_FOLLOWUP_TRAINING)
    if len(cohorts) == 5:
        expected.update(REPLICATION_FOLLOWUP_TRAINING)
    groups = [group for cohort in cohorts
              if (group := paired_examples(cohort, candidate, later.state3_history_steps)) is not None]
    assert groups, 'no first intervention was observed in the paired training runs'
    seeds, observations, previous, elapsed, effect = (np.concatenate(parts) for parts in zip(*groups))
    assert len(seeds) == len(set(seeds)) and set(seeds).issubset(expected) and set(candidate) == expected
    protected = set(plan['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS
    assert expected.isdisjoint(protected)
    first_fit_roots = sorted(map(int, seeds))
    fitted_roots = sorted(set(first_fit_roots) | set(plan['fitted_roots']))
    assert set(fitted_roots).isdisjoint(protected)
    x = state_features(torch.from_numpy(observations), torch.from_numpy(elapsed))
    if args.temporal_context:
        prior = canonical_prior(later.reference, observations)
        x = temporal_features(torch.from_numpy(observations), torch.from_numpy(elapsed),
                              torch.from_numpy(previous), torch.from_numpy(prior))
    target = torch.from_numpy(effect + 1).long()
    out_of_fold = np.empty(len(seeds), dtype=np.float32)
    folds = [sorted(int(seed) for group in groups for seed in group[0][i::4]) for i in range(4)]
    for fold in folds:
        held = np.isin(seeds, fold)
        model = fit(x[~held], target[~held])
        with torch.inference_mode():
            out_of_fold[held] = model.benefit(x[held]).numpy()
    measures = []
    margins = (-2., -.75, -.4, -.2, *MARGINS) if args.compare_default_commit else MARGINS
    for margin in margins:
        act = out_of_fold > margin
        measures.append({'margin': margin, 'interventions': int(act.sum()),
                         'rescues': int((act & (effect > 0)).sum()), 'regressions': int((act & (effect < 0)).sum())})
    best = max(measures, key=lambda r: (r['rescues'] - 2*r['regressions'], r['rescues'], r['margin']))
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    cold = fit(x, target)
    frozen = GuardedFirstPolicy(cold, later, best['margin'], args.temporal_context).eval()
    output = args.out / 'guarded_first.ts'
    torch.jit.script(frozen).save(str(output))
    restored = torch.jit.load(str(output)).eval()
    with torch.inference_mode():
        for row, past, value in zip(observations, previous, elapsed):
            obs = torch.from_numpy(row)
            prior = restored.reference(obs[:522])[0]
            for age in (85, 105, 115):
                params = (obs, prior, age, int(value), torch.from_numpy(past))
                assert torch.equal(restored.state3_context_logits(*params)[0], frozen.state3_context_logits(*params)[0])
                assert torch.equal(restored.state3_followup_logits(*params)[0], later.state3_followup_logits(*params)[0])
    examples = args.out / 'training_targets.npz'
    np.savez_compressed(examples, seeds=seeds, observed_state=observations, elapsed=elapsed,
                        previous_observed_state=previous,
                        paired_native_effect=effect, out_of_fold_benefit=out_of_fold)
    assert registry() == panel
    save_json(args.out / 'plan.json', {**plan, 'fitted_roots': fitted_roots, 'first_fit_roots': first_fit_roots,
              'frozen_second_fit_roots': plan['fitted_roots'], 'whole_seed_folds': folds,
              'registered_final_panels': panel, 'frozen_second_checkpoint_sha256': checksum,
              'first_decision_temporal_context': args.temporal_context,
              'candidate_proofs': {str(p): sha256(p / 'verification.json') for p in args.candidate},
              'cohort_proofs': cohort_proofs, 'source_sha256': sha256(__file__)})
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': STEPS * (len(folds) + 1), 'actual_natural_training_pairs': len(seeds),
              'natural_pairs_without_first_intervention': sorted(expected - set(seeds.tolist())),
              'fixed_first_rescues': int((effect > 0).sum()), 'fixed_first_regressions': int((effect < 0).sum()),
              'registered_final_panels': panel, 'training_targets_sha256': sha256(examples), 'all_margins': measures,
              'models': {'guarded_first': {'checkpoint_sha256': sha256(output), 'out_of_fold_calibration': best}}})
    print('first decision grouped out-of-fold', best, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--cohort', type=Path, nargs='+', required=True)
    parser.add_argument('--candidate', type=Path, nargs='+', required=True)
    parser.add_argument('--compare-default-commit', action='store_true')
    parser.add_argument('--temporal-context', action='store_true')
    main(parser.parse_args())
