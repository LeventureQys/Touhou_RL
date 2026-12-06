"""Fit matched changes in terminal outcome and actual resources at the 6B handoff."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1738_stage5_state3_targets import load_origin, outcome
from tools.rl.v1743_stage5_state3_fit import canonical_prior, chronological_queries, evaluate_first
from tools.rl.v1755_state3_context_fit import (
    ACTIONS, ContextPolicy, chosen_probes, MARGINS, model_inputs, read_table, source_histories, STEPS,
)
from tools.rl.v1760_state3_measured_first_choice_audit import native_labels
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import (
    FOLLOWUP_SCREEN_SEEDS, REPLICATION_FOLLOWUP_TRAINING, WIDE_FOLLOWUP_TRAINING,
)

RESOURCE_MARGIN = .125
CONSERVATIVE_MARGINS = (*MARGINS, .75, .85, .9, .95, .99, 1.)


class RelativePolicy(ContextPolicy):
    def __init__(self):
        super().__init__(use_context=True)
        self.guard = False
        self.resource_margin = RESOURCE_MARGIN

    def ranking(self, x, prior, age, elapsed, previous):
        logits = self.values(x, prior, age, elapsed, previous)
        predicted = (logits[:, 1:] - logits[:, :1]).tanh()
        advantages = predicted[:, :, 0]
        if self.guard:
            # Each resource delta is predicted at half scale. The guard
            # permits trading Bomb for a life while pricing Bomb losses.
            utility = 2. * (predicted[:, :, 1] + .25 * predicted[:, :, 2])
            advantages = advantages.masked_fill(utility < self.resource_margin, -1.e4)
        moves = torch.stack((advantages, torch.full_like(advantages, -1.e4)), dim=-1).flatten(1)
        return torch.cat((torch.zeros_like(logits[:, :1, 0]), moves), dim=-1)


def train(data, mask, support_penalty, regression_weight):
    torch.manual_seed(1761)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RelativePolicy().to(device).eval()
    inputs = model_inputs(data, mask, device)
    y = torch.from_numpy(data['outcomes'][mask][:, ACTIONS]).to(device)
    resources = torch.from_numpy(data['resources'][mask][:, ACTIONS]).to(device)
    known = y[:, 1:] >= 0
    relative_y = (y[:, 1:] - y[:, :1]).float()
    relative_resources = (resources[:, 1:] - resources[:, :1]) / 2.
    finite = torch.isfinite(relative_resources).all(-1)
    relative_resources = torch.nan_to_num(relative_resources).clamp(-1., 1.)
    weight = torch.where(relative_y == 0., 1., 2.5) * known
    weight = torch.where(relative_y < 0., weight * regression_weight, weight)
    ordered = (y[:, :, None] == 1) & (y[:, None, :] == 0)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=.0015, weight_decay=.04)
    generator = torch.Generator(device=device).manual_seed(1761)
    for _ in range(STEPS):
        i = torch.randint(len(y), (min(24, len(y)),), generator=generator, device=device)
        values = model.values(*(x[i] for x in inputs))
        delta = (values[:, 1:] - values[:, :1]).tanh()
        terminal = F.smooth_l1_loss(delta[:, :, 0], relative_y[i], reduction='none', beta=.25)
        resource = F.smooth_l1_loss(delta[:, :, 1:], relative_resources[i], reduction='none', beta=.25).mean(-1)
        logits = values[:, :, 0]
        pairs = F.softplus(.5 - (logits[:, :, None] - logits[:, None, :]))
        loss = ((terminal * weight[i]).sum() / weight[i].sum()
                + .65 * (resource * finite[i]).sum() / finite[i].sum().clamp(min=1)
                + .35 * (pairs * ordered[i]).sum() / ordered[i].sum().clamp(min=1))
        if support_penalty:
            scores = 3. * (logits - logits[:, :1]).tanh()
            measured = scores.masked_fill(y[i] < 0, -torch.inf)
            loss += support_penalty * (scores.logsumexp(-1) - measured.logsumexp(-1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.network.parameters(), 2.)
        optimizer.step()
    assert all(int(item['step']) == STEPS for item in optimizer.state.values())
    return model.cpu()


def full_movement_hold(arm):
    with np.load(Path(arm['source']) / 'trajectory.npz', allow_pickle=False) as q:
        x = q['features'][:4]
        return len(x) == 4 and ((q['stage'][:4] == 5) & (x[:, 3] == 0) & (x[:, 8] < .5) & (x[:, 11] > .5)).all()


def add_labels(data, queries, paths, protected, panel, sweep=None):
    verified = native_labels(paths, panel)
    where = {(int(seed), int(index)): j for j, (seed, index) in enumerate(zip(data['seed'], data['index']))}
    clocks = {(int(seed), int(index)): j for j, (seed, index) in enumerate(zip(queries['seed'], queries['index']))}
    added, appended = 0, 0
    shortened = []
    if sweep:
        plan = read(sweep / 'plan.json')
        assert plan['training_only'] and plan['registered_final_panels'] == panel
    sources = [*paths, sweep] if sweep else paths
    for path in sources:
        proof = read(path / 'verification.json')
        assert proof['training_only']
        for row in proof['rows']:
            if path != sweep and not row.get('full_hold_in_deployable_scope'):
                continue
            seed, index = int(row['seed']), int(row['source_index'])
            assert seed not in protected
            q = clocks[seed, index]
            if (seed, index) not in where:
                where[seed, index] = len(data['seed'])
                for name in data:
                    value = queries[name][q] if name != 'resources' else np.full((37, 2), np.nan, np.float32)
                    data[name] = np.concatenate((data[name], value[None]), axis=0)
                appended += 1
            j = where[seed, index]
            prior = int(data['prior'][j].argmax())
            for arm in row['arms']:
                option, win, _ = outcome(arm, seed, index, prior)
                if path == sweep:
                    if option and not full_movement_hold(arm):
                        assert data['outcomes'][j, option] < 0
                        shortened.append([seed, index, option])
                        continue
                else:
                    assert int(win) == verified[seed, index, option]['clear']
                if data['outcomes'][j, option] < 0:
                    data['outcomes'][j, option] = queries['outcomes'][q, option] = int(win)
                    added += 1
                else:
                    assert data['outcomes'][j, option] == queries['outcomes'][q, option] == int(win)
                if arm['entry6B']:
                    state = arm['entry6B']
                    levels = [state['lives_remaining'], state['bombs_remaining']]
                    if np.isfinite(data['resources'][j, option]).all():
                        assert np.array_equal(data['resources'][j, option], levels)
                    data['resources'][j, option] = levels
    return added, appended, shortened


def extra_training_data(cohort, capture, protected, panel):
    folder = capture / 'verification.json'
    proof = read(folder)
    plan = read(capture / 'plan.json')
    assert proof['training_only'] and plan['training_only'] and plan['registered_final_panels'] == panel
    if plan.get('first_control_proofs'):
        roots = {seed for seed, age in plan['clocks'] if age == 85}
        allowed = set(WIDE_FOLLOWUP_TRAINING).union(REPLICATION_FOLLOWUP_TRAINING)
        assert len(roots) == len(plan['clocks']) and roots.issubset(allowed)
        assert set(plan['first_control_proofs']) == set(map(str, roots))
        assert proof['actual_complete_native_replays'] == 19 * len(roots)
        cohort_proofs = plan['cohort_proofs']
    else:
        roots = set(plan['roots'])
        cohort_proofs = plan['cohort_proof_sha256']
    assert cohort_proofs[str(cohort)] == sha256(cohort / 'verification.json')
    assert roots.isdisjoint(protected)
    records = []
    shortened = []
    for row in proof['rows']:
        seed, index = row['seed'], row['source_index']
        assert seed in roots
        features, prior, age, _ = load_origin(row['arms'], index, seed)
        assert age == row['age_decisions']
        endings = np.full(37, -1, np.int8)
        resources = np.full((37, 2), np.nan, np.float32)
        for arm in row['arms']:
            option, win, _ = outcome(arm, seed, index, prior)
            if option and not full_movement_hold(arm):
                shortened.append([seed, index, option])
                continue
            assert endings[option] < 0
            endings[option] = int(win)
            if arm['entry6B']:
                entry = arm['entry6B']
                resources[option] = [entry['lives_remaining'], entry['bombs_remaining']]
        assert endings[0] == int(row['Phi_clear'])
        if (endings[1:] >= 0).any():
            records.append((seed, index, age, features, endings, resources))
    names = ('seed', 'index', 'age_decisions', 'features', 'outcomes', 'resources')
    assert records, 'new cohort contains no full deployable movement holds'
    records.sort(key=lambda row: row[:2])
    data = {name: np.stack(items) for name, items in zip(names, zip(*records))}
    phi = torch.jit.load(str(REFERENCE), map_location='cpu').eval()
    data['prior'] = canonical_prior(phi, data['features'])
    queries, _ = chronological_queries([cohort], data, phi)
    source_histories([cohort], data, queries)
    return data, queries, shortened


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    proof, plan = (read(args.parent_fit / f'{name}.json') for name in ('verification', 'plan'))
    panel = registry()
    assert proof['training_only'] and proof['frozen_Phi'] and plan['registered_final_panels'] == panel
    protected = set(plan['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS
    data = read_table(args.parent_fit / 'training_targets.npz', proof['training_targets_sha256'])
    queries = read_table(args.parent_fit / 'clock_calibration.npz', proof['clock_calibration_sha256'])
    added, appended, sweep_shortened = add_labels(data, queries, args.probes, protected, panel, args.sweep)
    roots = set(plan['fitted_roots'])
    assert set(data['seed']) == set(queries['seed']) == roots and roots.isdisjoint(protected)
    spec = {**plan, 'parent_fit_sha256': sha256(args.parent_fit / 'verification.json'), 'resource_guard_margin': RESOURCE_MARGIN,
            'probe_proofs': {str(p): sha256(p / 'verification.json') for p in args.probes},
            'protected_never_gradient': sorted(protected),
            'unmeasured_action_support_penalty': args.support_penalty, 'regression_weight': args.regression_weight}
    margins = CONSERVATIVE_MARGINS if args.conservative_margin else MARGINS
    spec['calibration_margins'] = margins
    additional_cohort = {}
    if args.sweep:
        spec.update(sweep_proof_sha256=sha256(args.sweep / 'verification.json'), sweep_shortened_holds=sweep_shortened)
    if args.capture:
        more, next_queries, shortened = extra_training_data(args.cohort, args.capture, protected, panel)
        new = sorted(set(more['seed'].tolist()))
        assert new and roots.isdisjoint(new)
        assert set(data) == set(more) and set(queries) == set(next_queries)
        additional_cohort = {'additional_cohort_origins': len(more['seed']),
                             'additional_cohort_ending_labels': int((more['outcomes'] >= 0).sum())}
        data = {k: np.concatenate((v, more[k]), axis=0) for k, v in data.items()}
        queries = {k: np.concatenate((v, next_queries[k]), axis=0) for k, v in queries.items()}
        order = np.lexsort((queries['index'], queries['seed']))
        queries = {k: v[order] for k, v in queries.items()}
        spec.update(fitted_roots=sorted(roots | set(new)), new_training_roots=new,
                    whole_seed_folds=[sorted(fold + new[i::3]) for i, fold in enumerate(spec['whole_seed_folds'])],
                    cohort_proof_sha256=sha256(args.cohort / 'verification.json'),
                    capture_proof_sha256=sha256(args.capture / 'verification.json'), new_shortened_holds=shortened)
    assert (data['outcomes'][:, 0] >= 0).all()
    out = args.out
    out.mkdir(exist_ok=False)
    for file in ('v1761_state3_relative_resources_fit.py', 'v1755_state3_context_fit.py',
                 'v1352_temporal_option_campaigns.py', 'v1349_temporal_option_audit.py'):
        source = ROOT / 'tools/rl' / file
        shutil.copy2(source, out / file)
        spec['source_sha256'][source.relative_to(ROOT).as_posix()] = sha256(source)
    save_json(out / 'plan.json', spec)
    np.savez_compressed(out / 'training_targets.npz', **data)
    np.savez_compressed(out / 'clock_calibration.npz', **queries)
    scores = {guard: np.empty_like(queries['outcomes'], dtype=np.float32) for guard in (False, True)}
    for fold in spec['whole_seed_folds']:
        test = np.isin(queries['seed'], fold)
        model = train(data, ~np.isin(data['seed'], fold), args.support_penalty, args.regression_weight)
        with torch.inference_mode():
            inputs = model_inputs(queries, test)
            for guard in scores:
                model.guard = guard
                scores[guard][test] = model.ranking(*inputs).numpy()
    model = train(data, np.ones(len(data['seed']), dtype=bool), args.support_penalty, args.regression_weight)
    arms = {}
    for name, guard in (('relative', False), ('resource_guard', True)):
        by_margin = [evaluate_first(scores[guard], queries, margin) for margin in margins]
        best = max(by_margin, key=lambda d: (d['rescues'] - 1.5*d['regressions'] - .6*d['unmeasured'],
                                              d['rescues'], d['margin']))
        model.guard, model.margin = guard, best['margin']
        path = out / f'{name}.ts'
        torch.jit.script(model).save(str(path))
        restored = torch.jit.load(str(path)).eval()
        with torch.inference_mode():
            for i in range(len(data['seed'])):
                x, p, age, elapsed, previous = model_inputs(data, i)
                inputs = (x, p, int(age), int(elapsed), previous)
                assert torch.equal(model.state3_context_logits(*inputs)[0], restored.state3_context_logits(*inputs)[0])
        score_file = out / f'{name}_out_of_fold.npy'
        np.save(score_file, scores[guard])
        eligible = best['rescues'] > 0 and best['regressions'] == 0 and best['unmeasured'] <= 1
        arms[name] = {'checkpoint_sha256': sha256(path), 'out_of_fold_scores_sha256': sha256(score_file),
                      'chosen_margin': best, 'all_margins': by_margin, 'qualified_for_fresh_screen': eligible,
                      'probes_at_fixed_margin': chosen_probes(scores[guard], queries)}
        print(name, best, eligible, flush=True)
    assert registry() == panel
    save_json(out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': 4 * STEPS, 'actual_origins': len(data['seed']),
              'actual_ending_labels': int((data['outcomes'] >= 0).sum()), 'new_native_labels': added,
              'new_origins': appended, 'actual_resource_labels': int(np.isfinite(data['resources']).all(-1).sum()),
              'training_targets_sha256': sha256(out / 'training_targets.npz'),
              'clock_calibration_sha256': sha256(out / 'clock_calibration.npz'), 'models': arms, **additional_cohort})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-fit', type=Path, required=True)
    parser.add_argument('--probes', type=Path, nargs='+', default=[])
    parser.add_argument('--cohort', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--sweep', type=Path)
    parser.add_argument('--support-penalty', type=float, default=0.)
    parser.add_argument('--regression-weight', type=float, default=1.)
    parser.add_argument('--conservative-margin', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists() and args.support_penalty >= 0. and args.regression_weight > 0.
    assert bool(args.cohort) == bool(args.capture)
    assert args.probes or args.sweep or args.capture
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
