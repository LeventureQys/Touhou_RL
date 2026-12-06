"""Train the follow-up move from actual paths changed by a preceding online intervention."""

import argparse
import hashlib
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
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1738_stage5_state3_targets import outcome
from tools.rl.v1743_stage5_state3_fit import canonical_prior, evaluate
from tools.rl.v1755_state3_context_fit import ACTIONS, HISTORY, MARGINS, model_inputs, STEPS
from tools.rl.v1761_state3_relative_resources_fit import train
from tools.rl.v1786_state3_two_clock_controller import TwoClockProbe
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import (
    FOLLOWUP_SCREEN_SEEDS, NATURAL_LATE_TRAINING, REPLICATION_FOLLOWUP_TRAINING, WIDE_FOLLOWUP_TRAINING,
)
from touhou_rl.v400.teacher.motion import MOVES


CONSERVATIVE_MARGINS = (*MARGINS, .75, .85, .9, .95, .99, 1.)
EFFECT_ENSEMBLE_SEEDS = (1790, 2701, 4217)


class FollowupPolicy(TwoClockProbe):
    def __init__(self, followup, history_steps):
        super().__init__()
        self.stage5_state3_ages = [85, 105, 115]
        self.state3_history_steps = history_steps
        self.uses_state3_followup = True
        self.followup = followup

    @torch.jit.export
    def state3_context_logits(self, x, prior, age: int, elapsed: int, previous):
        return self.state3_logits(x, prior, age)

    @torch.jit.export
    def state3_followup_logits(self, x, prior, age: int, elapsed: int, previous):
        return self.followup.state3_context_logits(x, prior, age, elapsed, previous)


class FollowupOutcomes(nn.Module):
    def __init__(self, outputs=19):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(652, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, outputs))
        self.margin = .125

    def values(self, x, prior, age, elapsed, previous):
        geometry_change = (x[:, 339:393] - previous[:, 339:393]).clamp(-2., 2.)
        move_prior = prior.reshape(-1, 18, 4).amax(-1) - prior.amax(-1, keepdim=True)
        time = torch.stack(((age.to(x.dtype) - 105.) / 20., elapsed.to(x.dtype) / 12000.), dim=-1)
        inputs = torch.cat((x.clamp(-4., 4.), geometry_change, x[:, :2] - previous[:, :2],
                            move_prior.clamp(-8., 0.) / 4., time), dim=-1)
        return self.network(inputs)

    def ranking(self, x, prior, age, elapsed, previous):
        win = self.values(x, prior, age, elapsed, previous).sigmoid()
        benefit = win[:, 1:] - win[:, :1]
        moves = torch.stack((benefit, torch.full_like(benefit, -1.e4)), dim=-1).flatten(1)
        return torch.cat((torch.zeros_like(win[:, :1]), moves), dim=-1)

    @torch.jit.export
    def state3_context_logits(self, x, prior, age: int, elapsed: int, previous):
        scores = self.ranking(x.unsqueeze(0), prior.unsqueeze(0), x.new_full((1,), age),
                              x.new_full((1,), elapsed), previous.unsqueeze(0))[0]
        return torch.cat((scores[:1], scores[1:] - self.margin)), scores[0]


class FollowupEffects(FollowupOutcomes):
    def __init__(self):
        super().__init__(54)

    def ranking(self, x, prior, age, elapsed, previous):
        prob = self.values(x, prior, age, elapsed, previous).reshape(-1, 18, 3).softmax(-1)
        benefit = prob[:, :, 2] - 2. * prob[:, :, 0]
        moves = torch.stack((benefit, torch.full_like(benefit, -1.e4)), dim=-1).flatten(1)
        return torch.cat((torch.zeros_like(benefit[:, :1]), moves), dim=-1)


class SharedFollowupOutcomes(FollowupOutcomes):
    def __init__(self, outputs=1):
        nn.Module.__init__(self)
        self.margin = .125
        self.context = nn.Sequential(nn.Linear(580, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.network = nn.Sequential(nn.Linear(27, 24), nn.SiLU(), nn.Linear(24, outputs))
        self.register_buffer('movement', torch.tensor(
            [[dx, dy, float(focus)] for focus in range(2) for dx, dy in MOVES], dtype=torch.float32))

    def values(self, x, prior, age, elapsed, previous):
        geometry = x[:, 339:393].reshape(-1, 18, 3)
        earlier = previous[:, 339:393].reshape(-1, 18, 3)
        movement_prior = prior.reshape(-1, 18, 4).amax(-1) - prior.amax(-1, keepdim=True)
        time = torch.stack(((age.to(x.dtype) - 105.) / 20., elapsed.to(x.dtype) / 12000.), dim=-1)
        context = self.context(torch.cat((x.clamp(-4., 4.), x[:, :2] - previous[:, :2], time), dim=-1))
        movements = torch.cat((geometry, (geometry - earlier).clamp(-2., 2.),
                               self.movement.expand(len(x), -1, -1),
                               movement_prior.clamp(-8., 0.).unsqueeze(-1) / 4.), dim=-1)
        reference = (prior.argmax(-1) // 4).reshape(-1, 1, 1).expand(-1, 1, movements.shape[-1])
        choices = torch.cat((movements.gather(1, reference), movements), dim=1)
        defer = torch.zeros_like(choices[..., :1])
        defer[:, 0] = 1.
        features = torch.cat((context.unsqueeze(1).expand(-1, 19, -1), choices, defer), dim=-1)
        return self.network(features).squeeze(-1)


class SharedFollowupEffects(SharedFollowupOutcomes):
    def __init__(self):
        super().__init__(3)

    def ranking(self, x, prior, age, elapsed, previous):
        probability = self.values(x, prior, age, elapsed, previous)[:, 1:].softmax(-1)
        benefit = probability[:, :, 2] - 2. * probability[:, :, 0]
        moves = torch.stack((benefit, torch.full_like(benefit, -1.e4)), dim=-1).flatten(1)
        return torch.cat((torch.zeros_like(benefit[:, :1]), moves), dim=-1)


class FollowupEffectEnsemble(FollowupOutcomes):
    def __init__(self, models):
        nn.Module.__init__(self)
        self.margin = .125
        self.members = nn.ModuleList(models)

    def ranking(self, x, prior, age, elapsed, previous):
        scores = prior.new_zeros((len(x), 37))
        for member in self.members:
            scores = scores + member.ranking(x, prior, age, elapsed, previous)
        return scores / len(self.members)


def train_outcomes(data, selected, initial=None, anchor_inputs=None, shared_movement=False):
    torch.manual_seed(1790)
    network = initial
    if network is None:
        network = (SharedFollowupOutcomes() if shared_movement else FollowupOutcomes()).eval()
    inputs = model_inputs(data, selected)
    y = torch.from_numpy(data['outcomes'][selected][:, ACTIONS])
    known = y >= 0
    ordered = (y[:, :, None] == 1) & (y[:, None, :] == 0)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002 if initial is None else .0005, weight_decay=.06)
    anchor = None
    if anchor_inputs is not None:
        with torch.no_grad():
            anchor = network.values(*anchor_inputs).sigmoid()
    for _ in range(STEPS):
        logits = network.values(*inputs)
        terminal = F.binary_cross_entropy_with_logits(logits, y.clamp(min=0).float(), reduction='none')
        pairs = F.softplus(1. - (logits[:, :, None] - logits[:, None, :]))
        loss = ((terminal * known).sum() / known.sum()
                + .6 * (pairs * ordered).sum() / ordered.sum().clamp(min=1))
        probability = logits.sigmoid()
        unmeasured = (~known) * (probability - probability[:, :1]).clamp(min=0.).square()
        loss += .4 * unmeasured.sum() / (~known).sum().clamp(min=1)
        if anchor is not None:
            loss += .5 * (network.values(*anchor_inputs).sigmoid() - anchor).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 2.)
        optimizer.step()
    assert all(int(v['step']) == STEPS for v in optimizer.state.values())
    return network


def train_effects(data, selected, balanced=False, shared=False, seed=1790):
    torch.manual_seed(seed)
    network = (SharedFollowupEffects() if shared else FollowupEffects()).eval()
    inputs = model_inputs(data, selected)
    outcomes = torch.from_numpy(data['outcomes'][selected][:, ACTIONS])
    observed = outcomes[:, 1:] >= 0
    effect = (outcomes[:, 1:] - outcomes[:, :1] + 1).clamp(min=0).long()
    weights = observed.to(dtype=torch.float32)
    if balanced:
        counts = torch.bincount(effect[observed], minlength=3).float()
        weights = weights * (counts.sum() / counts.clamp_min(1.)).sqrt()[effect]
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.06)
    for _ in range(STEPS):
        raw = network.values(*inputs)
        logits = raw[:, 1:] if shared else raw.reshape(-1, 18, 3)
        paired = F.cross_entropy(logits.transpose(1, 2), effect, reduction='none')
        prob = logits.softmax(-1)
        benefit = prob[:, :, 2] - 2. * prob[:, :, 0]
        unmeasured = (~observed) * benefit.clamp(min=0.).square()
        loss = ((paired * weights).sum() / weights.sum()
                + .4 * unmeasured.sum() / (~observed).sum().clamp(min=1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 2.)
        optimizer.step()
    assert all(int(v['step']) == STEPS for v in optimizer.state.values())
    return network


def train_resources(data, mask):
    return train(data, mask, .25, 2.)


def train_shared_movement(data, mask):
    return train_outcomes(data, mask, shared_movement=True)


def train_balanced_effects(data, mask):
    return train_effects(data, mask, balanced=True)


def train_shared_effects(data, mask):
    return train_effects(data, mask, shared=True)


def train_effect_ensemble(data, mask):
    members = [train_effects(data, mask, seed=seed) for seed in EFFECT_ENSEMBLE_SEEDS]
    return FollowupEffectEnsemble(members).eval()


def collect(paths, parent, panel, origins=None, *, history_steps=HISTORY):
    protected = set(parent['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS
    items = {}
    for folder in paths:
        plan, proof = (read(folder / f'{n}.json') for n in ('plan', 'verification'))
        assert plan['training_only'] and proof['training_only'] and plan['registered_final_panels'] == panel
        for row in proof['rows']:
            seed, index, age = row['seed'], row['second_index'], row['second_age']
            assert seed not in protected
            baseline = next(a for a in row['arms'] if a['arm'] == 'Phi')
            episode = read(Path(baseline['source']) / 'episode.json')
            source = Path(episode['source'])
            before = read(source / 'episode.json')
            assert before['normal_cleared'] == baseline['normal_cleared']
            assert before['seed'] == seed and index >= row['first_index'] + 4
            assert sha256(source / 'episode.json') == episode['source_record_sha256']
            assert sha256(source / 'trajectory.npz') == episode['source_trajectory_sha256'] == before['trajectory_sha256']
            with np.load(source / 'trajectory.npz', allow_pickle=False) as q:
                x, stage = q['features'], q['stage']
                start = int(np.flatnonzero(stage == 5)[0])
                current = int(q['action'][index])
                previous = x[max(start, index - history_steps)].copy()
                features = x[index].copy()
                prefix = hashlib.sha256(np.asarray(q['mask'][:index], dtype='<u2').tobytes()).digest()
            endings = np.full(37, -1, np.int8)
            resources = np.full((37, 2), np.nan, np.float32)
            for arm in row['arms']:
                if not arm['full_hold_in_deployable_scope']:
                    continue
                option, clear, _ = outcome(arm, seed, index, current)
                assert endings[option] < 0
                endings[option] = int(clear)
                if arm['entry6B']:
                    entry = arm['entry6B']
                    resources[option] = [entry['lives_remaining'], entry['bombs_remaining']]
            assert endings[0] == int(before['normal_cleared'])
            if (endings[1:] >= 0).any():
                key = seed, index, age, prefix
                if key in items:
                    _, _, _, elapsed, old, past, known, supply = items[key]
                    assert elapsed == index - start and np.array_equal(old, features) and np.array_equal(past, previous)
                    overlap = (known >= 0) & (endings >= 0)
                    assert np.array_equal(known[overlap], endings[overlap])
                    shared = np.isfinite(supply) & np.isfinite(resources)
                    assert np.array_equal(supply[shared], resources[shared])
                    endings = np.where(endings >= 0, endings, known)
                    resources = np.where(np.isfinite(resources), resources, supply)
                items[key] = (seed, index, age, index-start, features, previous, endings, resources)
                if origins is not None:
                    origins[key] = (source, row['first_index'], row['first_age'])
    assert items
    fields = ('seed', 'index', 'age_decisions', 'elapsed', 'features', 'previous', 'outcomes', 'resources')
    data = {k: np.stack(v) for k, v in zip(fields, zip(*items.values()))}
    phi = torch.jit.load(str(REFERENCE), map_location='cpu').eval()
    data['prior'] = canonical_prior(phi, data['features'])
    return data


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    panel = registry()
    parent = read(args.parent / 'plan.json')
    assert parent['training_only'] and parent['registered_final_panels'] == panel
    data = collect(args.paired, parent, panel, history_steps=args.history_steps)
    if args.late_only:
        eligible = data['age_decisions'] == 115
        data = {name: values[eligible] for name, values in data.items()}
    anchor = collect(args.anchor_paired, parent, panel, history_steps=args.history_steps) if args.anchor_paired else None
    roots = sorted(set(data['seed'].tolist()))
    allowed = set(parent['fitted_roots']).union(NATURAL_LATE_TRAINING, WIDE_FOLLOWUP_TRAINING, REPLICATION_FOLLOWUP_TRAINING)
    assert len(roots) >= 3 and set(roots).issubset(allowed)
    folds = [roots[i::3] for i in range(3)]
    if anchor is not None:
        trainer, target = train_outcomes, 'native ending probabilities with earlier fitted predictions retained'
    elif args.balance_effects:
        trainer, target = train_balanced_effects, 'matched outcomes with inverse-square-root class-frequency weights'
    elif args.shared_effects:
        trainer, target = train_shared_effects, 'matched outcomes with one effect scorer for all movements'
    elif args.effect_ensemble:
        trainer, target = train_effect_ensemble, 'mean matched effect scores across independent initializations'
    elif args.effects:
        trainer, target = train_effects, 'matched rescue, unchanged, and regression probabilities'
    elif args.shared_movement:
        trainer, target = train_shared_movement, 'native ending probabilities with one scorer for all movements'
    elif args.wide:
        trainer, target = train_outcomes, 'known native ending probabilities'
    else:
        trainer, target = train_resources, 'matched native ending and resource differences'
    margins = CONSERVATIVE_MARGINS if args.conservative_margin else MARGINS
    args.out.mkdir(exist_ok=False)
    sources = [Path(__file__), ROOT / 'tools/rl/v1761_state3_relative_resources_fit.py',
               ROOT / 'tools/rl/v1352_temporal_option_campaigns.py', ROOT / 'tools/rl/v1349_temporal_option_audit.py']
    for p in sources:
        shutil.copy2(p, args.out / p.name)
    save_json(args.out / 'plan.json', {**parent, 'fitted_roots': roots, 'whole_seed_folds': folds,
              'registered_final_panels': panel, 'training_role': 'fit only the second decision in genuinely changed live paths',
              'fit_target': target, 'calibration_margins': margins,
              'effect_member_initializations': EFFECT_ENSEMBLE_SEEDS if args.effect_ensemble else None,
              'state3_history_steps': args.history_steps,
              'enabled_state3_clocks': [85, 115] if args.late_only else [85, 105, 115],
              'anchor_proofs': {str(p): sha256(p / 'verification.json') for p in (args.anchor_paired or [])},
              'paired_proofs': {str(p): sha256(p / 'verification.json') for p in args.paired},
              'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}})
    table = args.out / 'training_targets.npz'
    np.savez_compressed(table, **data)
    predictions = np.empty_like(data['outcomes'], dtype=np.float32)
    for fold in folds:
        held = np.isin(data['seed'], fold)
        if anchor is None:
            model = trainer(data, ~held)
        else:
            earlier = ~np.isin(anchor['seed'], fold)
            assert earlier.any()
            initial = train_outcomes(anchor, earlier)
            model = train_outcomes(data, ~held, initial, model_inputs(anchor, earlier))
        with torch.inference_mode():
            predictions[held] = model.ranking(*model_inputs(data, held)).numpy()
    by_margin = [evaluate(predictions, data['outcomes'], margin) for margin in margins]
    best = max(by_margin, key=lambda r: (r['rescues']-2*r['regressions']-.6*r['unmeasured'],r['rescues'],r['margin']))
    all_rows = np.ones(len(data['seed']), dtype=bool)
    if anchor is None:
        second = trainer(data, all_rows)
    else:
        earlier = np.ones(len(anchor['seed']), dtype=bool)
        initial = train_outcomes(anchor, earlier)
        second = train_outcomes(data, all_rows, initial, model_inputs(anchor, earlier))
    second.margin = best['margin']
    with torch.inference_mode():
        fitted_scores = second.ranking(*model_inputs(data, all_rows)).numpy()
    fitted = evaluate(fitted_scores, data['outcomes'], best['margin'])
    combined = FollowupPolicy(second, args.history_steps).eval()
    if args.late_only:
        combined.stage5_state3_ages = [85, 115]
    checkpoint = args.out / 'followup.ts'
    torch.jit.script(combined).save(str(checkpoint))
    restored = torch.jit.load(str(checkpoint)).eval()
    assert restored.stage5_state3_ages == combined.stage5_state3_ages
    assert restored.state3_history_steps == args.history_steps
    with torch.inference_mode():
        for j in range(len(data['seed'])):
            x, p, age, elapsed, previous = model_inputs(data, j)
            call = (x, p, int(age), int(elapsed), previous)
            assert int(restored.state3_context_logits(*call)[0].argmax()) == 17
            assert torch.equal(restored.state3_followup_logits(*call)[0], combined.state3_followup_logits(*call)[0])
    scores = args.out / 'followup_out_of_fold.npy'
    np.save(scores, predictions)
    assert registry() == panel
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': STEPS * (1 + len(folds)) * (
                  len(EFFECT_ENSEMBLE_SEEDS) if args.effect_ensemble else 2 if anchor is not None else 1),
              'actual_first_paths': len(data['seed']),
              'actual_native_second_labels': int((data['outcomes'] >= 0).sum()), 'actual_seed_roots': len(roots),
              'training_targets_sha256': sha256(table), 'registered_final_panels': panel,
              'models': {'followup': {'checkpoint_sha256': sha256(checkpoint), 'changed_path_calibration': best,
                                      'exact_fitted_path_choices': fitted,
                                      'all_margins': by_margin, 'out_of_fold_scores_sha256': sha256(scores)}}})
    print('second decision path calibration', best, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired', type=Path, nargs='+', required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    objectives = parser.add_mutually_exclusive_group()
    objectives.add_argument('--wide', action='store_true')
    objectives.add_argument('--effects', action='store_true')
    objectives.add_argument('--balance-effects', action='store_true')
    objectives.add_argument('--shared-effects', action='store_true')
    objectives.add_argument('--effect-ensemble', action='store_true')
    objectives.add_argument('--shared-movement', action='store_true')
    parser.add_argument('--conservative-margin', action='store_true')
    parser.add_argument('--late-only', action='store_true')
    parser.add_argument('--history-steps', type=int, choices=(HISTORY, 32), default=HISTORY)
    parser.add_argument('--anchor-paired', type=Path, nargs='+')
    args = parser.parse_args()
    assert not args.anchor_paired or (args.wide and not args.late_only and set(args.anchor_paired).issubset(args.paired))
    main(args)
