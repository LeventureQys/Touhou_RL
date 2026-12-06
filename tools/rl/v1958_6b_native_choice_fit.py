"""Train a shared movement scorer on complete terminal effects in 6B."""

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
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1948_6b_first_hit_forecast import HISTORY, geometry_input
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS, REPLICATION_FOLLOWUP_TRAINING
from touhou_rl.v400.teacher.motion import MOVES


STEPS = 650
MARGINS = (.025, .1, .2, .35, .5, .7, .85, .95, .99, 1.)


def movement_input(state, past, action, elapsed):
    context = geometry_input(state, past, action, elapsed)
    geometry = state[:, 339:393].reshape(-1, 18, 3)
    original = geometry[np.arange(len(state)), action // 4]
    delta = (geometry - past[:, 339:393].reshape(-1, 18, 3)).clip(-2., 2.)
    moves = np.asarray([(dx, dy, focus) for focus in (0, 1) for dx, dy in MOVES], np.float32)
    return np.concatenate((np.broadcast_to(context[:, None, :], (len(state), 18, context.shape[1])),
                           (geometry - original[:, None]).clip(-2., 2.), delta,
                           np.broadcast_to(moves, (len(state), *moves.shape))), axis=2)


def collect(cohort, paired, panel):
    plan, proof = (read(cohort / f'{n}.json') for n in ('plan', 'verification'))
    assert plan['training_only'] and proof['training_only'] and plan['registered_final_panels'] == panel
    assert plan['seeds'] == list(REPLICATION_FOLLOWUP_TRAINING)
    assert proof['all_actions_are_frozen_reference'] and proof['all_reached_6B']
    roots = {row['seed']: row for row in proof['rows']}
    cohort_sha = sha256(cohort / 'verification.json')
    cases = {}
    for folder in paired:
        spec, checked = (read(folder / f'{n}.json') for n in ('plan', 'verification'))
        assert spec['training_only'] and checked['training_only'] and spec['stage'] == 7
        assert spec['source_cohort_sha256'] == cohort_sha and spec['registered_final_panels'] == panel
        assert spec['Phi_sha256'] == sha256(REFERENCE) and spec['binary_sha256'] == sha256(BINARY)
        assert checked['actual_native_full_replays'] == 19 * len(checked['rows'])
        assert checked['private_audio_configs_muted'] == 2 * checked['actual_native_full_replays']
        for row in checked['rows']:
            seed, index = row['seed'], row['source_index']
            assert seed in roots and seed not in FOLLOWUP_SCREEN_SEEDS
            baseline = roots[seed]
            source = Path(baseline['source'])
            assert source == cohort / 'Phi' / f'campaign-{seed}'
            assert sha256(source / 'episode.json') == baseline['record_sha256']
            assert sha256(source / 'trajectory.npz') == baseline['trajectory_sha256']
            with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
                stage = d['stage']
                start = int(np.flatnonzero(stage == 7)[0])
                action = int(d['action'][index])
                assert 0 <= action < 72 and (stage[index:index + 4] == 7).all()
                features = d['features']
                now = features[index].copy()
                before = features[max(start, index - HISTORY)].copy()
            labels = np.full(19, -1, dtype=np.int8)
            for arm in row['arms']:
                episode = Path(arm['source']) / 'episode.json'
                assert sha256(episode) == arm['episode_sha256']
                assert arm['native_full576_replayed'] and arm['full_final_state_status_equal']
                assert arm['all_NN_actions_masks_memory_rewards_equal'] and arm['origin_stage'] == 7
                record = read(episode)
                assert record['source'] == str(source) and record['source_index'] == index
                assert record['source_record_sha256'] == baseline['record_sha256']
                assert record['source_trajectory_sha256'] == baseline['trajectory_sha256']
                assert record['normal_cleared'] == arm['normal_cleared']
                forced = record['forced_action']
                if forced is None:
                    assert arm['arm'] == 'Phi' and arm['baseline_exact_source_suffix']
                    option = 0
                else:
                    assert record['initial_forced_frames'] == 8 and 0 <= forced < 72 and forced % 4 == action % 4
                    option = forced // 4 + 1
                assert labels[option] == -1
                labels[option] = int(arm['normal_cleared'])
            assert (labels >= 0).all() and labels[0] == int(baseline['normal_cleared']) == row['Phi_clear']
            assert (seed, index) not in cases
            cases[seed, index] = (seed, index, now, before, action, index - start, labels)
    fields = ('seed', 'index', 'state', 'past', 'action', 'elapsed', 'outcomes')
    return dict(zip(fields, map(np.stack, zip(*cases.values()))))


class ChoiceModel(nn.Module):
    def __init__(self, training):
        super().__init__()
        self.register_buffer('center', training.mean(dim=(0, 1)))
        self.register_buffer('scale', training.std(dim=(0, 1), unbiased=False).clamp(min=.05))
        self.network = nn.Sequential(nn.Linear(training.shape[-1], 16), nn.SiLU(), nn.Linear(16, 3))
        self.margin = 1.

    def forward(self, features):
        return self.network(((features - self.center) / self.scale).clamp(-6., 6.))

    @torch.jit.export
    def advantage(self, features):
        probabilities = self(features).softmax(-1)
        return probabilities[..., 2] - 2. * probabilities[..., 0]


def fit(features, effects, balanced):
    torch.manual_seed(1958)
    actor = ChoiceModel(features).eval()
    weight = None
    if balanced:
        counts = torch.bincount(effects.flatten(), minlength=3).clamp(min=1)
        weight = (counts.sum() / counts).sqrt()
    optim = torch.optim.AdamW(actor.parameters(), lr=.003, weight_decay=.15)
    for _ in range(STEPS):
        logits = actor(features).flatten(0, 1)
        loss = F.cross_entropy(logits, effects.flatten(), weight=weight)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    assert all(int(v['step']) == STEPS for v in optim.state.values())
    return actor


def evaluate(scores, endings, margin):
    best = scores.argmax(axis=1)
    moves = np.where(scores[np.arange(len(scores)), best] > margin, best + 1, 0)
    actual = endings[np.arange(len(scores)), moves]
    reference = endings[:, 0]
    return {'margin': margin, 'interventions': int((moves > 0).sum()), 'rescues': int((actual > reference).sum()),
            'regressions': int((actual < reference).sum())}, moves


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    data = collect(args.cohort, args.paired, panel)
    groups = sorted(set(data['seed'].tolist()))
    assert len(groups) >= 4
    folds = [groups[i::4] for i in range(4)]
    packed = movement_input(*(data[k] for k in ('state', 'past', 'action', 'elapsed')))
    x = torch.from_numpy(packed)
    labels = torch.from_numpy(data['outcomes'][:, 1:] - data['outcomes'][:, :1] + 1).long()
    scores = np.zeros(labels.shape, np.float32)
    for fold in folds:
        held = np.isin(data['seed'], fold)
        actor = fit(x[~held], labels[~held], args.balance)
        with torch.inference_mode():
            scores[held] = actor.advantage(x[held]).numpy()
    margins = [evaluate(scores, data['outcomes'], limit)[0] for limit in MARGINS]
    best = max(margins, key=lambda r: (r['rescues'] - 2 * r['regressions'], r['rescues'], r['margin']))
    _, held_choices = evaluate(scores, data['outcomes'], best['margin'])
    actor = fit(x, labels, args.balance)
    actor.margin = best['margin']
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    table, checkpoint = args.out / 'native_outcomes.npz', args.out / 'choice.ts'
    np.savez_compressed(table, **data, out_of_fold_scores=scores, held_choices=held_choices)
    torch.jit.script(actor).save(str(checkpoint))
    restored = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    with torch.inference_mode():
        frozen = restored.advantage(x)
        assert torch.equal(frozen, actor.advantage(x)) and restored.margin == best['margin']
    fitted, _ = evaluate(frozen.numpy(), data['outcomes'], best['margin'])
    assert registry() == panel
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': (len(folds) + 1) * STEPS, 'actual_native_origins': len(x),
              'actual_native_labels': int(data['outcomes'].size), 'whole_seed_folds': folds, 'class_balance': args.balance,
              'native_outcomes_sha256': sha256(table), 'checkpoint_sha256': sha256(checkpoint),
              'source_cohort_sha256': sha256(args.cohort / 'verification.json'),
              'paired_proofs': {str(p): sha256(p / 'verification.json') for p in args.paired},
              'registered_final_panels': panel, 'held': best, 'fitted': fitted, 'all_margins': margins})
    print('6B native movement effects', best, fitted, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--paired', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--balance', action='store_true')
    main(parser.parse_args())
