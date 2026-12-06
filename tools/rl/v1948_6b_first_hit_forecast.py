"""Learn when to query a 6B move from observed initial hit windows."""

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
from tools.rl.v1934_state3_replication_6b_choice_sweep import alive_to_hit
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS, REPLICATION_FOLLOWUP_TRAINING


LEAD_MIN, LEAD_MAX = 12, 20
HISTORY = 8
STEPS = 800
THRESHOLDS = (.5, .7, .85, .95, .98, .99, .995, .999, 1.)


def geometry_input(now, earlier, action, elapsed):
    current = now[:, 339:393].reshape(-1, 18, 3)
    delta = (current - earlier[:, 339:393].reshape(-1, 18, 3)).clip(-2., 2.)
    indexes = np.arange(len(now)), action // 4
    phase = now[:, 394:490].reshape(-1, 4, 24)
    boss = (phase[:, :, 0] > .5) & (phase[:, :, 1] > .5)
    interpreter = (phase[:, :, 5:9] * boss[:, :, None]).sum(1).clip(-2., 2.)
    parts = (now[:, :8], current[indexes], delta[indexes], current.min(1), current.max(1),
             delta.min(1), delta.max(1), now[:, :2] - earlier[:, :2], interpreter, elapsed[:, None] / 12000.)
    return np.concatenate(parts, axis=1).astype(np.float32)


def collect(cohort, panel):
    plan, proof = (read(cohort / f'{n}.json') for n in ('plan', 'verification'))
    seeds = list(REPLICATION_FOLLOWUP_TRAINING)
    assert plan['training_only'] and proof['training_only'] and plan['registered_final_panels'] == panel
    assert plan['seeds'] == seeds == [r['seed'] for r in proof['rows']]
    assert set(seeds).isdisjoint(FOLLOWUP_SCREEN_SEEDS)
    assert proof['all_actions_are_frozen_reference'] and proof['all_reached_6B']
    assert plan['Phi_sha256'] == sha256(REFERENCE) and plan['simulator_sha256'] == sha256(BINARY)
    records, groups = [], []
    for row in proof['rows']:
        seed = row['seed']
        source = Path(row['source'])
        assert source == cohort / 'Phi' / f'campaign-{seed}'
        episode = read(source / 'episode.json')
        assert episode['natural_start'] and episode['warm_prefix'] is None and not episode['continues']
        assert sha256(source / 'episode.json') == row['record_sha256']
        assert sha256(source / 'trajectory.npz') == episode['trajectory_sha256'] == row['trajectory_sha256']
        with np.load(source / 'trajectory.npz', allow_pickle=False) as q:
            x, stage = q['features'], q['stage']
            alive, hits = alive_to_hit(x, stage, episode['final_state']['player_state'])
            active = np.flatnonzero(stage == 7)
            start, end = int(active[0]), int(active[-1])
            hit = int(hits[0]) if len(hits) else None
            candidates = np.flatnonzero((stage == 7) & alive)
            candidates = candidates[candidates <= (hit if hit is not None else end)]
            elapsed = candidates - start
            features = geometry_input(x[candidates], x[np.maximum(start, candidates - HISTORY)],
                                      q['action'][candidates], elapsed)
            lead = np.full(len(candidates), -1, dtype=np.int64) if hit is None else hit - candidates
            target = (lead >= LEAD_MIN) & (lead <= LEAD_MAX)
        groups.append({'seed': seed, 'first_observed_hit': hit, 'has_actionable_window': bool(target.any()),
                       'stage_entry': start, 'decisions': len(features), 'Phi_clear': row['normal_cleared']})
        records.append((np.full(len(candidates), seed), elapsed, features, lead, target))
    data = dict(zip(('seed', 'elapsed', 'features', 'lead', 'target'), map(np.concatenate, zip(*records))))
    return data, groups


class Forecast(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer('mean', features.mean(0))
        self.register_buffer('scale', features.std(0, unbiased=False).clamp(min=.05))
        width = features.shape[1]
        self.network = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.network(((x - self.mean) / self.scale).clamp(-6., 6.)).squeeze(-1)


def fit(features, target):
    torch.manual_seed(1948)
    model = Forecast(features).eval()
    positives = torch.nonzero(target).flatten()
    negatives = torch.nonzero(~target).flatten()
    assert len(positives) > 0 and len(negatives) > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.1)
    for _ in range(STEPS):
        p = positives[torch.randint(len(positives), (64,))]
        n = negatives[torch.randint(len(negatives), (192,))]
        indexes = torch.cat((p, n))
        loss = F.binary_cross_entropy_with_logits(model(features[indexes]), target[indexes].float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert all(int(v['step']) == STEPS for v in optimizer.state.values())
    return model


def outcomes(data, groups, enabled):
    rows = []
    for group in groups:
        candidates = np.flatnonzero(enabled & (data['seed'] == group['seed']))
        if not len(candidates):
            rows.append({'seed': group['seed'], 'trigger': None, 'lead': None, 'status': 'no_trigger'})
            continue
        first = candidates[0]
        lead = int(data['lead'][first])
        if lead < 0:
            kind = 'no_hit'
        elif lead > LEAD_MAX:
            kind = 'early'
        elif lead < LEAD_MIN:
            kind = 'late'
        else:
            kind = 'within_window'
        rows.append({'seed': group['seed'], 'trigger': int(data['elapsed'][first]), 'lead': lead, 'status': kind})
    return {kind: sum(r['status'] == kind for r in rows) for kind in ('within_window', 'early', 'late', 'no_hit', 'no_trigger')}, rows


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    data, groups = collect(args.cohort, panel)
    features, target = map(torch.from_numpy, (data['features'], data['target']))
    scores = np.empty(len(target), np.float32)
    elapsed_trigger = np.zeros(len(target), dtype=bool)
    roots = list(REPLICATION_FOLLOWUP_TRAINING)
    folds = [roots[i::4] for i in range(4)]
    for fold in folds:
        held = np.isin(data['seed'], fold)
        model = fit(features[~held], target[~held])
        with torch.inference_mode():
            scores[held] = model(features[held]).sigmoid().numpy()
        exact = [g['first_observed_hit'] - g['stage_entry'] - 16 for g in groups
                 if g['seed'] not in fold and g['has_actionable_window']]
        elapsed_trigger[held] = data['elapsed'][held] >= np.median(exact)
    measured = []
    for threshold in THRESHOLDS:
        result, _ = outcomes(data, groups, scores > threshold)
        measured.append({'threshold': threshold, **result})
    def value(r):
        return r['within_window'] - 2 * (r['early'] + r['no_hit']) - r['late'], r['within_window'], r['threshold']
    best = max(measured, key=value)
    _, choices = outcomes(data, groups, scores > best['threshold'])
    baseline, _ = outcomes(data, groups, elapsed_trigger)
    actor = fit(features, target)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    checkpoint = args.out / 'forecast.ts'
    torch.jit.script(actor).save(str(checkpoint))
    restored = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    with torch.inference_mode():
        assert torch.equal(restored(features[:128]), actor(features[:128]))
    table = args.out / 'training_windows.npz'
    np.savez_compressed(table, **data, out_of_fold_scores=scores)
    assert registry() == panel
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True, 'model_runs_on_native_observation': True,
              'actual_gradient_updates': (len(folds) + 1) * STEPS, 'actual_natural_campaigns': len(groups),
              'actual_observed_candidate_decisions': len(target), 'actual_positive_windows': int(target.sum()),
              'actual_game_policies_run': 0, 'whole_seed_folds': folds, 'source_cohort_sha256': sha256(args.cohort / 'verification.json'),
              'registered_final_panels': panel, 'training_windows_sha256': sha256(table), 'checkpoint_sha256': sha256(checkpoint),
              'held_first_trigger': best, 'held_elapsed_only': baseline, 'all_thresholds': measured,
              'chosen_whole_seed_events': choices, 'source_groups': groups})
    print('6B first hit forecast', best, 'elapsed-only', baseline, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
