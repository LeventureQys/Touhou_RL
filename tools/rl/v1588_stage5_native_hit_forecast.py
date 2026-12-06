"""Fit current-observation forecasts of frozen Phi's native stage-five hits."""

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

SEEDS = tuple(range(37400, 37432))
HORIZONS = (16, 32, 64)
STEPS = 1200


def read(path):
    return json.loads(path.read_text())


def native_hit_distances(features, stages):
    """Frames from the observation until the next actual mobile-to-hit transition."""
    hit = (stages[:-1] == 5) & (stages[1:] == 5)
    hit &= (features[:-1, 8] > .5) | (features[:-1, 11] > .5)
    hit &= features[1:, 10] > .5
    actions = np.flatnonzero(hit)
    indices = np.arange(len(stages))
    later = np.searchsorted(actions, indices)
    distance = np.full(len(stages), np.iinfo(np.int32).max, np.int32)
    found = later < len(actions)
    distance[found] = 2 * (1 + actions[later[found]] - indices[found])
    return distance, actions


class HitForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('features', torch.tensor(list(range(16)) + list(range(339, 576))))
        self.register_buffer('mean', torch.zeros(271))
        self.register_buffer('scale', torch.ones(271))
        self.network = nn.Sequential(nn.Linear(271, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))

    @torch.jit.export
    def context(self, obs, action):
        move = nn.functional.one_hot(action // 4, 18).to(obs.dtype)
        return torch.cat((obs.index_select(-1, self.features), move), -1)

    def forward(self, obs, action):
        standardized = ((self.context(obs, action) - self.mean) / self.scale).clamp(-8., 8.)
        return self.network(standardized)


def collect(cohort, proposals, out):
    split, evidence = [read(cohort / n) for n in ('plan.json', 'verification.json')]
    branches = read(proposals / 'verification.json')
    branch_plan = read(proposals / 'plan.json')
    assert split['disjoint_from_development_validation_and_final'] and tuple(split['seeds']) == SEEDS
    assert set(SEEDS).isdisjoint(split['known_seeds_excluded_from_allocation'])
    assert tuple(r['seed'] for r in evidence['rows']) == SEEDS and branches['training_only']
    cases = {c['seed']: c for c in branch_plan['cases']}
    terminal = {r['seed']: r for r in branches['scores']}
    assert set(cases) == set(terminal) <= set(SEEDS)
    groups, traces, paired = [], [], []
    for item in evidence['rows']:
        seed = item['seed']
        assert item['all_physical_actions_equal_reference']
        proof = cohort / 'audit' / f'campaign-{seed}' / 'verification.json'
        entry = {**item, 'audit': str(proof), 'audit_sha256': item['all_action_audit_sha256']}
        _, _, d = baseline(entry)
        x, stage, action = d['features'], d['stage'], d['action']
        outcome, hits = native_hit_distances(x, stage)
        indices, = np.nonzero((stage == 5) & (x[:, 8] > .5))
        assert len(indices) and np.all(np.diff(indices) >= 1)
        hits_with_window = int(np.unique(np.searchsorted(hits, indices[outcome[indices] <= 32])).size)
        groups.append({'seed': seed, 'normal_cleared': item['normal_cleared'], 'native_hits': len(hits),
            'native_hits_with_live_32f_window': hits_with_window, 'live_rows': len(indices),
            'positive_rows': [int((outcome[indices] <= h).sum()) for h in HORIZONS],
            'source_proof_sha256': sha256(proof)})
        traces.append((x[indices], action[indices], outcome[indices], np.full(len(indices), seed),
            np.searchsorted(hits, indices)))
        if seed in cases:
            c = cases[seed]['first_proposal']
            i = c['source_index']
            assert d['frame'][i - 1] == c['frame'] and i in indices
            r = terminal[seed]
            paired.append({'seed': seed, 'source_index': i, 'frames_until_Phi_hit': int(outcome[i]) if outcome[i] < 100000 else None,
                'Phi_clear': r['Phi_clear'], 'candidate_clear': r['candidate_clear'], 'arm': r['selected_arm']})
    features, action, distance, seed, hit = [np.concatenate(a) for a in zip(*traces)]
    file = out / 'native_hit_windows.npz'
    np.savez_compressed(file, features=features, action=action, distance=distance, seed=seed, hit=hit)
    proof = {'data_sha256': sha256(file), 'cohort_proof_sha256': sha256(cohort / 'verification.json'),
        'branch_proof_sha256': sha256(proposals / 'verification.json'), 'horizons_in_native_frames': HORIZONS,
        'eligible_native_observations': len(features), 'audited_source_roots': groups,
        'actual_first_proposal_outcomes': paired, 'native_hit_label': 'player state 0 or 3 to state 2 within the same stage',
        'training_roots_only': True, 'new_engine_steps': 0}
    save_json(out / 'data_proof.json', proof)
    return features, action, distance, seed, hit


def report(scores, truth, roots, hits, threshold):
    alerts = scores >= threshold
    unique_events = set(zip(roots[truth].tolist(), hits[truth].tolist()))
    warned = set(zip(roots[alerts & truth].tolist(), hits[alerts & truth].tolist()))
    return {'threshold': float(threshold), 'total_rows': len(truth), 'positive_rows': int(truth.sum()),
        'total_alerts': int(alerts.sum()), 'correct_alerts': int((alerts & truth).sum()),
        'native_events': len(unique_events), 'native_events_alerted': len(warned)}


def use_cached(cached, cohort, proposals, out):
    proof = read(cached / 'data_proof.json')
    file = cached / 'native_hit_windows.npz'
    assert proof['training_roots_only'] and proof['data_sha256'] == sha256(file)
    assert proof['cohort_proof_sha256'] == sha256(cohort / 'verification.json')
    assert proof['branch_proof_sha256'] == sha256(proposals / 'verification.json')
    for name in ('data_proof.json', 'native_hit_windows.npz'):
        shutil.copy2(cached / name, out / name)
    with np.load(out / file.name, allow_pickle=False) as saved:
        rows = tuple(saved[k] for k in ('features', 'action', 'distance', 'seed', 'hit'))
    assert len(rows[0]) == proof['eligible_native_observations'] and set(rows[3].tolist()) == set(SEEDS)
    return rows


def fit(cohort, proposals, out, cached=None):
    torch.set_num_threads(2)
    torch.manual_seed(1588)
    rng = np.random.default_rng(1588)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    x, actions, distance, roots, event = collect(cohort, proposals, out) if cached is None else use_cached(cached, cohort, proposals, out)
    eval_roots = SEEDS[3::4]
    check = np.isin(roots, eval_roots)
    train = ~check
    truth = distance[:, None] <= np.asarray(HORIZONS)
    x, actions, y = torch.from_numpy(x), torch.from_numpy(actions), torch.from_numpy(truth).float()
    model = HitForecast()
    with torch.no_grad():
        encoded = model.context(x[train], actions[train])
        model.mean.copy_(encoded.mean(0))
        model.scale.copy_(encoded.std(0).clamp_min(.02))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    ids = np.flatnonzero(train)
    positives = np.flatnonzero(train & truth[:, 2])
    negative = np.flatnonzero(train & ~truth[:, 2])
    save_json(out / 'plan.json', {'train_roots': sorted(set(roots[train].tolist())), 'hazard_only_eval_roots': list(eval_roots),
        'optimizer_steps': STEPS, 'horizons': HORIZONS, 'native_data_sha256': sha256(out / 'native_hit_windows.npz'),
        'Phi_sha256': sha256(REFERENCE), 'source_sha256': sha256(__file__),
        'sampled_batch': '256 near-hit rows and 768 other rows with weights restoring their native prevalence',
        'alert_budgets_from_train': [.01, .02, .05], 'verified_reused_dataset': str(cached) if cached is not None else None})
    loss_samples = []
    pop = len(positives) / len(ids)
    for i in range(1, STEPS + 1):
        batch = np.r_[rng.choice(positives, 256), rng.choice(negative, 768)]
        weights = torch.cat((torch.full((256,), pop / .25), torch.full((768,), (1 - pop) / .75)))[:, None]
        optimizer.zero_grad(set_to_none=True)
        output = model(x[batch], actions[batch])
        loss = (nn.functional.binary_cross_entropy_with_logits(output, y[batch], reduction='none') * weights).mean()
        loss.backward()
        optimizer.step()
        if i == 1 or i % 300 == 0:
            loss_samples.append({'update': i, 'weighted_BCE': float(loss.detach())})
    model.eval()
    exported = out / 'hit_forecast.ts'
    torch.jit.script(model).save(str(exported))
    torch.save(optimizer.state_dict(), out / 'optimizer.pt')
    recorded = torch.load(out / 'optimizer.pt', weights_only=True)
    steps = [int(v['step']) for v in recorded['state'].values()]
    assert steps == [STEPS] * 6
    old = torch.jit.load(str(exported)).eval()
    assert all(torch.equal(v, old.state_dict()[k]) for k, v in model.state_dict().items())
    with torch.inference_mode():
        logits = np.concatenate([old(a, b).numpy() for a, b in zip(x.split(4096), actions.split(4096))])
    acts = actions.numpy() // 4
    risk = -x.numpy()[np.arange(len(x)), 339 + 3 * acts]
    metrics = {}
    for k, horizon in enumerate(HORIZONS):
        metrics[horizon] = {
            name: {str(frac): report(s[check], truth[check, k], roots[check], event[check],
                np.quantile(s[train], 1-frac)) for frac in (.01, .02, .05)}
            for name, s in (('learned_hazard', logits[:, k]), ('native_H16_clearance', risk))}
    result = {'actual_New_Adam_steps': STEPS, 'all_optimizer_steps': steps, 'observations_train': int(train.sum()),
        'observations_hazard_only_eval': int(check.sum()), 'checkpoint_sha256': sha256(exported),
        'native_event_alerts': metrics, 'loss_samples': loss_samples, 'full_campaign_policy_evaluated': False}
    save_json(out / 'verification.json', result)
    print('stage5 native hit forecast verified', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'proposals', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--cached', type=Path)
    args = parser.parse_args()
    fit(args.cohort, args.proposals, args.out, args.cached)
