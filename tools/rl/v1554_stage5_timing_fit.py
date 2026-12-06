"""Fit a separate first-hit timing predictor and audit its first proposed moment."""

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
from tools.rl.v1508_early_stage_paired_endings import NATURAL
from touhou_rl.training_arena.logic import sha256

UPDATES = 3000
THRESHOLDS = (.90, .95, .99, .999)


class Timing(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('centre', torch.zeros(594))
        self.register_buffer('scale', torch.ones(594))
        self.head = nn.Sequential(nn.Linear(594, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))

    @torch.jit.export
    def context(self, x, phi_action):
        return torch.cat((x.clamp(-8., 8.), nn.functional.one_hot(phi_action // 4, 18).to(x.dtype)), -1)

    def forward(self, x, phi_action):
        raw = self.context(x, phi_action)
        return self.head(((raw - self.centre) / self.scale).clamp(-8., 8.)).squeeze(-1)


def dense_eval(model, info):
    run = NATURAL / f"campaign-{info['seed']}"
    assert sha256(run / 'episode.json') == info['source_record_sha256']
    ep = json.loads((run / 'episode.json').read_text())
    assert sha256(run / 'trajectory.npz') == ep['trajectory_sha256']
    with np.load(run / 'trajectory.npz', allow_pickle=False) as z:
        x = z['features']
        eligible = np.flatnonzero((z['stage'] == 5) & (x[:, 8] > .5))
        moves = z['action'][eligible]
    with torch.inference_mode():
        scores = torch.cat([model(torch.from_numpy(x[indices]), torch.from_numpy(a)).sigmoid()
            for indices, a in zip(np.array_split(eligible, (len(eligible) + 1023) // 1024),
                                  np.array_split(moves, (len(eligible) + 1023) // 1024))]).numpy()
    hit = info['native_first_hit_index']
    actual_window = (eligible >= hit - 10) & (eligible <= hit - 6) if hit is not None else np.zeros(len(eligible), bool)
    results = {}
    for threshold in THRESHOLDS:
        crossings = np.flatnonzero(scores >= threshold)
        first = int(eligible[crossings[0]]) if len(crossings) else None
        results[str(threshold)] = {'first_trigger': first, 'on_target_window': bool(len(crossings) and actual_window[crossings[0]]),
            'lead_decisions': hit - first if hit is not None and first is not None else None,
            'later_target_exists': bool((scores[actual_window] >= threshold).any()),
            'total_threshold_crossings': len(crossings)}
    return {'seed': info['seed'], 'actual_hit_index': hit, 'eligible_count': len(eligible), 'target_window_count': int(actual_window.sum()),
        'dense_first_trigger': results}


def main(data, direction, out):
    torch.set_num_threads(1)
    torch.manual_seed(1554)
    evidence = json.loads((data / 'verification.json').read_text())
    sources = {r['seed']: r for r in evidence['rows'] if r['reached5']}
    directions = json.loads((direction / 'plan.json').read_text())
    prior_grad = set(directions['gradient_roots'])
    roots = sorted(set(sources) - prior_grad)
    eval_seeds = [roots[i] for i in np.linspace(0, len(roots) - 1, 16, dtype=int)]
    grad_seeds = sorted(set(sources) - set(eval_seeds))
    assert len(eval_seeds) == len(set(eval_seeds)) == 16
    assert set(sources).isdisjoint(directions['selection_roots_never_gradient'] + directions['fresh_validation_roots'])
    archive = data / 'observed_timing.npz'
    assert evidence['data_sha256'] == sha256(archive)
    with np.load(archive, allow_pickle=False) as z:
        train = np.isin(z['seed'], grad_seeds)
        x = torch.from_numpy(z['features'][train])
        action = torch.from_numpy(z['Phi_action'][train])
        label = torch.from_numpy(z['first_hit_window'][train])
    pos, neg = torch.nonzero(label).flatten(), torch.nonzero(~label).flatten()
    assert len(pos) > 100 and len(neg) > len(pos)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'data_sha256': sha256(archive), 'training_roots': grad_seeds, 'timing_only_holdout_roots': eval_seeds,
        'updates': UPDATES, 'thresholds_predeclared': THRESHOLDS, 'first_crossing_on_all_eligible_states': True,
        'inference_uses_only_current_state_and_current_Phi_action': True, 'frozen_direction_evaluations_unchanged': True,
        'result_scope': 'offline actual first-hit timing under Phi; never a changed action or full-campaign gain'})
    model = Timing()
    with torch.no_grad():
        raw = model.context(x, action)
        model.centre.copy_(raw.mean(0))
        model.scale.copy_(raw.std(0).clamp_min(.05))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.001)
    g = torch.Generator().manual_seed(1554)
    progress = []
    for step in range(1, UPDATES + 1):
        sample = torch.cat((pos[torch.randint(len(pos), (48,), generator=g)], neg[torch.randint(len(neg), (144,), generator=g)]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[sample], action[sample]), label[sample].float())
        loss.backward()
        optimizer.step()
        if step % 500 == 0:
            progress.append({'step': step, 'actual_minibatch_CE': float(loss.detach())})
    model.eval()
    torch.jit.script(model).save(str(out / 'timing.ts'))
    torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict()}, out / 'last.pt')
    scripted = torch.jit.load(str(out / 'timing.ts')).eval()
    frozen = torch.load(out / 'last.pt', weights_only=False, map_location='cpu')
    counts = [int(v['step']) for v in frozen['optimizer_state']['state'].values()]
    assert counts == [UPDATES] * 6 and all(torch.equal(v, scripted.state_dict()[k]) for k, v in frozen['model_state'].items())
    checks = [dense_eval(scripted, sources[s]) for s in eval_seeds]
    totals = {}
    for threshold in THRESHOLDS:
        d = [r['dense_first_trigger'][str(threshold)] for r in checks]
        totals[str(threshold)] = {'roots_with_proposal': sum(r['first_trigger'] is not None for r in d),
            'first_proposal_in_actual_window': sum(r['on_target_window'] for r in d),
            'some_proposal_in_actual_window': sum(r['later_target_exists'] for r in d)}
    save_json(out / 'verification.json', {'epochs_are_actual_minibatch_optimizer_steps': counts,
        'actual_supervised_updates': UPDATES, 'timing_checkpoint_sha256': sha256(out / 'timing.ts'),
        'training_positive_rows': len(pos), 'training_negative_rows': len(neg), 'plan_sha256': sha256(out / 'plan.json'),
        'dense_total_observations': sum(r['eligible_count'] for r in checks), 'dense_eval': checks, 'totals': totals,
        'loss_samples': progress, 'no_policy_intervention_executed': True, 'goal_complete': False})
    print('timing first-trigger diagnostic', totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'direction', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.data, args.direction, args.out)
