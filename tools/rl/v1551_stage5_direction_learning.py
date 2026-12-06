"""Learn one causal stage-five correction from paired complete endings."""

import argparse
import copy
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
from tools.rl.v1550_stage5_direction_contrasts import ARMS, PREVIOUS_ROOTS
from touhou_rl.training_arena.logic import sha256

FIRST = Path('.tmp_v1509_early_stage_paired_audit_20261202/verification.json')
PILOT = Path('.tmp_v1548_stage5_paired_pilot_20261202/verification.json')
UPDATES = 2500


class Stage5Gate(WestGate):
    def __init__(self):
        super().__init__(use_phase=True)
        self.head = nn.Sequential(nn.Linear(211, 16), nn.Tanh(), nn.Linear(16, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('positive_support', torch.zeros(2, 1, 211))
        self.register_buffer('valid_support', torch.zeros(2, 1, dtype=torch.bool))

    @torch.jit.export
    def predict(self, features, prior):
        x = self.normalized(features, prior)
        logits = self.head(x).unflatten(-1, (2, 3))
        probs = logits.softmax(-1)
        squared = (x[..., None, None, :] - self.positive_support).square().mean(-1)
        distance = squared.masked_fill(~self.valid_support, float('inf')).amin(-1)
        eligible = ((features[..., 165] > .5) & (features[..., 8] > .5)).unsqueeze(-1)
        take = eligible & (probs[..., 2] >= .75) & (probs[..., 0] <= .1) & (distance <= .075)
        value = (probs[..., 2] - 2. * probs[..., 0]).masked_fill(~take, -float('inf'))
        choice = torch.where(take.any(-1), value.argmax(-1) + 1, torch.zeros_like(value.argmax(-1)))
        return probs, distance, choice


def plan(fit, branch, out):
    protocol = json.loads((fit / 'protocol.json').read_text())
    definition = json.loads((branch / 'plan.json').read_text())
    assert sha256(fit / 'protocol.json') == definition['fit_protocol_sha256']
    seeds = sorted(list(PREVIOUS_ROOTS) + [r['seed'] for r in definition['roots']])
    excluded = protocol['selection_roots_never_gradient'] + protocol['fresh_validation_roots']
    assert len(seeds) == len(set(seeds)) == 24 and set(seeds).isdisjoint(excluded)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'branch_plan_sha256': sha256(branch / 'plan.json'),
        'previous_proofs_sha256': {str(p): sha256(p) for p in (FIRST, PILOT)},
        'gradient_roots': seeds, 'selection_roots_never_gradient': protocol['selection_roots_never_gradient'],
        'fresh_validation_roots': protocol['fresh_validation_roots'], 'seed': 1551, 'updates_each': UPDATES,
        'arms': list(ARMS), 'gradient_targets': 'actual paired full-ending delta for each direction',
        'models': ['terminal', 'bounded'], 'anchor_loss_weight': 1.,
        'winner_bounds': 'only training-side audited Phi wins; factual no positive delta; do not impute an untested action ending',
        'eligible_scope': 'once per campaign, stage5 PS0, physical8frames, original focus, shot, Bomb; frozen Phi afterward',
        'thresholds': {'p_rescue_min': .75, 'p_harm_max': .1, 'positive_squared_distance_max': .075},
        'tie_break': 'highest P(rescue)-2*P(harm), then North8',
        'stage5_selection': 'same natural14, paired gain then regressions then interventions; best with positive gain and no regressions enters fresh validation',
        'source_sha256': sha256(__file__)})


def measured(branch, p):
    proof = json.loads((branch / 'verification.json').read_text())
    assert proof['plan_sha256'] == p['branch_plan_sha256'] == sha256(branch / 'plan.json')
    assert proof['actual_new_branches'] == 32 and proof['all_changed_endings_replayed']
    previous = [json.loads(q.read_text()) for q in (FIRST, PILOT)]
    assert all(sha256(q) == p['previous_proofs_sha256'][str(q)] for q in (FIRST, PILOT))
    cases = [x for x in previous[0]['arms'] + previous[1]['checks'] + proof['checks']
        if x['origin_stage'] == 5 and x['arm'] in ARMS]
    by_seed = {(r['seed'], r['arm']): r for r in cases}
    assert len(cases) == len(by_seed) == 2 * len(p['gradient_roots'])
    features, delta, infos = [], [], []
    for seed in p['gradient_roots']:
        rows = [by_seed[seed, a] for a in ARMS]
        assert rows[0]['origin_native'] == rows[1]['origin_native'] and rows[0]['origin_state'] == rows[1]['origin_state']
        observed = []
        for row in rows:
            source = Path(row['source'])
            assert row['all_NN_actions_masks_memory_rewards_equal'] and row['episode_sha256'] == sha256(source / 'episode.json')
            ep = json.loads((source / 'episode.json').read_text())
            assert sha256(source / 'trajectory.npz') == ep['trajectory_sha256']
            with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
                observed.append(d['features'][0])
        assert np.array_equal(*observed)
        features.append(observed[0])
        delta.append([int(r['normal_cleared']) - int(r['original_clear']) for r in rows])
        infos.append({'seed': seed, 'origin_frame': rows[0]['origin_state']['frame'], 'outcomes': rows})
    return np.stack(features), np.array(delta, dtype=np.int64), infos


def bounds(fit, model, seeds):
    protocol = json.loads((fit / 'protocol.json').read_text())
    evidence = Path(protocol['survey']) / 'verification.json'
    assert sha256(evidence) == protocol['survey_sha256']
    candidates = [r for r in json.loads(evidence.read_text())['rows'] if r['normal_cleared'] and r['seed'] in seeds]
    anchors, rows = [], []
    with torch.no_grad():
        for info in candidates:
            source = Path(info['source'])
            assert sha256(source / 'episode.json') == info['record_sha256']
            assert sha256(source / 'trajectory.npz') == info['trajectory_sha256']
            ep = json.loads((source / 'episode.json').read_text())
            assert ep['final_native_status']['cleared'] == 1 and ep['final_native_status']['supervisor'] == 9
            with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
                x = d['features']
                eligible = (x[:, 165] > .5) & (x[:, 8] > .5)
                prior = nn.functional.one_hot(torch.from_numpy(d['action'][eligible]), 72).float()
                z = model.normalized(torch.from_numpy(x[eligible]), prior)
            z = torch.from_numpy(np.unique(z.numpy(), axis=0))
            positive = model.positive_support[model.valid_support]
            distance = torch.cat([(u[:, None] - positive).square().mean(-1).amin(-1) for u in z.split(512)])
            keep = torch.argsort(distance, stable=True)[:192]
            anchors.append(z[keep])
            rows.append({'seed': info['seed'], 'eligible_distinct': len(z), 'anchors': len(keep),
                'original_record_sha256': info['record_sha256']})
    return torch.cat(anchors), rows


def fit_arm(out, model, encoded, labels, anchors, x, priors, expected):
    out.mkdir()
    model = copy.deepcopy(model)
    opt = torch.optim.Adam(model.head.parameters(), lr=.001, weight_decay=.001)
    rng = torch.Generator().manual_seed(1551)
    weights = torch.tensor([4., 1., 1.])
    history = []
    for step in range(1, UPDATES + 1):
        opt.zero_grad(set_to_none=True)
        actual = nn.functional.cross_entropy(model.head(encoded).reshape(-1, 3), labels.flatten(), weight=weights)
        bound = torch.zeros(())
        if anchors is not None:
            logits = model.head(anchors[torch.randint(len(anchors), (192,), generator=rng)]).reshape(-1, 3)
            bound = (torch.logsumexp(logits, -1) - torch.logsumexp(logits[:, :2], -1)).mean()
        (actual + bound).backward()
        opt.step()
        if step % 500 == 0:
            history.append({'update': step, 'measured_triplet_CE': float(actual.detach()), 'winning_prefix_bound': float(bound.detach())})
    model.eval()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in expected.items())
    torch.jit.script(model).save(str(out / 'policy.ts'))
    torch.save({'model_state': model.state_dict(), 'optimizer_state': opt.state_dict()}, out / 'last.pt')
    exported = torch.jit.load(str(out / 'policy.ts')).eval()
    recorded = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    steps = [int(s['step']) for s in recorded['optimizer_state']['state'].values()]
    assert steps == [UPDATES] * 4
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in recorded['model_state'].items())
    with torch.inference_mode():
        for a, b in zip(x, priors):
            assert all(torch.equal(y, z) for y, z in zip(model.predict(a, b), exported.predict(a, b)))
        choices = exported.predict(x, priors)[2]
        selected = torch.where(choices > 0, labels.gather(1, (choices - 1).clamp_min(0)[:, None]).flatten() - 1, 0)
    save_json(out / 'verification.json', {'actual_supervised_updates': UPDATES, 'all_Adam_steps': steps,
        'checkpoint_sha256': sha256(out / 'policy.ts'), 'training_state_sha256': sha256(out / 'last.pt'),
        'frozen_non_head_tensors_and_script_export_verified': True, 'measured_inputs_torchscript_equal': len(x),
        'train_acted': int((choices > 0).sum()), 'train_selected_rescues': int((selected > 0).sum()),
        'train_selected_regressions': int((selected < 0).sum()), 'objective_history': history})


def train(fit, branch, out):
    torch.manual_seed(1551)
    p = json.loads((out / 'plan.json').read_text())
    assert p['source_sha256'] == sha256(__file__)
    features, delta, cases = measured(branch, p)
    np.savez_compressed(out / 'measured_pairs.npz', features=features, delta=delta, seed=np.array(p['gradient_roots']))
    save_json(out / 'measured_origins.json', {'cases': cases, 'source_proof_sha256': sha256(branch / 'verification.json')})
    x = torch.from_numpy(features)
    y = torch.from_numpy(delta + 1)
    model = Stage5Gate().eval()
    with torch.no_grad():
        prior = torch.stack([model.reference(v[:522])[0] for v in x])
        raw = model.context(x, prior)
        model.mean.copy_(raw.mean(0))
        model.scale.copy_(raw.std(0).clamp_min(.05))
        encoded = model.normalized(x, prior)
        model.positive_support = encoded.new_zeros((2, len(x), 211))
        model.valid_support = torch.zeros((2, len(x)), dtype=torch.bool)
        for arm in range(2):
            winning = encoded[y[:, arm] == 2]
            model.positive_support[arm, :len(winning)] = winning
            model.valid_support[arm, :len(winning)] = True
        assert model.valid_support.any()
    anchors, anchor_origins = bounds(fit, model, p['gradient_roots'])
    np.savez_compressed(out / 'winner_bound_context.npz', context=anchors.numpy())
    expected = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('head.')}
    for arm, inputs in (('terminal', None), ('bounded', anchors)):
        fit_arm(out / arm, model, encoded, y, inputs, x, prior, expected)
    save_json(out / 'verification.json', {'data_sha256': sha256(out / 'measured_pairs.npz'),
        'case_source_sha256': sha256(out / 'measured_origins.json'), 'anchors_sha256': sha256(out / 'winner_bound_context.npz'),
        'plan_sha256': sha256(out / 'plan.json'), 'winner_bound_origins': anchor_origins, 'anchor_rows': len(anchors),
        'real_gradient_origins': len(x), 'true_direction_targets': int(y.numel()),
        'counts_by_direction': {name: {str(k): int((delta[:, j] == k).sum()) for k in (-1, 0, 1)} for j, name in enumerate(ARMS)},
        'actual_supervised_updates': 2 * UPDATES, 'new_PPO_updates': 0, 'goal_complete': False})
    print('stage-five paired fitting complete', len(x), 'origins', len(anchors), 'winner bounds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'train'))
    for name in ('fit', 'branch', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    (plan if args.phase == 'plan' else train)(args.fit, args.branch, args.out)
