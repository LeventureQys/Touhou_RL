"""Fit West8 from measured endings and an independent pool of winning prefixes."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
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
from tools.rl.v1540_west8_trigger_survey import PROTOCOL
from touhou_rl.training_arena.logic import sha256

OLD = Path('.tmp_v1532_diverse_measured_pairs_20261202')
UPDATES = 2500


def protocol(survey, out):
    start = json.loads(PROTOCOL.read_text())
    survey_proof = json.loads((survey / 'verification.json').read_text())
    branch_plan = json.loads((survey / 'branch_plan.json').read_text())
    assert sha256(survey / 'branch_plan.json') == survey_proof['branch_plan_sha256']
    previous_fit = set(start['old_gradient_roots'] + start['new_gradient_allowed_roots'])
    branch_fit = {j['seed'] for j in branch_plan['jobs']}
    protected = start['old_selection_roots_never_gradient'] + start['new_selection_roots_never_gradient']
    surveyed = survey_proof['rows']
    available = [r for r in surveyed if r['seed'] not in previous_fit | branch_fit | set(protected)]
    new_selection = []
    for won in (False, True):
        roots = sorted(r['seed'] for r in available if r['normal_cleared'] == won)
        assert len(roots) >= 4
        new_selection.extend(roots[j] for j in np.linspace(0, len(roots) - 1, 4, dtype=int))
    selection = sorted(protected + new_selection)
    anchors = [r for r in surveyed if r['normal_cleared'] and r['seed'] not in selection]
    save_json(out / 'protocol.json', {'survey': str(survey), 'survey_sha256': sha256(survey / 'verification.json'),
        'branch_plan_sha256': survey_proof['branch_plan_sha256'], 'original_no_gradient_roots': sorted(protected),
        'new_selection_roots': sorted(new_selection), 'selection_roots_never_gradient': selection,
        'measured_gradient_allowed_roots': sorted(previous_fit | branch_fit),
        'anchor_roots': [r['seed'] for r in anchors], 'selection_rule': 'paired gain, then fewer regressions, then fewer interventions',
        'updates': UPDATES, 'matched_init_seed': 1542, 'arms': ['measured', 'winning_bound'],
        'anchor_objective': 'for audited Phi win, P(delta>0) is penalized without assigning a West8 fate',
        'base_case_selection': 'four wins and four losses from evenly spaced unused training roots by seed before new branch outcomes',
        'anchor_mining': 'up to256 distinct eligible observations per winning seed nearest to any measured positive in fixed normalized encoding',
        'fresh_validation_roots': start['new_validation_roots_never_gradient_or_model_selection'],
        'qualification': 'positive paired selection gain with zero regressions; selected frozen arm only to fresh validation'})


def measured(branches, p):
    proof = json.loads((OLD / 'verification.json').read_text())
    assert sha256(OLD / 'measured_pairs.npz') == proof['pairs_npz_sha256']
    with np.load(OLD / 'measured_pairs.npz', allow_pickle=False) as z:
        matrix, target, seed = z['features'], z['delta'], z['seed']
        assert np.array_equal(z['gradient_allowed'], np.isin(seed, p['measured_gradient_allowed_roots']))
    all_checks = json.loads((branches / 'verification.json').read_text())
    assert all_checks['all_outcomes_retained'] and all_checks['all_changed_endings_replayed']
    plan = json.loads((branches / 'plan.json').read_text())
    assert plan['branch_plan_sha256'] == p['branch_plan_sha256']
    assert len(all_checks['checks']) == len(plan['jobs'])
    x, y, roots = list(matrix), target.tolist(), seed.tolist()
    for check in all_checks['checks']:
        folder = Path(check['source'])
        assert check['all_NN_actions_masks_memory_rewards_equal'] and check['origin_stage'] == 4
        assert check['episode_sha256'] == sha256(folder / 'episode.json')
        row = json.loads((folder / 'episode.json').read_text())
        assert row['trajectory_sha256'] == sha256(folder / 'trajectory.npz')
        assert check['seed'] == row['seed'] and check['normal_cleared'] == row['normal_cleared']
        assert check['seed'] not in roots
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            x.append(data['features'][0].copy())
        y.append(int(check['normal_cleared']) - int(check['original_clear']))
        roots.append(check['seed'])
    train = np.isin(roots, p['measured_gradient_allowed_roots'])
    assert np.array_equal(~train, np.isin(roots, p['selection_roots_never_gradient']))
    return {'features': np.array(x, np.float32), 'delta': np.array(y, np.int64),
        'seed': np.array(roots, np.int64), 'gradient_allowed': train}


def anchor_job(job):
    info, mean, scale, centres = job
    torch.set_num_threads(1)
    source = Path(info['source'])
    assert sha256(source / 'episode.json') == info['record_sha256']
    assert sha256(source / 'trajectory.npz') == info['trajectory_sha256']
    original = json.loads((source / 'episode.json').read_text())
    assert original['final_native_status']['cleared'] == 1 and original['final_native_status']['supervisor'] == 9
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        features = z['features']
        indices = np.flatnonzero((features[:, 164] > .5) & (features[:, 8] > .5))
        moves = z['action'][indices] // 4
    columns = [0, 1, 2, 3, 4, 5, 8, 11, 13, 14, 15] + list(range(339, 393)) + list(range(394, 522))
    raw = np.concatenate((features[np.ix_(indices, columns)].clip(-8., 8.), np.eye(18, dtype=np.float32)[moves]), axis=1)
    context = ((raw - mean) / scale).clip(-8., 8.)
    distance = np.concatenate([((part[:, None] - centres) ** 2).mean(axis=-1).min(axis=-1)
        for part in np.array_split(context, (len(context) + 511) // 512)])
    _, unique = np.unique(context, axis=0, return_index=True)
    keep = unique[np.argsort(distance[unique], kind='stable')[:256]]
    return info['seed'], context[keep], indices[keep], distance[keep], len(indices)


def train(model, encoded, labels, flags, anchors, out, data_sha):
    out.mkdir(exist_ok=False)
    model = copy.deepcopy(model)
    baseline = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('head.')}
    opt = torch.optim.Adam(model.head.parameters(), lr=.001, weight_decay=.001)
    generator = torch.Generator().manual_seed(1543)
    weights = torch.tensor([4., 1., 1.])
    history = []
    for step in range(1, UPDATES + 1):
        opt.zero_grad(set_to_none=True)
        actual = nn.functional.cross_entropy(model.head(encoded[flags]), labels[flags], weight=weights)
        if anchors is not None:
            batch = anchors[torch.randint(len(anchors), (256,), generator=generator)]
            logits = model.head(batch)
            bound = (torch.logsumexp(logits, -1) - torch.logsumexp(logits[:, :2], -1)).mean()
            loss = actual + 5. * bound
        else:
            bound = None
            loss = actual
        loss.backward()
        opt.step()
        if step % 500 == 0:
            history.append({'step': step, 'measured_CE': float(actual.detach()),
                'winning_bound': float(bound.detach()) if bound is not None else None})
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in baseline.items())
    model.eval()
    torch.jit.script(model).save(str(out / 'policy.ts'))
    torch.save({'model_state': model.state_dict(), 'optimizer_state': opt.state_dict()}, out / 'last.pt')
    saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    steps = [int(s['step']) for s in saved['optimizer_state']['state'].values()]
    exported = torch.jit.load(str(out / 'policy.ts')).eval()
    assert steps == [UPDATES] * 4 and all(torch.equal(v, exported.state_dict()[k]) for k, v in saved['model_state'].items())
    with torch.inference_mode():
        predictions = model.head(encoded).argmax(-1)
        assert torch.equal(model.head(encoded), exported.head(encoded))
    save_json(out / 'verification.json', {'actual_supervised_updates': UPDATES, 'Adam_steps': steps,
        'checkpoint_sha256': sha256(out / 'policy.ts'), 'training_state_sha256': sha256(out / 'last.pt'),
        'reference_and_non_head_buffers_equal': True, 'export_all_tensors_equal': True, 'data_sha256': data_sha,
        'train_correct': int((predictions[flags] == labels[flags]).sum()),
        'selection_labels_correct': int((predictions[~flags] == labels[~flags]).sum()), 'history': history})


def fit(survey, branches, out):
    torch.set_num_threads(1)
    torch.manual_seed(1542)
    p = json.loads((out / 'protocol.json').read_text())
    assert sha256(survey / 'verification.json') == p['survey_sha256']
    arrays = measured(branches, p)
    np.savez_compressed(out / 'measured_pairs.npz', **arrays)
    data_sha = sha256(out / 'measured_pairs.npz')
    flags = torch.from_numpy(arrays['gradient_allowed'])
    features = torch.from_numpy(arrays['features'])
    labels = torch.from_numpy(arrays['delta'] + 1)
    model = WestGate(use_phase=True).eval()
    with torch.no_grad():
        prior = torch.stack([model.reference(x[:522])[0] for x in features])
        raw = model.context(features, prior)
        model.mean.copy_(raw[flags].mean(0))
        model.scale.copy_(raw[flags].std(0).clamp_min(.05))
        encoded = model.normalized(features, prior)
        model.centres = encoded[flags & (labels == 2)].clone()
    anchor_rows = [r for r in json.loads((survey / 'verification.json').read_text())['rows'] if r['seed'] in p['anchor_roots']]
    assert set(r['seed'] for r in anchor_rows) == set(p['anchor_roots'])
    assert not set(p['selection_roots_never_gradient']) & set(p['anchor_roots'] + p['measured_gradient_allowed_roots'])
    jobs = [(r, model.mean.numpy(), model.scale.numpy(), model.centres.numpy()) for r in anchor_rows]
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        mined = list(pool.map(anchor_job, jobs))
    values = np.concatenate([r[1] for r in mined])
    np.savez_compressed(out / 'winning_anchors.npz', context=values,
        seed=np.concatenate([np.full(len(r[1]), r[0]) for r in mined]), index=np.concatenate([r[2] for r in mined]),
        distance=np.concatenate([r[3] for r in mined]))
    reference_state = torch.jit.load(str(REFERENCE)).state_dict()
    assert all(torch.equal(v, reference_state[k]) for k, v in model.reference.state_dict().items())
    for arm in ('measured', 'winning_bound'):
        train(model, encoded, labels, flags, torch.from_numpy(values) if arm == 'winning_bound' else None, out / arm, data_sha)
    with torch.inference_mode():
        diagnostics = {}
        for arm in ('measured', 'winning_bound'):
            exported = torch.jit.load(str(out / arm / 'policy.ts')).eval()
            assert torch.equal(exported.centres, model.centres) and torch.equal(exported.mean, model.mean)
            positive_triggers = (flags & (labels == 2) & exported.predict(features, prior)[2]).numpy()
            probs = exported.head(torch.from_numpy(values)).softmax(-1)
            support = np.concatenate([r[3] for r in mined]) <= .05
            diagnostics[arm] = {'actual_positive_gradient_worlds_triggered': len(set(arrays['seed'][positive_triggers])),
                'supported_winning_anchors_triggered': int((support & (probs[:, 2].numpy() >= .8) & (probs[:, 0].numpy() <= .05)).sum())}
    save_json(out / 'verification.json', {'protocol_sha256': sha256(out / 'protocol.json'),
        'branch_proof_sha256': sha256(branches / 'verification.json'), 'data_sha256': data_sha,
        'anchor_sha256': sha256(out / 'winning_anchors.npz'), 'actual_measured_rows': len(flags),
        'actual_gradient_rows': int(flags.sum()), 'actual_measured_gradient_worlds': len(set(arrays['seed'][flags.numpy()])),
        'gradient_counts': {str(k): int(np.sum(flags.numpy() & (arrays['delta'] == k))) for k in (-1, 0, 1)},
        'winning_anchor_worlds': len(mined), 'winning_anchor_rows': len(values),
        'winning_eligible_states_scanned': sum(r[4] for r in mined), 'diagnostics': diagnostics,
        'actual_supervised_updates': 2 * UPDATES, 'new_PPO_updates': 0, 'goal_complete': False})
    print('matched expanded training finished', diagnostics, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'fit'))
    parser.add_argument('--survey', type=Path, required=True)
    parser.add_argument('--branches', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'plan':
        args.out.mkdir(exist_ok=False)
        shutil.copy2(__file__, args.out / Path(__file__).name)
        protocol(args.survey, args.out)
    else:
        assert args.branches is not None
        fit(args.survey, args.branches, args.out)
