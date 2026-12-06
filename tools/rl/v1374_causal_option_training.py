"""Paired geometry/telegraph learning with actual8f/student96 native probes."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1346_temporal_option_policy import TemporalOptionPolicy
from tools.rl.v1373_telegraph_option_policy import TelegraphOptionPolicy
from tools.rl.v1347_temporal_option_training import canonical_prior, ANCHORS
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

INITIAL = Path('.tmp_v1347_temporal_option_training_20261201/policy.ts')
OLD = Path('.tmp_v1342_counterfactual_dataset_20261201')


def labels(scores):
    fatal = -scores[..., 3]
    return np.stack((fatal >= 4, fatal >= 16, (scores[..., 1] == 0) & (scores[..., 2] == 0)), -1).astype(np.float32)


def train_one(tag, out, old, current, anchors, anchor_prior, updates):
    out.mkdir(exist_ok=False)
    torch.manual_seed(1374)
    if tag == 'telegraph':
        model = TelegraphOptionPolicy(REFERENCE, INITIAL).eval()
    else:
        model = TemporalOptionPolicy(REFERENCE).eval()
        model.load_state_dict(torch.jit.load(str(INITIAL)).state_dict())
    x, prior, target, fit, heldout = old
    nx, np_, nt, native_score = current
    frozen = {k: v.detach().cpu().clone() for k, v in model.reference.state_dict().items()}
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    scripted_initial = torch.jit.script(model)
    scripted_initial.save(str(out / 'initial.ts'))
    original = torch.jit.load(str(INITIAL)).eval()
    initial_error = 0.
    initial_actions = 0
    with torch.inference_mode():
        for begin in range(0, len(x), 128):
            values = torch.from_numpy(x[begin:begin + 128])
            cached = torch.from_numpy(prior[begin:begin + 128])
            a = original.option_logits(values, cached)[0]
            b = model.option_logits(values, cached)[0]
            initial_error = max(initial_error, float((a - b).abs().max()))
            initial_actions += int((a.argmax(-1) != b.argmax(-1)).sum())
    assert initial_error < 1e-6 and initial_actions == 0
    model.cuda().train()
    xx, pp, yy, ax, ap, cx, cp, cy, score = [torch.from_numpy(v).cuda() for v in (x, prior, target, anchors, anchor_prior, nx, np_, nt, native_score.astype(np.float32))]
    fit_t = torch.from_numpy(fit).cuda()
    torch.manual_seed(1374)  # Same sampled rows/order in both ablation arms.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=.001)
    history, best, selected_step = [], float('inf'), 0
    began = time.perf_counter()
    for step in range(1, updates + 1):
        oi = fit_t[torch.randint(len(fit_t), (128,), device='cuda')]
        ni = torch.randint(len(cx), (32,), device='cuda')
        ai = torch.randint(len(ax), (128,), device='cuda')
        h, _ = model.predict_heads(xx[oi], pp[oi])
        nh, _ = model.predict_heads(cx[ni], cp[ni])
        ah, _ = model.predict_heads(ax[ai], ap[ai])
        # Old held32/Phi96 observations supply the first8 prefix only. Their
        # longer outcomes are not the deployed8f/current-student transition.
        old8 = F.binary_cross_entropy_with_logits(h[..., 0], yy[oi, :, 0])
        current_survival = F.binary_cross_entropy_with_logits(nh[..., :3], cy[ni])
        fatal_time = (-score[ni, :, 3]).clamp(max=48) / 48.
        regress = F.smooth_l1_loss(nh[..., 3].sigmoid(), fatal_time) + F.smooth_l1_loss(F.softplus(nh[..., 4]), score[ni, :, 1].clamp(max=4))
        # Phi-only safe anchors justify only the dynamic option's first8.
        anchor8 = F.binary_cross_entropy_with_logits(ah[:, 0, 0], torch.ones_like(ah[:, 0, 0]))
        loss = old8 + .5 * current_survival + .15 * regress + .25 * anchor8
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.)
        optimizer.step()
        if step % 250 == 0 or step == updates:
            with torch.no_grad():
                hv = torch.cat([model.predict_heads(xx[j], pp[j])[0] for j in np.array_split(heldout, max(1, len(heldout) // 128))])
                validation = float(F.binary_cross_entropy_with_logits(hv[..., 0], yy[heldout, :, 0]))
                error = float(((hv[..., 0] > 0) != yy[heldout, :, 0].bool()).float().mean())
            row = {'step': step, 'loss': float(loss.detach()), 'heldout8_first8_BCE': validation, 'heldout8_error': error,
                'seconds': time.perf_counter() - began}
            history.append(row)
            save_json(out / 'progress.json', row)
            print('causal option', tag, json.dumps(row), flush=True)
            if validation < best:
                best, selected_step = validation, step
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_steps': step}, out / f'selected-{step}.pt')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_steps': updates}, out / 'last.pt')
    selected = torch.load(out / f'selected-{selected_step}.pt', map_location='cpu', weights_only=False)
    model.cpu().eval()
    model.load_state_dict(selected['model'])
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in frozen.items())
    export = torch.jit.script(model)
    changed = sum(not torch.equal(v, model.state_dict()[k]) for k, v in initial.items() if not k.startswith('reference.'))
    assert changed > 0
    inputs = np.concatenate((x, nx))
    priors = np.concatenate((prior, np_))
    count = 0
    with torch.inference_mode():
        for begin in range(0, len(inputs), 128):
            values = torch.from_numpy(inputs[begin:begin + 128])
            cached = torch.from_numpy(priors[begin:begin + 128])
            assert torch.equal(model.option_logits(values, cached)[0], export.option_logits(values, cached)[0])
            count += len(values)
    export.save(str(out / 'policy.ts'))
    save_json(out / 'verification.json', {'tag': tag, 'checkpoint_sha256': sha256(out / 'policy.ts'),
        'initial_checkpoint_sha256': sha256(out / 'initial.ts'), 'selected_checkpoint_sha256': sha256(out / f'selected-{selected_step}.pt'),
        'last_checkpoint_sha256': sha256(out / 'last.pt'), 'actual_new_Adam_updates': updates, 'selected_new_Adam_updates': selected_step,
        'initial_geometry_output_max_error': initial_error, 'initial_geometry_option_mismatches': initial_actions,
        'frozen_reference_equal': True, 'changed_nonreference_tensors': changed, 'python_jit_actual_inputs_equal': count,
        'heldout8_first8_BCE': best, 'history': history,
        'scope': 'paired actual training with new same8f/student96 labels; no new native fullNormal capability result', 'goal_complete': False})


def main(args):
    args.out.mkdir(exist_ok=False)
    for name in ('v1373_telegraph_option_policy.py', 'v1374_causal_option_training.py'):
        shutil.copy2(ROOT / 'tools/rl' / name, args.out / name)
    torch.set_num_threads(1)
    deadline = time.monotonic() + 14400
    save_json(args.out / 'waiting_plan.json', {'required_current_data': str(args.current), 'updates_per_arm': args.updates,
        'arms': ['geometry', 'telegraph'], 'scope': 'same data/order/steps; new native128 current context branch; no validation16/dev/final gradient'})
    while not (args.current / 'manifest.json').exists():
        if (args.current / 'execution_failure.json').exists():
            raise RuntimeError('actual causal counterfactual source failed')
        if time.monotonic() > deadline:
            raise TimeoutError('actual completed native counterfactuals required')
        time.sleep(10)
    meta = json.loads((OLD / 'manifest.json').read_text())
    assert sha256(OLD / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(OLD / 'counterfactuals.npz', allow_pickle=False) as data:
        x, prior, native = [data[k].copy() for k in ('features', 'frozen_reference_logits', 'native_scores')]
    roots = np.array([q['seed'] for q in meta['queries']])
    fit, heldout = np.flatnonzero(roots < 36668), np.flatnonzero(roots >= 36668)
    current = json.loads((args.current / 'manifest.json').read_text())
    assert sha256(args.current / 'counterfactuals.npz') == current['counterfactuals_sha256']
    assert all(36740 <= root < 38000 for root in current['source_roots'])
    assert current['original576_all_equal'] and current['parent_hashes_all_unchanged'] and current['two_independent_current576_replays_per_query']
    with np.load(args.current / 'counterfactuals.npz', allow_pickle=False) as data:
        nx, ns = data['features'].copy(), data['native_scores'].copy()
    reference = torch.jit.load(str(REFERENCE)).eval()
    new_prior = canonical_prior(reference, nx)
    anchor_arrays = []
    for folder in ANCHORS:
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert sha256(folder / 'anchors.npz') == manifest['anchors_sha256']
        with np.load(folder / 'anchors.npz', allow_pickle=False) as data:
            anchor_arrays.append(data['features'].copy())
    anchors = np.concatenate(anchor_arrays)
    anchor_prior = canonical_prior(reference, anchors)
    save_json(args.out / 'plan.json', {'initial_geometry_checkpoint_sha256': sha256(INITIAL),
        'old_manifest_sha256': sha256(OLD / 'manifest.json'), 'new_manifest_sha256': sha256(args.current / 'manifest.json'),
        'old_states': len(x), 'current8f_learner96_states': len(nx), 'all37_current_outcomes': len(nx) * 37,
        'fit_old_roots': list(range(36628, 36668)), 'heldout_old_roots': list(range(36668, 36676)),
        'new_fit_roots': current['source_roots'], 'excluded_internal16': list(range(36676, 36692)),
        'labels': 'old first8 only; new actual8f/currStudent32/96 plus fatalTime/deaths; anchors only Phi first8',
        'selection': 'minimum first8 BCE on eight training-heldout roots only', 'updates_each_arm': args.updates,
        'extra_context': 'current native128 telegraph,32hidden,identity initialized fusion; no global clock/score/Fourier or native future inference',
        'goal_complete': False})
    for tag in ('geometry', 'telegraph'):
        train_one(tag, args.out / tag, (x, prior, labels(native), fit, heldout),
            (nx, new_prior, labels(ns), ns), anchors, anchor_prior, args.updates)
    save_json(args.out / 'manifest.json', {'arms': {tag: json.loads((args.out / tag / 'verification.json').read_text())['checkpoint_sha256'] for tag in ('geometry', 'telegraph')},
        'actual_new_Adam_updates_each': args.updates, 'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'current'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--updates', type=int, default=6000)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
