"""Fit all real option outcomes; anchor only the observed dynamicPhi option."""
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
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

DATA = Path('.tmp_v1342_counterfactual_dataset_20261201')
ANCHORS = [Path('.tmp_v1228_successful_reference_anchors_20261130'), Path('.tmp_v1248_successful_early_anchors_20261130')]


def canonical_prior(model, x):
    parts = []
    with torch.inference_mode():
        for chunk in torch.from_numpy(x).split(256):
            logits = model(chunk[:, :522])[0]
            gap = logits.topk(2, dim=-1).values
            for i in torch.nonzero(gap[:, 0] - gap[:, 1] < 1e-4).flatten().tolist():
                logits[i] = model(chunk[i, :522])[0]
            parts.append(logits.numpy().copy())
    return np.concatenate(parts)


def main(args):
    args.out.mkdir(exist_ok=False)
    for name in ('v1346_temporal_option_policy.py', 'v1347_temporal_option_training.py'):
        shutil.copy2(ROOT / 'tools/rl' / name, args.out / name)
    torch.set_num_threads(1)
    torch.manual_seed(1347)
    np.random.seed(1347)
    meta = json.loads((DATA / 'manifest.json').read_text())
    assert meta['gradient_roots'] == list(range(36628, 36676))
    assert sha256(DATA / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(DATA / 'counterfactuals.npz', allow_pickle=False) as data:
        x = data['features'].copy()
        prior = data['frozen_reference_logits'].copy()
        score = data['native_scores'].copy()
    fatal = -score[:, :, 3]
    target = np.stack((fatal >= 4, fatal >= 16, (score[:, :, 1] == 0) & (score[:, :, 2] == 0)), -1).astype(np.float32)
    time_target = np.minimum(fatal, 48).astype(np.float32) / 48.
    death_target = np.minimum(score[:, :, 1], 4).astype(np.float32)
    seeds = np.array([q['seed'] for q in meta['queries']])
    fit = np.flatnonzero(seeds < 36668)
    validation = np.flatnonzero(seeds >= 36668)
    assert len(fit) + len(validation) == len(x)
    # Eight roots are held out of this fit. The separate16 internal validation
    # roots remain completely unused, as do all dev/final labels.
    anchor_x, provenance = [], []
    for folder in ANCHORS:
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert sha256(folder / 'anchors.npz') == manifest['anchors_sha256']
        assert all(r['seed'] < 38000 for r in manifest['sources'])
        with np.load(folder / 'anchors.npz', allow_pickle=False) as data:
            anchor_x.append(data['features'].copy())
        provenance.append({'path': str(folder), 'manifest_sha256': sha256(folder / 'manifest.json'), 'rows': manifest['rows']})
    anchors = np.concatenate(anchor_x)
    model = TemporalOptionPolicy(REFERENCE, enabled=False).eval()
    torch.jit.script(model).save(str(args.out / 'baseline.ts'))
    model.learned_enabled = True
    anchor_prior = canonical_prior(model.reference, anchors)
    initial = {k: v.detach().cpu().clone() for k, v in model.reference.state_dict().items()}
    save_json(args.out / 'plan.json', {'dataset_manifest_sha256': sha256(DATA / 'manifest.json'), 'rows': len(x),
        'fit_roots': list(range(36628, 36668)), 'within_training_holdout_roots': list(range(36668, 36676)),
        'excluded_internal_validation_roots': list(range(36676, 36692)), 'fit_states': len(fit), 'heldout_states': len(validation),
        'all37_outcomes_retained': True, 'no_safe96_states_retained': int((target[:, 1:, 2].sum(-1) == 0).sum()),
        'updates_requested': args.updates, 'anchor_sources': provenance, 'reference_sha256': sha256(REFERENCE),
        'labels': 'observed safe8 prefix, auxiliary held32/Phi96 survival, firstFatalTime, death count; anchor labels only dynamicPhi0',
        'execution': '37options;8f commitment as4 existing2f steps, canceled outside original zeroBomb scope; student no native future queries',
        'final_qualification_unchanged': True, 'goal_complete': False})
    device = torch.device('cuda')
    model.to(device).train()
    xx, pp, yy, tt, dd, aa, ap = [torch.from_numpy(v).to(device) for v in (x, prior, target, time_target, death_target, anchors, anchor_prior)]
    fit_t = torch.from_numpy(fit).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.001)
    began = time.perf_counter()
    log = []
    best = float('inf')
    for step in range(1, args.updates + 1):
        indices = fit_t[torch.randint(len(fit_t), (128,), device=device)]
        h, _ = model.predict_heads(xx[indices], pp[indices])
        classification = F.binary_cross_entropy_with_logits(h[..., :3], yy[indices])
        regression = F.smooth_l1_loss(h[..., 3].sigmoid(), tt[indices]) + F.smooth_l1_loss(F.softplus(h[..., 4]), dd[indices])
        ai = torch.randint(len(aa), (128,), device=device)
        ah, _ = model.predict_heads(aa[ai], ap[ai])
        # No alternative-action supervision is invented at safe anchors.
        anchor_loss = F.binary_cross_entropy_with_logits(ah[:, 0, :3], torch.ones_like(ah[:, 0, :3])) + .2 * F.smooth_l1_loss(ah[:, 0, 3].sigmoid(), torch.ones_like(ah[:, 0, 3])) + .2 * F.softplus(ah[:, 0, 4]).mean()
        loss = classification + .3 * regression + .35 * anchor_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.)
        optimizer.step()
        if step % 250 == 0 or step == args.updates:
            with torch.no_grad():
                hv = torch.cat([model.predict_heads(xx[t], pp[t])[0] for t in np.array_split(validation, max(1, len(validation) // 128))])
                val = float(F.binary_cross_entropy_with_logits(hv[..., :3], yy[validation]))
                error = ((hv[..., :3] > 0) != yy[validation].bool()).float().mean((0, 1)).cpu().tolist()
            row = {'step': step, 'loss': float(loss.detach()), 'heldout_BCE': val, 'heldout_safety_error_8_32_96': error, 'seconds': time.perf_counter() - began}
            log.append(row)
            save_json(args.out / 'progress.json', row)
            print('option update', json.dumps(row), flush=True)
            if val < best:
                best = val
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step, 'heldout_BCE': val}, args.out / f'selected-{step}.pt')
                selected_step = step
    final_path = args.out / 'last.pt'
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': args.updates}, final_path)
    selected_path = args.out / f'selected-{selected_step}.pt'
    checkpoint = torch.load(selected_path, map_location='cpu', weights_only=False)
    model.cpu().eval()
    model.load_state_dict(checkpoint['model'])
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in initial.items())
    export = torch.jit.script(model)
    max_error = 0.
    action_errors = 0
    with torch.inference_mode():
        for start in range(0, len(x), 128):
            values = torch.from_numpy(x[start:start + 128])
            cached = torch.from_numpy(prior[start:start + 128])
            eager = model.option_logits(values, cached)[0]
            actual = export.option_logits(values, cached)[0]
            max_error = max(max_error, float((eager - actual).abs().max()))
            action_errors += int((eager.argmax(-1) != actual.argmax(-1)).sum())
    assert max_error == 0 and action_errors == 0
    export.save(str(args.out / 'policy.ts'))
    counters = sorted({int(v['step']) for v in checkpoint['optimizer']['state'].values()})
    assert counters == [selected_step]
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'), 'selected_checkpoint_sha256': sha256(selected_path),
        'last_checkpoint_sha256': sha256(final_path), 'actual_updates': args.updates, 'selected_updates': selected_step,
        'Adam_counters': counters, 'frozen_reference_equal': True, 'actual_inputs_python_jit_checked': len(x),
        'max_output_error': max_error, 'option_action_mismatches': action_errors, 'heldout_BCE': best,
        'history': log, 'selection': 'minimum heldout root survivalBCE only; no native development outcomes used',
        'scope': 'real short-horizon supervised option training; no claim of fullNormal improvement', 'goal_complete': False})
    print('option training complete', selected_step, sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--updates', type=int, default=6000)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
