"""Train on broad audited last-life trajectories, preserving all seed splits."""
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
from tools.rl.v1415_calibrated_lastlife_policy import CalibratedLastLifePolicy
from tools.rl.v1416_lastlife_risk_training import INITIAL, OLD, targets, load_dense, balanced_indices, draw
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

START = Path('.tmp_v1416_lastlife_risk_training_20261201/policy.ts')
BASELINE = Path('.tmp_v1416_lastlife_risk_training_20261201/baseline.ts')
OBSERVED = Path('.tmp_v1424_expanded_phi_risk_targets_20261201')


def balanced_BCE(logits, target, roots):
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none').detach().cpu().numpy()
    labels = target.detach().cpu().numpy()
    groups = []
    for seed in sorted(set(roots.tolist())):
        items = []
        for label in (0, 1):
            selected = (roots == seed).reshape((-1,) + (1,) * (labels.ndim - 1)) & (labels == label)
            if selected.any():
                items.append(float(loss[selected].mean()))
        groups.append(float(np.mean(items)))
    return float(np.mean(groups))


def validate(model, sets):
    metrics = {}
    with torch.no_grad():
        for tag, x, pp, y, roots in sets:
            pieces, choices = [], []
            for begin in range(0, len(x), 128):
                h, _ = model.predict_heads(x[begin:begin + 128], pp[begin:begin + 128])
                pieces.append(h[:, 0, 2] if tag == 'observed' else h[..., 2])
                if tag == 'dense':
                    choices.extend(model.option_logits(x[begin:begin + 128], pp[begin:begin + 128])[0].argmax(-1).cpu().tolist())
            logits = torch.cat(pieces); label = y[:, 2] if tag == 'observed' else y[..., 2]
            metrics[tag + '_balanced_root_BCE96'] = balanced_BCE(logits, label, roots)
            if tag == 'dense':
                truth = label.cpu().numpy(); chosen = truth[np.arange(len(truth)), choices]; baseline = truth[:, 0]
                metrics.update(dense_Phi_safe96=int(baseline.sum()), dense_chosen_safe96=int(chosen.sum()),
                    dense_help=int(((chosen == 1) & (baseline == 0)).sum()), dense_harm=int(((chosen == 0) & (baseline == 1)).sum()))
            if tag == 'observed':
                p = logits.sigmoid().cpu().numpy(); truth = label.cpu().numpy()
                metrics.update(observed_unsafe96=int((truth == 0).sum()),
                    observed_unsafe_predicted_safe=int(((truth == 0) & (p >= .5)).sum()),
                    observed_safe96=int((truth == 1).sum()), observed_safe_predicted_unsafe=int(((truth == 1) & (p < .5)).sum()))
    return (.45 * metrics['dense_balanced_root_BCE96'] + .45 * metrics['observed_balanced_root_BCE96']
        + .1 * metrics['old_balanced_root_BCE96']), metrics


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1); torch.manual_seed(1425); np.random.seed(1425)
    model = CalibratedLastLifePolicy(REFERENCE, INITIAL).eval()
    initial = torch.jit.load(str(START)).eval()
    model.load_state_dict(initial.state_dict())
    shutil.copyfile(START, args.out / 'initial.ts')
    shutil.copyfile(BASELINE, args.out / 'baseline.ts')
    save_json(args.out / 'waiting_plan.json', {'data': str(args.data), 'observed': str(OBSERVED),
        'initial_checkpoint_sha256': sha256(START), 'baseline_checkpoint_sha256': sha256(BASELINE),
        'updates_requested': args.updates, 'fit_roots': list(range(37000, 37112)),
        'heldout_roots': list(range(37112, 37128)), 'goal_complete': False})
    deadline = time.monotonic() + 18000
    while not all((p / 'manifest.json').exists() for p in (args.data, OBSERVED)):
        for p in (args.data, OBSERVED):
            if (p / 'execution_failure.json').exists():
                raise RuntimeError(f'actual data prerequisite failed: {p}')
        if time.monotonic() > deadline:
            raise TimeoutError('complete real broad last-life labels required')
        time.sleep(10)
    ox, oscore, oroots, ometa = load_dense(OLD)
    nx, nscore, nroots, nmeta = load_dense(args.data)
    bmeta = json.loads((OBSERVED / 'manifest.json').read_text())
    assert nmeta['fit_roots'] == bmeta['fit_roots'] == list(range(37000, 37112))
    assert nmeta['heldout_roots'] == bmeta['heldout_roots'] == list(range(37112, 37128))
    assert not nmeta['internal16_development_final_used'] and not bmeta['internal16_development_final_used']
    assert sha256(OBSERVED / 'observed_targets.npz') == bmeta['observed_targets_sha256']
    with np.load(OBSERVED / 'observed_targets.npz', allow_pickle=False) as d:
        bx, bp, by, broots = [d[k].copy() for k in ('features', 'prior', 'targets', 'roots')]
    with np.load(OLD / 'counterfactuals.npz', allow_pickle=False) as d:
        op = d['frozen_reference_logits'].copy()
    npred = canonical_prior(model.reference, nx)
    oy, ot, od = targets(oscore); ny, nt, nd = targets(nscore)
    ofit = np.flatnonzero(oroots < 36668); ohold = np.flatnonzero(oroots >= 36668)
    nfit = np.flatnonzero(nroots < 37112); nhold = np.flatnonzero(nroots >= 37112)
    bfit = np.flatnonzero(broots < 37112); bhold = np.flatnonzero(broots >= 37112)
    assert all(len(i) for i in (ofit, ohold, nfit, nhold, bfit, bhold))
    save_json(args.out / 'plan.json', {'actual_updates_requested': args.updates, 'initial_checkpoint_sha256': sha256(START),
        'old_manifest_sha256': sha256(OLD / 'manifest.json'), 'new_manifest_sha256': sha256(args.data / 'manifest.json'),
        'observed_manifest_sha256': sha256(OBSERVED / 'manifest.json'),
        'old_fit_roots': list(range(36628, 36668)), 'old_heldout_roots': list(range(36668, 36676)),
        'new_fit_roots': list(range(37000, 37112)), 'new_heldout_roots': list(range(37112, 37128)),
        'dense_fit_states': len(nfit), 'dense_heldout_states': len(nhold), 'observed_fit_states': len(bfit),
        'observed_heldout_states': len(bhold), 'actual_new_optimizer': True, 'learning_rate': 5e-5,
        'scope': 'same held32/Phi96; balanced root/outcome sampling; observedPhi labels only; real known Phi/alternative pairwise ranking',
        'selection': 'weighted root/class-balanced96 BCE, dense heldout harm<=help; every100 updates',
        'no_internal16_development_final_gradients': True, 'goal_complete': False})
    initial_state = {k: p.clone() for k, p in model.state_dict().items()}
    device = torch.device('cuda'); model.to(device).train()
    vals = [torch.from_numpy(a).to(device) for a in (ox, op, oy, nx, npred, ny, nt, nd, bx, bp, by)]
    OX, OP, OY, NX, NP, NY, NT, ND, BX, BP, BY = vals
    pools_n = balanced_indices(nroots, ny[:, 0, 2], set(nroots[nfit]))
    pools_b = balanced_indices(broots, by[:, 2], set(broots[bfit]))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=.002)
    validation = [('old', OX[ohold], OP[ohold], OY[ohold], oroots[ohold]),
        ('dense', NX[nhold], NP[nhold], NY[nhold], nroots[nhold]),
        ('observed', BX[bhold], BP[bhold], BY[bhold], broots[bhold])]
    w3 = torch.tensor([.25, .5, 1.], device=device)
    best = float('inf'); selected_step = None; history = []; began = time.perf_counter()
    for step in range(1, args.updates + 1):
        oi = torch.tensor(np.random.choice(ofit, 64), device=device)
        ni = draw(pools_n, 128, device); bi = draw(pools_b, 128, device)
        oh, _ = model.predict_heads(OX[oi], OP[oi]); nh, _ = model.predict_heads(NX[ni], NP[ni]); bh, _ = model.predict_heads(BX[bi], BP[bi])
        dense_loss = (F.binary_cross_entropy_with_logits(nh[..., :3], NY[ni], reduction='none') * w3).mean()
        observed_loss = F.binary_cross_entropy_with_logits(bh[:, 0, 2], BY[bi, 2]) + .25 * F.binary_cross_entropy_with_logits(bh[:, 0, :2], BY[bi, :2])
        delta = NY[ni, :, 2] - NY[ni, :1, 2]
        difference = nh[..., 2] - nh[:, :1, 2]
        pairs = delta != 0
        rank_loss = F.softplus(-difference[pairs] * delta[pairs]).mean() if pairs.any() else difference.sum() * 0.
        auxiliary = F.smooth_l1_loss(nh[..., 3].sigmoid(), NT[ni]) + F.smooth_l1_loss(F.softplus(nh[..., 4]), ND[ni])
        loss = 2. * dense_loss + observed_loss + .5 * rank_loss + .1 * F.binary_cross_entropy_with_logits(oh[..., :3], OY[oi]) + .05 * auxiliary
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.); optimizer.step()
        if step % 100 == 0 or step == args.updates:
            score, metrics = validate(model, validation)
            row = {'step': step, 'loss': float(loss.detach()), 'heldout_BCE': score, **metrics, 'seconds': time.perf_counter() - began}
            history.append(row); save_json(args.out / 'progress.json', row)
            print('expanded lastlife actual risk update', json.dumps(row), flush=True)
            if score < best and metrics['dense_harm'] <= metrics['dense_help']:
                best = score; selected_step = step
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_steps': step, 'metrics': row}, args.out / f'selected-{step}.pt')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_steps': args.updates}, args.out / 'last.pt')
    assert selected_step is not None, 'no nonnegative heldout safety candidate; preserve trained weights and inspect'
    selected_path = args.out / f'selected-{selected_step}.pt'
    selected = torch.load(selected_path, weights_only=False, map_location='cpu')
    model.cpu().eval(); model.load_state_dict(selected['model'])
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial_state.items() if k.startswith('reference.'))
    export = torch.jit.script(model)
    x = np.concatenate((ox, nx, bx)); pp = np.concatenate((op, npred, bp))
    with torch.inference_mode():
        for begin in range(0, len(x), 128):
            xx, p = torch.from_numpy(x[begin:begin + 128]), torch.from_numpy(pp[begin:begin + 128])
            assert torch.equal(model.option_logits(xx, p)[0], export.option_logits(xx, p)[0])
    export.save(str(args.out / 'policy.ts'))
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'),
        'initial_checkpoint_sha256': sha256(args.out / 'initial.ts'), 'baseline_checkpoint_sha256': sha256(args.out / 'baseline.ts'),
        'actual_new_Adam_updates': args.updates, 'selected_new_Adam_updates': selected_step,
        'selected_checkpoint_sha256': sha256(selected_path), 'last_checkpoint_sha256': sha256(args.out / 'last.pt'),
        'selected_heldout_BCE': best, 'frozen_reference_equal': True, 'python_jit_actual_inputs_equal': len(x),
        'changed_tensors': sum(not torch.equal(v, model.state_dict()[k]) for k, v in initial_state.items()),
        'history': history, 'goal_complete': False, 'scope': 'actual broad lastlife risk training; fullNormal improvement still requires native closed-loop validation'})
    print('expanded real risk training complete', selected_step, sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--updates', type=int, default=6000)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
