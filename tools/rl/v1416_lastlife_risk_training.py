"""Train matched held32 risk with real last-life negatives and frozen Phi."""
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
from tools.rl.v1347_temporal_option_training import canonical_prior, ANCHORS
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

INITIAL = Path('.tmp_v1347_temporal_option_training_20261201/policy.ts')
OLD = Path('.tmp_v1342_counterfactual_dataset_20261201')
OBSERVED = Path('.tmp_v1411_lastlife_risk_diagnostic_20261201')


def targets(scores):
    fatal = -scores[..., 3]
    labels = np.stack((fatal >= 4, fatal >= 16, (scores[..., 1] == 0) & (scores[..., 2] == 0)), -1).astype(np.float32)
    return labels, np.minimum(fatal, 48).astype(np.float32) / 48., np.minimum(scores[..., 1], 4).astype(np.float32)


def observed_targets():
    proof = json.loads((OBSERVED / 'verification.json').read_text())
    assert not proof['internal16_development_final_used']
    assert sha256(OBSERVED / 'predictions.npz') == proof['predictions_sha256']
    with np.load(OBSERVED / 'predictions.npz', allow_pickle=False) as d:
        x, pp, roots, indices, known96 = [d[k].copy() for k in ('features', 'prior', 'roots', 'source_indices', 'actual_Phi_safe96')]
    y = np.full((len(x), 3), -1., np.float32)
    provenance = []
    for seed in sorted(set(roots.tolist())):
        folder = Path('.tmp_v1395_phi_training_reference_20261201') / f'campaign-{seed}'
        row = json.loads((folder / 'episode.json').read_text())
        assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as d:
            xx, death = d['features'].copy(), d['native_deaths_delta'].copy()
        selected = np.flatnonzero(roots == seed)
        assert np.array_equal(x[selected], xx[indices[selected]])
        after_dying = np.r_[xx[1:, 10] > .5, row['final_state']['player_state'] == 2]
        bombs_after = np.r_[xx[1:, 3] * 8, row['final_state']['bombs_remaining']]
        fatal = ((((xx[:, 8] > .5) | (xx[:, 11] > .5)) & after_dying & (bombs_after == 0)) | (death > 0))
        for j in selected:
            at = int(indices[j])
            for k, horizon in enumerate((4, 16, 48)):
                end = min(at + horizon, len(xx))
                if fatal[at:end].any():
                    y[j, k] = 0.
                elif end == at + horizon or row['normal_cleared']:
                    y[j, k] = 1.
        provenance.append({'seed': seed, 'episode_sha256': sha256(folder / 'episode.json'), 'rows': len(selected)})
    assert np.array_equal(y[:, 2], known96)
    assert (y >= 0).all(), 'censored observations require a loss mask, never fake labels'
    return x, pp, y, roots, provenance


def load_dense(path):
    meta = json.loads((path / 'manifest.json').read_text())
    assert sha256(path / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(path / 'counterfactuals.npz', allow_pickle=False) as d:
        x, score = d['features'].copy(), d['native_scores'].copy()
    roots = np.array([q['seed'] for q in meta['queries']])
    assert len(x) == len(score) == len(roots)
    if path != OLD:
        assert meta['original576_all_equal'] and meta['original_dynamicPhi_full96_prefix_equal']
        for q in meta['queries']:
            p = Path(q['verification'])
            assert sha256(p) == q['verification_sha256']
            check = json.loads(p.read_text())
            assert check['parent_hash_unchanged'] and check['original576_equal']
            assert len(check['cases']) == 37 and len(check['independent_cases']) == 2
            assert all(r['all576_equal'] and r['native_final_equal'] for r in check['independent_cases'])
    return x, score, roots, meta


def balanced_indices(roots, y96, allowed):
    pools = []
    for seed in sorted(allowed):
        for label in (0, 1):
            indices = np.flatnonzero((roots == seed) & (y96 == label))
            if len(indices):
                pools.append(indices)
    assert pools
    return pools


def draw(pools, count, device):
    # Equal draw probability per present root/outcome group. These are actual
    # observed labels, never synthesized counterfactuals.
    groups = torch.randint(len(pools), (count,)).tolist()
    return torch.tensor([int(pools[g][torch.randint(len(pools[g]), ()).item()]) for g in groups], device=device)


def validate(model, sets):
    scores, records = [], {}
    with torch.no_grad():
        for name, x, pp, y, roots in sets:
            pieces = []
            choices = []
            for begin in range(0, len(x), 128):
                h, _ = model.predict_heads(x[begin:begin + 128], pp[begin:begin + 128])
                pieces.append(h[:, 0, :3] if name == 'observed' else h[..., :3])
                if name == 'dense':
                    choices.extend(model.option_logits(x[begin:begin + 128], pp[begin:begin + 128])[0].argmax(-1).cpu().tolist())
            logits = torch.cat(pieces)
            losses = F.binary_cross_entropy_with_logits(logits, y, reduction='none').cpu().numpy()
            group_losses = []
            for seed in sorted(set(roots.tolist())):
                group_losses.append(float(losses[roots == seed].mean()))
            score = float(np.mean(group_losses))
            scores.append(score)
            records[name + '_root_BCE'] = score
            if name == 'observed':
                p96 = logits[:, 2].sigmoid().cpu().numpy()
                target = y[:, 2].cpu().numpy()
                records.update(observed_unsafe96=int((target == 0).sum()),
                    observed_unsafe96_predicted_safe=int(((target == 0) & (p96 >= .5)).sum()))
            if name == 'dense':
                labels = y[..., 2].cpu().numpy()
                chosen = labels[np.arange(len(labels)), choices]
                baseline = labels[:, 0]
                records.update(dense_Phi_safe96=int(baseline.sum()), dense_chosen_safe96=int(chosen.sum()),
                    dense_help=int(((chosen == 1) & (baseline == 0)).sum()),
                    dense_harm=int(((chosen == 0) & (baseline == 1)).sum()))
    return float(np.mean(scores)), records


def main(args):
    args.out.mkdir(exist_ok=False)
    for name in ('v1415_calibrated_lastlife_policy.py', 'v1416_lastlife_risk_training.py'):
        shutil.copy2(ROOT / 'tools/rl' / name, args.out / name)
    torch.set_num_threads(1)
    torch.manual_seed(1416); np.random.seed(1416)
    model = CalibratedLastLifePolicy(REFERENCE, INITIAL).eval()
    assert not torch.isin(torch.tensor([2, 5]), model.context_indices).any()
    torch.jit.script(model).save(str(args.out / 'initial.ts'))
    model.enabled = False
    torch.jit.script(model).save(str(args.out / 'baseline.ts'))
    model.enabled = True
    save_json(args.out / 'waiting_plan.json', {'data': str(args.data), 'updates': args.updates,
        'initial_checkpoint_sha256': sha256(args.out / 'initial.ts'), 'baseline_checkpoint_sha256': sha256(args.out / 'baseline.ts'),
        'fit_roots': [36740, 36747, 36748, 36749], 'heldout_training_roots': [36753, 36755],
        'remove_risk_context_features': [2, 5], 'preserve_originalPhi_all_inputs': True, 'goal_complete': False})
    deadline = time.monotonic() + 10800
    while not (args.data / 'manifest.json').exists():
        if (args.data / 'execution_failure.json').exists():
            raise RuntimeError('actual last-life native collection failed')
        if time.monotonic() > deadline:
            raise TimeoutError('complete actual last-life native labels required')
        time.sleep(10)
    ox, oscore, oroots, ometa = load_dense(OLD)
    nx, nscore, nroots, nmeta = load_dense(args.data)
    assert set(nroots) == {36740, 36747, 36748, 36749, 36753, 36755}
    bx, bp, by, broots, provenance = observed_targets()
    np.savez_compressed(args.out / 'observed_targets.npz', features=bx, prior=bp, targets=by, roots=broots)
    with np.load(OLD / 'counterfactuals.npz', allow_pickle=False) as d:
        op = d['frozen_reference_logits'].copy()
    npred = canonical_prior(model.reference, nx)
    anchors = []
    for folder in ANCHORS:
        m = json.loads((folder / 'manifest.json').read_text())
        assert sha256(folder / 'anchors.npz') == m['anchors_sha256']
        with np.load(folder / 'anchors.npz', allow_pickle=False) as d:
            anchors.append(d['features'].copy())
    ax = np.concatenate(anchors); ap = canonical_prior(model.reference, ax)
    oy, ot, od = targets(oscore); ny, nt, nd = targets(nscore)
    ofit = np.flatnonzero(oroots < 36668); ohold = np.flatnonzero(oroots >= 36668)
    nfit = np.flatnonzero(nroots < 36752); nhold = np.flatnonzero(nroots >= 36752)
    bfit = np.flatnonzero(broots < 36752); bhold = np.flatnonzero(broots >= 36752)
    assert all(len(t) for t in (ofit, ohold, nfit, nhold, bfit, bhold))
    x_all = np.concatenate((ox, nx, bx))
    pp_all = np.concatenate((op, npred, bp))
    save_json(args.out / 'plan.json', {'actual_updates_requested': args.updates,
        'old_manifest_sha256': sha256(OLD / 'manifest.json'), 'new_manifest_sha256': sha256(args.data / 'manifest.json'),
        'observed_targets_sha256': sha256(args.out / 'observed_targets.npz'), 'observed_provenance': provenance,
        'old_fit_roots': list(range(36628, 36668)), 'old_heldout_roots': list(range(36668, 36676)),
        'new_fit_roots': sorted(set(nroots[nfit].tolist())), 'new_heldout_roots': sorted(set(nroots[nhold].tolist())),
        'observed_fit_roots': sorted(set(broots[bfit].tolist())), 'observed_heldout_roots': sorted(set(broots[bhold].tolist())),
        'dense_fit_states': len(nfit), 'dense_heldout_states': len(nhold), 'observed_fit_states': len(bfit),
        'observed_heldout_states': len(bhold), 'risk_context_excludes_lives_deaths': True,
        'labels': 'all37 actual held32/Phi96 outcomes plus actualPhi8/32/96 observed future; anchor only observedPhi0',
        'selection': 'mean old heldout, new heldout root BCE, observedPhi heldout root BCE; dense heldout harm<=help',
        'no_internal16_development_final_gradients': True, 'goal_complete': False})
    device = torch.device('cuda'); model.to(device).train()
    tensors = [torch.from_numpy(a).to(device) for a in (ox, op, oy, ot, od, nx, npred, ny, nt, nd, bx, bp, by, ax, ap)]
    OX, OP, OY, OT, OD, NX, NP, NY, NT, ND, BX, BP, BY, AX, AP = tensors
    pools_n = balanced_indices(nroots, ny[:, 0, 2], set(nroots[nfit]))
    pools_b = balanced_indices(broots, by[:, 2], set(broots[bfit]))
    frozen = {k: p.detach().cpu().clone() for k, p in model.reference.state_dict().items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=.001)
    valid = [('old', OX[ohold], OP[ohold], OY[ohold], oroots[ohold]),
        ('dense', NX[nhold], NP[nhold], NY[nhold], nroots[nhold]),
        ('observed', BX[bhold], BP[bhold], BY[bhold], broots[bhold])]
    best = float('inf'); selected_step = None; history = []; started = time.perf_counter()
    for step in range(1, args.updates + 1):
        oi = torch.tensor(np.random.choice(ofit, 96), device=device)
        ni = draw(pools_n, 96, device); bi = draw(pools_b, 128, device)
        ai = torch.randint(len(AX), (64,), device=device)
        oh, _ = model.predict_heads(OX[oi], OP[oi]); nh, _ = model.predict_heads(NX[ni], NP[ni])
        bh, _ = model.predict_heads(BX[bi], BP[bi]); ah, _ = model.predict_heads(AX[ai], AP[ai])
        old_loss = F.binary_cross_entropy_with_logits(oh[..., :3], OY[oi])
        new_loss = F.binary_cross_entropy_with_logits(nh[..., :3], NY[ni])
        observed_loss = F.binary_cross_entropy_with_logits(bh[:, 0, :3], BY[bi])
        anchor_loss = F.binary_cross_entropy_with_logits(ah[:, 0, :3], torch.ones_like(ah[:, 0, :3]))
        auxiliary = F.smooth_l1_loss(nh[..., 3].sigmoid(), NT[ni]) + F.smooth_l1_loss(F.softplus(nh[..., 4]), ND[ni])
        loss = new_loss + .25 * old_loss + observed_loss + .1 * anchor_loss + .1 * auxiliary
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.)
        optimizer.step()
        if step % 250 == 0 or step == args.updates:
            score, metrics = validate(model, valid)
            row = {'step': step, 'loss': float(loss.detach()), 'heldout_BCE': score, **metrics, 'seconds': time.perf_counter() - started}
            history.append(row); save_json(args.out / 'progress.json', row)
            print('lastlife actual risk update', json.dumps(row), flush=True)
            if score < best and metrics['dense_harm'] <= metrics['dense_help']:
                best = score; selected_step = step
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_steps': step,
                    'metrics': row}, args.out / f'selected-{step}.pt')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_steps': args.updates}, args.out / 'last.pt')
    assert selected_step is not None, 'no risk candidate satisfied actual heldout nonnegative safety; keep all trained weights'
    selected_path = args.out / f'selected-{selected_step}.pt'
    selected = torch.load(selected_path, weights_only=False, map_location='cpu')
    model.cpu().eval(); model.load_state_dict(selected['model'])
    assert all(torch.equal(p, model.reference.state_dict()[k]) for k, p in frozen.items())
    export = torch.jit.script(model)
    with torch.inference_mode():
        for begin in range(0, len(x_all), 128):
            xx, pp = torch.from_numpy(x_all[begin:begin + 128]), torch.from_numpy(pp_all[begin:begin + 128])
            assert torch.equal(model.option_logits(xx, pp)[0], export.option_logits(xx, pp)[0])
    export.save(str(args.out / 'policy.ts'))
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'),
        'initial_checkpoint_sha256': sha256(args.out / 'initial.ts'), 'baseline_checkpoint_sha256': sha256(args.out / 'baseline.ts'),
        'selected_checkpoint_sha256': sha256(selected_path), 'last_checkpoint_sha256': sha256(args.out / 'last.pt'),
        'actual_new_Adam_updates': args.updates, 'selected_new_Adam_updates': selected_step,
        'selected_heldout_BCE': best, 'frozen_reference_equal': True, 'python_jit_actual_inputs_equal': len(x_all),
        'history': history, 'goal_complete': False, 'scope': 'actual matched-risk training; fullNormal closed loop still unmeasured'})
    print('lastlife actual risk training complete', selected_step, sha256(args.out / 'policy.ts'), flush=True)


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
