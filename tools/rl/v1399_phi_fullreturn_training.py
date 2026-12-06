"""Phi-aligned fullNormal Q learning, retaining true all-failure teacher states."""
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
from tools.rl.v1389_full_return_option_policy import FullReturnOptionPolicy
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

BASIS = Path('.tmp_v1374_causal_option_training_20261201/telegraph/policy.ts')


def main(args):
    args.out.mkdir(exist_ok=False)
    for name in ('v1389_full_return_option_policy.py', 'v1390_full_return_training.py'):
        shutil.copy2(ROOT / 'tools/rl' / name, args.out / name)
    torch.set_num_threads(1)
    torch.manual_seed(1390)
    save_json(args.out / 'waiting_plan.json', {'data': str(args.data), 'actual_requested_updates': args.updates,
        'target': 'real fullNormal terminal1/else0 for observed actions, all37 teacher fates',
        'scope': 'fullreturn value regression, not PPO or a short-horizon survival target; no gradients from internal16/dev/final'})
    deadline = time.monotonic() + 14400
    while not (args.data / 'manifest.json').exists():
        if (args.data / 'execution_failure.json').exists():
            raise RuntimeError('real audited fullreturn data failed')
        if time.monotonic() > deadline:
            raise TimeoutError('completed actual fullreturn labels required')
        time.sleep(10)
    meta = json.loads((args.data / 'manifest.json').read_text())
    prior_path = Path(meta['prior_checkpoint'])
    assert sha256(prior_path) == meta['prior_checkpoint_sha256']
    assert sha256(args.data / 'montecarlo.npz') == meta['montecarlo_sha256']
    assert sha256(args.data / 'fullending_counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(args.data / 'montecarlo.npz', allow_pickle=False) as d:
        x, option, target, seed, group = [d[k].copy() for k in ('features', 'option', 'normal_return', 'seed', 'group')]
    with np.load(args.data / 'fullending_counterfactuals.npz', allow_pickle=False) as d:
        tx, ty = d['features'].copy(), d['normal_return'].copy()
    rescuable = ty.any(axis=1)
    if not rescuable.any():
        save_json(args.out / 'no_corrective_teacher_state.json', {'actual_new_Adam_updates': 0, 'reason': 'all measured initial8f options fail underPhi continuation; need earlier or multi-step training interventions, do not invent positive actions', 'goal_complete': False})
        return
    assert tx.shape[1] == 576 and ty.shape == (len(tx), 37) and set(np.unique(target)) == {0., 1.}
    fit = np.flatnonzero(seed < 36752)
    heldout = np.flatnonzero(seed >= 36752)
    assert len(heldout) and not set(seed) & set(range(36676, 36692))
    fit_groups = [np.flatnonzero((group == g) & (seed < 36752)) for g in sorted(set(group[fit].tolist()))]
    fit_groups = [values for values in fit_groups if len(values)]
    model = FullReturnOptionPolicy(REFERENCE, BASIS, prior_path, margin=.1).eval()
    prior = canonical_prior(model.reference, x)
    teacher_prior = canonical_prior(model.reference, tx)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    frozen = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith(('reference.', 'prior_policy.'))}
    scripted = torch.jit.script(model)
    scripted.save(str(args.out / 'initial.ts'))
    initial_mismatch = 0
    with torch.inference_mode():
        natural = np.flatnonzero(group < 16)
        for block in np.array_split(natural, max(1, len(natural) // 256)):
            xx, pp = torch.from_numpy(x[block]), torch.from_numpy(prior[block])
            logits = model.option_logits(xx, pp)[0]
            gap = logits.topk(2, -1).values
            for i in torch.nonzero(gap[:, 0] - gap[:, 1] < 1e-4).flatten().tolist():
                logits[i] = model(torch.from_numpy(x[block[i]]))[0]
            initial_mismatch += int((logits.argmax(-1).numpy() != option[block]).sum())
    assert initial_mismatch == 0
    save_json(args.out / 'plan.json', {'dataset_manifest_sha256': sha256(args.data / 'manifest.json'),
        'prior_checkpoint': str(prior_path), 'prior_checkpoint_sha256': sha256(prior_path), 'basis_checkpoint': str(BASIS), 'basis_sha256': sha256(BASIS),
        'observed_MC_rows': len(x), 'teacher_states': len(tx), 'teacher_actual_fullreturn_labels': len(ty) * 37,
        'fit_roots': list(range(36740, 36752)), 'heldout_roots': list(range(36752, 36756)),
        'actual_heldout_roots_with_rows': sorted(set(seed[heldout].tolist())),
        'sampling': 'uniform source group then uniform observed state; unobserved alternatives have no BCE label',
        'objective': 'actual selected-option fullreturn BCE plus complete37 teacher BCE; conservative score regularizer and frozen risk-feature distillation are regularizers, not fabricated outcomes',
        'scope': 'Phi before6B; fixed prior37-option continuation in6B unless learned fullreturn advantage>.1; no native future at student inference',
        'selection': 'minimum heldout source-root BCE among checkpoints choosing actual winning teacher options at all measured fullreturn states',
        'actual_requested_new_Adam_updates': args.updates, 'initial_6B_natural_choices_match_prior': True, 'goal_complete': False})
    model.cuda().train()
    basis = torch.jit.load(str(BASIS), map_location='cuda').eval()
    for parameter in basis.parameters():
        parameter.requires_grad_(False)
    xx, pp, aa, yy, cx, cp, cy = [torch.from_numpy(v).cuda() for v in (x, prior, option, target, tx, teacher_prior, ty)]
    optimizer = torch.optim.AdamW([
        {'params': list(model.context.parameters()) + list(model.scorer[:-1].parameters()), 'lr': 1e-5},
        {'params': list(model.scorer[-1].parameters()), 'lr': 3e-4}], weight_decay=.001)
    rng = np.random.default_rng(1390)
    history, best, selected_step = [], float('inf'), None
    started = time.perf_counter()
    for step in range(1, args.updates + 1):
        chosen_groups = rng.integers(len(fit_groups), size=128)
        cpu_index = np.array([fit_groups[g][rng.integers(len(fit_groups[g]))] for g in chosen_groups], np.int64)
        index = torch.from_numpy(cpu_index).cuda()
        heads, _ = model.predict_heads(xx[index], pp[index])
        q = heads[..., 5]
        chosen_q = q.gather(1, aa[index, None]).squeeze(1)
        mc_loss = F.binary_cross_entropy_with_logits(chosen_q, yy[index])
        teacher_heads, _ = model.predict_heads(cx, cp)
        teacher_loss = F.binary_cross_entropy_with_logits(teacher_heads[..., 5], cy)
        conservative = (q.logsumexp(-1) - chosen_q).mean()
        with torch.no_grad():
            risk_target = basis.predict_heads(xx[index], pp[index])[0]
        distill = F.smooth_l1_loss(heads[..., :5], risk_target)
        loss = mc_loss + 2. * teacher_loss + .02 * conservative + .05 * distill
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], .5)
        optimizer.step()
        if step % 200 == 0 or step == args.updates:
            with torch.no_grad():
                values = []
                for root in sorted(set(seed[heldout].tolist())):
                    rows = np.flatnonzero(seed == root)
                    logits = torch.cat([model.predict_heads(xx[part], pp[part])[0][..., 5] for part in np.array_split(rows, max(1, len(rows) // 256))])
                    selected = logits.gather(1, aa[rows, None]).squeeze(1)
                    values.append(float(F.binary_cross_entropy_with_logits(selected, yy[rows])))
                validation = float(np.mean(values))
                actor_logits, _ = model.option_logits(cx, cp)
                teacher_choice = actor_logits.argmax(-1)
                teacher_successes = int(cy.gather(1, teacher_choice[:, None]).sum())
                teacher_error = int(((teacher_heads[..., 5] > 0) != cy.bool()).sum())
            row = {'step': step, 'MC_BCE': float(mc_loss.detach()), 'teacher_BCE': float(teacher_loss.detach()),
                'heldout_root_BCE': validation, 'teacher_conditional_winning_choices': teacher_successes,
                'teacher_states': len(tx), 'rescuable_teacher_states': int(rescuable.sum()), 'teacher_threshold_errors': teacher_error, 'seconds': time.perf_counter() - started}
            history.append(row)
            save_json(args.out / 'progress.json', row)
            print('fullending value update', json.dumps(row), flush=True)
            if teacher_successes == int(rescuable.sum()) and validation < best:
                best, selected_step = validation, step
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_updates': step}, args.out / f'selected-{step}.pt')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'actual_new_Adam_updates': args.updates}, args.out / 'last.pt')
    if selected_step is None:
        save_json(args.out / 'unqualified_teacher_fit.json', {'actual_new_Adam_updates': args.updates,
            'reason': 'no saved candidate chose actual winning options at every measured fullreturn teacher state', 'history': history, 'goal_complete': False})
        return
    selected_path = args.out / f'selected-{selected_step}.pt'
    selected = torch.load(selected_path, weights_only=False, map_location='cpu')
    model.cpu().eval()
    model.load_state_dict(selected['model'])
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items())
    export = torch.jit.script(model)
    count = 0
    with torch.inference_mode():
        for begin in range(0, len(x), 256):
            values, cached = torch.from_numpy(x[begin:begin + 256]), torch.from_numpy(prior[begin:begin + 256])
            assert torch.equal(model.option_logits(values, cached)[0], export.option_logits(values, cached)[0])
            count += len(values)
        teacher_choice = export(torch.from_numpy(tx))[0].argmax(-1).numpy()
        assert np.all(ty[np.arange(len(ty)), teacher_choice][rescuable] == 1)
    export.save(str(args.out / 'policy.ts'))
    changed = sum(not torch.equal(v, model.state_dict()[k]) for k, v in initial.items() if not k.startswith(('reference.', 'prior_policy.')))
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'),
        'selected_checkpoint_sha256': sha256(selected_path), 'last_checkpoint_sha256': sha256(args.out / 'last.pt'),
        'actual_new_Adam_updates': args.updates, 'selected_new_Adam_updates': selected_step,
        'heldout_root_BCE': best, 'frozen_reference_and_prior_equal': True, 'changed_trainable_tensors': changed,
        'python_jit_actual_inputs_equal': count, 'teacher_conditional_selected_options': teacher_choice.tolist(),
        'teacher_conditional_winning_choices': int(rescuable.sum()), 'teacher_states': len(tx), 'rescuable_teacher_states': int(rescuable.sum()), 'history': history,
        'scope': 'actual fullreturn value learning; selected teacher options have measured winning prior-policy continuations, not yet a new closed-loop fullNormal score', 'goal_complete': False})
    print('actual fullending value training complete', selected_step, sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'data'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--updates', type=int, default=4000)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
