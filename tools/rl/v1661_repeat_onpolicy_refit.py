"""Refit repeated repairs against measured continuations of the frozen student."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1651_repeated_early_option_fit import EarlyRepeatPolicy, anchors, checked_export, teacher_rows
from touhou_rl.training_arena.logic import sha256

STEPS = 800
DIAGNOSTIC = (37430, 37720)


def whole_game_pairs(folders, student_dir, checkpoint_sha, protected):
    source_path = student_dir / 'verification.json'
    student = read(source_path)
    assert student['training_only'] and student['actual_roots'] == student['native_full_replays'] == 4
    origins = {row['seed']: row for row in student['rows']}
    seen = set()
    results = []
    for folder in folders:
        plan = read(folder / 'plan.json')
        proof = read(folder / 'verification.json')
        assert plan['training_only'] and proof['training_only']
        assert plan['checkpoint_sha256'] == checkpoint_sha and plan['student_proof_sha256'] == sha256(source_path)
        assert proof['exact_unchanged_full_suffixes'] == proof['actual_origins'] == 4
        for row in proof['rows']:
            seed, index = row['seed'], row['branch_index']
            assert seed in origins and seed not in protected and (seed, index) not in seen
            seen.add((seed, index))
            native = origins[seed]
            data_path = Path(native['source']) / 'trajectory.npz'
            assert sha256(data_path) == native['trajectory_sha256']
            with np.load(data_path, allow_pickle=False) as source:
                state = source['features'][index]
                assert source['option_decision'][index] and int(source['option'][index]) == row['actual_student_option']
                assert int(source['stage'][index]) == row['stage'] and row['stage'] in (4, 5)
            good, bad = [], []
            for arm in row['arms']:
                option = arm['option']
                episode = Path(arm['source']) / 'episode.json'
                replay = folder / f'seed-{seed}-index-{index}' / f'audit-{option:02d}' / 'verification.json'
                assert sha256(episode) == arm['episode_sha256']
                assert sha256(replay) == arm['independent_replay_sha256']
                audit = read(replay)
                assert audit['all_replayed576_equal'] and audit['native_final_equal']
                assert audit['normal_cleared'] == arm['normal_cleared']
                (good if arm['normal_cleared'] else bad).append(option)
            results.extend((seed, index, state, win, loss) for win in good for loss in bad)
    assert len(seen) == 8 and results
    return results


def teacher_options(data, phi):
    x, physical, roots, evidence = data
    prior = canonical_prior(phi, x)
    original = prior.argmax(-1)
    usable = (physical < 0) | ((physical % 2 == 0) & (physical != original) & (physical // 2 % 2 == original // 2 % 2))
    target = np.where(physical < 0, 0, 1 + (physical // 4) * 2).astype(np.int64)
    return x[usable], prior[usable], target[usable], roots[usable], evidence


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = read(args.fit / 'plan.json')
    proof = read(args.fit / 'verification.json')
    parent_path = args.fit / 'terminal.ts'
    parent_sha = sha256(parent_path)
    assert proof['training_only'] and proof['frozen_Phi'] and parent_sha == proof['models']['terminal']['checkpoint_sha256']
    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    protected = set(plan['protected_never_gradient'])
    protected.update(s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds'])
    assert set(DIAGNOSTIC).issubset(protected)
    a, a_roots, known, a_proof = anchors(args.cohorts, protected)
    phi = torch.jit.load(str(REFERENCE)).eval()
    ap = canonical_prior(phi, a)
    t, tp, target, t_roots, t_proof = teacher_options(teacher_rows([args.balanced], known), phi)
    old, oldp, oldtarget, oldroots, d_proof = teacher_options(teacher_rows(args.diagnostics, known), phi)
    hold = np.isin(oldroots, DIAGNOSTIC)
    assert hold.sum() == proof['models']['terminal']['whole_seed_teacher_holdout']
    assert set(np.unique(t_roots)) == {37702, 37713, 37726, 37728}
    pairs = whole_game_pairs(args.endings, args.student, parent_sha, protected)
    x = np.stack([entry[2] for entry in pairs])
    prior = canonical_prior(phi, x)
    positive = np.array([entry[3] for entry in pairs], dtype=np.int64)
    negative = np.array([entry[4] for entry in pairs], dtype=np.int64)
    parent = torch.jit.load(str(parent_path)).eval()
    with torch.inference_mode():
        previous = parent.option_logits(torch.from_numpy(a), torch.from_numpy(ap))[0]
        pair_logits = parent.option_logits(torch.from_numpy(x), torch.from_numpy(prior))[0]
    row_ids = np.arange(len(x))
    usable = (pair_logits[row_ids, positive].numpy() > -9999) & (pair_logits[row_ids, negative].numpy() > -9999)
    assert usable.any()
    x, prior, positive, negative = [item[usable] for item in (x, prior, positive, negative)]
    included = [entry for entry, accepted in zip(pairs, usable) if accepted]
    fitted = set(plan['fitted_seeds']) | set(t_roots.tolist()) | set(a_roots.tolist()) | {entry[0] for entry in included}
    assert protected.isdisjoint(fitted)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {
        'training_only': True, 'Phi_sha256': sha256(REFERENCE), 'parent_sha256': parent_sha,
        'fitted_seeds': sorted(fitted), 'protected_never_gradient': sorted(protected),
        'teacher_sources': t_proof, 'teacher_diagnostic_sources': d_proof, 'winner_anchors': a_proof,
        'native_ending_evidence': {str(folder / 'verification.json'): sha256(folder / 'verification.json')
                                   for folder in args.endings},
        'native_pairs': [[seed, index, win, loss] for seed, index, _, win, loss in included],
        'teacher_fit_rows': len(t), 'anchor_rows': len(a), 'teacher_diagnostic_rows': int(hold.sum()),
        'steps_per_arm': STEPS, 'trainable_layers': ['head.macro.2', 'head.adaptive.2'],
        'source_sha256': sha256(__file__), 'terminal_weight': .18, 'anchor_weight': 2.,
    })
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def array(value):
        return torch.from_numpy(value).to(device)

    ax, av, px, pv, pos, neg = map(array, (a, ap, x, prior, positive[:, None], negative[:, None]))
    tx, tv, labels = map(array, (t, tp, target))
    reference_logits = previous.to(device)
    legal_anchors = (reference_logits > -9999).sum(-1)
    weights = np.array([sum(other[:2] == entry[:2] for other in included) for entry in included])
    pair_weights = array((1 / weights).astype(np.float32))
    results = {}
    for name, use_return in (('balanced', False), ('onpolicy_return', True)):
        torch.manual_seed(1661)
        model = EarlyRepeatPolicy().eval()
        model.load_state_dict(parent.state_dict(), strict=True)
        model.requires_grad_(False)
        actor = list(model.head.macro[-1].requires_grad_(True).parameters())
        actor += list(model.head.adaptive[-1].requires_grad_(True).parameters())
        model.to(device)
        optimizer = torch.optim.AdamW(actor, lr=.00015, weight_decay=.007)
        random = torch.Generator(device=device).manual_seed(1661)
        losses = []
        for step in range(1, STEPS + 1):
            i = torch.randint(len(tx), (96,), device=device, generator=random)
            j = torch.randint(len(ax), (112,), device=device, generator=random)
            imitation = F.cross_entropy(model.options(tx[i], tv[i]), labels[i])
            delta = model.options(ax[j], av[j]) - reference_logits[j]
            anchor = (delta.square().sum(-1) / legal_anchors[j]).mean()
            loss = imitation + 2. * anchor
            if use_return:
                predicted = model.options(px, pv)
                difference = predicted.gather(-1, pos) - predicted.gather(-1, neg)
                preference = (F.softplus(-difference.flatten()) * pair_weights).sum() / pair_weights.sum()
                loss = loss + .18 * preference
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor, 1.)
            optimizer.step()
            if step % 200 == 0:
                losses.append(float(loss.detach()))
                print(name, 'updates', step, losses[-1], flush=True)
        assert all(int(item['step']) == STEPS for item in optimizer.state.values())
        file = checked_export(model, args.out, name, old[hold], oldp[hold])
        for key, value in model.state_dict().items():
            if not key.startswith(('head.macro.2.', 'head.adaptive.2.')):
                assert torch.equal(value, parent.state_dict()[key]), key
        with torch.inference_mode():
            predicted = model.options(torch.from_numpy(x), torch.from_numpy(prior)).numpy()
            held = model.options(torch.from_numpy(old[hold]), torch.from_numpy(oldp[hold])).argmax(-1).numpy()
        margin = predicted[np.arange(len(x)), positive] - predicted[np.arange(len(x)), negative]
        results[name] = {'checkpoint_sha256': sha256(file), 'actual_optimizer_steps': STEPS,
            'paired_win_margins': margin.tolist(), 'actual_pairs_ranked_correctly': int((margin > 0).sum()),
            'held_teacher_correct': int((held == oldtarget[hold]).sum()), 'loss_checkpoints': losses}
    assert registry == {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    result = {'training_only': True, 'frozen_Phi': True, 'actual_gradient_updates': STEPS * len(results),
        'measured_preference_pairs': len(included), 'measured_origins_with_outcome_changes': len({r[:2] for r in included}),
        'new_complete_games_in_fit': 0, 'models': results}
    save_json(args.out / 'verification.json', result)
    print('refit complete', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('fit', 'student', 'balanced', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    for key, count in (('cohorts', 2), ('endings', 2), ('diagnostics', 4)):
        parser.add_argument('--' + key, nargs=count, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
