"""Refit the 6B student with independently replayed low-resource rescues."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl import v1673_late_teacher_fit as baseline
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS

NEW_TEACHER_ROOTS = (38603, 38605, 38607)
SCREEN = tuple(range(38800, 38808))
UPDATES = 2 * (1 + len(NEW_TEACHER_ROOTS)) * baseline.STEPS


def score(model, x, prior, targets):
    with torch.inference_mode():
        prediction = model.option_logits(torch.from_numpy(x), torch.from_numpy(prior))[0].argmax(-1).numpy()
    return {'matched_teacher_action': int((prediction == targets).sum()),
            'predicted_interventions': int((prediction > 0).sum()), 'teacher_interventions': int((targets > 0).sum())}


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    old_plan = read(args.base / 'plan.json')
    old_proof = read(args.base / 'verification.json')
    assert old_proof['training_only'] and old_proof['frozen_Phi'] and old_proof['actual_gradient_updates'] == 4200
    assert old_plan['Phi_sha256'] == sha256(REFERENCE)
    frozen = {name: args.base / f'{name}.ts' for name in ('imitation', 'local_risk')}
    assert all(sha256(path) == old_proof['models'][name]['checkpoint_sha256'] for name, path in frozen.items())
    previous = {name: torch.jit.load(str(path)).eval() for name, path in frozen.items()}
    phi = previous['local_risk'].reference

    old_support = {Path(p): h for p, h in old_plan['teacher_evidence'].items()}
    anchors = {Path(p): h for p, h in old_plan['anchor_sources'].items()}
    assert len(old_support) == 4 and len(anchors) == 2
    assert all(sha256(path) == expected for path, expected in (old_support | anchors).items())
    new_proof = read(args.new / 'verification.json')
    assert new_proof['training_only'] and new_proof['seeds'] == new_proof['teacher_full_clear_roots'] == list(NEW_TEACHER_ROOTS)
    assert new_proof['actual_origins'] == 149 and new_proof['actual_positive_Bomb_origins'] == 0
    assert sha256(args.new / 'local_actions.npz') == new_proof['data_sha256']

    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    final_roots = {s for name in registry for s in read(REGISTRY / name)['seeds']}
    protected = set(read(args.protection / 'plan.json')['protected_never_gradient']) | set(old_plan['protected_never_gradient'])
    protected |= set(SCREEN) | set(read(PROTOCOL)['development_roots']) | final_roots
    assert set(SCREEN).issubset(EXPOSED_NON_FINAL_SEEDS) and set(SCREEN).isdisjoint(final_roots)
    historical_plan = read(args.initial / 'plan.json')
    historical_roots = set(historical_plan['historical_training_roots'])
    initial = args.initial / 'head-historical.pt'
    assert historical_roots.isdisjoint(protected | set(NEW_TEACHER_ROOTS))
    assert sha256(initial) == old_plan['initial_head_sha256']
    weights = torch.load(initial, map_location='cpu', weights_only=True)
    assert weights['training_seed'] is None and weights['plan_sha256'] == sha256(args.initial / 'plan.json')

    data = baseline.verified_teachers([*(p.parent for p in old_support), args.new], protected, phi)
    x, prior, target, roots, _, teacher_evidence = data
    inputs = data[:-1]
    assert set(NEW_TEACHER_ROOTS).issubset(roots) and (x[:, 3] == 0).all()
    safe, safe_roots, anchor_checks = baseline.safe_6B_anchors([p.parent for p in anchors], protected | set(baseline.MATCHED))
    assert set(safe_roots).isdisjoint(NEW_TEACHER_ROOTS)
    safe_logits = canonical_prior(phi, safe)
    fitted = set(roots.tolist()) | set(safe_roots) | historical_roots
    assert fitted.isdisjoint(protected) and set(old_plan['fitted_roots']).issubset(fitted)

    out = args.out
    out.mkdir(exist_ok=False)
    for path in (Path(__file__), Path(baseline.__file__)):
        shutil.copy2(path, out / path.name)
    save_json(out / 'plan.json', {'training_only': True, 'fitted_roots': sorted(fitted), 'locked_screen_seeds': SCREEN,
              'protected_never_gradient': sorted(protected), 'new_holdout_roots': NEW_TEACHER_ROOTS, 'registered_final_panels': registry,
              'Phi_sha256': sha256(REFERENCE), 'parent_sha256': sha256(frozen['local_risk']), 'initial_head_sha256': sha256(initial),
              'teacher_evidence': teacher_evidence, 'anchor_sources': anchor_checks,
              'label_row_by_seed': {str(s): int((roots == s).sum()) for s in sorted(set(roots.tolist()))},
              'updates_per_fit': baseline.STEPS, 'source_sha256': sha256(__file__), 'fit_implementation_sha256': sha256(baseline.__file__),
              'scope': 'same decoder, loss weights, old teachers and winning anchors; add replayed 6B decisions; entire seed held in each fold'})
    models = {}
    for name, risk in (('imitation', False), ('local_risk', True)):
        diagnostics = []
        for seed in NEW_TEACHER_ROOTS:
            held = roots == seed
            model = baseline.train(weights['head'], inputs, ~held, safe, safe_logits, risk)
            diagnostics.append({'seed': seed, 'actual_held_rows': int(held.sum()),
                                'old': score(previous[name], x[held], prior[held], target[held]),
                                'refit': score(model, x[held], prior[held], target[held])})
        model = baseline.train(weights['head'], inputs, np.ones(len(x), bool), safe, safe_logits, risk)
        for key, value in model.reference.state_dict().items():
            assert torch.equal(value, phi.state_dict()[key])
        path = baseline.checked_export(model, out, name, x, prior)
        models[name] = {'checkpoint_sha256': sha256(path), 'actual_gradient_updates': UPDATES // 2,
                        'held_diagnostics': diagnostics, 'intervention_margin': model.intervention_margin}
        print(name, models[name], flush=True)
    assert registry == {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    result = {'training_only': True, 'frozen_Phi': True, 'actual_gradient_updates': UPDATES, 'actual_teacher_rows': len(x),
              'actual_new_teacher_rows': int(np.isin(roots, NEW_TEACHER_ROOTS).sum()), 'actual_winning_anchors': len(safe), 'models': models}
    save_json(out / 'verification.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'new', 'initial', 'protection', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
