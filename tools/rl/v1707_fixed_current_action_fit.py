"""Train matched 6B students with different access to fixed current Phi actions."""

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
from tools.rl import v1651_repeated_early_option_fit as decoder
from tools.rl import v1673_late_teacher_fit as late
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS

SCREEN = tuple(range(39000, 39008))
ROOTS = (38603, 38605, 38607, 38906, 38907, 38911, 38912)
MODES = {'exclude_current': 0, 'include_current': 1, 'only_current': 2}
TOTAL_UPDATES = len(MODES) * (len(ROOTS) + 1) * late.STEPS


def score(model, x, prior, target):
    base = prior.argmax(-1)
    fixed = 1 + (base // 4) * 2
    hold = (target == fixed) & (base % 2 == 0)
    with torch.inference_mode():
        pick = model.option_logits(torch.from_numpy(x), torch.from_numpy(prior))[0].argmax(-1).numpy()
    return {'rows': len(x), 'correct': int((pick == target).sum()), 'hold_rows': int(hold.sum()),
            'matched_holds': int(((pick == target) & hold).sum()), 'fixed_current_proposals': int(((pick == fixed) & (base % 2 == 0)).sum()),
            'other_teacher_moves': int(((target > 0) & ~hold).sum())}


def main(args):
    identity()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    prev = read(args.baseline / 'plan.json')
    prev_proof = read(args.baseline / 'verification.json')
    assert prev_proof['training_only'] and prev_proof['frozen_Phi'] and prev_proof['actual_gradient_updates'] == 5600
    assert prev['Phi_sha256'] == sha256(REFERENCE)
    support = {Path(p): h for p, h in prev['teacher_evidence'].items() if 'v1696_low_stock_repair' not in p}
    anchors = {Path(p): h for p, h in prev['anchor_sources'].items()}
    assert len(support) == 4 and len(anchors) == 2
    assert all(sha256(p) == h for p,h in (support | anchors).items())
    extra = read(args.examples / 'verification.json')
    assert extra['training_only'] and extra['seeds'] == extra['teacher_full_clear_roots'] == list(ROOTS)
    assert extra['actual_origins'] == 308 and extra['teacher_selected_hold_current_Phi'] == 81
    assert sha256(args.examples / 'local_actions.npz') == extra['data_sha256']

    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    final_roots = {s for p in registry for s in read(REGISTRY / p)['seeds']}
    protected = set(prev['protected_never_gradient']) | set(read(PROTOCOL)['development_roots']) | set(SCREEN) | final_roots
    assert set(SCREEN).issubset(EXPOSED_NON_FINAL_SEEDS) and set(SCREEN).isdisjoint(final_roots)
    initial = args.initial / 'head-historical.pt'
    assert sha256(initial) == prev['initial_head_sha256']
    weights = torch.load(initial, map_location='cpu', weights_only=True)
    assert weights['training_seed'] is None and weights['plan_sha256'] == sha256(args.initial / 'plan.json')
    history = set(read(args.initial / 'plan.json')['historical_training_roots'])
    assert history.isdisjoint(protected | set(ROOTS))
    phi = torch.jit.load(str(REFERENCE)).eval()
    sources = [*(p.parent for p in support), args.examples]
    datasets = {n: late.verified_teachers(sources, protected, phi, hold_current_mode=m) for n,m in MODES.items()}
    canonical = datasets['include_current']
    assert set(ROOTS).issubset(canonical[3])
    safe, anchor_roots, anchor_checks = late.safe_6B_anchors([p.parent for p in anchors], protected | set(late.MATCHED) | set(ROOTS))
    safe_logits = canonical_prior(phi, safe)
    fitted = history | set(anchor_roots) | set(canonical[3].tolist())
    assert fitted.isdisjoint(protected) and set(anchor_roots).isdisjoint(ROOTS)

    out = args.out
    out.mkdir(exist_ok=False)
    files = (Path(__file__), Path(late.__file__), Path(decoder.__file__))
    for path in files:
        shutil.copy2(path, out / path.name)
    save_json(out / 'plan.json', {'training_only': True, 'fitted_roots': sorted(fitted), 'locked_screen_seeds': SCREEN,
        'protected_never_gradient': sorted(protected), 'held_roots': ROOTS, 'registered_final_panels': registry,
        'Phi_sha256': sha256(REFERENCE), 'initial_head_sha256': sha256(initial), 'teacher_evidence': canonical[-1],
        'anchor_sources': anchor_checks, 'mode_by_arm': MODES, 'updates_per_fit': late.STEPS,
        'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
        'scope': 'same training rows where representable; modes retain compatible targets; same 8-frame decoder, anchor objective, and zero Bomb scope'})
    x, prior, target, roots, _, _ = canonical
    result = {}
    for name, mode in MODES.items():
        data = datasets[name][:-1]
        fit_roots = data[3]
        metrics = []
        for seed in ROOTS:
            held = roots == seed
            train = fit_roots != seed
            model = late.train(weights['head'], data, train, safe, safe_logits, True, hold_current_mode=mode)
            metrics.append({'seed': seed, **score(model, x[held], prior[held], target[held])})
        model = late.train(weights['head'], data, np.ones(len(fit_roots), bool), safe, safe_logits, True, hold_current_mode=mode)
        assert all(torch.equal(v, phi.state_dict()[k]) for k,v in model.reference.state_dict().items())
        path = late.checked_export(model, out, name, x, prior)
        aggregate = {field: sum(row[field] for row in metrics) for field in metrics[0] if field != 'seed'}
        result[name] = {'checkpoint_sha256': sha256(path), 'actual_gradient_updates': (len(ROOTS)+1)*late.STEPS,
            'teacher_rows': len(fit_roots), 'new_teacher_rows': int(np.isin(fit_roots, ROOTS).sum()), 'saved_mode': mode,
            'margin': model.intervention_margin, 'held': aggregate, 'held_by_root': metrics}
        print(name, aggregate, flush=True)
    assert registry == {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    save_json(out/'verification.json', {'training_only': True, 'frozen_Phi': True, 'actual_gradient_updates': TOTAL_UPDATES,
              'actual_winning_anchors': len(safe), 'models': result})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'examples', 'initial', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
