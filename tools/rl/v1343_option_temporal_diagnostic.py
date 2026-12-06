"""Measure real action-option diversity and short-prefix safety without relabeling."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    source = Path('.tmp_v1342_counterfactual_dataset_20261201')
    meta = json.loads((source / 'manifest.json').read_text())
    assert sha256(source / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(source / 'counterfactuals.npz', allow_pickle=False) as data:
        action = data['candidate_action'].copy()
        scores = data['native_scores'].copy()
        reference = data['frozen_reference_logits'].argmax(-1)
    fatal_step = -scores[:, :, 3]
    safe8 = fatal_step >= 4
    safe32 = fatal_step >= 16
    safe96 = (scores[:, :, 1] == 0) & (scores[:, :, 2] == 0)
    same_first = []
    changed = improved8 = improved32 = improved96 = 0
    for i, current in enumerate(reference):
        found = np.flatnonzero(action[i, 1:] == current)
        if not len(found):
            continue
        j = int(found[0]) + 1
        physical_change = bool(np.any(scores[i, 0, :5] != scores[i, j, :5]))
        a = bool(not safe8[i, 0] and safe8[i, j])
        b = bool(not safe32[i, 0] and safe32[i, j])
        c = bool(not safe96[i, 0] and safe96[i, j])
        changed += physical_change
        improved8 += a
        improved32 += b
        improved96 += c
        if (a or b or c) and len(same_first) < 12:
            same_first.append({'query': meta['queries'][i], 'reference_action': int(current),
                'dynamicPhi_native_score': scores[i, 0].tolist(),
                'hold_same_first_action32_native_score': scores[i, j].tolist(),
                'hold_same_first_action_option_column': j,
                'scope': 'same first2f input, different later continuation; does not prove a specific8f policy full-game outcome'})
    result = {
        'source_manifest_sha256': sha256(source / 'manifest.json'), 'actual_query_states': len(action),
        'actual_alternative_outcomes': len(action) * 36,
        'states_with_safe_alternative8': int(safe8[:, 1:].any(-1).sum()),
        'states_with_safe_alternative32': int(safe32[:, 1:].any(-1).sum()),
        'states_with_safe_alternative96': int(safe96[:, 1:].any(-1).sum()),
        'same_first_action_different_physical_outcomes': changed,
        'same_first_action_better8_prefix': improved8,
        'same_first_action_better32_prefix': improved32,
        'same_first_action_better96': improved96, 'examples': same_first,
        'scope': 'real recorded37 native option outcomes; fatal index is observed after2f steps, index>=4 implies no tracked fatal in first8f; original scores unchanged; held32 and dynamicPhi differ after first action, not immediate-action labels or final Normal acceptance',
    }
    save_json(args.out / 'verification.json', result)
    print('actual option temporal diagnostic', len(action), 'states;', changed,
          'same-first-action different-continuation outcomes;', improved8, 'better8prefix', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
