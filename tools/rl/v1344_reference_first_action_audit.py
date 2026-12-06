"""Verify the dynamic-Phi first action under the original single-query CPU layout."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    source = Path('.tmp_v1342_counterfactual_dataset_20261201')
    meta = json.loads((source / 'manifest.json').read_text())
    assert sha256(source / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    model = torch.jit.load(str(REFERENCE)).eval()
    assert sha256(REFERENCE) == meta['reference_sha256']
    with np.load(source / 'counterfactuals.npz', allow_pickle=False) as data:
        x = data['features'][:, :522].copy()
        cached = data['frozen_reference_logits'].argmax(-1)
        candidates = data['candidate_action'].copy()
    actual = []
    with torch.inference_mode():
        for row in torch.from_numpy(x):
            logits = model(row.unsqueeze(0))[0][0]
            top = logits.topk(2).values
            if bool(top[0] - top[1] < 1e-4):
                logits = model(row)[0]
            actual.append(int(logits.argmax()))
    actual = np.asarray(actual)
    mismatch = int((cached != actual).sum())
    same_shoot = int(((candidates[:, 1] // 2) % 2 == (actual // 2) % 2).sum())
    assert mismatch == 0 and same_shoot == len(x)
    save_json(args.out / 'verification.json', {'source_manifest_sha256': sha256(source / 'manifest.json'),
        'reference_sha256': sha256(REFERENCE), 'actual_query_rows': len(x),
        'original_cpu1_single_query_action_mismatches': mismatch,
        'candidate_shoot_bit_matches_original_baseline': same_shoot,
        'scope': 'same actual current observations, exact original baseline first-step CPU1/single-query layout; establishes matching initial action, not future option or final Normal success'})
    print('original baseline first actions audited', len(x), 'rows; mismatches', mismatch, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
