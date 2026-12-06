"""Inspect hard gate errors in the actual observable classifier representation."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SOURCE = Path('.tmp_v1329_margin_gate_refinement_20261201')
GATE = Path('.tmp_v1324_incremental48_preservation_gate_20261201')
DATA = Path('.tmp_v1324_incremental48_preservation_data_20261201')


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    model = torch.jit.load(str(SOURCE / 'raw_policy.ts')).eval()
    meta = json.loads((DATA / 'manifest.json').read_text())
    assert sha256(DATA / 'gate.npz') == meta['gate_sha256']
    with np.load(GATE / 'arbitration.npz', allow_pickle=False) as data:
        effective = data['effective_disagreement'].copy()
    with np.load(DATA / 'gate.npz', allow_pickle=False) as data:
        y = data['intervene'].copy()
        indices = np.flatnonzero((y > .5) | effective)
        x, y = data['features'][indices].copy(), y[indices]
    representations, scores = [], []
    canonical = 0
    with torch.inference_mode():
        for values in torch.from_numpy(x).split(256):
            p = model.base(values[:, :522])[0]
            q = model.inner.action_logits(values, p)
            score = model.paired_score(values, p, q)
            p, q = p.clone(), q.clone()
            pa, qa = p.topk(2, dim=-1).values, q.topk(2, dim=-1).values
            boundary = ((pa[:, 0] - pa[:, 1] < 1e-4) | (qa[:, 0] - qa[:, 1] < 1e-4)
                        | ((score.sigmoid() - .95).abs() < 1e-4))
            for i in torch.nonzero(boundary).flatten().tolist():
                p[i] = model.base(values[i, :522])[0]
                q[i] = model.inner.action_logits(values[i], p[i])
                canonical += 1
            relative = (q - q.amax(-1, keepdim=True)).clamp(-16, 0) / 8
            visible = torch.cat((model.context(values, p), relative), dim=-1)
            representations.append(visible.numpy().copy())
            scores.append(model.classifier(visible).squeeze(-1).numpy().copy())
    visible = np.concatenate(representations)
    score = np.concatenate(scores)
    positive, negative = np.flatnonzero(y > .5), np.flatnonzero(y < .5)
    cutoff = float(np.log(.95 / .05))
    bad = negative[score[negative] > cutoff]
    pairs = []
    for at in bad:
        difference = visible[positive] - visible[at]
        mse = np.square(difference).mean(-1)
        neighbors = np.argsort(mse)[:5]
        nearest = []
        for near in neighbors:
            other = int(positive[near])
            changed = np.flatnonzero(visible[other] != visible[at])
            nearest.append({
                'positive_full_dataset_row': int(indices[other]), 'positive_logit': float(score[other]),
                'representation_bitwise_equal': bool(np.array_equal(visible[at], visible[other])),
                'maximum_visible_difference': float(np.abs(visible[at] - visible[other]).max()),
                'visible_mse': float(mse[near]), 'differing_visible_components': changed.tolist(),
                'raw_observation_max_difference': float(np.abs(x[at] - x[other]).max()),
                'differing_raw_components': np.flatnonzero(x[at] != x[other]).tolist(),
            })
        pairs.append({'negative_full_dataset_row': int(indices[at]), 'negative_logit': float(score[at]),
            'is_known_win_appended_anchor': bool(indices[at] >= meta['winning_preservation_offset']),
            'nearest_opposite_labels': nearest})
    save_json(args.out / 'verification.json', {
        'checkpoint_sha256': sha256(SOURCE / 'raw_policy.ts'),
        'data_manifest_sha256': sha256(DATA / 'manifest.json'),
        'actual_effective_rows': len(x), 'classifier_visible_features': visible.shape[1],
        'canonical_single_rows': canonical,
        'cpu_positive_false_negatives': int((score[positive] <= cutoff).sum()),
        'cpu_negative_false_positives': len(bad), 'pairs': pairs,
        'scope': 'actual current model visible representation and training labels; exact collision or nearest-neighbor diagnostic only, no labels changed and no native capability claim',
    })
    print('visible gate conflicts inspected', len(x), 'rows;', len(bad), 'false positive states', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
