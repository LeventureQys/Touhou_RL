"""Calibrate causal8f option interventions using training-heldout probes only."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


class ConfidentOptions(nn.Module):
    input_features: int
    option_count: int
    commitment_steps: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    confidence_margin: float

    def __init__(self, source, margin):
        super().__init__()
        self.policy = torch.jit.load(str(source), map_location='cpu').eval()
        self.reference = self.policy.reference
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.confidence_margin = margin
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.jit.export
    def option_logits(self, features, prior):
        logits, value = self.policy.option_logits(features, prior)
        heads, _ = self.policy.predict_heads(features, prior)
        survival = heads[..., 0].sigmoid()
        gain = survival - survival[..., :1]
        allowed = gain >= self.confidence_margin
        allowed[..., 0] = True
        return torch.where(allowed, logits, torch.zeros_like(logits) - 100.), value

    def forward(self, features):
        prior, _ = self.reference(features[..., :522])
        return self.option_logits(features, prior)


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    source = torch.jit.load(str(args.checkpoint)).eval()
    dataset = Path('.tmp_v1342_counterfactual_dataset_20261201')
    meta = json.loads((dataset / 'manifest.json').read_text())
    assert sha256(dataset / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(dataset / 'counterfactuals.npz', allow_pickle=False) as data:
        x, scores = data['features'].copy(), data['native_scores'].copy()
    eligible = np.array([q['seed'] >= 36668 for q in meta['queries']])
    assert set(q['seed'] for q in meta['queries'] if q['seed'] >= 36668) == set(range(36668, 36676))
    indices = np.flatnonzero(eligible)
    xx = torch.from_numpy(x[indices])
    logits, survival = [], []
    with torch.inference_mode():
        # Calibration uses the same scalar current-state computations as
        # runtime. No actual internal16 outcome or label is read here.
        for row in xx:
            prior = source.reference(row[:522])[0]
            logits.append(source.option_logits(row, prior)[0].numpy().copy())
            survival.append(source.predict_heads(row, prior)[0][:, 0].sigmoid().numpy().copy())
    logits = np.stack(logits)
    survival = np.stack(survival)
    safe = (-scores[indices, :, 3]) >= 4
    baseline = safe[:, 0]
    candidates = []
    for margin in (.05, .10, .20, .30, .40):
        allowed = survival - survival[:, :1] >= margin
        allowed[:, 0] = True
        choice = np.where(allowed, logits, -100.).argmax(-1)
        chosen = safe[np.arange(len(choice)), choice]
        candidates.append({'margin': margin, 'improved8': int((chosen & ~baseline).sum()),
            'regressed8': int((~chosen & baseline).sum()), 'safe8': int(chosen.sum()),
            'interventions': int((choice != 0).sum())})
    conservative = [r for r in candidates if r['regressed8'] <= 1]
    assert conservative, 'No declared margin satisfies training-heldout regression cap'
    selected = max(conservative, key=lambda r: (r['improved8'] - r['regressed8'], -r['regressed8'], r['margin']))
    model = ConfidentOptions(args.checkpoint, selected['margin']).eval()
    exported = torch.jit.script(model)
    with torch.inference_mode():
        for row in torch.from_numpy(x):
            assert torch.equal(model(row)[0], exported(row)[0])
    exported.save(str(args.out / 'policy.ts'))
    save_json(args.out / 'verification.json', {'source_checkpoint': str(args.checkpoint), 'source_checkpoint_sha256': sha256(args.checkpoint),
        'checkpoint_sha256': sha256(args.out / 'policy.ts'), 'calibration_roots': list(range(36668, 36676)),
        'calibration_states': len(xx), 'all_declared_margins': candidates, 'selected': selected,
        'baseline_safe8': int(baseline.sum()), 'python_jit_scalar_actual_inputs': len(x), 'actual_gradient_updates': 0,
        'selection': 'maximize actual first8 safe gain subject to at most1 regression on eight training-heldout roots, higher margin breaks ties; never reads internal16/dev/final outcomes',
        'scope': 'frozen inference confidence calibration from real first8 prefixes; no new fullNormal result or final qualification',
        'goal_complete': False})
    print('causal8 option confidence calibration', json.dumps(selected), sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
