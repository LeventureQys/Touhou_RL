"""Evaluate an immutable current576 policy on the fixed natural Normal panels."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256


def audit_one(job):
    return audit(Path(job[0]), Path(job[1]), 0)


def evaluate(checkpoint, out, minimum_initial_clears=12):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    shutil.copy2(__file__, out / Path(__file__).name)
    identity = sha256(checkpoint)
    model = torch.jit.load(str(checkpoint)).eval()
    assert model.input_features == 576 and model.uses_custom_lasers and model.motion_delay_frames == 1
    del model
    roots = json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())['training_roots']
    dev = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert len(roots) == len(set(roots)) == 128 and len(dev) == len(set(dev)) == 32
    assert not set(roots) & set(dev)
    save_json(out / 'plan.json', {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': identity, 'binary_sha256': sha256(BINARY),
        'training_roots': roots, 'development_roots': dev, 'native_batch': 8,
        'minimum_initial_clears': minimum_initial_clears, 'minimum_training_clears_for_dev': 86,
        'source_sha256': sha256(Path(__file__)), 'additional_optimizer_steps': 0,
        'scope': 'natural cold full Normal, fixed exposed training/dev panels, no final allocation; independent CPU1 dev audit required',
    })
    rows = []
    for begin in range(0, len(roots), 8):
        assert sha256(checkpoint) == identity
        rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', out / 'training', roots[begin:begin + 8],
            checkpoint, RECIPE, env_class=CampaignLogicEnv, inference_threads=2))
        save_json(out / 'training-progress.json', {'summary': summary(rows)})
        if begin == 8 and summary(rows)['normal_clears'] < minimum_initial_clears:
            save_json(out / 'results.json', {'checkpoint_sha256': identity, 'first16_gate_passed': False,
                'training_summary': summary(rows), 'qualification_ready': False, 'final_allocated': False, 'goal_complete': False})
            return
    assert len(rows) == len({r['seed'] for r in rows}) == 128
    save_json(out / 'training-results.json', {'episodes': rows, 'summary': summary(rows)})
    development = None
    qualified = False
    if summary(rows)['normal_clears'] >= 86:
        checks = []
        for begin in range(0, len(dev), 8):
            checks.extend(batch_campaigns(BINARY, '/root/v400-data/game', out / 'development', dev[begin:begin + 8],
                checkpoint, RECIPE, env_class=CampaignLogicEnv, inference_threads=2))
            save_json(out / 'development-progress.json', {'summary': summary(checks)})
        development = {'episodes': checks, 'summary': summary(checks)}
        save_json(out / 'development-results.json', development)
        jobs = [(str(out / 'development' / f'campaign-{seed}'), str(checkpoint)) for seed in dev]
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
            audits = list(pool.map(audit_one, jobs))
        (out / 'development-audit').mkdir()
        save_json(out / 'development-audit/verification.json', {'checkpoint_sha256': identity,
            'episodes': audits, 'decisions': sum(r['decisions'] for r in audits), 'rng_draws': 0,
            'scope': 'all32 natural cold actual NN actions/native flags/rewards checked with unchanged CPU1 verifier; no final allocation'})
        qualified = development['summary']['normal_clears'] >= 30
    assert sha256(checkpoint) == identity
    save_json(out / 'results.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': identity,
        'training_summary': summary(rows), 'development': development, 'qualification_ready': qualified,
        'final_allocated': False, 'goal_complete': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--minimum-initial-clears', type=int, default=12)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.out, args.minimum_initial_clears)
