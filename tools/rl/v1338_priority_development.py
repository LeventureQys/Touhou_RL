"""Prioritize the unchanged complete cold-development qualification for a frozen policy."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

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


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    deadline = time.monotonic() + 21600
    save_json(args.out / 'waiting_plan.json', {'checkpoint': str(args.checkpoint),
        'required_update_audit': None if args.required_update_audit is None else str(args.required_update_audit),
        'scope': 'prioritize actual cold32 development, final threshold/independent audit unchanged; no gradient or final allocation'})
    if args.required_update_audit is not None:
        while not args.required_update_audit.exists():
            if (args.checkpoint.parent / 'execution_failure.json').exists():
                raise RuntimeError('required trained checkpoint failed; do not run an unaudited substitute')
            if time.monotonic() > deadline:
                raise TimeoutError('actual independent update and retention audit required')
            time.sleep(10)
        proof = json.loads(args.required_update_audit.read_text())
        assert proof['checkpoint_sha256'] == sha256(args.checkpoint)
        assert proof['retained_action_mismatches'] == 0
    identity = sha256(args.checkpoint)
    model = torch.jit.load(str(args.checkpoint)).eval()
    assert model.input_features == 576 and model.uses_custom_lasers and model.motion_delay_frames == 1
    del model
    roots = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert len(roots) == len(set(roots)) == 32
    save_json(args.out / 'plan.json', {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': identity,
        'binary_sha256': sha256(BINARY), 'seeds': roots, 'development_roots': roots,
        'observation_encoder': CampaignLogicEnv.encoder_label, 'native_batch': 8, 'natural_start': True,
        'continues': False, 'additional_optimizer_steps': 0,
        'required_update_audit_sha256': None if args.required_update_audit is None else sha256(args.required_update_audit),
        'scope': 'all32 original cold development seeds, same frozen policy, unchangedCPU1 actual-action audit; training benchmark may still run separately'})
    records = []
    for begin in range(0, len(roots), 8):
        assert sha256(args.checkpoint) == identity
        records.extend(batch_campaigns(BINARY, '/root/v400-data/game', args.out / 'development',
            roots[begin:begin + 8], args.checkpoint, RECIPE, env_class=CampaignLogicEnv, inference_threads=2))
        save_json(args.out / 'development-progress.json', {'summary': summary(records)})
    assert len(records) == len({r['seed'] for r in records}) == 32
    development = {'episodes': records, 'summary': summary(records)}
    save_json(args.out / 'development-results.json', development)
    jobs = [(str(args.out / 'development' / f'campaign-{seed}'), str(args.checkpoint)) for seed in roots]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(audit_one, jobs))
    (args.out / 'development-audit').mkdir()
    save_json(args.out / 'development-audit/verification.json', {'checkpoint_sha256': identity,
        'episodes': checks, 'decisions': sum(row['decisions'] for row in checks), 'rng_draws': 0,
        'scope': 'all32 original natural cold actual NN decisions, rewards, resources and native flags with unchangedCPU1 verifier'})
    assert sha256(args.checkpoint) == identity
    qualified = development['summary']['normal_clears'] >= 30
    save_json(args.out / 'results.json', {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': identity,
        'development': development, 'qualification_ready': qualified, 'final_allocated': False, 'goal_complete': False})
    print('priority cold development complete', development['summary']['normal_clears'], '/32; qualified', qualified, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--required-update-audit', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
