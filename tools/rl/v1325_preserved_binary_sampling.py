"""Collect new terminal-PPO behavior from the audited winning-preservation gate."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1320_sparse_binary_policy import SparseBinaryCampaignPolicy
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

SEED = Path('.tmp_v1305_selected_preservation_gate_20261201/policy.ts')


def main(args):
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1325)
    for path in (Path(__file__), ROOT / 'tools/rl/v1320_sparse_binary_policy.py'):
        shutil.copy2(path, args.out / path.name)
    proof = SEED.with_name('winning_behavior_verification.json')
    verified = json.loads(proof.read_text())
    assert verified['checkpoint_sha256'] == sha256(SEED)
    assert verified['recorded_winning_action_mismatches'] == 0
    roots = list(range(36716, 36732))
    protocol = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    assert max(roots) < 38000 and not set(roots) & set(protocol['development_roots'])
    assert not set(roots) & set(range(36676, 36692))
    actor = SparseBinaryCampaignPolicy(SEED, binary_temperature=1.).eval()
    initial = args.out / 'initial.ts'
    torch.jit.script(actor).save(str(initial))
    comparison_source = SEED.parent / 'training/campaign-36503'
    row = json.loads((comparison_source / 'episode.json').read_text())
    assert sha256(comparison_source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(comparison_source / 'trajectory.npz', allow_pickle=False) as data:
        source = data['features']
        x = torch.from_numpy(source[np.linspace(0, len(source) - 1, 8192).astype(int)].copy())
    del source
    base = torch.jit.load(str(SEED)).eval()
    changed = 0
    with torch.inference_mode():
        for values in x.split(256):
            a, _ = actor(values)
            b, _ = base(values)
            changed += int((a.argmax(-1) != b.argmax(-1)).sum())
    assert changed == 0
    save_json(args.out / 'initial_equivalence.json', {
        'seed_checkpoint_sha256': sha256(SEED), 'initial_checkpoint_sha256': sha256(initial),
        'real_input_rows': len(x), 'greedy_action_mismatches': changed,
        'source_record_sha256': sha256(comparison_source / 'episode.json'),
        'scope': 'actual native training observations; binary temperature changes sampling probabilities, not tested initial greedy choices',
    })
    save_json(args.out / 'plan.json', {
        'training_roots': roots, 'seed_checkpoint': str(SEED), 'seed_checkpoint_sha256': sha256(SEED),
        'seed_winning_proof_sha256': sha256(proof), 'initial_checkpoint_sha256': sha256(initial),
        'binary_temperature': 1., 'rollout_temperature': 1., 'inference_threads': 2, 'native_batch': 8,
        'reward_objective': 'full_clear_probability', 'gamma': 1., 'gae_lambda': 1.,
        'planned_retention': 'signed-margin replay of actual corrected actions and all known-winning disagreements; explicit rare-state checks before adoption',
        'scope': 'fresh training-side natural full-game samples only; no validation/dev/final gradient roots; sampling is not a completed optimizer update',
    })
    deadline = time.monotonic() + 21600
    while True:
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))) * 1024
        if available >= 6 * 1024 ** 3:
            break
        if time.monotonic() > deadline:
            raise TimeoutError('6GiB available host memory required before native sampling')
        time.sleep(10)
    save_json(args.out / 'resource_precheck.json', {'host_MemAvailable_bytes': available})
    sampled = []
    for start in range(0, len(roots), 8):
        sampled.extend(batch_campaigns(BINARY, '/root/v400-data/game', args.out / 'sample',
            roots[start:start + 8], initial, RECIPE, mode='sample', temperature=1.,
            rng_offset=132500003, env_class=CampaignLogicEnv, inference_threads=2))
        save_json(args.out / 'sampling-progress.json', {'summary': summary(sampled)})
    save_json(args.out / 'sampling-results.json', {
        'episodes': sampled, 'summary': summary(sampled), 'actual_optimizer_steps': 0,
        'scope': 'completed initial-policy native samples; grouped behavior/probability audit and actual constrained PPO still required',
    })
    print('preserved-policy natural sampling completed', summary(sampled)['normal_clears'], '/16', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
