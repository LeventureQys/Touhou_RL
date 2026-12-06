"""Wait for actual complete32 qualification, then freeze and run the unchanged fresh64 gate."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1464_soft_actor_longrun import run
from tools.rl.v1470_group_macro_acceptance import freeze_config
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

DEVELOPMENT = Path('.tmp_v1489_group_candidate_development_20261201')
CHECKPOINT = Path('.tmp_v1486_group_return_training_loop_20261201/training/policy.ts')


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    identity = sha256(CHECKPOINT)
    save_json(args.out / 'plan.json', {'checkpoint_sha256': identity, 'actual_development': str(DEVELOPMENT),
        'require_before_allocation': 'complete32, actual>=30, all controls/memory/native outcomes and full576 replay audited',
        'after_qualified': 'frozen current-source identity, shared registry fresh64 total>=61 each>=30, all inputs and2 draw traces',
        'new_final_allocations_at_start': 0, 'goal_complete': False})
    deadline = time.monotonic() + 21600
    while not (DEVELOPMENT / 'verification.json').exists():
        if (DEVELOPMENT / 'execution_failure.json').exists():
            raise RuntimeError('actual complete32 development failed technically; no final allocation')
        if time.monotonic() > deadline:
            raise TimeoutError('inspect the same actual development process before proceeding')
        time.sleep(5)
    proof = json.loads((DEVELOPMENT / 'verification.json').read_text())
    assert sha256(CHECKPOINT) == proof['checkpoint_sha256'] == identity
    assert proof['purpose'] == 'development' and proof['summary']['campaigns'] == 32
    assert proof['all_actual_inputs_memory_native_rewards_audited'] and proof['one_full576_native_replay']
    if not proof['qualification_ready']:
        save_json(args.out / 'results.json', {'checkpoint_sha256': identity, 'development': proof['summary'],
            'qualification_ready': False, 'new_final_allocation': False, 'goal_complete': False})
        print('paired-return candidate complete32 below qualification; no final allocation', json.dumps(proof['summary']), flush=True)
        return
    assert proof['summary']['normal_clears'] >= 30
    sources = ['tools/rl/v1482_group_rollout_campaigns.py', 'tools/rl/v1483_group_return_collection.py',
        'tools/rl/v1484_group_advantage_ppo.py', 'tools/rl/v1485_group_advantage_audit.py',
        'tools/rl/v1486_group_return_training_loop.py', 'tools/rl/v1491_group_candidate_final.py']
    generation = {p: sha256(Path(p)) for p in sources}
    for p in sources:
        target = args.out / 'generation_sources' / p; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    save_json(args.out / 'generation_identity.json', {'checkpoint_sha256': identity,
        'source_sha256': generation, 'development_sha256': sha256(DEVELOPMENT / 'verification.json'),
        'update_audit_sha256': sha256(Path('.tmp_v1486_group_return_training_loop_20261201/update-audit/verification.json')),
        'group_collection_sha256': sha256(Path('.tmp_v1483_group_return_collection_20261201/manifest.json')),
        'goal_complete': False})
    config = args.out / 'frozen_final_config.json'
    game = Path('/root/v400-data/game'); reference = Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')
    freeze_config(CHECKPOINT, game, reference, config)
    run(args.out, 'final-acceptance', ['tools/rl/v1470_group_macro_acceptance.py', '--config', str(config),
        '--game', str(game), '--reference', str(reference), '--development-audit', str(DEVELOPMENT),
        '--registry', '.tmp_v955_acceptance_registry_20261130', '--out', str(args.out / 'final'), '--batch', '8'])
    assert all(sha256(Path(p)) == h for p, h in generation.items())
    final = json.loads((args.out / 'final/results.json').read_text())
    save_json(args.out / 'results.json', {'checkpoint_sha256': identity, 'development': proof['summary'],
        'qualification_ready': True, 'final_result': str(args.out / 'final/results.json'),
        'final_passed': final['passed'], 'final_status': final['status'], 'root_completion_audit_required': True,
        'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
