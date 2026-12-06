"""Paired full16 native evaluation of originalPhi and terminal-option PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1352_temporal_option_campaigns import batch_campaigns
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.logic import sha256


def run_actor(job):
    name, checkpoint, output = job
    checkpoint, output = Path(checkpoint), Path(output)
    output.mkdir(exist_ok=False)
    rows = []
    for begin in (36676, 36684):
        rows.extend(batch_campaigns(output / 'campaigns', list(range(begin, begin + 8)), checkpoint))
        save_json(output / 'progress.json', {'summary': summary(rows)})
    save_json(output / 'results.json', {'episodes': rows, 'summary': summary(rows)})
    return name, rows


def check(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]), replay=job[3])


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    proof_path = Path('.tmp_v1357_option_ppo_update_audit_20261201/verification.json')
    save_json(args.out / 'waiting_plan.json', {'required': str(proof_path), 'scope': 'paired16 internal validation; no dev/final or gradients'})
    deadline = time.monotonic() + 7200
    while not proof_path.exists():
        if Path('.tmp_v1356_temporal_option_terminal_ppo_20261201/execution_failure.json').exists():
            raise RuntimeError('PPO checkpoint failed')
        if time.monotonic() > deadline:
            raise TimeoutError('independent actual PPO update audit required')
        time.sleep(5)
    proof = json.loads(proof_path.read_text())
    assert proof['checkpoint_sha256'] == sha256(args.checkpoint) and proof['frozen_reference_equal']
    models = {'Phi': Path('.tmp_v1347_temporal_option_training_20261201/baseline.ts'), 'PPO': args.checkpoint}
    save_json(args.out / 'plan.json', {'models': {k: {'path': str(v), 'sha256': sha256(v)} for k, v in models.items()},
        'roots': list(range(36676, 36692)), 'native_batches': 'two actors x8', 'natural_start': True, 'continues': False,
        'required_PPO_proof_sha256': sha256(proof_path), 'gradient_updates': 0, 'final_allocated': False, 'goal_complete': False})
    jobs = [(name, str(path), str(args.out / name)) for name, path in models.items()]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = dict(pool.map(run_actor, jobs))
    (args.out / 'audit').mkdir()
    jobs = []
    for name, rows in results.items():
        for row in rows:
            jobs.append((str(args.out / name / 'campaigns' / f"campaign-{row['seed']}"), str(models[name]), str(args.out / 'audit' / f"{name}-{row['seed']}"), name == 'PPO' and row['seed'] == 36676))
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(check, jobs))
    original = {r['seed']: r['normal_cleared'] for r in results['Phi']}
    updated = {r['seed']: r['normal_cleared'] for r in results['PPO']}
    supervised = json.loads(Path('.tmp_v1354_temporal_option_validation_20261201/native_results.json').read_text())
    save_json(args.out / 'verification.json', {'summaries': {k: summary(v) for k, v in results.items()},
        'SL_internal16': supervised['summary'], 'paired_improvements_vsPhi': [k for k in original if updated[k] and not original[k]],
        'paired_regressions_vsPhi': [k for k in original if original[k] and not updated[k]],
        'audits': checks, 'all_actual_physical_decisions': sum(r['decisions'] for r in checks),
        'all_option_memory_actual_actions_native_rewards_audited': True, 'PPO_one_full576_native_replay': True,
        'final_allocated': False, 'goal_complete': False,
        'scope': 'same16 already internal-validation seeds; not32-development or fresh64 qualification'})
    print('paired internal16 complete', {k: summary(v) for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
