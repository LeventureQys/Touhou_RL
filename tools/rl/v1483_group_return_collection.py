"""Four actual fit seeds, eight independent action-RNG trajectories per frozen policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1464_soft_actor_longrun import run
from tools.rl.v1454_group_macro_audit import audit
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

INITIAL = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/training/policy.ts')
SEEDS = [37000, 37001, 37003, 37016]


def checked(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]), replay=job[3])


def collect(job):
    out, replica = Path(job[0]), job[1]
    folder = out / f'replica-{replica:02d}'; folder.mkdir()
    base = 148200 + replica * 65536
    run(folder, 'sampling', ['tools/rl/v1482_group_rollout_campaigns.py', '--out', str(folder / 'sampling'),
        '--checkpoint', str(INITIAL), '--seeds'] + list(map(str, SEEDS)) + ['--batch', '4', '--mode', 'sample',
        '--temperature', '.2', '--policy-rng-base', str(base), '--purpose', 'same native fit seed, independent policy RNG; grouped terminal return baseline'])
    data = json.loads((folder / 'sampling/results.json').read_text())
    assert [row['seed'] for row in data['episodes']] == SEEDS
    assert all(row['sampling_rng_seed'] == base + row['seed'] for row in data['episodes'])
    save_json(folder / 'completed_replica.json', {'replica': replica, 'policy_rng_base': base,
        'summary': data['summary'], 'source_results_sha256': sha256(folder / 'sampling/results.json'), 'goal_complete': False})
    return data


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    identity = sha256(INITIAL)
    old_proof = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/update-audit/verification.json')
    assert json.loads(old_proof.read_text())['checkpoint_sha256'] == identity
    sources = ['tools/rl/v1482_group_rollout_campaigns.py', 'tools/rl/v1483_group_return_collection.py',
        'tools/rl/v1454_group_macro_audit.py', 'tools/rl/v1445_soft_risk_actor.py',
        'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/campaign_logic.py']
    closure = {p: sha256(Path(p)) for p in sources}
    save_json(args.out / 'plan.json', {'checkpoint': str(INITIAL), 'checkpoint_sha256': identity,
        'fit_seeds': SEEDS, 'replicas_per_seed': 8, 'actual_games_planned': 32, 'concurrent_replicas': 2,
        'policy_rng_bases': [148200 + i * 65536 for i in range(8)], 'sampling_temperature': .2,
        'same_native_seed_reset_assets_recipe_policy': True, 'deterministic_temperature': .2,
        'leave_one_out': 'for episode_i use mean fullNormal0/1 of the other seven independently sampled episodes with the same native seed',
        'all_failures_preserved': True, 'no_validation_development_final_gradients': True,
        'runtime_source_sha256': closure, 'goal_complete': False})
    # Exactly two independent collector processes, each with four native
    # instances. The parent never shares an environment or torch RNG between
    # replicas; each child records its explicit actual generator seed.
    with ThreadPoolExecutor(max_workers=2) as pool:
        replicas = list(pool.map(collect, [(str(args.out), i) for i in range(8)]))
    rows, jobs = [], []
    (args.out / 'audit').mkdir()
    for replica, data in enumerate(replicas):
        for row in data['episodes']:
            source = args.out / f'replica-{replica:02d}/sampling' / f"campaign-{row['seed']}"
            assert row['checkpoint_sha256'] == identity and row['mode'] == 'sample' and row['bootstrap'] == 0
            assert row['end'] != 'frame_cap' and row['natural_start'] and not row['continues']
            rows.append({'replica': replica, 'source': str(source), 'seed': row['seed'],
                'sampling_rng_seed': row['sampling_rng_seed'], 'normal_cleared': row['normal_cleared'],
                'episode_sha256': sha256(source / 'episode.json'), 'trajectory_sha256': row['trajectory_sha256'],
                'reset_hash': row['reset_hash'], 'reset_state': row['reset_state'],
                'binary_sha256': row['binary_sha256'], 'recipe': row['recipe']})
            jobs.append((str(source), str(INITIAL), str(args.out / 'audit' / f"replica-{replica:02d}-seed-{row['seed']}"), replica == 0 and row['seed'] == SEEDS[0]))
    assert len(rows) == 32 and len({(row['seed'], row['sampling_rng_seed']) for row in rows}) == 32
    groups = []
    for seed in SEEDS:
        group = [r for r in rows if r['seed'] == seed]
        assert len(group) == 8 and {r['replica'] for r in group} == set(range(8))
        assert all(r['reset_hash'] == group[0]['reset_hash'] and r['reset_state'] == group[0]['reset_state']
                   and r['binary_sha256'] == group[0]['binary_sha256'] and r['recipe'] == group[0]['recipe'] for r in group)
        total = sum(r['normal_cleared'] for r in group)
        for r in group:
            r['leave_one_out_baseline'] = (total - int(r['normal_cleared'])) / 7.
            r['terminal_advantage'] = int(r['normal_cleared']) - r['leave_one_out_baseline']
        groups.append({'seed': seed, 'clears': total, 'episodes': 8, 'informative': 0 < total < 8,
                       'returns_by_replica': [int(r['normal_cleared']) for r in group]})
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(checked, jobs))
    assert all(sha256(Path(p)) == h for p, h in closure.items()) and sha256(INITIAL) == identity
    save_json(args.out / 'manifest.json', {'checkpoint': str(INITIAL), 'checkpoint_sha256': identity,
        'episodes': rows, 'groups': groups, 'actual_games': 32, 'actual_clears': sum(r['normal_cleared'] for r in rows),
        'informative_groups': sum(g['informative'] for g in groups), 'all_complete_actual_source_controls_audited': True,
        'actual_physical_controls': sum(r['decisions'] for r in checks),
        'actual_policy_RNG_draws': sum(r['exact_sampling_draws'] for r in checks), 'one_full576_native_replay': True,
        'proofs': checks, 'sampling_temperature': .2, 'source_closure_unchanged': True,
        'no_validation_development_final_gradients': True, 'goal_complete': False})
    print('actual grouped terminal-return collection audited', json.dumps(groups), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
