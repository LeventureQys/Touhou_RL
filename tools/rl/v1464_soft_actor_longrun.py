"""Ten fresh-cohort fullNormal RL rounds; carry learner weights, freeze candidates separately."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

INITIAL = Path('.tmp_v1451_soft_actor_ppo_continuation_20261201/policy.ts')
INITIAL_AUDIT = Path('.tmp_v1452_soft_actor_continuation_audit_20261201/verification.json')
FIRST_SAMPLES = Path('.tmp_v1459_soft_actor_round2_samples_20261201')
FIRST_TRAINING = Path('.tmp_v1460_soft_actor_round2_training_20261201')
FIRST_AUDIT = Path('.tmp_v1462_soft_actor_round2_audit_20261201')


def run(out, tag, command):
    with (out / (tag + '.log')).open('w') as log:
        process = subprocess.Popen([sys.executable, '-u'] + command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        save_json(out / (tag + '_process.json'), {'pid': process.pid, 'command': [sys.executable, '-u'] + command,
            'started_UTC': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        status = process.wait()
    save_json(out / (tag + '_exit.json'), {'returncode': status})
    if status:
        raise RuntimeError(f'{tag} failed; preserve actual run and inspect its log')


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert 1 <= args.rounds <= 10
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    reference = json.loads(Path('.tmp_v1414_phi_training_cohort_20261201/natural/results.json').read_text())
    audit = json.loads(Path('.tmp_v1422_phi_cohort_audit_20261201/verification.json').read_text())
    assert audit['actual_controls_checked'] == 8175269
    used = {37000, 37001, 37002, 37003, 37004, 37005, 37009, 37023}
    fit = [row for row in reference['episodes'] if 37000 <= row['seed'] < 37112 and row['seed'] not in used]
    failures = sorted(row['seed'] for row in fit if not row['normal_cleared'])
    wins = sorted(row['seed'] for row in fit if row['normal_cleared'])
    cohorts = [sorted(failures[4 * r:4 * r + 4] + wins[4 * r:4 * r + 4]) for r in range(args.rounds)]
    assert all(len(c) == len(set(c)) == 8 for c in cohorts)
    assert len(set(sum(cohorts, []))) == args.rounds * 8
    assert cohorts[0] == [37006, 37007, 37008, 37010, 37025, 37026, 37027, 37028]
    sources = ('tools/rl/v1445_soft_risk_actor.py', 'tools/rl/v1453_group_macro_campaigns.py',
        'tools/rl/v1454_group_macro_audit.py', 'tools/rl/v1461_onpolicy_soft_actor_ppo.py',
        'tools/rl/v1462_onpolicy_soft_actor_audit.py', 'tools/rl/v1463_onpolicy_actor_panel.py',
        'tools/rl/v1464_soft_actor_longrun.py', 'touhou_rl/training_arena/logic.py',
        'touhou_rl/training_arena/phase_logic.py', 'touhou_rl/training_arena/campaign_logic.py')
    closure = {p: sha256(Path(p)) for p in sources}
    save_json(args.out / 'plan.json', {'objective': 'same frozen policy stable fullNormal; actual development>=30/32 then fresh2x32>=61,each>=30 and two draw traces',
        'rounds': args.rounds, 'cohorts': cohorts, 'initial_policy': str(INITIAL), 'initial_policy_sha256': sha256(INITIAL),
        'runtime_source_sha256': closure, 'sampling_temperature': .2, 'native_batch': 8, 'PPO_clip': .2,
        'learner': 'always carry latest audited weights even if internal score temporarily regresses; fresh Adam per new onpolicy batch',
        'candidate': 'separate best frozen evidence; internal never gradients; evaluate every2 rounds; actual32 qualification unchanged',
        'observed_Phi_root_baseline': True, 'first_existing_samples': str(FIRST_SAMPLES),
        'first_existing_training': str(FIRST_TRAINING), 'first_existing_update_audit': str(FIRST_AUDIT),
        'old_WP05_untouched': True, 'no_final_allocation': True, 'goal_complete': False})
    learner, learner_audit = INITIAL, INITIAL_AUDIT
    records = []; cumulative = 3328; warm_updates = 500; best = None
    for r, seeds in enumerate(cohorts):
        assert all(sha256(Path(p)) == h for p, h in closure.items())
        folder = args.out / f'round-{r:02d}'; folder.mkdir()
        before = sha256(learner)
        if r == 0:
            sampling, training, checked = FIRST_SAMPLES, FIRST_TRAINING, FIRST_AUDIT
            deadline = time.monotonic() + 7200
            while not (checked / 'verification.json').exists():
                for p in (sampling, training, checked):
                    if (p / 'execution_failure.json').exists():
                        raise RuntimeError(f'actual first live prerequisite failed: {p}')
                if time.monotonic() > deadline:
                    raise TimeoutError('existing first round must finish; never restart it on observation timeout')
                time.sleep(5)
        else:
            sampling, training, checked = folder / 'sampling', folder / 'training', folder / 'update-audit'
            save_json(args.out / 'progress.json', {'round': r, 'phase': 'fresh_native_sampling', 'completed_rounds': len(records)})
            run(folder, 'sampling', ['tools/rl/v1453_group_macro_campaigns.py', '--out', str(sampling),
                '--checkpoint', str(learner), '--seeds'] + list(map(str, seeds)) + ['--batch', '8', '--mode', 'sample', '--temperature', '.2',
                '--purpose', 'new_onpolicy_fit_cohort_fullNormal_return'])
            run(folder, 'training', ['tools/rl/v1461_onpolicy_soft_actor_ppo.py', '--out', str(training),
                '--source', str(sampling), '--checkpoint', str(learner), '--seeds'] + list(map(str, seeds)))
            run(folder, 'update-audit', ['tools/rl/v1462_onpolicy_soft_actor_audit.py', '--source', str(training),
                '--initial', str(learner), '--out', str(checked), '--seeds'] + list(map(str, seeds)))
        source = json.loads((sampling / 'results.json').read_text())
        proof = json.loads((checked / 'verification.json').read_text())
        assert [row['seed'] for row in source['episodes']] == seeds
        assert all(row['checkpoint_sha256'] == before and row['mode'] == 'sample' for row in source['episodes'])
        assert sha256(training / 'policy.ts') == proof['checkpoint_sha256']
        new_updates = proof['actual_actor_updates']; cumulative += new_updates
        warm_updates += proof['actual_critic_warm_updates']
        if new_updates:
            learner, learner_audit = training / 'policy.ts', checked / 'verification.json'
        else:
            assert proof['checkpoint_sha256'] == before
        record = {'round': r, 'seeds': seeds, 'sampled_fullNormal': source['summary'], 'learner_before_sha256': before,
            'learner_after_sha256': sha256(learner), 'actual_actor_updates_this_batch': new_updates,
            'actual_critic_warm_updates_this_batch': proof['actual_critic_warm_updates'],
            'cumulative_actor_updates_since_soft_initial': cumulative, 'new_batch_Adam_reinitialized': True,
            'update_audit': str(checked / 'verification.json'), 'update_audit_sha256': sha256(checked / 'verification.json')}
        records.append(record); save_json(args.out / 'progress.json', {'round': r, 'phase': 'updated_and_audited', 'completed_rounds': len(records),
            'cumulative_actor_updates': cumulative, 'learner': str(learner), 'learner_sha256': sha256(learner)})
        if r % 2 == 1 or r == len(cohorts) - 1:
            validation = folder / 'internal-validation'
            run(folder, 'internal-validation', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(learner),
                '--required-proof', str(learner_audit), '--out', str(validation), '--purpose', 'internal_validation', '--batch', '8'])
            result = json.loads((validation / 'verification.json').read_text())
            record['internal'] = result['summary']; score = (result['summary']['normal_clears'], -result['summary']['deaths'])
            if best is None or score > best[0]:
                best = (score, str(learner), sha256(learner))
            if result['summary']['normal_clears'] >= 15:
                development = folder / 'development'
                run(folder, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(learner),
                    '--required-proof', str(learner_audit), '--out', str(development), '--purpose', 'development', '--batch', '8'])
                qualified = json.loads((development / 'verification.json').read_text())
                record['development'] = qualified['summary']
                if qualified['qualification_ready']:
                    save_json(args.out / 'qualification_ready.json', {'checkpoint': str(learner), 'checkpoint_sha256': sha256(learner),
                        'development': str(development / 'verification.json'), 'final_allocated': False, 'goal_complete': False})
                    save_json(args.out / 'results.json', {'rounds': records, 'completed_rounds': len(records),
                        'qualification_ready': True, 'best_internal_candidate': best, 'goal_complete': False})
                    return
        save_json(folder / 'round.json', record)
    save_json(args.out / 'results.json', {'rounds': records, 'completed_rounds': len(records),
        'actual_new_sampled_campaigns': len(records) * 8, 'cumulative_actor_updates': cumulative,
        'critic_warm_updates': warm_updates, 'best_internal_candidate': best, 'qualification_ready': False,
        'no_final_allocation': True, 'goal_complete': False})
    print('fresh-cohort soft actor package finished; Normal goal remains unproven', len(records), cumulative, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=10); args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
