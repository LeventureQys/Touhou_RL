"""Freeze the best completed main-route candidate and run actual full32 qualification."""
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

MAIN = Path('.tmp_v1464_soft_actor_longrun_20261201')


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'main_route': str(MAIN),
        'selection_before_development': 'main completed best_internal_candidate; maximum internal clears then fewer deaths, first exact tie retained',
        'actual_qualification': 'complete frozen32 audited natural Normal>=30, regardless of heuristic internal15 screening',
        'reuse': 'reuse a matching completed actual32 main-route proof if already available; do not duplicate its score',
        'only_after_actual_qualified': 'freeze identities then shared registry fresh64, total>=61 each32>=30; all actions plus2 full draw traces',
        'current_final_allocation': False, 'goal_complete': False})
    deadline = time.monotonic() + 21600
    while not (MAIN / 'results.json').exists():
        if (MAIN / 'execution_failure.json').exists():
            raise RuntimeError('main route actually failed; inspect it without restarting or inventing a completed candidate')
        if time.monotonic() > deadline:
            raise TimeoutError('observe the actual main controller again before proceeding')
        time.sleep(5)
    result = json.loads((MAIN / 'results.json').read_text())
    qualification = MAIN / 'qualification_ready.json'
    if qualification.exists():
        selected = json.loads(qualification.read_text()); checkpoint = Path(selected['checkpoint'])
        development = Path(selected['development']).parent
    else:
        best = result['best_internal_candidate']; assert best is not None
        checkpoint = Path(best[1]); assert sha256(checkpoint) == best[2]
        records = [row for row in result['rounds'] if row['learner_after_sha256'] == best[2]]
        assert records
        development = None
        for row in records:
            candidate = MAIN / f"round-{row['round']:02d}" / 'development'
            if (candidate / 'verification.json').exists():
                verified = json.loads((candidate / 'verification.json').read_text())
                if verified['checkpoint_sha256'] == best[2] and verified['purpose'] == 'development':
                    development = candidate; break
        save_json(args.out / 'frozen_selection.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': best[2],
            'main_results_sha256': sha256(MAIN / 'results.json'), 'best_internal_candidate': best,
            'selected_before_new_development': True, 'existing_matching_development': str(development) if development else None,
            'goal_complete': False})
        if development is None:
            development = args.out / 'development'
            record = next(row for row in records if row['actual_actor_updates_this_batch'] > 0)
            update_proof = Path(record['update_audit'])
            assert json.loads(update_proof.read_text())['checkpoint_sha256'] == best[2]
            run(args.out, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(checkpoint),
                '--required-proof', str(update_proof), '--out', str(development), '--purpose', 'development', '--batch', '8'])
    dev = json.loads((development / 'verification.json').read_text())
    assert dev['checkpoint_sha256'] == sha256(checkpoint) and dev['purpose'] == 'development'
    assert dev['summary']['campaigns'] == 32 and dev['all_actual_inputs_memory_native_rewards_audited'] and dev['one_full576_native_replay']
    if not dev['qualification_ready']:
        save_json(args.out / 'results.json', {'checkpoint_sha256': sha256(checkpoint), 'development': dev['summary'],
            'development_proof': str(development / 'verification.json'), 'qualification_ready': False,
            'new_final_allocation': False, 'goal_complete': False})
        print('actual best main-candidate full32 did not qualify', json.dumps(dev['summary']), flush=True)
        return
    assert dev['summary']['normal_clears'] >= 30
    game = Path('/root/v400-data/game'); reference = Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')
    config = args.out / 'frozen_final_config.json'; freeze_config(checkpoint, game, reference, config)
    run(args.out, 'final-acceptance', ['tools/rl/v1470_group_macro_acceptance.py', '--config', str(config),
        '--game', str(game), '--reference', str(reference), '--development-audit', str(development),
        '--registry', '.tmp_v955_acceptance_registry_20261130', '--out', str(args.out / 'final'), '--batch', '8'])
    final = json.loads((args.out / 'final/results.json').read_text())
    save_json(args.out / 'results.json', {'checkpoint_sha256': sha256(checkpoint), 'development': dev['summary'],
        'qualification_ready': True, 'final_result_path': str(args.out / 'final/results.json'),
        'final_passed': final['passed'], 'final_status': final['status'], 'goal_complete': False,
        'root_completion_audit_required': True})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
