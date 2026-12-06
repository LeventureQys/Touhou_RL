"""Natural full-Normal panels with the matched fixed32/Phi64 macro decoder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1435_backup_macro_campaigns import batch_campaigns
from tools.rl.v1436_backup_macro_audit import audit
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.logic import sha256


def check(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]), replay=job[3])


def main(args):
    proof_path = args.required_proof
    proof = json.loads(proof_path.read_text())
    baseline_path = Path('.tmp_v1436_macro_baseline_audit_20261201/verification.json')
    baseline = json.loads(baseline_path.read_text())
    identity = sha256(args.checkpoint)
    assert identity in (proof['checkpoint_sha256'], proof['initial_checkpoint_sha256'])
    assert proof['actual_new_Adam_updates'] == 6000
    assert proof['all_selected_and_last_Adam_counters_equal'] and proof['frozen_Phi_all_tensors_equal']
    assert proof['export_all_tensors_equal'] and proof['no_internal16_development_final_gradients']
    assert baseline['checkpoint_sha256'] == proof['baseline_checkpoint_sha256']
    assert baseline['original_Phi_complete_trace_equal'] and baseline['all_replayed576_equal']
    alignment_path = Path('.tmp_v1437_macro_native_alignment_strict_20261201/verification.json')
    alignment = json.loads(alignment_path.read_text())
    assert alignment['all_actual_physical_inputs_equal'] and alignment['nonzero_macro_frames'] == 96
    assert alignment['actual_native_plans'] == 2664 and alignment['actual_native_controls'] == 113958
    roots = list(range(36676, 36692))
    if args.purpose == 'development':
        roots = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert len(set(roots)) == len(roots) == (16 if args.purpose == 'internal_validation' else 32)
    sources = ('tools/rl/v1415_calibrated_lastlife_policy.py', 'tools/rl/v1416_lastlife_risk_training.py', 'tools/rl/v1417_lastlife_risk_audit.py', 'tools/rl/v1435_backup_macro_campaigns.py',
        'tools/rl/v1436_backup_macro_audit.py', 'tools/rl/v1437_macro_native_alignment.py', 'tools/rl/v1438_backup_macro_panel.py',
        'tools/rl/v1254_campaign_fast_rollouts.py', 'tools/rl/v1058_terminal_branch_teacher.py',
        'tools/rl/v904_logic_learning.py', 'tools/rl/v912_normal_campaign.py',
        'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/fast_logic.py',
        'touhou_rl/training_arena/phase_logic.py', 'touhou_rl/training_arena/dual_horizon.py',
        'touhou_rl/training_arena/campaign_logic.py')
    closure = {name: sha256(Path(name)) for name in sources}
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': identity,
        'seeds': roots, 'purpose': args.purpose, 'runtime_source_sha256': closure,
        'builder_verification_sha256': sha256(proof_path), 'complete_baseline_verification_sha256': sha256(baseline_path),
        'native_batch': args.batch, 'natural_start': True, 'continues': False, 'actual_new_gradient_updates': 0,
        'constant_option_frames': 32, 'Phi_backup_frames': 64, 'nonzero_macro_frames': 96, 'baseline_frames': 2, 'native_plan_alignment_sha256': sha256(alignment_path),
        'training_provenance_Adam_updates': proof['actual_new_Adam_updates'], 'meaning': 'frozen calibrated risk learner; this panel performs no gradient updates',
        'qualification': 'development32 >=30 and all controls audited; final fresh2x32 >=61 and each>=30 plus two draw traces',
        'final_allocated': False, 'goal_complete': False})
    records = []
    for begin in range(0, len(roots), args.batch):
        assert sha256(args.checkpoint) == identity
        assert all(sha256(Path(name)) == digest for name, digest in closure.items())
        records.extend(batch_campaigns(args.out / 'campaigns', roots[begin:begin + args.batch], args.checkpoint))
        save_json(args.out / 'progress.json', {'summary': summary(records)})
    save_json(args.out / 'native_results.json', {'episodes': records, 'summary': summary(records)})
    (args.out / 'audit').mkdir()
    jobs = [(str(args.out / 'campaigns' / f'campaign-{seed}'), str(args.checkpoint),
        str(args.out / 'audit' / f'campaign-{seed}'), seed == roots[0]) for seed in roots]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(check, jobs))
    assert len(checks) == len(records) == len(roots)
    assert sha256(args.checkpoint) == identity and all(sha256(Path(name)) == digest for name, digest in closure.items())
    save_json(args.out / 'verification.json', {'checkpoint_sha256': identity, 'purpose': args.purpose,
        'summary': summary(records), 'episodes': checks, 'actual_physical_decisions': sum(r['decisions'] for r in checks),
        'actual_option_boundaries': sum(r['option_boundaries'] for r in checks),
        'all_actual_inputs_memory_native_rewards_audited': True, 'one_full576_native_replay': True,
        'runtime_source_closure_unchanged': True, 'actual_new_gradient_updates': 0,
        'qualification_ready': args.purpose == 'development' and summary(records)['normal_clears'] >= 30,
        'final_allocated': False, 'goal_complete': False})
    print('held32 last-life panel complete', args.purpose, summary(records), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--required-proof', type=Path, required=True)
    p.add_argument('--purpose', choices=('internal_validation', 'development'), required=True)
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
