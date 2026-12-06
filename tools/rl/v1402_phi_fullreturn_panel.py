"""Full native natural panels for frozen fullEnding value-based option policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1352_temporal_option_campaigns import batch_campaigns
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.logic import sha256


def check(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]), replay=job[3])


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    identity = sha256(args.checkpoint)
    proof = json.loads(args.required_proof.read_text())
    assert proof['checkpoint_sha256'] == identity
    baseline = json.loads(Path('.tmp_v1353_option_baseline_complete_audit_20261201/verification.json').read_text())
    assert baseline['original_Phi_complete_trace_equal'] and baseline['all_replayed576_equal']
    roots = list(range(36676, 36692)) if args.purpose == 'internal_validation' else json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert len(roots) == len(set(roots)) == (16 if args.purpose == 'internal_validation' else 32)
    sources = ('tools/rl/v1398_phi_fullreturn_dataset.py', 'tools/rl/v1399_phi_fullreturn_training.py', 'tools/rl/v1401_phi_fullreturn_audit.py', 'tools/rl/v1389_full_return_option_policy.py', 'tools/rl/v1390_full_return_training.py', 'tools/rl/v1391_full_return_update_audit.py', 'tools/rl/v1394_full_return_dataset.py', 'tools/rl/v1373_telegraph_option_policy.py', 'tools/rl/v1374_causal_option_training.py', 'tools/rl/v1380_causal_option_update_audit.py', 'tools/rl/v1346_temporal_option_policy.py', 'tools/rl/v1361_confident_temporal_options.py',
        'tools/rl/v1352_temporal_option_campaigns.py', 'tools/rl/v1349_temporal_option_audit.py',
        'tools/rl/v1254_campaign_fast_rollouts.py', 'tools/rl/v904_logic_learning.py', 'tools/rl/v912_normal_campaign.py',
        'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/fast_logic.py', 'touhou_rl/training_arena/phase_logic.py',
        'touhou_rl/training_arena/dual_horizon.py', 'touhou_rl/training_arena/campaign_logic.py', 'tools/rl/v1402_phi_fullreturn_panel.py')
    closure = {name: sha256(Path(name)) for name in sources}
    save_json(args.out / 'plan.json', {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': identity, 'seeds': roots,
        'purpose': args.purpose, 'required_proof_sha256': sha256(args.required_proof), 'runtime_source_sha256': closure,
        'native_batch': args.batch, 'natural_start': True, 'continues': False, 'gradient_updates': 0,
        'qualification': 'development32 >=30 plus all actual actions audit',
        'ultimate_final': 'same frozen policy; fresh2x32 >=61 and each>=30; two full traces vsdraw', 'final_allocated': False, 'goal_complete': False})
    records = []
    for begin in range(0, len(roots), args.batch):
        assert sha256(args.checkpoint) == identity
        assert all(sha256(Path(name)) == digest for name, digest in closure.items())
        records.extend(batch_campaigns(args.out / 'campaigns', roots[begin:begin + args.batch], args.checkpoint))
        save_json(args.out / 'progress.json', {'summary': summary(records)})
    save_json(args.out / 'native_results.json', {'episodes': records, 'summary': summary(records)})
    (args.out / 'audit').mkdir()
    jobs = [(str(args.out / 'campaigns' / f'campaign-{seed}'), str(args.checkpoint), str(args.out / 'audit' / f'campaign-{seed}'), seed == roots[0]) for seed in roots]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(check, jobs))
    assert len(records) == len(checks) == len(roots)
    assert sha256(args.checkpoint) == identity and all(sha256(Path(name)) == digest for name, digest in closure.items())
    qualified = args.purpose == 'development' and summary(records)['normal_clears'] >= 30
    save_json(args.out / 'verification.json', {'checkpoint_sha256': identity, 'purpose': args.purpose, 'summary': summary(records),
        'episodes': checks, 'actual_physical_decisions': sum(r['decisions'] for r in checks),
        'actual_option_boundaries': sum(r['option_boundaries'] for r in checks), 'all_actual_inputs_memory_native_rewards_audited': True,
        'one_full576_native_replay': True, 'runtime_source_closure_unchanged': True,
        'qualification_ready': qualified, 'final_allocated': False, 'goal_complete': False})
    print('frozen option panel complete', args.purpose, summary(records), 'qualification', qualified, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'required-proof', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--purpose', choices=('internal_validation', 'development'), required=True)
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
