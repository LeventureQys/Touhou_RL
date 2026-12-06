"""Exercise the frozen clock policy in real training campaigns, then replay them."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1724_stage5_handoff_screen import compare, registry
from touhou_rl.training_arena.logic import sha256

SEEDS = (38900,38906,38909,38912)


def main(args):
    identity()
    fit = read(args.fit/'verification.json')
    plan = read(args.fit/'plan.json')
    panel = registry()
    assert fit['training_only'] and fit['frozen_Phi'] and panel==plan['registered_final_panels']
    seeds = args.seeds
    assert len(seeds)==len(set(seeds)) and set(seeds).isdisjoint(plan['protected_never_gradient'])
    checkpoint = args.fit/f'{args.arm}.ts'
    assert sha256(checkpoint)==fit['models'][args.arm]['checkpoint_sha256']
    cohort = read(args.cohort/'verification.json')
    assert cohort['training_only'] and cohort['all_actions_are_frozen_reference']
    checked = {}
    for row in cohort['rows']:
        if row['seed'] in seeds:
            source = args.cohort/'Phi'/f"campaign-{row['seed']}"
            assert source==Path(row['source']) and sha256(source/'episode.json')==row['record_sha256']
            checked[row['seed']] = row['normal_cleared']
    assert set(checked)==set(seeds)
    out = args.out
    out.mkdir(exist_ok=False)
    (out/'audit').mkdir()
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'seeds':seeds,'arm':args.arm,'checkpoint_sha256':sha256(checkpoint),
        'reference_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy',
        'fit_proof_sha256':sha256(args.fit/'verification.json'),'cohort_proof_sha256':sha256(args.cohort/'verification.json'),
        'source_sha256':sha256(__file__)})
    rows = []
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for offset in range(0,len(seeds),4):
            batch = list(seeds[offset:offset+4])
            assert sha256(checkpoint)==fit['models'][args.arm]['checkpoint_sha256']
            rollout = roll(out/args.arm,batch,checkpoint)
            assert [r['seed'] for r in rollout]==batch
            jobs = [pool.submit(compare,out,out,args.arm,s,checkpoint,True,phi_root=args.cohort) for s in batch]
            rows.extend(f.result() for f in jobs)
            save_json(out/'progress.json',{'actual_audited_games':len(rows),'actual_clear':sum(r['normal_cleared'] for r in rows)})
    assert registry()==panel and all(r['native_replayed'] for r in rows)
    result = {'training_only':True,'actual_native_full_replays':len(rows),'actual_controls':sum(r['decisions'] for r in rows),
              'state3_queries':sum(r['state3_queries'] for r in rows),'actual_state3_commits':sum(r['option_starts'] for r in rows),
              'actual_changed_controls':sum(r['actual_changed_controls'] for r in rows),
              'actual_clear':sum(r['normal_cleared'] for r in rows),'Phi_clear':sum(checked.values()),
              'rescues':[r['seed'] for r in rows if not checked[r['seed']] and r['normal_cleared']],
              'regressions':[r['seed'] for r in rows if checked[r['seed']] and not r['normal_cleared']], 'rows':rows}
    save_json(out/'verification.json',result)
    print(args.arm,'online diagnostic',[r['state3_commit_ages'] for r in rows],result['actual_clear'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','cohort','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--arm', choices=('timed','relative','resource_guard','first_move','two_moves','followup','guarded_first','first_effect'), default='timed')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
