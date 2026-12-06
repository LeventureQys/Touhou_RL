"""Measure all eighteen legal movements on sealed state-3 training prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import audit, reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1736_stage5_state3_endings import origin
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import (
    FOLLOWUP_SCREEN_SEEDS, REPLICATION_FOLLOWUP_TRAINING, WIDE_FOLLOWUP_TRAINING,
)

SCREEN = tuple(range(39500,39512))
CLOCKS = ((38602,85),(38605,105),(38906,85),(38911,115))
EXPANDED_CLOCKS = ((38610,85),(39602,85),(39607,105),(39609,105),(39610,85),
                   (39612,85),(39613,115),(39614,85),(39615,105))
FIRST_DECISION_CLOCKS = ((39601,85),(39609,85),(39615,85))


def checked(job):
    folder,arm = job
    result = audit((folder/arm,folder/f'audit-{arm}',True))
    assert result['native_full576_replayed'] and result['origin_state']['player_state']==3
    for path in (folder/arm/'game/th08.cfg',folder/f'audit-{arm}/engine/game/th08.cfg'):
        cfg = decode(path) or {}
        assert all(cfg.get(key)==0 for key in FIELDS),path
    return result


def verified_first_control(folder, seed, reference_row, shared_failure):
    plan = read(folder/'plan.json')
    assert plan['training_only'] and plan['arm'] == 'first_move' and seed in plan['seeds']
    trace = folder/'first_move'/f'campaign-{seed}'
    row = read(trace/'episode.json')
    proof = folder/'audit'/f'first_move-{seed}'/'verification.json'
    checked_row = read(proof)
    assert checked_row['all_replayed576_equal'] and checked_row['native_final_equal']
    assert checked_row['source_record_sha256'] == sha256(trace/'episode.json')
    assert row['checkpoint_sha256'] == checked_row['checkpoint_sha256'] == plan['checkpoint_sha256']
    assert row['trajectory_sha256'] == sha256(trace/'trajectory.npz')
    assert row['seed'] == seed and checked_row['normal_cleared'] == row['normal_cleared']
    if shared_failure:
        assert not row['normal_cleared'] and not reference_row['normal_cleared']
    else:
        assert row['normal_cleared'] != reference_row['normal_cleared']
    return trace, sha256(proof)


def main(args):
    identity()
    parent = read(args.protection/'plan.json')
    panel = registry()
    assert panel==parent['registered_final_panels']
    if args.wide_first_control:
        assert len(args.cohorts) == 1 and args.wide_first_seeds
        assert len(args.wide_first_seeds) == len(set(args.wide_first_seeds))
        allowed = set(WIDE_FOLLOWUP_TRAINING).union(REPLICATION_FOLLOWUP_TRAINING)
        assert set(args.wide_first_seeds).issubset(allowed)
        clocks = tuple((seed, 85) for seed in sorted(args.wide_first_seeds))
        reference_wins = None
    elif args.first_decision_coverage:
        clocks, reference_wins = FIRST_DECISION_CLOCKS, 2
    elif args.expanded_coverage:
        clocks, reference_wins = EXPANDED_CLOCKS, 4
    else:
        clocks, reference_wins = CLOCKS, 1
    protected = set(parent['protected_never_gradient']) | set(SCREEN) | FOLLOWUP_SCREEN_SEEDS
    assert set(seed for seed,_ in clocks).isdisjoint(protected)
    rows = {}
    for file in args.cohorts:
        proof = read(file/'verification.json')
        assert proof['training_only'] and proof['all_actions_are_frozen_reference']
        for row in proof['rows']:
            assert row['seed'] not in rows
            rows[row['seed']]=row
    first_controls = {}
    if args.wide_first_control:
        first_controls = {seed: verified_first_control(args.wide_first_control, seed, rows[seed], args.shared_failure)
                          for seed, _ in clocks}
    else:
        assert sum(rows[s]['normal_cleared'] for s,_ in clocks)==reference_wins
    out = args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'clocks':clocks,'native_branches_per_clock':19,
        'Phi_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),'registered_final_panels':panel,
        'protected_never_gradient':sorted(protected),'SDL_AUDIODRIVER':'dummy','source_sha256':sha256(__file__),
        'first_control_proofs': {str(seed): checksum for seed, (_, checksum) in first_controls.items()},
        'shared_failure_at_collection': args.shared_failure,
        'cohort_proofs':{str(p):sha256(p/'verification.json') for p in args.cohorts}})
    tasks = []
    completed = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=5,mp_context=ctx) as reviewers:
        for seed,age in clocks:
            row = rows[seed]
            src = Path(row['source'])
            episode = read(src/'episode.json')
            assert row['all_physical_actions_equal_reference'] and sha256(src/'episode.json')==row['record_sha256']
            assert sha256(src/'trajectory.npz')==episode['trajectory_sha256']==row['trajectory_sha256']
            data,index,_ = origin(src,age)
            assert source_arrays(str(src)) is data
            if seed in first_controls:
                trace, _ = first_controls[seed]
                with np.load(trace/'trajectory.npz', allow_pickle=False) as q:
                    starts = np.flatnonzero(q['option_decision'] & (q['option'] > 0))
                    assert starts.tolist() == [index] and int(q['option'][index]) == 17
                    assert np.array_equal(q['features'][:index+1], data['features'][:index+1])
                    assert all(np.array_equal(q[k][:index], data[k][:index]) for k in ('action','mask','stage','frame'))
                    if args.shared_failure:
                        assert not np.array_equal(q['mask'][index:index+4], data['mask'][index:index+4])
            prior = int(data['action'][index])
            assert prior%2==0
            arms = {'Phi':None,**{f'move-{j:02d}':j*4+prior%4 for j in range(18)}}
            destination = out/f'seed-{seed}-age-{age}'
            run_state(destination,src,episode,data,index,reference(),arms=arms,
                      selection=f'first observed zero-Bomb state-3 age {age}; all same-shoot movements')
            jobs = [reviewers.submit(checked,(destination,name)) for name in arms]
            tasks.append((seed,age,index,jobs))
            save_json(out/'progress.json',{'generated_origins':len(tasks),'finished_independent_replays':
                      sum(f.done() and f.exception() is None for _,_,_,group in tasks for f in group)})
        for seed,age,index,jobs in tasks:
            arms = [f.result() for f in as_completed(jobs)]
            completed.append({'seed':seed,'source_index':index,'age_decisions':age,
                              'Phi_clear':rows[seed]['normal_cleared'],'arms':sorted(arms,key=lambda a:a['arm'])})
    assert registry()==panel and len(completed)==len(clocks)
    arms = [(r,a) for r in completed for a in r['arms']]
    result = {'training_only':True,'gradient_updates':0,'actual_origins':len(completed),'actual_complete_native_replays':len(arms),
        'actual_controls':sum(a['decisions'] for _,a in arms),'private_audio_configs_muted':2*len(arms),
        'rescues':sum(a['normal_cleared'] and not r['Phi_clear'] for r,a in arms),
        'regressions':sum(not a['normal_cleared'] and r['Phi_clear'] for r,a in arms)}
    save_json(out/'verification.json',{**result,'rows':completed})
    print('all-movement state-3 sweep',result,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohorts',nargs='+',type=Path,required=True)
    coverage = p.add_mutually_exclusive_group()
    coverage.add_argument('--expanded-coverage',action='store_true')
    coverage.add_argument('--first-decision-coverage',action='store_true')
    coverage.add_argument('--wide-first-control',type=Path)
    p.add_argument('--wide-first-seeds',type=int,nargs='+')
    p.add_argument('--shared-failure', action='store_true')
    p.add_argument('--protection',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    assert bool(args.wide_first_control) == bool(args.wide_first_seeds)
    assert not args.shared_failure or args.wide_first_control
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
