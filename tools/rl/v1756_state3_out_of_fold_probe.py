"""Resolve unknown first choices from sealed whole-seed-out predictions in the simulator."""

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

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1754_state3_movement_sweep import CLOCKS, checked
from tools.rl.v1755_state3_context_fit import PROBE_MARGIN, chosen_probes, read_table
from touhou_rl.training_arena.logic import sha256


def run(folder,row,proposal):
    source = Path(row['source'])
    episode = read(source/'episode.json')
    assert row['all_physical_actions_equal_reference'] and sha256(source/'episode.json')==row['record_sha256']
    assert sha256(source/'trajectory.npz')==episode['trajectory_sha256']==row['trajectory_sha256']
    data = source_arrays(str(source))
    index = proposal['index']
    x = data['features']
    scope = (data['stage']==5)&(x[:,3]==0)&(x[:,11]>.5)&(x[:,8]<.5)
    age = proposal['age']
    starts = np.flatnonzero(scope&~np.r_[False,scope[:-1]])
    first = next(int(i+age) for i in starts if i+age<len(scope) and scope[i:i+age+1].all())
    assert first==index
    if not scope[index:index+4].all():
        return {**proposal,'reason':'natural scope shorter than eight input frames','arms':[]}
    prior = int(data['action'][index])
    option = proposal['option']
    assert option%2 and prior%2==0
    action = (option//2)*4+prior%4
    run_state(folder,source,episode,data,index,reference(),arms={'Phi':None,'predicted':action},
              selection='first previously unmeasured held-seed predicted movement at a real state-3 clock')
    results = [checked((folder,name)) for name in ('Phi','predicted')]
    with np.load(folder/'predicted/trajectory.npz',allow_pickle=False) as q:
        xx = q['features'][:4]
        assert (q['stage'][:4]==5).all() and (q['action'][:4]==action).all()
        full = len(xx)==4 and ((xx[:,3]==0)&(xx[:,11]>.5)&(xx[:,8]<.5)).all()
    return {**proposal,'arms':results,'full_hold_in_deployable_scope':bool(full),'source_index':index}


def main(args):
    identity()
    spec=read(args.fit/'plan.json')
    fit=read(args.fit/'verification.json')
    panel=registry()
    assert fit['training_only'] and spec['training_only'] and panel==spec['registered_final_panels']
    queries=read_table(args.fit/'clock_calibration.npz',fit['clock_calibration_sha256'])
    previous = read(args.exclude_plan) if args.exclude_plan else None
    if previous:
        assert previous['training_only'] and previous['registered_final_panels']==panel
    accounted = {(p['seed'],p['index'],p['option']) for p in previous['tasks']} if previous else set()
    picked={}
    margins={}
    for name,item in fit['models'].items():
        path=args.fit/f'{name}_out_of_fold.npy'
        assert sha256(path)==item['out_of_fold_scores_sha256']
        scores=np.load(path,allow_pickle=False)
        assert chosen_probes(scores,queries)==item['probes_at_fixed_margin']
        margin = item['chosen_margin']['margin'] if args.deployed_margin else PROBE_MARGIN
        margins[name] = margin
        for p in chosen_probes(scores,queries,margin):
            key=p['seed'],p['index'],p['option']
            if p['true_label']>=0 or (p['seed'],p['age']) in CLOCKS or key in accounted:
                continue
            if key not in picked:
                picked[key]={**p,'requested_by':[name]}
            else:
                picked[key]['requested_by'].append(name)
    # Include both rescue opportunities and risk to known wins.
    tasks=[]
    for base,limit in ((False,6),(True,4)):
        ordered=sorted((p for p in picked.values() if p['Phi_clear']==base),
                       key=lambda p:(-p['predicted_delta'],p['seed'],p['index'],p['option']))
        tasks.extend(ordered if args.all_first_choices else ordered[:limit])
    assert tasks and set(p['seed'] for p in tasks).isdisjoint(spec['protected_never_gradient'])
    rows={}
    for cohort in args.cohorts:
        proof=read(cohort/'verification.json')
        assert proof['training_only'] and proof['all_actions_are_frozen_reference']
        rows.update((r['seed'],r) for r in proof['rows'])
    assert all(rows[p['seed']]['normal_cleared']==p['Phi_clear'] for p in tasks)
    out=args.out
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'training_only':True,'tasks':tasks,'probe_margins':margins,'separate_sweep_clocks':CLOCKS,
        'all_first_choices':args.all_first_choices,
        'earlier_probe_plan_sha256':sha256(args.exclude_plan) if args.exclude_plan else None,
        'fit_proof_sha256':sha256(args.fit/'verification.json'),'Phi_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),
        'source_sha256':sha256(__file__),'SDL_AUDIODRIVER':'dummy','registered_final_panels':panel,
        'cohort_proofs':{str(p):sha256(p/'verification.json') for p in args.cohorts}})
    seen=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(run,out/f"seed-{p['seed']}-index-{p['index']}-option-{p['option']}",rows[p['seed']],p) for p in tasks]
        for f in as_completed(jobs):
            seen.append(f.result())
            save_json(out/'progress.json',{'actual_tasks':len(seen)})
    assert registry()==panel
    full=[r for r in seen if r.get('full_hold_in_deployable_scope')]
    report={'training_only':True,'gradient_updates':0,'actual_origin_options':len(full),
        'actual_native_full_replays':sum(len(r['arms']) for r in seen),
        'actual_controls':sum(a['decisions'] for r in seen for a in r['arms']),
        'private_audio_configs_muted':2*sum(len(r['arms']) for r in seen),
        'actual_rescues':sum(not r['Phi_clear'] and r['arms'][1]['normal_cleared'] for r in full),
        'actual_regressions':sum(r['Phi_clear'] and not r['arms'][1]['normal_cleared'] for r in full)}
    save_json(out/'verification.json',{**report,'rows':sorted(seen,key=lambda r:(r['seed'],r['index'],r['option']))})
    print('previously unmeasured held-seed choices',report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',type=Path,required=True)
    parser.add_argument('--cohorts',type=Path,nargs='+',required=True)
    parser.add_argument('--deployed-margin',action='store_true')
    parser.add_argument('--all-first-choices',action='store_true')
    parser.add_argument('--exclude-plan',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists() and (args.deployed_margin or not args.all_first_choices)
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
