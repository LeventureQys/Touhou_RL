"""Expand real receding-horizon teacher coverage across failed training phases."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stdout,redirect_stderr
import json
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1114_receding_horizon_teacher import main as teacher


def run_job(job):
    seed,out,phase=job
    folder=out/f'campaign-{seed}'
    with (out/'logs'/f'seed-{seed}.txt').open('x') as log,redirect_stdout(log),redirect_stderr(log):
        try:
            teacher(argparse.Namespace(seed=seed,out=folder,horizon=48,forced_steps=16,max_queries=2048))
            row=json.loads((folder/'episode.json').read_text())
            return {'seed':seed,'original_failure_phase':phase,'folder':str(folder),'completed':row['end']!='query_cap',
                    **{k:row[k] for k in ('normal_cleared','end','frames','deaths','corrections','future_decisions','trajectory_sha256')}}
        except BaseException as error:
            report={'seed':seed,'original_failure_phase':phase,'folder':str(folder),'completed':False,
                    'normal_cleared':False,'error':repr(error),'traceback':traceback.format_exc()}
            save_json(out/'failures'/f'seed-{seed}.json',report)
            return report


def main(args):
    args.out.mkdir(exist_ok=False);(args.out/'logs').mkdir();(args.out/'failures').mkdir()
    for rel in ('tools/rl/v1121_mpc_collection.py','tools/rl/v1114_receding_horizon_teacher.py','touhou_rl/training_arena/fork_logic.py'):
        target=args.out/'sources'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
    manifest=json.loads(Path('.tmp_v1106_fork_teacher_manifest_20261130/manifest.json').read_text());assert manifest['usable_for_training']
    buckets={}
    for item in manifest['states']:
        seed=item['state']['seed']
        if seed in (36505,36512,36516):continue
        assert seed<38000
        first=item['records'][0]
        path=Path(first['folder']).parents[1]/'observation.npy'
        vector=np.load(path,allow_pickle=False);contexts=vector[394:490].reshape(4,24)
        boss=np.flatnonzero((contexts[:,0]>.5)&(contexts[:,1]>.5));assert len(boss)
        phase=int(round(float(contexts[boss[0],8])*512))
        buckets.setdefault(phase,[]).append(seed)
    selected=[]
    while len(selected)<args.count:
        progress=False
        for phase,seeds in sorted(buckets.items()):
            if seeds:
                selected.append((seeds.pop(0),phase));progress=True
                if len(selected)==args.count:break
        if not progress:raise ValueError('not enough untouched actual training failures')
    save_json(args.out/'plan.json',{'selected':[{'seed':s,'original_failure_phase':p} for s,p in selected],
              'workers':2,'horizon_frames':96,'forced_frames':32,'selection':'round-robin across observed real failed phase contexts',
              'scope':'exposed failed training roots; real future-query teachers only; never final acceptance or student performance'})
    records=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(run_job,(seed,args.out,phase)) for seed,phase in selected]
        for future in as_completed(pending):
            row=future.result();records.append(row)
            save_json(args.out/'progress.json',{'finished_jobs':len(records),'native_completed':sum(r['completed'] for r in records),
                      'teacher_clears':sum(r['normal_cleared'] for r in records),'records':records})
            print('diverse MPC teacher finished',row['seed'],row['normal_cleared'],row.get('end',row.get('error')),flush=True)
    save_json(args.out/'results.json',{'records':records,'teacher_trials':len(records),
              'teacher_clears':sum(r['normal_cleared'] for r in records),'incomplete':sum(not r['completed'] for r in records),'goal_complete':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1121_mpc_collection_20261130'))
    parser.add_argument('--count',type=int,default=8)
    main(parser.parse_args())
