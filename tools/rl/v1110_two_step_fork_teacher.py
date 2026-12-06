"""Extend failed complete-outcome teacher branches with a second real action."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1103_fork_teacher import collect_source
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    for rel in ('tools/rl/v1110_two_step_fork_teacher.py','tools/rl/v1103_fork_teacher.py','tools/rl/v985_fast_campaign.py'):
        target=args.out/'sources'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
    manifest=json.loads(args.manifest.read_text());assert manifest['usable_for_training']
    selected=[]
    for item in manifest['states']:
        if any(r['episode']['normal_cleared'] for r in item['records']):continue
        options=[]
        for record in item['records']:
            if record['choice']%2:continue
            folder=Path(record['folder']);row=record['episode']
            assert sha256(folder/'episode.json')==record['record_sha256']
            with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
                x=data['features'];events=np.flatnonzero(data['native_deaths_delta']>0)
                if not len(events):continue
                hits=np.flatnonzero(((x[:,8]>.5)|(x[:,11]>.5))&np.r_[x[1:,10]>.5,row['final_state']['player_state']==2]&
                    (np.arange(len(x))<=events[-1]))
                if not len(hits) or hits[-1]<args.lead+row['forced_action_steps']+2:continue
                options.append((int(data['frame'][hits[-1]-1]),record))
        if not options:continue
        _,record=max(options,key=lambda r:r[0]);meta=item['state'];seed=meta['seed']
        natural=Path(meta['source'])
        assert sha256(natural/'episode.json')==meta['source_record_sha256']
        with np.load(natural/'trajectory.npz',allow_pickle=False) as data:
            index=meta['source_row']
            past=np.repeat(data['mask'][:index],np.diff(np.r_[0,data['frame'][:index]])).astype(np.uint16)
        assert len(past)==meta['frames']
        folder=args.out/'history'/f'seed-{seed}';folder.mkdir(parents=True)
        np.save(folder/'prefix.npy',past)
        history={'prefix':str(folder/'prefix.npy'),'prefix_sha256':sha256(folder/'prefix.npy'),
                 'source_decisions':index,'first_intervention_source':record['folder'],
                 'first_record_sha256':record['record_sha256'],'first_forced_action':record['episode']['forced_first_action'],
                 'first_forced_steps':record['episode']['forced_action_steps'],'teacher_manifest_sha256':sha256(args.manifest),
                 'selection':'furthest actual final hit among zero-success first-depth branches; no positive label until actual native ending'}
        selected.append((Path(record['folder']),seed,history))
        if len(selected)>=args.count:break
    assert len(selected)==args.count
    save_json(args.out/'plan.json',{'sources':[str(p) for p,_,_ in selected],'history':[h for _,_,h in selected],
              'lead':args.lead,'forced_steps':args.forced_steps,'scope':'two actual legal interventions; first alone failed; no resource or state writes; teacher only'})
    results=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(collect_source,p,args.out/f'seed-{seed}',args.lead,args.forced_steps,12,list(range(36)),history)
                 for p,seed,history in selected]
        for future in as_completed(pending):
            results.append(future.result())
            save_json(args.out/'progress.json',{'completed_states':len(results),'trials':sum(r['teacher_trials'] for r in results),
                      'successes':sum(r['teacher_successes'] for r in results)})
    save_json(args.out/'results.json',{'states':results,'teacher_trials':sum(r['teacher_trials'] for r in results),
              'teacher_successes':sum(r['teacher_successes'] for r in results),'goal_complete':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('.tmp_v1106_fork_teacher_manifest_20261130/manifest.json'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1110_two_step_fork_teacher_20261130'))
    parser.add_argument('--count',type=int,default=8)
    parser.add_argument('--lead',type=int,default=4)
    parser.add_argument('--forced-steps',type=int,default=4)
    main(parser.parse_args())
