"""Independently bind each completed teacher input to its real episode file."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json,action_mask
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    deadline=time.monotonic()+1800
    while not (args.source/'results.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('real teacher collection did not finish')
        time.sleep(10)
    collection=json.loads((args.source/'results.json').read_text())
    plan=json.loads((args.source/'plan.json').read_text())
    roots=[args.source/f"seed-{json.loads((Path(p)/'episode.json').read_text())['seed']}" for p in plan['sources']]
    states=[];mismatches=[];trials=0;successes=0
    for root in roots:
        meta=json.loads((root/'state.json').read_text())
        baseline=json.loads((root/'baseline_verified.json').read_text())
        assert all(baseline['equal'].values()) and meta['seed']<38000
        raw=json.loads((root/'results.json').read_text())
        records=[]
        for choice in meta['choices']:
            folder=root/f'choice-{choice}'/f"campaign-{meta['seed']}"
            row=json.loads((folder/'episode.json').read_text())
            assert row['seed']==meta['seed'] and row['mode']=='branch_probe' and row['teacher_fork']
            assert row['forced_action_steps']==meta['forced_steps'] and row['end']!='frame_cap'
            assert row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages'])
            assert row['final_native_status']['practice']==row['final_native_status']['retries']==0
            assert sha256(folder/'trajectory.npz')==row['trajectory_sha256']
            with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
                actions=data['action'][:meta['forced_steps']].copy()
                masks=data['mask'][:meta['forced_steps']].copy()
                first=data['features'][0].copy()
            assert np.array_equal(first,np.load(root/'observation.npy',allow_pickle=False))
            assert len(actions)==meta['forced_steps'] and np.all(actions==row['forced_first_action'])
            assert np.all(masks==action_mask(row['forced_first_action']))
            actual_choice=(row['forced_first_action']//4)*2+row['forced_first_action']%2
            assert actual_choice==choice,(folder,actual_choice,choice)
            old=next(r for r in raw['records'] if r['choice']==choice)
            if old['episode']['trajectory_sha256']!=row['trajectory_sha256']:
                mismatches.append({'seed':meta['seed'],'choice':choice,'old_forced_action':old['episode']['forced_first_action'],
                                   'actual_forced_action':row['forced_first_action']})
            records.append({'choice':choice,'folder':str(folder),'record_sha256':sha256(folder/'episode.json'),
                            'episode':row})
            trials+=1;successes+=row['normal_cleared']
        states.append({'state':meta,'state_sha256':sha256(root/'state.json'),
                       'baseline_proof_sha256':sha256(root/'baseline_verified.json'),'records':records})
        print('teacher identity verified',meta['seed'],len(records),flush=True)
    assert trials==collection['teacher_trials'] and successes==collection['teacher_successes']
    save_json(args.out/'manifest.json',{'source':str(args.source),'source_results_sha256':sha256(args.source/'results.json'),
              'states':states,'teacher_trials':trials,'teacher_successes':successes,
              'mixed_states':sum(0<sum(r['episode']['normal_cleared'] for r in s['records'])<len(s['records']) for s in states),
              'aggregate_order_mismatches':mismatches,'usable_for_training':True,
              'scope':'actual candidate-folder actions, trajectory SHA and original baseline proofs; preserve erroneous aggregate and correct identity only in this new manifest; no acceptance'})
    print('teacher manifest',trials,successes,'corrected ordering',len(mismatches),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
