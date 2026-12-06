"""Replay complete teacher inputs against old logic and drawing reference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v938_full_campaign_hashes import replay
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False);deadline=time.monotonic()+1800
    while not (args.source/'episode.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('actual complete teacher episode missing')
        time.sleep(5)
    row=json.loads((args.source/'episode.json').read_text())
    assert row['mode']=='mpc_teacher' and row['normal_cleared'] and row['end']=='normal_clear'
    assert sha256(args.source/'trajectory.npz')==row['trajectory_sha256']
    meta=row['warm_prefix'];folder=Path(meta['folder'])
    assert sha256(folder/'prefix.npy')==meta['prefix_sha256']
    past=np.load(folder/'prefix.npy',allow_pickle=False)
    with np.load(args.source/'trajectory.npz',allow_pickle=False) as data:
        masks=data['mask'].copy();frames=data['frame'].copy()
    steps=np.diff(np.r_[len(past),frames]);assert np.all((steps>=0)&(steps<=2))
    actions=np.r_[past,np.repeat(masks,steps)].astype(np.uint16)
    assert len(actions)==row['frames']
    np.save(args.out/'actual_full_inputs.npy',actions)
    binaries=[Path('/root/v1099_private_fork_stdout_20261130/build/th08-sim'),
              Path('/root/v1004_native_phase_20261130/build/th08-sim'),
              Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')]
    save_json(args.out/'plan.json',{'source':str(args.source),'source_record_sha256':sha256(args.source/'episode.json'),
              'inputs_sha256':sha256(args.out/'actual_full_inputs.npy'),'frames':len(actions),
              'binaries':{str(p):sha256(p) for p in binaries},'comparison':'all25 tracked state fields every actual native frame; same cooperative loader'})
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(replay,b,'/root/v400-data/game',args.out/f'engine-{i}',row['seed'],actions) for i,b in enumerate(binaries)]
        results=[f.result() for f in jobs]
    reference=results[0]
    assert reference['status']['cleared']==1 and reference['status']['supervisor']==9
    assert reference['status']['practice']==reference['status']['retries']==0
    for result in results:
        assert result['frames']==len(actions)
        assert np.array_equal(reference['hashes'],result['hashes'])
        assert reference['state']==result['state'] and reference['status']==result['status']
    differences={k:[row['final_state'][k],v] for k,v in reference['state'].items() if row['final_state'][k]!=v}
    assert set(differences).issubset({'stage_generation'})
    save_json(args.out/'verification.json',{'seed':row['seed'],'frames':len(actions),'comparisons':3,
              'all_per_frame_hashes_equal':True,'per_frame_mismatches':0,'native_final_status':reference['status'],
              'capture_origin_differences':differences,'trace_sha256':[r['trace_sha256'] for r in results],
              'audio':[r['audio'] for r in results],
              'scope':'full actual teacher inputs, independent old logic and same-loader drawing reference; not a deployed student or universal retail equality'})
    print('complete MPC teacher hashes match all3 builds',row['seed'],len(actions),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('.tmp_v1116_receding_horizon_teacher_20261130'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1119_mpc_full_hashes_20261130'))
    main(parser.parse_args())
