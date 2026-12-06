"""Reuse verified current-state winning features for the next trained action body."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


@lru_cache(maxsize=1)
def model(path):
    torch.set_num_threads(1)
    return torch.jit.load(path).eval()


def filter_one(job):
    record,body,out=job;body=Path(body);out=Path(out)
    verification=Path(record['native_replay_verification'])
    proof=json.loads(verification.read_text());path=verification.with_name('features.npz')
    assert sha256(verification)==record['native_replay_verification_sha256']
    assert proof['all_original522_equal']and proof['all_peeks_zero_advance']
    assert sha256(path)==proof['features_sha256']
    with np.load(path,allow_pickle=False)as d:x=d['features'].copy();indices=d['source_indices'].copy()
    assert len(x)==record['all_active_states_examined']
    source=Path(proof['source']);assert sha256(source/'episode.json')==proof['source_record_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False)as d:actions=d['action'][indices].copy()
    predictions=[];margins=[]
    with torch.no_grad():
        for values in torch.from_numpy(x).split(256):
            logits=model(str(body))(values)[0];top=logits.topk(2,dim=-1).values
            predictions.append(logits.argmax(-1).numpy());margins.append((top[:,0]-top[:,1]).numpy())
    predictions=np.concatenate(predictions);margins=np.concatenate(margins)
    chosen=(predictions!=actions)|(margins<.001)
    folder=out/'shards'/record['label'];folder.mkdir()
    target=folder/'preservation.npz'
    np.savez_compressed(target,features=x[chosen],source_indices=indices[chosen],reference_action=actions[chosen],proposed_action=predictions[chosen])
    result={**record,'body_sha256':sha256(body),'all_active_states_examined':len(x),'actual_proposed_disagreements':int((predictions!=actions).sum()),
        'preservation_rows':int(chosen.sum()),'filtered_path':str(target),'filtered_sha256':sha256(target),
        'cached_full_features_path':str(path),'cached_full_features_sha256':proof['features_sha256']}
    save_json(folder/'selection.json',result)
    print('verified winning geometry reused',record['label'],len(x),int(chosen.sum()),flush=True)
    return result


def main(args):
    args.out.mkdir(exist_ok=False);(args.out/'shards').mkdir();shutil.copy2(__file__,args.out/Path(__file__).name);torch.set_num_threads(1)
    save_json(args.out/'waiting_plan.json',{'body':str(args.body),'training_data':str(args.data),'prior_geometry_cache':str(args.cache),
        'scope':'wait actual complete body update and independent audit, reuse physically verified full current576 data; no new engine or dev/final labels'})
    deadline=time.monotonic()+21600
    while not args.body.with_name('update-audit').joinpath('verification.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('actual audited expanded-data body not ready')
        time.sleep(10)
    update=json.loads(args.body.with_name('update.json').read_text())
    if update['teacher_action_correct']!=update['teacher_action_rows']:
        save_json(args.out/'incomplete_body_fit.json',{'update':update,'scope':'do not start gate from incompletely fitted body; refine or select a valid saved checkpoint first'})
        return 2
    assert update['checkpoint_sha256']==sha256(args.body)
    cache=json.loads((args.cache/'manifest.json').read_text());assert len(cache['sources'])==123 and cache['all_peeks_zero_advance']
    rows=[]
    with ProcessPoolExecutor(max_workers=4)as pool:
        for future in as_completed([pool.submit(filter_one,(r,str(args.body),str(args.out)))for r in cache['sources']]):
            rows.append(future.result());save_json(args.out/'progress.json',{'completed':len(rows),'total':123})
    arrays=[]
    for row in sorted(rows,key=lambda r:r['label']):
        with np.load(row['filtered_path'],allow_pickle=False)as d:arrays.append(d['features'].copy())
    anchors=np.concatenate(arrays);np.savez_compressed(args.out/'anchors.npz',features=anchors)
    examined=sum(r['all_active_states_examined']for r in rows);assert examined==cache['all_winning_active_states_examined']
    save_json(args.out/'manifest.json',{'sources':sorted(rows,key=lambda r:r['label']),'rows':len(anchors),
        'anchors_sha256':sha256(args.out/'anchors.npz'),'body_sha256':sha256(args.body),'reference_sha256':cache['reference_sha256'],
        'all_winning_active_states_examined':examined,'all_body_disagreements_included':True,'all_peeks_zero_advance':True,
        'reused_geometry_manifest_sha256':sha256(args.cache/'manifest.json'),'scope':'complete new-body disagreement coverage on original123wins via exact immutable native576 cache; no new physics run or native ability claim'})
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--body',type=Path,default=Path('.tmp_v1303_incremental32_body_training_20261201/raw_policy.ts'))
    p.add_argument('--data',type=Path,default=Path('.tmp_v1294_gradient_data_stream_20261201/panel-32'))
    p.add_argument('--cache',type=Path,default=Path('.tmp_v1297_winning_campaign_disagreements_20261201'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--gate-data',type=Path,required=True);p.add_argument('--gate-out',type=Path,required=True)
    args=p.parse_args();code=main(args)
    if code==0:
        command=[sys.executable,'-u','tools/rl/v1298_campaign_preservation_gate.py','--data',str(args.data),'--winning',str(args.out),
                 '--body',str(args.body),'--out',str(args.gate_data),'--gate-out',str(args.gate_out)]
        result=subprocess.run(command,check=False);save_json(args.out/'next_stage_exit.json',{'command':command,'exit_code':result.returncode,'goal_complete':False});code=result.returncode
    sys.exit(code)
