"""Dense committed teacher actions, preserving the real8-frame correction sequence."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1187_expanded_dense_behavior_20261130');replay.OUT=OUT

def predictions(model,x):
    result=[]
    with torch.inference_mode():
        for block in torch.from_numpy(x).split(512):
            scores,_=model(block);top=scores.topk(2,dim=-1).values
            for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():scores[i]=model(block[i])[0]
            result.append(scores.argmax(-1).numpy())
    return np.concatenate(result)

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    proof=Path('.tmp_v1186_expanded_resource_hashes_20261130/manifest.json');deadline=__import__('time').monotonic()+6000
    while not proof.exists():
        if __import__('time').monotonic()>deadline:raise TimeoutError('complete independently verified expanded teachers required')
        __import__('time').sleep(5)
    verified=json.loads(proof.read_text());assert verified['successful_teacher_sources']>=16
    previous=json.loads(Path('.tmp_v1170_resource_teacher_hashes_20261130/manifest.json').read_text())
    sources=[Path('.tmp_v1154_resource_teacher_36570_20261130')]+[Path(r['source']) for r in previous['verified_sources']+verified['verified_sources']]
    model=torch.jit.load(str(REFERENCE),map_location='cpu').eval();rng=np.random.default_rng(1178)
    jobs=[];targets=[];flags=[];records=[]
    for source in sources:
        row=json.loads((source/'episode.json').read_text());assert row['normal_cleared'] and row['checkpoint_sha256']==sha256(REFERENCE)
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as data:
            x=data['features'].copy();actions=data['action'].copy();stages=data['stage'].copy()
        candidates=np.flatnonzero(np.isin(stages,[4,5])&(x[:,8]>.5)&(x[:,3]==0))
        prior=predictions(model,x[candidates]);changed=prior!=actions[candidates]
        positive=candidates[changed];negative=candidates[~changed]
        kept=np.r_[positive,np.sort(rng.choice(negative,min(512,len(negative)),replace=False))]
        assert len(positive)>0
        jobname=f"dense-{row['seed']}";jobs.append((jobname,source,kept,x[kept]));targets.append(actions[kept]);flags.append(np.arange(len(kept))<len(positive))
        records.append({'source':str(source),'source_record_sha256':sha256(source/'episode.json'),'changed_native_decisions':len(positive),
                        'unchanged_teacher_anchors':len(kept)-len(positive),'selected_indices':kept.tolist()})
        print('actual committed behavior rows',row['seed'],len(positive),flush=True)
    save_json(OUT/'plan.json',{'sources':records,'reference_sha256':sha256(REFERENCE),
              'scope':'actual teacher inputs at every committed2-frame state; preserve8-frame correction behavior, not just query origin; all sources real full natural clear, PS0 and zeroBomb only'})
    paths={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(replay.attach,job) for job in jobs]
        for future in as_completed(pending):
            label,path=future.result();paths[label]=path
    values=[]
    for label,_,_,expected in jobs:
        with np.load(paths[label],allow_pickle=False) as data:actual=data['features'].copy()
        assert np.array_equal(actual[:,:522],expected);values.append(actual)
    x=np.concatenate(values);y=np.concatenate(targets);changed=np.concatenate(flags)
    np.savez_compressed(OUT/'behavior.npz',features=x,action=y,changed=changed)
    base=Path('.tmp_v1160_resource_collision_data_20261130');meta=json.loads((base/'manifest.json').read_text())
    assert sha256(base/'baseline.npz')==meta['baseline_sha256']
    with np.load(base/'baseline.npz',allow_pickle=False) as data:
        bx=data['features'].copy();safe=(data['unsafe32']<.5)&(bx[:,8]>.5)&(bx[:,3]==0);anchors=bx[safe]
    np.savez_compressed(OUT/'anchors.npz',features=anchors)
    save_json(OUT/'manifest.json',{'reference_sha256':sha256(REFERENCE),'behavior_sha256':sha256(OUT/'behavior.npz'),
              'anchors_sha256':sha256(OUT/'anchors.npz'),'behavior_rows':len(x),'changed_rows':int(changed.sum()),
              'safe_reference_anchors':len(anchors),'sources':records,
              'scope':'real dense teacher behavior + safe frozen reference anchors; no hypothetical actions, fake trajectories, future query at inference, or final acceptance'})
    print('dense resource behavior data complete',len(x),int(changed.sum()),len(anchors),flush=True)

if __name__=='__main__':main()
