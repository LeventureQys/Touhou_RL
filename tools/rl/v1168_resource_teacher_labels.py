"""Add actual on-teacher-path macro32 and baseline32 outcomes to resource training."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1168_resource_teacher_labels_20261130')
BASE=Path('.tmp_v1160_resource_collision_data_20261130')
COLLECTION=Path('.tmp_v1161_resource_teacher_collection_20261130')
replay.OUT=OUT

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py')
    deadline=time.monotonic()+1800
    while not ((BASE/'manifest.json').exists() and (COLLECTION/'manifest.json').exists()):
        if time.monotonic()>deadline:raise TimeoutError('complete real resource source collection required')
        time.sleep(5)
    collection=json.loads((COLLECTION/'manifest.json').read_text())
    sources=[Path('.tmp_v1154_resource_teacher_36570_20261130')]+[Path(r['folder']) for r in collection['sources']]
    jobs=[];all_labels=[];baseline_labels=[];records=[]
    for source in sources:
        record=source/'episode.json';row=json.loads(record.read_text())
        assert row['seed']<38000 and row['checkpoint_sha256']==sha256(REFERENCE)
        assert row['visited_stages']==[0,1,2,4,5,7] and row['end'] in ('normal_clear','native_failure')
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as data:
            x=data['features'].copy();frames=data['frame'].copy();stages=data['stage'].copy()
        mapping={int(v):i for i,v in enumerate(np.r_[row['warm_prefix']['frames'],frames[:-1]])}
        indices=[];ys=[];bys=[]
        for file in sorted((source/'query_labels').glob('q-*/outcomes.json')):
            panel=json.loads(file.read_text());i=mapping[panel['origin_frame']]
            assert stages[i] in (4,5)
            assert sha256(file.with_name('observation.npy'))==panel['observation_sha256']
            assert np.array_equal(np.load(file.with_name('observation.npy'),allow_pickle=False),x[i])
            y=np.full(72,-1.,np.float32);cases=[r for r in panel['cases'] if r['forced_action'] is not None]
            assert len(cases)==36
            for case in cases:
                first=-case['score'][3];assert int(first)==first and 0<=first<=17
                y[case['forced_action']]=float(first<16)
            original=[r for r in panel['cases'] if r['forced_action'] is None];assert len(original)==1
            first=-original[0]['score'][3];assert int(first)==first and 0<=first<=17
            indices.append(i);ys.append(y);bys.append(float(first<16))
        assert indices
        label=f"teacher-{row['seed']}";jobs.append((label,source,np.asarray(indices,np.int64),x[indices]))
        all_labels.append(np.stack(ys));baseline_labels.extend(bys)
        records.append({'source':str(source),'source_record_sha256':sha256(record),'panels':len(indices),'normal_cleared':row['normal_cleared']})
    save_json(OUT/'plan.json',{'sources':records,'source_base_manifest_sha256':sha256(BASE/'manifest.json'),
              'scope':'actual reference-future query cases only; corrected teacher continuation is never mislabeled as baselineNN future'})
    paths={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(replay.attach,job) for job in jobs]
        for future in as_completed(pending):
            label,path=future.result();paths[label]=path
    extra=[]
    for label,_,_,expected in jobs:
        with np.load(paths[label],allow_pickle=False) as data:values=data['features'].copy()
        assert np.array_equal(values[:,:522],expected);extra.append(values)
    qx=np.concatenate(extra);qy=np.concatenate(all_labels);by_extra=np.asarray(baseline_labels,np.float32)
    meta=json.loads((BASE/'manifest.json').read_text())
    with np.load(BASE/'baseline.npz',allow_pickle=False) as data:bx=data['features'].copy();by=data['unsafe32'].copy()
    with np.load(BASE/'macros.npz',allow_pickle=False) as data:oldqx=data['features'].copy();oldqy=data['unsafe32'].copy()
    assert sha256(BASE/'baseline.npz')==meta['baseline_sha256'] and sha256(BASE/'macros.npz')==meta['macros_sha256']
    np.savez_compressed(OUT/'baseline.npz',features=np.r_[bx,qx],unsafe32=np.r_[by,by_extra])
    np.savez_compressed(OUT/'macros.npz',features=np.r_[oldqx,qx],unsafe32=np.r_[oldqy,qy])
    save_json(OUT/'manifest.json',{**meta,'baseline_states':len(bx)+len(qx),'baseline_positive':int(by.sum()+by_extra.sum()),
              'macro_states':len(oldqx)+len(qx),'new_teacher_sources':records,'baseline_sha256':sha256(OUT/'baseline.npz'),
              'macros_sha256':sha256(OUT/'macros.npz'),'scope':'actual4B/5 source trajectory labels plus on-teacher-path baselineNN and macro32 native query outcomes; no final acceptance'})
    print('expanded resource dataset',len(bx)+len(qx),len(oldqx)+len(qx),flush=True)

if __name__=='__main__':main()
