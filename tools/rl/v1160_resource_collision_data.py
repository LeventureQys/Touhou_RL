"""Native32 risk labels for resource preservation in real4B/5, with read-only576 inputs."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1148_dual_collision_features as features
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1160_resource_collision_data_20261130')
features.OUT=OUT


def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py')
    rng=np.random.default_rng(1160);jobs=[];labels=[];sources=[]
    for origin in (Path('.tmp_v1057_diverse_prefix_collection_20261130'),Path('.tmp_v1089_diverse_training_reference_20261130')):
        manifest=json.loads((origin/'manifest.json').read_text());assert manifest['usable']
        for seed in manifest['training_roots']:
            assert seed<38000
            source=origin/'reference'/f'campaign-{seed}';record=source/'episode.json';row=json.loads(record.read_text())
            assert row['checkpoint_sha256']==sha256(REFERENCE) and row['end']!='frame_cap'
            assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
            with np.load(source/'trajectory.npz',allow_pickle=False) as data:
                x=data['features'].copy();dead=data['native_deaths_delta'].copy();stage=data['stage'].copy()
            dying=np.r_[x[1:,10]>.5,row['final_state']['player_state']==2]
            bombs=np.r_[x[1:,3]*8,row['final_state']['bombs_remaining']]
            fatal=(((x[:,8]>.5)|(x[:,11]>.5))&dying&(bombs<=0))|(dead>0)
            total=np.r_[0,np.cumsum(fatal)];idx=np.arange(2,max(2,len(x)-15));risk=(total[idx+16]-total[idx])>0
            eligible=np.isin(stage[idx],[4,5])&((x[idx,8]>.5)|(x[idx,11]>.5))
            pos=idx[eligible&risk];neg=idx[eligible&~risk]
            chosen=np.r_[pos,np.sort(rng.choice(neg,min(128,len(neg)),replace=False))]
            target=np.r_[np.ones(len(pos),np.float32),np.zeros(len(chosen)-len(pos),np.float32)]
            label=f'early-baseline-{seed}';jobs.append((label,source,chosen,x[chosen]));labels.append(target)
            sources.append({'seed':seed,'source':str(source),'record_sha256':sha256(record),'positive':len(pos),'sampled_negative':len(chosen)-len(pos)})
    save_json(OUT/'plan.json',{'reference_sha256':sha256(REFERENCE),'sources':sources,'jobs':len(jobs),'workers':4,
              'scope':'natural training trajectories only; native zero-Bomb hit or counted death within32 frames; no hypothetical full-ending label'})
    paths={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(features.attach,job) for job in jobs]
        for future in as_completed(pending):
            name,path=future.result();paths[name]=path;save_json(OUT/'progress.json',{'verified_jobs':len(paths),'total_jobs':len(jobs)})
    arrays=[]
    for name,source,indices,expected in jobs:
        with np.load(paths[name],allow_pickle=False) as data:actual=data['features'].copy()
        assert np.array_equal(actual[:,:522],expected);arrays.append(actual)
    bx=np.concatenate(arrays);by=np.concatenate(labels)
    early=Path('.tmp_v1157_early_collision_panels_20261130');m=json.loads((early/'manifest.json').read_text())
    assert sha256(early/'macros.npz')==m['macros_sha256'] and m['native_trials']==864
    with np.load(early/'macros.npz',allow_pickle=False) as data:qx=data['features'].copy();qy=data['unsafe32'].copy()
    assert len(qx)==24 and bx.shape[1]==qx.shape[1]==576 and (qy>=0).sum()==864
    np.savez_compressed(OUT/'baseline.npz',features=bx,unsafe32=by)
    np.savez_compressed(OUT/'macros.npz',features=qx,unsafe32=qy)
    save_json(OUT/'manifest.json',{'reference_sha256':sha256(REFERENCE),'baseline_states':len(bx),'baseline_positive':int(by.sum()),
              'baseline_sources':sources,'baseline_sha256':sha256(OUT/'baseline.npz'),'macros_sha256':sha256(OUT/'macros.npz'),
              'macro_manifest_sha256':sha256(early/'manifest.json'),'macro_states':len(qx),'observation_features':576,
              'scope':'actual4B/5 native32 outcomes and verified original522 plus read-only geometry54; all192 roots training; no final acceptance'})
    print('resource collision data complete',len(bx),int(by.sum()),len(qx),flush=True)


if __name__=='__main__':main()
