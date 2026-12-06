"""Replay true source inputs and append current-geometry32-frame risk features."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,RECIPE,BINARY
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1148_dual_collision_features_20261130')
DATA=Path('.tmp_v1141_collision_labels_20261130')


def attach(job, extra_training_seeds=()):
    label,source,indices,expected=job;source=Path(source)
    row=json.loads((source/'episode.json').read_text())
    assert row['seed']<38000 or row['seed'] in extra_training_seeds
    assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False) as data:
        x=data['features'].copy();actions=data['action'].copy();masks=data['mask'].copy();frames=data['frame'].copy()
    if row.get('warm_prefix'):
        meta=row['warm_prefix'];p=Path(meta['folder'])/'prefix.npy';assert sha256(p)==meta['prefix_sha256']
        prefix=np.load(p,allow_pickle=False)
    else:prefix=np.empty(0,np.uint16)
    before=np.r_[len(prefix),frames[:-1]]
    timeline=np.r_[prefix,np.repeat(masks,np.diff(np.r_[len(prefix),frames]))].astype(np.uint16)
    folder=OUT/'shards'/label;values=np.empty((len(indices),576),np.float32)
    assert np.array_equal(x[indices],expected)
    with PhaseLogicEnv(BINARY,'/root/v400-data/game',folder) as env:
        reset=env.reset(row['seed']);assert reset==row['reset_state'] and env.reset_reply['hash']==row['reset_hash']
        for output_i in np.argsort(indices):
            i=int(indices[output_i]);assert i>=2;target=int(before[i])
            if env.frames<target-2:
                _,info=env.sequence(timeline[env.frames:target-2]);assert not info['terminated']
            if env.frames==target-2:
                cd=round(float(x[i-1,393])*32)
                env.observe(int(actions[i-2]),cd,RECIPE)
                env.fast_step(int(actions[i-1]),int(masks[i-1]),cd,RECIPE,2)
            assert env.frames==target
            cd=round(float(x[i,393])*32);previous=int(actions[i-1])
            state,short,reply=env.observe(previous,cd,RECIPE)
            assert np.array_equal(short,expected[output_i]),(label,i,'original522')
            other,long,long_reply=env.observe(previous,cd,replace(RECIPE,horizon=32))
            assert state==other and reply['hash']==long_reply['hash'] and int(long_reply['advanced'])==0
            assert np.array_equal(short[:339],long[:339]) and np.array_equal(short[393:],long[393:])
            values[output_i]=np.r_[short,long[339:393]]
        env.close()
        np.savez_compressed(folder/'features.npz',features=values,source_indices=indices)
        save_json(folder/'verification.json',{'label':label,'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
                  'rows':len(indices),'all_original522_equal':True,'all_peeks_zero_advance':True,
                  'features_sha256':sha256(folder/'features.npz'),'audio':env.audio})
    print('current-geometry extra54 verified',label,len(indices),flush=True)
    return label,str(folder/'features.npz')


def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py')
    proof=json.loads(Path('.tmp_v1145_dual_horizon_parity_20261130/verification.json').read_text())
    assert proof['all_original522_inputs_equal'] and proof['decisions']==67904
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert sha256(DATA/'baseline.npz')==manifest['baseline_sha256'] and sha256(DATA/'macros.npz')==manifest['macros_sha256']
    with np.load(DATA/'baseline.npz',allow_pickle=False) as d:bx=d['features'].copy();by=d['unsafe32'].copy()
    with np.load(DATA/'macros.npz',allow_pickle=False) as d:qx=d['features'].copy();qy=d['unsafe32'].copy()
    rng=np.random.default_rng(1138);jobs=[];baseline_order=[];macro_order=[];offset=0
    for item in manifest['baseline_sources']:
        source=Path(item['source']);row=json.loads((source/'episode.json').read_text())
        assert sha256(source/'episode.json')==item['record_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as d:
            x=d['features'].copy();dead=d['native_deaths_delta'].copy();stage=d['stage'].copy()
        dying=np.r_[x[1:,10]>.5,row['final_state']['player_state']==2]
        bombs=np.r_[x[1:,3]*8,row['final_state']['bombs_remaining']]
        fatal=(((x[:,8]>.5)|(x[:,11]>.5))&dying&(bombs<=0))|(dead>0)
        total=np.r_[0,np.cumsum(fatal)];idx=np.arange(max(0,len(x)-15));risk=(total[idx+16]-total[idx])>0
        eligible=(stage[idx]==7)&((x[idx,8]>.5)|(x[idx,11]>.5))
        pos=idx[eligible&risk];neg=idx[eligible&~risk]
        chosen=np.r_[pos,np.sort(rng.choice(neg,min(128,len(neg)),replace=False))]
        expected=bx[offset:offset+len(chosen)];assert np.array_equal(expected,x[chosen])
        label=f"baseline-{item['seed']}";jobs.append((label,source,chosen,expected));baseline_order.append(label);offset+=len(chosen)
    assert offset==len(bx);offset=0
    for item in manifest['macro_sources']:
        source=Path(item['source']);row=json.loads((source/'episode.json').read_text())
        with np.load(source/'trajectory.npz',allow_pickle=False) as d:frames=d['frame'].copy()
        before=np.r_[row['warm_prefix']['frames'],frames[:-1]];mapping={int(v):i for i,v in enumerate(before)}
        files=sorted((source/'query_labels').glob('q-*/outcomes.json'))
        indices=np.asarray([mapping[json.loads(p.read_text())['origin_frame']] for p in files],np.int64)
        expected=qx[offset:offset+len(indices)]
        label=f"macro-{row['seed']}";jobs.append((label,source,indices,expected));macro_order.append(label);offset+=len(indices)
    assert offset==len(qx)
    save_json(OUT/'plan.json',{'source_manifest_sha256':sha256(DATA/'manifest.json'),'baseline_rows':len(bx),'macro_rows':len(qx),
              'jobs':len(jobs),'binary_sha256':sha256(BINARY),'workers':4,
              'scope':'actual source-input replay; verify original522 then read current geometry with horizon32; no future frame advance, state writes or asset replacement'})
    paths={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(attach,job) for job in jobs]
        for future in as_completed(pending):
            label,path=future.result();paths[label]=path
            save_json(OUT/'progress.json',{'verified_jobs':len(paths),'total_jobs':len(jobs)})
    def combined(order):
        arrays=[]
        for label in order:
            with np.load(paths[label],allow_pickle=False) as d:arrays.append(d['features'].copy())
        return np.concatenate(arrays)
    b576=combined(baseline_order);q576=combined(macro_order)
    assert np.array_equal(b576[:,:522],bx) and np.array_equal(q576[:,:522],qx)
    np.savez_compressed(OUT/'baseline.npz',features=b576,unsafe32=by)
    np.savez_compressed(OUT/'macros.npz',features=q576,unsafe32=qy)
    save_json(OUT/'manifest.json',{**manifest,'baseline_sha256':sha256(OUT/'baseline.npz'),'macros_sha256':sha256(OUT/'macros.npz'),
              'observation_features':576,'reference_observation_features':522,'reference_features_all_equal':True,
              'source_labels_manifest_sha256':sha256(DATA/'manifest.json'),'scope':'same genuine native32 outcome labels; current read-only geometry forecast appended; no rendering or true future query during inference'})
    print('dual forecast dataset complete',len(b576),len(q576),flush=True)


if __name__=='__main__':main()
