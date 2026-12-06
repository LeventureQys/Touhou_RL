"""Append audited current-student DAgger states with explicit576 and checkpoint provenance."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,RECIPE,BINARY
from tools.rl.v1178_resource_behavior_data import predictions
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256
OUT=Path('.tmp_v1221_current_student_terminal_data_20261130')
OLD=Path('.tmp_v1215_diverse_fullscope_terminal_data_20261130')
STUDENT=Path('.tmp_v1210_fullscope_terminal_training_20261130/candidate-0/policy.ts')

def attach(job):
    label,source,indices,expected=job;source=Path(source)
    row=json.loads((source/'episode.json').read_text());assert row['seed']<38000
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
    assert np.array_equal(x[indices,:522],expected)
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
            assert np.array_equal(values[output_i],x[i]),(label,i,'actual saved576')
        env.close()
        np.savez_compressed(folder/'features.npz',features=values,source_indices=indices)
        save_json(folder/'verification.json',{'label':label,'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
                  'rows':len(indices),'all_original522_equal':True,'all_peeks_zero_advance':True,
                  'features_sha256':sha256(folder/'features.npz'),'audio':env.audio})
    print('current-geometry extra54 verified',label,len(indices),flush=True)
    return label,str(folder/'features.npz')

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    old=json.loads((OLD/'manifest.json').read_text())
    for name,key in [('teacher_actions.npz','teacher_actions_sha256'),('gate.npz','gate_sha256')]:assert sha256(OLD/name)==old[key]
    reference=torch.jit.load(str(REFERENCE)).eval();student=torch.jit.load(str(STUDENT)).eval()
    assert student.input_features==576 and student.prefix_policy_sha256==sha256(REFERENCE)
    assert all(torch.equal(v,student.base.state_dict()[k]) for k,v in reference.state_dict().items())
    deadline=time.monotonic()+2700;collection=Path('.tmp_v1222_student_dagger_collection_20261130/manifest.json')
    while not collection.exists():
        if time.monotonic()>deadline:raise TimeoutError('bounded current-student collection required')
        time.sleep(5)
    records=json.loads(collection.read_text())['records']
    sources=[(Path('.tmp_v1217_current_student_dagger_36507_20261130'),Path('.tmp_v1220_current_student_dagger_hashes_20261130'))]
    sources += [(Path(r['source']),Path(r['proof'])) for r in records if r.get('proof_exit_code')==0]
    jobs=[];labels=[];targets=[];new_records=[];actuals=[]
    for source,proof in sources:
        row=json.loads((source/'episode.json').read_text());verification=json.loads((proof/'verification.json').read_text())
        assert row['mode']=='mpc_teacher' and row['dagger'] and row['normal_cleared']
        assert row['checkpoint_sha256']==sha256(STUDENT) and row['expert_checkpoint_sha256']==sha256(REFERENCE)
        assert row['prefix_checkpoint_sha256']==sha256(REFERENCE) and row['seed']<38000
        assert verification['all_per_frame_hashes_equal'] and verification['per_frame_mismatches']==0 and verification['seed']==row['seed']
        proofplan=json.loads((proof/'plan.json').read_text());assert proofplan['source_record_sha256']==sha256(source/'episode.json')
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as d:x=d['features'].copy();a=d['action'].copy()
        assert x.shape[1]==576
        indices=np.flatnonzero((x[:,167]>.5)&((x[:,8]>.5)|(x[:,11]>.5))&(x[:,3]==0))
        assert len(indices)>0 and indices.min()>=2
        y=predictions(reference,x[indices,:522])!=a[indices]
        student_changed=predictions(student,x[indices])!=a[indices]
        name=f"dagger-{row['seed']}";jobs.append((name,source,indices,x[indices,:522]));actuals.append(x[indices]);labels.append(y);targets.append(a[indices])
        new_records.append({'source':str(source),'source_record_sha256':sha256(source/'episode.json'),'rows':len(indices),'changed_rows':int(y.sum()),
            'student_changed_rows':int(student_changed.sum()),'source_student_sha256':sha256(STUDENT),'expert_sha256':sha256(REFERENCE),
            'verification_sha256':sha256(proof/'verification.json'),'actual_saved_features':576,'dagger':True})
    save_json(OUT/'plan.json',{'sources':new_records,'previous_data_manifest_sha256':sha256(OLD/'manifest.json'),
        'scope':'current student576, distinct phi prefix/expert, true full-input physics proof and all current observations independently replayed; no final roots'})
    with ProcessPoolExecutor(max_workers=4) as pool:paths=list(pool.map(attach,jobs))
    arrays=[]
    for (_,path),expected in zip(paths,actuals):
        with np.load(path,allow_pickle=False) as d:values=d['features'].copy()
        assert np.array_equal(values,expected);arrays.append(values)
    with np.load(OLD/'teacher_actions.npz',allow_pickle=False) as d:
        teacher=np.concatenate([d['features'].copy()]+arrays);actions=np.concatenate([d['action'].copy()]+targets);changed=np.concatenate([d['changed'].copy()]+labels)
    with np.load(OLD/'gate.npz',allow_pickle=False) as d:anchors=d['features'][old['teacher_rows']:].copy()
    assert len(anchors)==old['safe96_reference_anchors']
    np.savez_compressed(OUT/'teacher_actions.npz',features=teacher,action=actions,changed=changed)
    np.savez_compressed(OUT/'gate.npz',features=np.r_[teacher,anchors],intervene=np.r_[changed.astype(np.float32),np.zeros(len(anchors),np.float32)])
    save_json(OUT/'manifest.json',{'reference_sha256':sha256(REFERENCE),'body_sha256':old['body_sha256'],
        'gate_sha256':sha256(OUT/'gate.npz'),'teacher_actions_sha256':sha256(OUT/'teacher_actions.npz'),
        'teacher_rows':len(teacher),'positive':int(changed.sum()),'source_changed_total':int(changed.sum()),
        'safe96_reference_anchors':len(anchors),'rows':len(teacher)+len(anchors),'sources':old['sources']+new_records,'observation_features':576,
        'scope':'all11 expert teachers plus independently verified current-student DAgger; actual576 only, expert/prefix/student identities kept distinct; not acceptance'})
    print('current student terminal dataset',len(teacher),int(changed.sum()),flush=True)
if __name__=='__main__':main()
