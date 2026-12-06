"""Full6B teacher-path intervention labels and genuinely96-frame-safe reference anchors."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v1178_resource_behavior_data import predictions
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1215_diverse_fullscope_terminal_data_20261130');replay.OUT=OUT
BODY=Path('.tmp_v1128_mpc_only_distillation_20261130/raw_policy.ts')

def safe_reference(job):
    item,shard=job;source=Path(item['source']);row=json.loads((source/'episode.json').read_text())
    assert sha256(source/'episode.json')==item['record_sha256'] and sha256(source/'trajectory.npz')==row['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False) as d:
        x=d['features'].copy();dead=d['native_deaths_delta'].copy()
    dying=np.r_[x[1:,10]>.5,row['final_state']['player_state']==2];bombs=np.r_[x[1:,3]*8,row['final_state']['bombs_remaining']]
    fatal=(((x[:,8]>.5)|(x[:,11]>.5))&dying&(bombs<=0))|(dead>0);total=np.r_[0,np.cumsum(fatal)]
    with np.load(shard,allow_pickle=False) as d:values=d['features'].copy();indices=d['source_indices'].copy()
    assert np.array_equal(values[:,:522],x[indices]);valid=indices+48<=len(x)
    safe=np.zeros(len(indices),bool);good=np.flatnonzero(valid);safe[good]=(total[indices[good]+48]-total[indices[good]])==0
    return values[safe]

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    model=torch.jit.load(str(REFERENCE),map_location='cpu').eval();body=torch.jit.load(str(BODY),map_location='cpu').eval()
    sources=[Path('.tmp_v1116_receding_horizon_teacher_20261130'),Path('.tmp_v1117_receding_horizon_teacher_36505_20261130'),Path('.tmp_v1118_receding_horizon_teacher_36516_20261130')]
    verified=json.loads(Path('.tmp_v1126_mpc_collection_audit_20261130/manifest.json').read_text())
    sources += [Path(r['folder']) for r in verified['sources']]
    assert len(sources)==11
    jobs=[];labels=[];target_actions=[];records=[];changed_total=0
    for source in sources:
        row=json.loads((source/'episode.json').read_text());assert row['normal_cleared'] and row['checkpoint_sha256']==sha256(REFERENCE)
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as d:x=d['features'].copy();actions=d['action'].copy()
        eligible=(x[:,167]>.5)&((x[:,8]>.5)|(x[:,11]>.5))
        candidates=np.flatnonzero(eligible);changed=predictions(model,x[candidates])!=actions[candidates]
        changed_total+=int(changed.sum());zero=x[candidates,3]==0;indices=candidates[zero];y=changed[zero].astype(np.float32)
        assert len(indices)>0 and y.sum()>0
        label=f"terminal-{row['seed']}";jobs.append((label,source,indices,x[indices]));labels.append(y);target_actions.append(actions[indices])
        records.append({'source':str(source),'source_record_sha256':sha256(source/'episode.json'),'rows':len(indices),'changed_rows':int(y.sum()),'excluded_changed_nonzero_bombs':int((changed&~zero).sum())})
    assert changed_total>=1602
    save_json(OUT/'plan.json',{'sources':records,'body_sha256':sha256(BODY),'reference_sha256':sha256(REFERENCE),
              'scope':'all11 genuine6B teachers, full ordinary-enemy andBoss scope, native96-safe anchors; data truth does not assume old3-teacher body fits new examples'})
    paths={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(replay.attach,job) for job in jobs]
        for future in as_completed(pending):
            label,path=future.result();paths[label]=path
    arrays=[]
    for label,_,_,expected in jobs:
        with np.load(paths[label],allow_pickle=False) as d:values=d['features'].copy()
        assert np.array_equal(values[:,:522],expected);arrays.append(values)
    original=Path('.tmp_v1141_collision_labels_20261130');meta=json.loads((original/'manifest.json').read_text());anchor_jobs=[]
    for item in meta['baseline_sources']:
        shard=Path('.tmp_v1148_dual_collision_features_20261130/shards')/f"baseline-{item['seed']}"/'features.npz'
        anchor_jobs.append((item,shard))
    safe=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for values in pool.map(safe_reference,anchor_jobs):
            if len(values):safe.append(values)
    anchors=np.concatenate(safe)
    with torch.inference_mode():keep=(anchors[:,167]>.5)&((anchors[:,8]>.5)|(anchors[:,11]>.5))&(anchors[:,3]==0)
    anchors=anchors[keep];assert len(anchors)>500
    teacher=np.concatenate(arrays);y=np.concatenate(labels);a=np.concatenate(target_actions)
    np.savez_compressed(OUT/'gate.npz',features=np.r_[teacher,anchors],intervene=np.r_[y,np.zeros(len(anchors),np.float32)])
    np.savez_compressed(OUT/'teacher_actions.npz',features=teacher,action=a,changed=y>.5)
    save_json(OUT/'manifest.json',{'reference_sha256':sha256(REFERENCE),'body_sha256':sha256(BODY),'gate_sha256':sha256(OUT/'gate.npz'),
              'teacher_actions_sha256':sha256(OUT/'teacher_actions.npz'),'teacher_rows':len(teacher),'positive':int(y.sum()),'source_changed_total':changed_total,
              'safe96_reference_anchors':len(anchors),'rows':len(teacher)+len(anchors),'sources':records,'observation_features':576,
              'scope':'actual current576, all selected teacher-path states, independently derived native96-safe anchors; no future queries in deployed policy or new final seeds'})
    print('terminal intervention data',len(teacher),int(y.sum()),'native96-safe anchors',len(anchors),flush=True)

if __name__=='__main__':main()
