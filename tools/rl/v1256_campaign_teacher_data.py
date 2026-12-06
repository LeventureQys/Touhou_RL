"""Collect actual full-route teacher decisions for a joint4B/5/6B learner."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1178_resource_behavior_data import predictions
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1256_campaign_teacher_data_20261130');replay.OUT=OUT
LATE=Path('.tmp_v1221_current_student_terminal_data_20261130')

@lru_cache(maxsize=1)
def reference_model():
    torch.set_num_threads(1)
    return torch.jit.load(str(REFERENCE)).eval()

def selected_source(item):
    source=Path(item['source']);row=json.loads((source/'episode.json').read_text())
    assert sha256(source/'episode.json')==item['record_sha256'] and row['normal_cleared']
    assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
    assert row['checkpoint_sha256']==sha256(REFERENCE) and row['seed']<38000
    with np.load(source/'trajectory.npz',allow_pickle=False)as d:x=d['features'].copy();actions=d['action'].copy()
    assert x.shape[1]==522
    early=((x[:,164]>.5)|(x[:,165]>.5))&(x[:,8]>.5)
    late=(x[:,167]>.5)&((x[:,8]>.5)|(x[:,11]>.5))
    eligible=np.flatnonzero((early|late)&(x[:,3]==0))
    changed=predictions(reference_model(),x[eligible])!=actions[eligible]
    positive=eligible[changed];negative=eligible[~changed]
    negative=negative[np.linspace(0,len(negative)-1,min(2048,len(negative))).astype(int)]
    indices=np.r_[positive,negative];assert indices.min()>=2
    label=f"full-teacher-{row['seed']}"
    flags=np.arange(len(indices))<len(positive)
    record={'source':str(source),'source_record_sha256':item['record_sha256'],'kind':item['kind'],
        'seed':row['seed'],'rows':len(indices),'changed_rows':len(positive),'unchanged_teacher_rows':len(negative),
        'early_changed_rows':int(early[positive].sum()),'late_changed_rows':int(late[positive].sum()),
        'full_input_verification':item['verification'],'full_input_verification_sha256':item['verification_sha256']}
    return (label,source,indices,x[indices]),actions[indices],flags,record

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    coverage=json.loads(Path('.tmp_v1234_teacher_failure_coverage_20261130/verification.json').read_text())
    assert coverage['verified_teacher_success_paths']==42 and coverage['same_frozen_policy']is False
    with ProcessPoolExecutor(max_workers=4)as pool:prepared=list(pool.map(selected_source,coverage['sources']))
    assert sum(p[3]['early_changed_rows']for p in prepared if p[3]['kind']=='resource_only4B5')==1057
    records=[p[3]for p in prepared]
    save_json(OUT/'plan.json',{'sources':records,'reference_sha256':sha256(REFERENCE),
        'prior_late_data_manifest_sha256':sha256(LATE/'manifest.json'),
        'scope':'all actual changed actions plus up to2048 unchanged eligible states per42 real full-clear teacher paths; joint4B/5 PS0 and6B PS0/3, zeroBomb; no dev/final'})
    paths={}
    with ProcessPoolExecutor(max_workers=4)as pool:
        pending=[pool.submit(replay.attach,p[0])for p in prepared]
        for future in as_completed(pending):
            label,path=future.result();paths[label]=path
            save_json(OUT/'progress.json',{'native_replayed_sources':len(paths),'total':len(pending)})
    arrays=[]
    for job,_,_,_ in prepared:
        with np.load(paths[job[0]],allow_pickle=False)as d:values=d['features'].copy()
        assert np.array_equal(values[:,:522],job[3]);arrays.append(values)
    late_meta=json.loads((LATE/'manifest.json').read_text())
    assert sha256(LATE/'teacher_actions.npz')==late_meta['teacher_actions_sha256'] and sha256(LATE/'gate.npz')==late_meta['gate_sha256']
    with np.load(LATE/'teacher_actions.npz',allow_pickle=False)as d:
        teacher=np.concatenate([d['features'].copy()]+arrays)
        actions=np.concatenate([d['action'].copy()]+[p[1]for p in prepared])
        changed=np.concatenate([d['changed'].copy()]+[p[2]for p in prepared])
    with np.load(LATE/'gate.npz',allow_pickle=False)as d:anchors=[d['features'][late_meta['teacher_rows']:].copy()]
    anchor_sources=[]
    for name in ('.tmp_v1228_successful_reference_anchors_20261130','.tmp_v1248_successful_early_anchors_20261130'):
        folder=Path(name);meta=json.loads((folder/'manifest.json').read_text());assert sha256(folder/'anchors.npz')==meta['anchors_sha256']
        with np.load(folder/'anchors.npz',allow_pickle=False)as d:values=d['features'].copy()
        anchors.append(values);anchor_sources.append({'source':name,'manifest_sha256':sha256(folder/'manifest.json'),'rows':len(values)})
    safe=np.concatenate(anchors)
    np.savez_compressed(OUT/'teacher_actions.npz',features=teacher,action=actions,changed=changed)
    np.savez_compressed(OUT/'gate.npz',features=np.r_[teacher,safe],intervene=np.r_[changed.astype(np.float32),np.zeros(len(safe),np.float32)])
    save_json(OUT/'manifest.json',{'reference_sha256':sha256(REFERENCE),'observation_features':576,
        'teacher_actions_sha256':sha256(OUT/'teacher_actions.npz'),'gate_sha256':sha256(OUT/'gate.npz'),
        'teacher_rows':len(teacher),'rows':len(teacher)+len(safe),'positive':int(changed.sum()),'source_changed_total':int(changed.sum()),
        'prior_late_teacher_positive':2233,'safe96_reference_anchors':len(safe),'anchor_sources':anchor_sources,
        'sources':late_meta['sources']+records,'distinct_controllers':True,
        'scope':'15 terminal original/current-student paths plus42 independently physics-verified natural full-clear teacher paths, all selected current576 replayed, successful train96-safe anchors; labels from distinct experts, not acceptance'})
    print('joint full-campaign teacher data complete',len(teacher)+len(safe),'true changed',int(changed.sum()),flush=True)

if __name__=='__main__':main()
