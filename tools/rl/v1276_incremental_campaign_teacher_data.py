"""Stream the first fixed16 new training roots into actual current-state labels."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v1256_campaign_teacher_data import selected_source
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1276_incremental_campaign_teacher_data_20261130');replay.OUT=OUT
OLD=Path('.tmp_v1256_campaign_teacher_data_20261130')
COLLECTION=Path('.tmp_v1268_full_normal_teacher_expansion_20261130')

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    protocol=json.loads((COLLECTION/'learning_protocol.json').read_text());seeds=protocol['first_incremental_training_panel']
    assert seeds==list(range(36628,36644))and set(seeds)<=set(protocol['gradient_training_roots'])and not set(seeds)&set(protocol['training_side_validation_roots'])
    save_json(OUT/'selection_plan.json',{'training_roots':seeds,'learning_protocol_sha256':sha256(COLLECTION/'learning_protocol.json'),
        'scope':'fixed first16 training roots before outcome selection, all failures reported; no teacher action from internal validation or dev/final used'})
    deadline=time.monotonic()+21600
    while True:
        path=COLLECTION/'progress.json'
        rows=json.loads(path.read_text())['records']if path.exists()else[]
        selected={r['seed']:r for r in rows if r['seed']in seeds}
        if set(selected)==set(seeds):break
        if time.monotonic()>deadline:raise TimeoutError('first fixed16 teacher outcomes incomplete')
        time.sleep(10)
    items=[];failed=[]
    for seed in seeds:
        record=selected[seed]
        if not record.get('verified_normal_clear'):
            failed.append(record);continue
        source=Path(record['selected_source']);proof=Path(record['selected_proof']);row=json.loads((source/'episode.json').read_text())
        verification=json.loads((proof/'verification.json').read_text());assert verification['all_per_frame_hashes_equal']and verification['seed']==seed
        assert row['normal_cleared']and row['final_native_status']['practice']==row['final_native_status']['retries']==0
        items.append({'seed':seed,'source':str(source),'record_sha256':sha256(source/'episode.json'),'kind':'expanded_full_reactive',
            'verification':str(proof/'verification.json'),'verification_sha256':sha256(proof/'verification.json')})
    assert items,'no actual complete teacher paths available; do not fabricate an incremental dataset'
    with ProcessPoolExecutor(max_workers=4)as pool:prepared=list(pool.map(selected_source,items))
    paths={}
    with ProcessPoolExecutor(max_workers=4)as pool:
        for future in as_completed([pool.submit(replay.attach,p[0])for p in prepared]):
            label,path=future.result();paths[label]=path
            save_json(OUT/'progress.json',{'native_replayed_sources':len(paths),'total':len(prepared)})
    arrays=[]
    for job,_,_,_ in prepared:
        with np.load(paths[job[0]],allow_pickle=False)as d:values=d['features'].copy()
        assert np.array_equal(values[:,:522],job[3]);arrays.append(values)
    old=json.loads((OLD/'manifest.json').read_text());assert sha256(OLD/'teacher_actions.npz')==old['teacher_actions_sha256']and sha256(OLD/'gate.npz')==old['gate_sha256']
    with np.load(OLD/'teacher_actions.npz',allow_pickle=False)as d:
        x=np.concatenate([d['features'].copy()]+arrays);actions=np.concatenate([d['action'].copy()]+[p[1]for p in prepared]);changed=np.concatenate([d['changed'].copy()]+[p[2]for p in prepared])
    with np.load(OLD/'gate.npz',allow_pickle=False)as d:anchors=d['features'][old['teacher_rows']:].copy()
    np.savez_compressed(OUT/'teacher_actions.npz',features=x,action=actions,changed=changed)
    np.savez_compressed(OUT/'gate.npz',features=np.r_[x,anchors],intervene=np.r_[changed.astype(np.float32),np.zeros(len(anchors),np.float32)])
    save_json(OUT/'manifest.json',{**old,'teacher_rows':len(x),'rows':len(x)+len(anchors),'positive':int(changed.sum()),'source_changed_total':int(changed.sum()),
        'teacher_actions_sha256':sha256(OUT/'teacher_actions.npz'),'gate_sha256':sha256(OUT/'gate.npz'),
        'sources':old['sources']+[p[3]for p in prepared],'new_training_panel':seeds,'new_successful_sources':len(prepared),'new_failed_teacher_records':failed,
        'old_positive_rows':old['positive'],'old_manifest_sha256':sha256(OLD/'manifest.json'),
        'scope':'actual fixed first16 expanded training-teacher outcomes, successful paths physically verified and current576 replayed; failures retained; no internal-validation/dev/final labels used'})
    print('incremental natural campaign data',len(prepared),'/',len(seeds),'true paths, positive',int(changed.sum()),flush=True)

if __name__=='__main__':main()
