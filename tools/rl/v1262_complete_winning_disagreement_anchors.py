"""Preserve complete known winning routes at every possible frozen-body disagreement."""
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
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1262_complete_winning_disagreement_anchors_20261130');replay.OUT=OUT
BODY=Path('.tmp_v1229_dagger_body_continuation_20261130/raw_policy.ts')

@lru_cache(maxsize=1)
def body_model():
    torch.set_num_threads(1)
    body=torch.jit.load(str(BODY)).eval();reference=torch.jit.load(str(REFERENCE)).eval()
    assert body.input_features==522 and body.residual_stage==7 and body.prefix_policy_sha256==sha256(REFERENCE)
    assert all(torch.equal(v,body.base.state_dict()[k])for k,v in reference.state_dict().items())
    return body

def select_source(item):
    source=Path(item['source']);row=json.loads((source/'episode.json').read_text())
    assert sha256(source/'episode.json')==item['record_sha256'] and row['seed']<38000
    assert row['normal_cleared'] and row['checkpoint_sha256']==sha256(REFERENCE)
    assert row['warm_prefix']is None and row['start_stage']==0 and row['stochastic_decisions']==0
    assert row['final_native_status']['cleared']==1 and row['final_native_status']['supervisor']==9
    assert row['final_native_status']['practice']==row['final_native_status']['retries']==0
    assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False)as d:x=d['features'].copy();actions=d['action'].copy()
    eligible=np.flatnonzero((x[:,167]>.5)&((x[:,8]>.5)|(x[:,11]>.5))&(x[:,3]==0))
    assert eligible.min()>=2;body=body_model();chosen=[];changed=uncertain=0
    with torch.no_grad():
        for start in range(0,len(eligible),512):
            indices=eligible[start:start+512];values=torch.from_numpy(x[indices]);scores=body(values)[0]
            top=scores.topk(2,dim=-1).values;border=top[:,0]-top[:,1]<1e-3
            for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():scores[i]=body(values[i])[0]
            disagree=scores.argmax(-1).numpy()!=actions[indices];border=border.numpy()
            chosen.extend(indices[disagree|border].tolist());changed+=int(disagree.sum());uncertain+=int(border.sum())
    indices=np.asarray(chosen,np.int64);label=f"preserve-win-{row['seed']}"
    record={'seed':row['seed'],'source':str(source),'source_record_sha256':item['record_sha256'],
        'complete_winning_active_states':len(eligible),'body_disagreement_states':changed,'near_tie_states':uncertain,'selected_rows':len(indices)}
    return (label,source,indices,x[indices]),record

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    meta=json.loads(Path('.tmp_v1141_collision_labels_20261130/manifest.json').read_text())
    items=[]
    development=set(json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'])
    for item in meta['baseline_sources']:
        row=json.loads((Path(item['source'])/'episode.json').read_text())
        assert row['seed']not in development and row['seed']<38000
        if row['normal_cleared']:items.append(item)
    assert len(items)==123
    with ProcessPoolExecutor(max_workers=4)as pool:prepared=list(pool.map(select_source,items))
    records=[p[1]for p in prepared];jobs=[p[0]for p in prepared if len(p[0][2])]
    save_json(OUT/'plan.json',{'sources':records,'body_sha256':sha256(BODY),'reference_sha256':sha256(REFERENCE),
        'all_winning_active_states_examined':sum(r['complete_winning_active_states']for r in records),
        'all_body_disagreements_included':True,'near_tie_guard':.001,
        'scope':'action-preservation labels along complete natural successful reference paths, including states before allowed misses; not a96-frame safety claim or heldout data'})
    paths={}
    with ProcessPoolExecutor(max_workers=4)as pool:
        pending=[pool.submit(replay.attach,job)for job in jobs]
        for future in as_completed(pending):
            label,path=future.result();paths[label]=path
            save_json(OUT/'progress.json',{'native_replayed_sources':len(paths),'total':len(jobs)})
    arrays=[]
    for label,_,_,expected in jobs:
        with np.load(paths[label],allow_pickle=False)as d:values=d['features'].copy()
        assert np.array_equal(values[:,:522],expected);arrays.append(values)
    anchors=np.concatenate(arrays);np.savez_compressed(OUT/'anchors.npz',features=anchors)
    save_json(OUT/'manifest.json',{'sources':records,'rows':len(anchors),'anchors_sha256':sha256(OUT/'anchors.npz'),
        'body_sha256':sha256(BODY),'reference_sha256':sha256(REFERENCE),
        'all_winning_active_states_examined':sum(r['complete_winning_active_states']for r in records),
        'actual_body_disagreement_states':sum(r['body_disagreement_states']for r in records),
        'all_body_disagreements_included':True,'all_original522_equal':True,'all_current54_reads_zero_advance':True,
        'scope':'complete known winning-path action preservation, every522-body disagreement and near-tie replayed to actual576; no new seed stability claim, not native96-safety labels'})
    print('complete winning-path disagreements verified',len(items),len(anchors),flush=True)

if __name__=='__main__':main()
