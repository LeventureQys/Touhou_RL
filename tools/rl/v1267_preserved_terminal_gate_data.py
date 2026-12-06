"""Add every proposed-change state from known complete reference wins."""
import hashlib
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
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1267_preserved_terminal_gate_data_20261130')
OLD=Path('.tmp_v1230_full_coverage_gate_data_20261130')
WIN=Path('.tmp_v1262_complete_winning_disagreement_anchors_20261130')
BODY=Path('.tmp_v1229_dagger_body_continuation_20261130/raw_policy.ts')

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    deadline=time.monotonic()+1800
    while not (WIN/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('all winning proposed-change states require actual replay')
        time.sleep(5)
    meta=json.loads((OLD/'manifest.json').read_text());wins=json.loads((WIN/'manifest.json').read_text())
    assert sha256(OLD/'gate.npz')==meta['gate_sha256'] and sha256(WIN/'anchors.npz')==wins['anchors_sha256']
    assert wins['body_sha256']==sha256(BODY) and wins['all_body_disagreements_included']
    with np.load(OLD/'gate.npz',allow_pickle=False)as d:x=d['features'].copy();y=d['intervene'].copy()
    with np.load(WIN/'anchors.npz',allow_pickle=False)as d:anchors=d['features'].copy()
    positive=np.flatnonzero(y>.5);body=torch.jit.load(str(BODY)).eval()
    def key(values):
        physical=np.r_[values[:6],values[8:18],values[20:576]].clip(-4,4).astype(np.float32)
        physical[physical==0]=0
        clocks=np.round(values[394:490].reshape(4,24)[:,5:8]*3600).astype(np.int32)%256
        return hashlib.sha256(physical.tobytes()+clocks.tobytes()).digest()
    lookup={}
    for i in positive:lookup.setdefault(key(x[i]),[]).append(int(i))
    pairs=[];retired=set()
    with torch.no_grad():
        for j,values in enumerate(anchors):
            for i in lookup.get(key(values),[]):
                one=torch.from_numpy(x[i,:522]);two=torch.from_numpy(values[:522])
                p1=body.base(one)[0];p2=body.base(two)[0];b1=body(one)[0];b2=body(two)[0]
                def relative(z):return(z-z.max()).clamp(-16,0)/8
                same=torch.equal(relative(p1),relative(p2))and torch.equal(relative(b1),relative(b2))
                pairs.append({'raw_positive_row':i,'winning_anchor_row':j,'all_gate_observable_inputs_equal':bool(same),
                    'prior_relative_max_difference':float((relative(p1)-relative(p2)).abs().max()),
                    'proposal_relative_max_difference':float((relative(b1)-relative(b2)).abs().max())})
                if same:retired.add(i)
    adjusted=y.copy()
    if retired:adjusted[np.asarray(sorted(retired),np.int64)]=0
    np.savez_compressed(OUT/'gate.npz',features=np.r_[x,anchors],intervene=np.r_[adjusted,np.zeros(len(anchors),np.float32)])
    save_json(OUT/'label_resolution.json',{'raw_source_manifest_sha256':sha256(OLD/'manifest.json'),'pairs':pairs,
        'raw_positive_rows_retired_for_known_winning_observable_pairs':sorted(retired),
        'policy':'when frozen reference/proposed scores and all current gate inputs are identical, prefer the recorded complete reference win; raw teacher action files preserved unchanged',
        'scope':'explicit intervention-label preference for impossible opposite-label inputs, not alteration of actual action records or a hidden-state equivalence claim'})
    save_json(OUT/'manifest.json',{**meta,'rows':len(x)+len(anchors),'gate_sha256':sha256(OUT/'gate.npz'),
        'positive':int(adjusted.sum()),'raw_teacher_positive':int(y.sum()),'winning_preservation_rows':len(anchors),
        'winning_preservation_offset':len(x),'all_original_winning_active_states_examined':wins['all_winning_active_states_examined'],
        'body_sha256':sha256(BODY),'source_manifest_sha256':sha256(OLD/'manifest.json'),'winning_manifest_sha256':sha256(WIN/'manifest.json'),
        'label_resolution_sha256':sha256(OUT/'label_resolution.json'),
        'scope':'actual teacher path states plus every frozen-body disagreement/near-tie along123complete winning training trajectories; winning preservation includes legal misses and is not96safety or heldout acceptance'})
    print('full winning-preserving gate data',len(x)+len(anchors),'positive',int(adjusted.sum()),'explicit alias resolution',len(retired),flush=True)

if __name__=='__main__':main()
