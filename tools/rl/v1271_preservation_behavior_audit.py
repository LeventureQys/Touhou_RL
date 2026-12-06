"""Recompute all potential action changes on the original complete winning routes."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

CHECKPOINT=Path('.tmp_v1260_paired_preserved_terminal_gate_20261130/candidate-0/policy.ts')
DATA=Path('.tmp_v1262_complete_winning_disagreement_anchors_20261130')
OUT=Path('.tmp_v1271_preservation_behavior_audit_20261130')

@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(1)
    return torch.jit.load(str(CHECKPOINT)).eval()

def one(item):
    source=Path(item['source']);record=source/'episode.json'
    assert sha256(record)==item['source_record_sha256']
    row=json.loads(record.read_text());assert row['normal_cleared']and sha256(source/'trajectory.npz')==row['trajectory_sha256']
    shard=DATA/'shards'/f"preserve-win-{item['seed']}";verification=json.loads((shard/'verification.json').read_text())
    assert sha256(shard/'features.npz')==verification['features_sha256']
    with np.load(shard/'features.npz',allow_pickle=False)as d:x=d['features'].copy();indices=d['source_indices'].copy()
    with np.load(source/'trajectory.npz',allow_pickle=False)as d:targets=d['action'][indices].copy()
    actor=model();failures=[]
    with torch.no_grad():
        for start in range(0,len(x),256):
            values=torch.from_numpy(x[start:start+256]);scores=actor(values)[0];top=scores.topk(2,dim=-1).values
            for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():scores[i]=actor(values[i])[0]
            actions=scores.argmax(-1).numpy();bad=np.flatnonzero(actions!=targets[start:start+len(values)])
            for i in bad:
                j=start+int(i);failures.append({'source_decision':int(indices[j]),'expected_reference_action':int(targets[j]),'policy_action':int(actions[i])})
    return{'seed':item['seed'],'source_record_sha256':item['source_record_sha256'],'current_features_sha256':verification['features_sha256'],
        'selected_actual_inputs':len(x),'original_winning_active_states_examined':item['complete_winning_active_states'],'action_mismatches':len(failures),'failures':failures}

def main():
    OUT.mkdir(exist_ok=False)
    manifest=json.loads((DATA/'manifest.json').read_text());assert manifest['all_body_disagreements_included']
    rows=[r for r in manifest['sources']if r['selected_rows']]
    assert len(rows)==123
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'))as pool:records=list(pool.map(one,rows))
    bad=sum(r['action_mismatches']for r in records)
    save_json(OUT/'verification.json',{'checkpoint_sha256':sha256(CHECKPOINT),'data_manifest_sha256':sha256(DATA/'manifest.json'),
        'episodes':records,'selected_actual_inputs':sum(r['selected_actual_inputs']for r in records),
        'all_original_winning_active_states_examined':manifest['all_winning_active_states_examined'],
        'action_mismatches':bad,'scope':'offline actual NN actions at every frozen-body disagreement/near-tie on123 previously recorded complete winning paths; not123new native rollouts or heldout stability'})
    print('complete winning-route potential action changes audited',sum(r['selected_actual_inputs']for r in records),'mismatches',bad,flush=True)
    return int(bad!=0)

if __name__=='__main__':sys.exit(main())
