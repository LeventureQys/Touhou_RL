"""Use all real ordinary zero-Bomb teacher-path states to learn when to intervene."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1178_resource_behavior_data import predictions
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

def main():
    torch.set_num_threads(1);out=Path('.tmp_v1190_intervention_gate_data_20261130');out.mkdir(exist_ok=False);shutil.copy2(__file__,out/'runner_source.py')
    origin=Path('.tmp_v1178_resource_behavior_data_20261130');meta=json.loads((origin/'manifest.json').read_text())
    model=torch.jit.load(str(REFERENCE),map_location='cpu').eval();vectors=[];labels=[];records=[]
    for item in meta['sources']:
        folder=Path(item['source']);assert sha256(folder/'episode.json')==item['source_record_sha256']
        row=json.loads((folder/'episode.json').read_text());assert row['normal_cleared'] and sha256(folder/'trajectory.npz')==row['trajectory_sha256']
        with np.load(folder/'trajectory.npz',allow_pickle=False) as d:
            x=d['features'].copy();a=d['action'].copy();stages=d['stage'].copy()
        indices=np.flatnonzero(np.isin(stages,[4,5])&(x[:,8]>.5)&(x[:,3]==0))
        current=x[indices];y=(predictions(model,current)!=a[indices]).astype(np.float32)
        assert int(y.sum())==item['changed_native_decisions'];vectors.append(current);labels.append(y)
        records.append({'source':str(folder),'record_sha256':sha256(folder/'episode.json'),'all_eligible_rows':len(indices),'changed_rows':int(y.sum())})
    assert sha256(origin/'anchors.npz')==meta['anchors_sha256']
    with np.load(origin/'anchors.npz',allow_pickle=False) as d:anchors=d['features'][:,:522].copy()
    x=np.concatenate(vectors+[anchors]);y=np.r_[np.concatenate(labels),np.zeros(len(anchors),np.float32)]
    assert int(y.sum())==208
    # Check exact aliases after the gate's explicit physical-feature selection.
    physical=np.concatenate((x[:,:6],x[:,8:18],np.zeros_like(x[:,18:20]),x[:,20:339],x[:,393:522]),axis=-1).clip(-4,4)
    seen={};conflicts=set()
    for row,target in zip(physical,y):
        key=row.tobytes();value=int(target)
        if key in seen and seen[key]!=value:conflicts.add(key)
        seen[key]=value
    np.savez_compressed(out/'gate.npz',features=x,intervene=y)
    save_json(out/'manifest.json',{'reference_sha256':sha256(REFERENCE),'source_dense_manifest_sha256':sha256(origin/'manifest.json'),
              'sources':records,'rows':len(x),'positive':int(y.sum()),'all_teacher_negatives_used':True,
              'physical_alias_conflict_keys':len(conflicts),'gate_sha256':sha256(out/'gate.npz'),
              'scope':'actual current522 from full successful real teachers plus actual safe reference anchors; labels compare actual teacher input with independently recomputed frozen network; no future queries at inference'})
    print('complete intervention data',len(x),int(y.sum()),'physical alias conflicts',len(conflicts),flush=True)

if __name__=='__main__':main()
