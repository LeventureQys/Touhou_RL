"""Measure real teacher interventions omitted by current player-state/bomb masks."""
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
from tools.rl.v1178_resource_behavior_data import predictions
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(1)
    return torch.jit.load(str(REFERENCE)).eval()

def one(item):
    source=Path(item['source']);row=json.loads((source/'episode.json').read_text())
    assert sha256(source/'episode.json')==item['source_record_sha256']and sha256(source/'trajectory.npz')==row['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False)as d:
        allx=d['features'].copy();actions=d['action'].copy();flags=d['teacher_corrected'].copy();frames=d['frame'].copy()
    indices=np.flatnonzero(flags!=0)
    if not len(indices):return{'seed':row['seed'],'source':str(source),'corrective_rows':0,'changed':0,'groups':{},'examples':[]}
    x=allx[indices,:522];actual=actions[indices];reference=predictions(model(),x);changed=reference!=actual
    ps=x[:,8:12].argmax(-1);early=(x[:,164]>.5)|(x[:,165]>.5);late=x[:,167]>.5;zero=x[:,3]==0
    masks={'in_current_scope':zero&((early&(ps==0))|(late&np.isin(ps,[0,3]))),
        'early_invulnerable_zero_bomb':early&(ps==3)&zero,
        'late_mobile_positive_bomb':(early|late)&np.isin(ps,[0,3])&~zero,
        'late_spawn_or_dying':(early|late)&np.isin(ps,[1,2]),
        'other_stage':~(early|late)}
    counts={k:int((v&changed).sum())for k,v in masks.items()};examples=[]
    for label,mask in masks.items():
        if label=='in_current_scope':continue
        for j in np.flatnonzero(mask&changed)[:16]:
            examples.append({'category':label,'source_index':int(indices[j]),'before_frame':int(frames[indices[j]]-2),
                'player_state':int(ps[j]),'bombs':float(x[j,3]*8),'teacher_action':int(actual[j]),'reference_action':int(reference[j])})
    return{'seed':row['seed'],'source':str(source),'source_record_sha256':item['source_record_sha256'],
        'corrective_rows':len(indices),'changed':int(changed.sum()),'groups':counts,'examples':examples}

def main():
    out=Path('.tmp_v1278_teacher_scope_audit_20261130');out.mkdir(exist_ok=False)
    meta=json.loads(Path('.tmp_v1256_campaign_teacher_data_20261130/manifest.json').read_text());sources=meta['sources']
    assert len(sources)==len({s['source']for s in sources})==57
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'))as pool:rows=list(pool.map(one,sources))
    keys=set().union(*(r['groups']for r in rows));totals={k:sum(r['groups'].get(k,0)for r in rows)for k in keys}
    save_json(out/'verification.json',{'source_manifest_sha256':sha256(Path('.tmp_v1256_campaign_teacher_data_20261130/manifest.json')),
        'reference_sha256':sha256(REFERENCE),'sources':rows,'groups':totals,
        'scope':'actual repaired teacher rows only, recomputed frozen reference; flags0 are reference outside current-student6Bmask by collector construction; omitted mobile decisions identified without claiming all are causally necessary'})
    print('actual teacher changed actions by scope',totals,flush=True)

if __name__=='__main__':main()
