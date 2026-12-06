"""Measure actual Bomb decisions, stock changes and pre-hit exploration support."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main():
    out=Path('.tmp_v1044_bomb_exploration_diagnostics_20261130');out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'runner_source.py')
    source=Path('.tmp_v1008_phase_feature_training_20261130/masked')
    result=json.loads((source/'results.json').read_text())
    checkpoint=source/'policy.ts';identity=sha256(checkpoint)
    model=torch.jit.load(str(checkpoint),map_location='cuda').eval()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    rows=[];gaps=[];probabilities=[]
    for record in result['episodes']:
        folder=source/'development'/f"campaign-{record['seed']}"
        assert record['checkpoint_sha256']==identity
        assert sha256(folder/'trajectory.npz')==record['trajectory_sha256']
        with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
            x=data['features'].copy();actions=data['action'].copy();spent=data['native_bombs_spent'].copy();stages=data['stage'].copy()
        bomb=actions%2==1
        edges=bomb & ~np.r_[False,bomb[:-1]]
        alive=x[:,8]>.5;dying=x[:,10]>.5;stock=x[:,3]>0
        native_hit=alive & np.r_[x[1:,10]>.5,record['final_state']['player_state']==2]
        near_hit=np.zeros(len(x),bool)
        for onset in np.flatnonzero(native_hit):near_hit[max(0,onset-7):onset+1]=True
        eligible=near_hit & alive & stock & (x[:,393]==0) & (stages>=3)
        selected=torch.from_numpy(x[eligible]).float().cuda()
        with torch.no_grad():
            for chunk in selected.split(1024):
                logits,_=model(chunk);joint=logits.reshape(-1,18,2,2)
                gap=joint[:,:,:,1].flatten(1).max(1).values-joint[:,:,:,0].flatten(1).max(1).values
                probability=(logits/.1).softmax(-1).reshape(-1,18,2,2)[:,:,:,1].sum((1,2))
                gaps.extend(gap.cpu().tolist());probabilities.extend(probability.cpu().tolist())
        categories={}
        for label,mask in (('alive',alive),('dying',dying),('other',~(alive|dying))):
            picked=edges & mask & stock
            categories[label]={'press_edges_with_stock':int(picked.sum()),'stock_drop_same_decision':float(spent[picked].sum()),
                              'stock_drop_histogram':{str(float(v)):int(c) for v,c in zip(*np.unique(spent[picked],return_counts=True))}}
        rows.append({'seed':record['seed'],'normal_cleared':record['normal_cleared'],'categories':categories,
                     'hit_onsets':int(native_hit.sum()),'eligible_pre_hit_states':int(eligible.sum()),
                     'pre_hit_actual_bomb_actions':int((eligible & bomb).sum()),
                     'source_record_sha256':sha256(folder/'episode.json'),'source_trajectory_sha256':record['trajectory_sha256']})
    assert gaps
    stats=lambda v:np.quantile(np.asarray(v,np.float64),[0,.1,.5,.9,1]).tolist()
    save_json(out/'verification.json',{'checkpoint_sha256':identity,'episodes':rows,'pre_hit_states':len(gaps),
              'pre_hit_bomb_logit_gap_quantiles':stats(gaps),'pre_hit_bomb_probability_at_T01_quantiles':stats(probabilities),
              'states_with_bomb_probability_below_1e_6':int((np.asarray(probabilities)<1e-6).sum()),
              'scope':'recorded32-root development diagnostics; before actual hit onsets, up to16frames; stock decrease is not by itself proof of accepted Bomb or missed strategy; no intervention or new success evidence'})
    print('Bomb exploration actual pre-hit states',len(gaps),'logit gap',stats(gaps),'T.1 probabilities',stats(probabilities),flush=True)


if __name__=='__main__':main()
