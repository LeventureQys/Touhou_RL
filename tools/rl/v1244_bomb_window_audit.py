"""Check actual failed/winning training traces for unused native death-bomb windows."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

def main():
    out=Path('.tmp_v1244_bomb_window_audit_20261130');out.mkdir(exist_ok=False)
    meta=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())
    selected=[r for r in meta['reference_episodes'] if not r['normal_cleared']][:8]+[r for r in meta['reference_episodes'] if r['normal_cleared']][:8]
    records=[]
    for reference in selected:
        source=Path('.tmp_v1089_diverse_training_reference_20261130/reference')/f"campaign-{reference['seed']}"
        row=json.loads((source/'episode.json').read_text());assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as d:x=d['features'].copy();a=d['action'].copy();deaths=d['native_deaths_delta'].copy();frames=d['frame'].copy()
        dying=(x[:,10]>.5)&(x[:,3]>0);bomb=a%2==1;available=dying&(x[:,393]==0)
        missed=np.flatnonzero(available&~bomb)
        counted_with_stock=np.flatnonzero((deaths>0)&(x[:,3]>0))
        records.append({'seed':row['seed'],'normal_cleared':row['normal_cleared'],'source_record_sha256':sha256(source/'episode.json'),
            'dying_positive_bomb_states':int(dying.sum()),'dying_zero_cooldown_states':int(available.sum()),
            'bomb_requested_when_available':int((available&bomb).sum()),'no_bomb_request_when_available':len(missed),
            'counted_deaths_with_before_bomb_stock':len(counted_with_stock),'missed_window_rows':missed.tolist(),
            'missed_window_frames':frames[missed].tolist()})
    save_json(out/'verification.json',{'sample':'first8 failed plus first8 successful known training roots','sources':records,
        'no_bomb_request_when_available_total':sum(r['no_bomb_request_when_available'] for r in records),
        'scope':'actual recorded states and inputs only; no counterfactual or native deathbomb efficacy claim'})
    print('actual potentially unused bomb-window rows',sum(r['no_bomb_request_when_available'] for r in records),flush=True)

if __name__=='__main__':main()
