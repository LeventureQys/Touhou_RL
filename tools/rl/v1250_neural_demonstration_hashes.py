"""Replay two full actual neural demonstration inputs against the drawing reference."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1247_warm_neural_demo_audit import full_inputs,CHECKPOINT
from tools.rl.v938_full_campaign_hashes import replay
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

def main():
    out=Path('.tmp_v1250_neural_demonstration_hashes_20261130');out.mkdir(exist_ok=False)
    sources=[CHECKPOINT.parent/'training'/f'campaign-{seed}' for seed in (36512,36507)]
    binaries=[Path('/root/v1004_native_phase_20261130/build/th08-sim'),Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')]
    rows=[];jobs=[]
    for source in sources:
        row=json.loads((source/'episode.json').read_text());assert row['normal_cleared'] and row['checkpoint_sha256']==sha256(CHECKPOINT)
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        inputs=full_inputs(source,row);np.save(out/f'actual_inputs-{row["seed"]}.npy',inputs)
        rows.append((source,row,inputs))
    save_json(out/'plan.json',{'checkpoint_sha256':sha256(CHECKPOINT),'binaries':{str(p):sha256(p) for p in binaries},
        'sources':[{'source':str(s),'record_sha256':sha256(s/'episode.json'),'frames':len(v)} for s,r,v in rows],
        'scope':'actual native natural full-input replay, known NN training demonstration seeds only, not new final acceptance'})
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(replay,b,'/root/v400-data/game',out/f'seed-{r["seed"]}'/f'engine-{i}',r['seed'],v) for s,r,v in rows for i,b in enumerate(binaries)]
        results=[f.result() for f in futures]
    records=[]
    for j,(source,row,inputs) in enumerate(rows):
        a,b=results[2*j:2*j+2]
        assert np.array_equal(a['hashes'],b['hashes']) and a['state']==b['state'] and a['status']==b['status']
        status=a['status'];assert status['cleared']==1 and status['supervisor']==9 and status['practice']==status['retries']==0
        differences={k:[row['final_state'][k],v]for k,v in a['state'].items()if row['final_state'][k]!=v}
        assert set(differences).issubset({'stage_generation'})
        records.append({'seed':row['seed'],'source_record_sha256':sha256(source/'episode.json'),'frames':len(inputs),
            'all_per_frame_hashes_equal':True,'per_frame_mismatches':0,'capture_origin_differences':differences,
            'native_final_status':status,'audio':[a['audio'],b['audio']]})
    save_json(out/'verification.json',{'checkpoint_sha256':sha256(CHECKPOINT),'episodes':records,
        'full_input_frames':sum(r['frames']for r in records),'all_per_frame_hashes_equal':True,
        'scope':'two complete actual NN training-demonstration traces, logic vs same-loader drawing reference25fields eachframe; not final seed acceptance or universal retail equality'})
    print('neural demonstration full-input hashes equal',sum(r['frames']for r in records),'frames',flush=True)

if __name__=='__main__':main()
