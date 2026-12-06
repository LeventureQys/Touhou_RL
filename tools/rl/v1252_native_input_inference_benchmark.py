"""Measure CPU batching on actual native NN inputs and verify recorded actions."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

def infer(model,features):
    logits,_=model(features);top=logits.topk(2,dim=-1).values
    for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[i]=model(features[i])[0]
    return logits.argmax(-1)

def main():
    out=Path('.tmp_v1252_native_input_inference_benchmark_20261130');out.mkdir(exist_ok=False)
    sources=[(Path('.tmp_v1243_wide_gate_refinement_20261130/candidate-0/policy.ts'),Path('.tmp_v1243_wide_gate_refinement_20261130/candidate-0/training/campaign-36512')),
        (Path('.tmp_v1241_composed_normal_evaluation_20261130/policy.ts'),Path('.tmp_v1241_composed_normal_evaluation_20261130/training/campaign-36500'))]
    records=[]
    for checkpoint,source in sources:
        row=json.loads((source/'episode.json').read_text());assert row['checkpoint_sha256']==sha256(checkpoint)
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        with np.load(source/'trajectory.npz',allow_pickle=False) as d:
            indices=np.linspace(0,len(d['action'])-1,1024).astype(int);x=torch.from_numpy(d['features'][indices].copy());y=torch.from_numpy(d['action'][indices].copy())
        model=torch.jit.load(str(checkpoint)).eval()
        for threads in (1,2,4):
            torch.set_num_threads(threads)
            for batch in (8,16,32):
                with torch.no_grad():
                    for _ in range(5):infer(model,x[:batch])
                    times=[]
                    for _ in range(3):
                        begin=time.perf_counter();prediction=torch.cat([infer(model,v)for v in x.split(batch)]);times.append(time.perf_counter()-begin)
                        assert torch.equal(prediction,y),(str(checkpoint),threads,batch,'actual input action mismatch')
                record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'source_record_sha256':sha256(source/'episode.json'),
                    'actual_input_rows':len(x),'threads':threads,'batch_size':batch,'seconds':times,'median_seconds':float(np.median(times)),
                    'milliseconds_per_actor_input':float(np.median(times))*1000/len(x),'recorded_action_mismatches':0}
                records.append(record);save_json(out/'progress.json',{'records':records});print('actual NN inference benchmark',threads,batch,record['milliseconds_per_actor_input'],flush=True)
    save_json(out/'verification.json',{'records':records,'scope':'CPU neural inference only on actual inputs; all recorded actions checked; excludes simulator/transport and does not establish new campaign capability'})

if __name__=='__main__':main()
