"""Measure real-state actor/critic gradient throughput without saving weights."""

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v942_stable_normal_ppo import StablePolicy
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    state=torch.jit.load(str(args.initial),map_location="cpu").state_dict()
    row=json.loads((args.source/"episode.json").read_text());assert row["mode"]=="sample"
    assert sha256(args.source/"trajectory.npz")==row["trajectory_sha256"]
    with np.load(args.source/"trajectory.npz",allow_pickle=False) as data:
        indices=np.flatnonzero(data["stochastic"])[::8][:512]
        x=torch.from_numpy(data["features"][indices].copy()).float()
    result={"gpu":torch.cuda.get_device_name(),"initial_sha256":sha256(args.initial),"trajectory_sha256":row["trajectory_sha256"],"batch":len(x),"timings":{},"outputs":{}}
    outputs={}
    for device in ("cpu","cuda"):
        model=StablePolicy(args.foundation,True);model.load_state_dict(state);model.to(device)
        samples=x.to(device)
        with torch.no_grad():a,b=model(samples);outputs[device]=(a.cpu(),b.cpu())
        def iteration():
            model.zero_grad(set_to_none=True);logits,values=model(samples)
            loss=logits.log_softmax(-1)[:,2].mean()+.5*values.square().mean();loss.backward()
        for _ in range(8):iteration()
        if device=="cuda":torch.cuda.synchronize()
        started=time.perf_counter()
        for _ in range(80):iteration()
        if device=="cuda":torch.cuda.synchronize()
        result["timings"][device]=(time.perf_counter()-started)/80
        del model,samples
        if device=="cuda":torch.cuda.empty_cache()
    first,second=outputs["cpu"],outputs["cuda"]
    result["outputs"]={"logit_max_error":float((first[0]-second[0]).abs().max()),"value_max_error":float((first[1]-second[1]).abs().max()),
                       "argmax_differences":int((first[0].argmax(-1)!=second[0].argmax(-1)).sum())}
    result["observed_gradient_speed_ratio"]=result["timings"]["cpu"]/result["timings"]["cuda"]
    result["scope"]="real native observations, forward/backward timing only; synthetic benchmark loss; no optimizer step, saved weights or clear-rate claim"
    save_json(args.out/"diagnostics.json",result);print("GPU gradient probe",result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("initial","foundation","source","out"):parser.add_argument("--"+key,type=Path,required=True)
    main(parser.parse_args())
