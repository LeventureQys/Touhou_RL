"""Measure actor saturation and actual online observation costs on native states."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,load_policy,save_json
from tools.rl.v912_normal_campaign import campaign_features
from touhou_rl.training_arena.logic import LogicEnv,sha256
from touhou_rl.training_arena.phase_risk import action_observations


def elapsed(function,count):
    start=time.perf_counter()
    for _ in range(count):function()
    return (time.perf_counter()-start)/count


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    row=json.loads((args.source/"episode.json").read_text())
    assert sha256(args.source/"trajectory.npz")==row["trajectory_sha256"]
    with np.load(args.source/"trajectory.npz",allow_pickle=False) as data:
        x,actions,masks,frames=[data[key].copy() for key in ("features","action","mask","frame")]
    torch.set_num_threads(1);rng=np.random.default_rng(976)
    chosen=rng.choice(len(x),min(4096,len(x)),replace=False)
    samples=torch.from_numpy(x[chosen]).float();normalized=samples.clone();normalized[:,7]*=.01
    diagnostics=[]
    for checkpoint in args.checkpoints:
        model=load_policy(checkpoint)
        with torch.no_grad():
            entry={"checkpoint":str(checkpoint),"sha256":sha256(checkpoint)}
            for name,width in (("context",339),("critic",394)):
                module=getattr(model,name,None)
                if module is None:continue
                linear=getattr(module,"0")
                raw=F.linear(samples[:,:width],linear.weight,linear.bias).tanh()
                scaled=F.linear(normalized[:,:width],linear.weight,linear.bias).tanh()
                entry[name]={"actual_saturated_over_095":float((raw.abs()>.95).float().mean()),
                             "hypothetical_score_scaled_saturation":float((scaled.abs()>.95).float().mean()),
                             "actual_mean_tanh_derivative":float((1-raw.square()).mean()),
                             "hypothetical_scaled_mean_derivative":float((1-scaled.square()).mean())}
            small=samples[:256]
            for sample in small[:8]:model(sample)
            start=time.perf_counter()
            for _ in range(4):
                for sample in small:model(sample)
            entry["single_neural_seconds"]=(time.perf_counter()-start)/(4*len(small))
            entry["batch_neural_seconds_per_state"]=elapsed(lambda:model(small),20)/len(small)
            diagnostics.append(entry)
    i=int(np.argmax(x[:,13]));origin=int(frames[i-1]) if i else int(row.get("warm_prefix",{}).get("frames",0))
    warm=row.get("warm_prefix")
    prefix=np.load(Path(warm["folder"])/"prefix.npy",allow_pickle=False) if warm else np.empty(0,np.int64)
    starts=np.r_[len(prefix),frames[:-1]];timeline=np.r_[prefix,np.repeat(masks,frames-starts)].astype(np.int64)
    recipe=Recipe(**row["recipe"])
    with LogicEnv(args.binary,args.game,args.out/"native") as env:
        env.reset(row["seed"]);env.sequence(timeline[:origin-2])
        prior=env.state();world=env.hazards();vector,physical=campaign_features(prior,world,int(actions[i-2]))
        action_observations(env,prior,world,physical,recipe,int(round(x[i-1,393]*32)),int(actions[i-2]),True)
        env.sequence(timeline[env.frames:origin]);state=env.state();world=env.hazards()
        previous=int(actions[i-1]);cooldown=int(round(x[i,393]*32))
        vector,physical=campaign_features(state,world,previous)
        extra,_=action_observations(env,state,world,physical,recipe,cooldown,previous,True)
        assert np.allclose(np.r_[vector,extra],x[i],atol=1e-6,rtol=0)
        before=env.client.request("HASH")
        timings={"hazards_ascii_and_objects_seconds":elapsed(env.hazards,100),
                 "base_features_seconds":elapsed(lambda:campaign_features(state,world,previous),100),
                 "risk_features_and_custom_query_seconds":elapsed(lambda:action_observations(env,state,world,physical,recipe,cooldown,previous,True),100)}
        assert env.client.request("HASH")==before
        timings.update(frame=origin,bullets=len(world.bullets),lasers=len(world.lasers),enemies=len(world.enemies),snapshot_unchanged=True,audio=env.audio)
    result={"source":str(args.source),"source_sha256":row["trajectory_sha256"],"network":diagnostics,"dense_native_state_timings":timings,
            "recorded_complete_online_seconds_per_decision":row["seconds"]/row["decisions"],
            "score_feature_quantiles":np.quantile(samples[:,7].numpy(),[0,.25,.5,.75,1]).tolist(),
            "scope":"read-only measurements on a real recorded training state; hypothetical normalization is not a trained performance result"}
    save_json(args.out/"diagnostics.json",result)
    print("learning diagnostics",[(v["checkpoint"],v.get("context"),v["single_neural_seconds"]) for v in diagnostics],flush=True)
    print("native observation timing",timings,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","source","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    main(parser.parse_args())
