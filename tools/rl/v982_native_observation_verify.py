"""Compare native observations against recorded Python observations and states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,load_policy,save_json
from tools.rl.v912_normal_campaign import campaign_features
from tools.rl.v915_normal_risk import action_observations as ordinary_observation
from touhou_rl.training_arena.phase_risk import action_observations as phase_observation
from touhou_rl.training_arena.fast_logic import FastLogicEnv
from touhou_rl.training_arena.logic import sha256


def python_observation(env,state,previous,cooldown,recipe):
    world=env.hazards();vector,physical=campaign_features(state,world,previous)
    if int(state["stage"])>=3:
        extra,_=phase_observation(env,state,world,physical,recipe,cooldown,previous,True)
    else:extra,_=ordinary_observation(state,world,physical,recipe,cooldown)
    return np.r_[vector,extra]


def verify(job):
    binary,game,source,folder,stride,checkpoint,source_tolerance,allow_source_difference=job
    folder=Path(folder);source=Path(source)
    record=json.loads((source/"episode.json").read_text())
    assert sha256(source/"trajectory.npz")==record["trajectory_sha256"]
    assert record["warm_prefix"] is None
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:
        x,action,masks,frames=[data[key].copy() for key in ("features","action","mask","frame")]
    starts=np.r_[0,frames[:-1]];timeline=np.repeat(masks,frames-starts).astype(np.int64)
    hits=np.flatnonzero((x[:,10]>.5)&np.r_[True,x[:-1,10]<=.5])
    selected=set(range(0,len(x),stride))
    selected.update(int(i) for hit in hits for i in range(max(2,int(hit)-4),min(len(x),int(hit)+2)))
    recipe=Recipe(**record["recipe"]);max_error=np.zeros(394,np.float64);differences=[];samples=[];traces=[];source_error=0.;source_actions_differ=0
    torch.set_num_threads(1);model=load_policy(checkpoint)
    with FastLogicEnv(binary,game,folder/"native") as env:
        state=env.reset(record["seed"]);assert env.reset_reply["hash"]==record["reset_hash"]
        for i in sorted(selected):
            origin=int(starts[i]);prime=max(0,origin-2)
            if prime>env.frames:
                state,info=env.sequence(timeline[env.frames:prime]);traces.append(info["hashes"])
            if prime>=env.frames and i>=2:
                previous=int(action[i-2]);cooldown=int(round(x[i-1,393]*32))
                env.observe(previous,cooldown,recipe)
                python_observation(env,env.state(),previous,cooldown,recipe)
            if origin>env.frames:
                state,info=env.sequence(timeline[env.frames:origin]);traces.append(info["hashes"])
            previous=int(action[i-1]) if i else 2;cooldown=int(round(x[i,393]*32))
            state,native,reply=env.observe(previous,cooldown,recipe)
            reference=python_observation(env,state,previous,cooldown,recipe)
            source_error=max(source_error,float(np.abs(reference-x[i]).max()))
            if not allow_source_difference:
                assert np.allclose(reference,x[i],atol=source_tolerance,rtol=0),(record["seed"],i,"source replay observation",float(np.abs(reference-x[i]).max()))
            assert env.client.request("HASH").split("hash=")[1].split()[0]==reply["hash"]
            errors=np.abs(native-reference);max_error=np.maximum(max_error,errors)
            if errors.max()>1e-5:
                ids=np.flatnonzero(errors>1e-5)
                if len(differences)<16:differences.append({"row":i,"frame":origin,"indices":ids.tolist(),"native":native[ids].tolist(),"python":reference[ids].tolist()})
            with torch.inference_mode():
                first=int(model(torch.from_numpy(native))[0].argmax());second=int(model(torch.from_numpy(reference).float())[0].argmax())
            source_actions_differ+=first!=int(action[i])
            samples.append({"row":i,"max_error":float(errors.max()),"actions_equal":first==second})
        if env.frames<len(timeline):
            state,info=env.sequence(timeline[env.frames:]);traces.append(info["hashes"])
        final=env.state()
        assert {k:v for k,v in final.items() if k!="stage_generation"}=={k:v for k,v in record["final_state"].items() if k!="stage_generation"}
        audio=env.audio
    np.save(folder/"hashes.npy",np.concatenate(traces))
    result={"source":str(source),"seed":record["seed"],"frames":record["frames"],"observations":len(samples),
            "max_base_error":float(max_error[:339].max()),"max_risk_error":float(max_error[339:].max()),
            "max_error_by_feature":max_error.tolist(),"actions_differ":sum(not row["actions_equal"] for row in samples),
            "examples":differences,"final_physics_equal":True,"audio":audio,"samples":samples,"source_observation_tolerance":source_tolerance,
            "source_encoder_comparison":"differences reported; source inputs and final physics still verified" if allow_source_difference else "strict numerical reproduction",
            "source_observation_max_error":source_error,"source_greedy_actions_differ_in_samples":source_actions_differ}
    save_json(folder/"verification.json",result)
    print("native observation comparison",record["seed"],len(samples),result["max_base_error"],result["max_risk_error"],result["actions_differ"],flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    jobs=[(str(args.binary),str(args.game),str(source),str(args.out/f"case-{i}"),args.stride,str(args.checkpoint),args.source_observation_tolerance,args.allow_source_encoder_difference) for i,source in enumerate(args.sources)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(verify,jobs))
    save_json(args.out/"verification.json",{"binary_sha256":sha256(args.binary),"checkpoint_sha256":sha256(args.checkpoint),"cases":rows,
              "observations":sum(row["observations"] for row in rows),"scope":"numeric observation comparison; physics checked separately; no speedup or stability claim inferred"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","checkpoint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    parser.add_argument("--stride",type=int,default=256)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--source-observation-tolerance",type=float,default=1e-6,help="source observation check only; native-vs-Python errors are still reported without rounding")
    parser.add_argument("--allow-source-encoder-difference",action="store_true",help="compare a new encoder against Python on old-encoder input traces; preserve and report source differences instead of declaring equivalence")
    main(parser.parse_args())
