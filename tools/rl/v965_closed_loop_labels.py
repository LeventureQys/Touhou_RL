"""Native first-action alternatives followed by the frozen policy, for training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from itertools import groupby
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,action_mask,load_policy,save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v912_normal_campaign import campaign_features,native_status
from touhou_rl.training_arena.logic import LogicEnv,sha256
from touhou_rl.training_arena.phase_risk import action_observations
from touhou_rl.v400.gym.protocol import parse_hazards_reply,parse_events_reply
from touhou_rl.v400.labels.state import state_from_reply


class ChildClient:
    def __init__(self,engine,handle):self.engine=engine;self.handle=handle
    def request(self,command,timeout=None):return self.engine.child(self.handle,command,timeout)


class ChildEnv:
    def __init__(self,parent,engine,handle):
        self.client=ChildClient(engine,handle);self.engine=engine;self.handle=handle
        self.frames=parent.frames
        if hasattr(parent,"phase_motion_tracker"):
            self.phase_motion_tracker=copy.deepcopy(parent.phase_motion_tracker)
    def disconnect(self):pass
    def state(self):return state_from_reply(self.client.request("STATE"))
    def hazards(self):return parse_hazards_reply(self.client.request("HAZARDS"))
    def step(self,mask,frames):
        reply=self.engine.child_step(self.handle,mask,frames)
        assert int(reply["advanced"])==frames
        state=self.state();self.frames=int(state["frame"])
        return state,reply


def observation(env,state,previous,recipe,cooldown):
    world=env.hazards();vector,physical=campaign_features(state,world,previous)
    extra,_=action_observations(env,state,world,physical,recipe,cooldown,previous,True)
    return np.r_[vector,extra].astype(np.float32)


def native_control(engine,template,inputs,expected,previous):
    handle=engine.spawn(template)
    try:
        for mask,items in groupby(inputs):engine.child_step(handle,int(mask),sum(1 for _ in items))
        state=state_from_reply(engine.child(handle,"STATE"))
        world=parse_hazards_reply(engine.child(handle,"HAZARDS"))
        vector,_=campaign_features(state,world,previous)
        assert np.allclose(vector,expected[:339],atol=1e-6,rtol=0),"recorded native control observation"
        return state
    finally:engine.child_quit(handle)


def rollout(parent,engine,template,model,recipe,previous,cooldown,horizon,candidate,hold,expected=None):
    handle=engine.spawn(template)
    try:
        env=ChildEnv(parent,engine,handle);state=env.state();initial=dict(state)
        hit=False;spent=0.;actions=[]
        for offset in range(0,horizon,2):
            vector=observation(env,state,previous,recipe,cooldown)
            with torch.inference_mode():action=int(model(torch.from_numpy(vector))[0].argmax())
            if expected is not None:
                assert np.allclose(vector,expected["features"][offset//2],atol=1e-6,rtol=0),(offset,"closed-loop observation")
                assert action==int(expected["action"][offset//2]),(offset,"closed-loop action")
            if candidate is not None and offset<hold:action=int(candidate)*4+action%4
            before=state;state,reply=env.step(action_mask(action),2)
            events=parse_events_reply(env.client.request("EVENTS"))
            hit=hit or (before["player_state"]==0 and (events.player_hit or state["player_state"]==2))
            spent+=max(0,before["bombs_remaining"]-state["bombs_remaining"])
            cooldown=max(0,cooldown-2)
            if action%2 and before["bombs_remaining"]>0:cooldown=32
            previous=action;actions.append(action)
            if reply.get("exit")=="1":break
        deaths=max(0,state["deaths"]-initial["deaths"])
        return {"candidate":candidate,"final_state":state,"actions":actions,"hit":bool(hit),"deaths":deaths,
                "bombs_spent":spent,"danger":4*deaths+float(hit)+.05*spent}
    finally:engine.child_quit(handle)


def probe(job):
    binary,game,source,checkpoint,out,limit,horizon,hold,ordinary,allow_sample=job
    source=Path(source);out=Path(out)
    row=json.loads((source/"episode.json").read_text())
    assert sha256(source/"trajectory.npz")==row["trajectory_sha256"]
    assert sha256(checkpoint)==row["checkpoint_sha256"]
    assert row["mode"]=="student" or (allow_sample and row["mode"]=="sample")
    torch.set_num_threads(1);model=load_policy(checkpoint)
    assert model.uses_custom_lasers and model.motion_delay_frames==1
    recipe=Recipe(**row["recipe"])
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:
        x,actions,masks,frames,stages=[data[key].copy() for key in ("features","action","mask","frame","stage")]
    warm=row.get("warm_prefix")
    prefix=np.load(Path(warm["folder"])/"prefix.npy",allow_pickle=False) if warm else np.empty(0,np.int64)
    starts=np.r_[len(prefix),frames[:-1]]
    timeline=np.r_[prefix,np.repeat(masks,frames-starts)].astype(np.int64)
    assert len(timeline)==row["frames"]
    hit_starts=np.flatnonzero((x[:,10]>.5)&np.r_[True,x[:-1,10]<=.5])
    selected=[];ordinary_rows=set();rng=np.random.default_rng(965000+row["seed"])
    for stage in (4,5,7):
        candidates=[]
        for hit in hit_starts[stages[hit_starts]==stage]:
            for offset in (16,8,4):
                i=int(hit-offset)
                end=i+horizon//2
                if i>=2 and end<len(x) and stages[i]==stage==stages[end] and x[i,8]>.5 and i not in candidates:
                    candidates.append(i)
        selected.extend(candidates[:limit])
        safe=np.flatnonzero((stages==stage)&(x[:,8]>.5))
        safe=safe[(safe>=2)&(safe+horizon//2<len(x))]
        safe=safe[stages[np.minimum(safe+horizon//2,len(x)-1)]==stage]
        if len(hit_starts):
            safe=safe[np.min(np.abs(safe[:,None]-hit_starts[None]),axis=1)>40]
        count=min(ordinary,len(safe))
        chosen=rng.choice(safe,count,replace=False).tolist() if count else []
        selected.extend(chosen);ordinary_rows.update(chosen)
    selected=sorted(set(selected));labels=[]
    with LogicEnv(binary,game,out) as env:
        env.reset(row["seed"]);assert env.reset_reply["hash"]==row["reset_hash"]
        engine=AttachedBranches(env)
        for i in selected:
            origin=int(starts[i]);prime=origin-2
            if prime>env.frames:env.sequence(timeline[env.frames:prime])
            if prime<env.frames:
                # Adjacent sampled rows share a current frame; retain the actual tracker.
                if origin!=env.frames:raise RuntimeError("selected counterfactual windows overlap")
            observation(env,env.state(),int(actions[i-2]),recipe,int(round(x[i-1,393]*32)))
            if env.frames<origin:env.sequence(timeline[env.frames:origin])
            state=env.state();previous=int(actions[i-1]);cooldown=int(round(x[i,393]*32))
            vector=observation(env,state,previous,recipe,cooldown)
            assert np.allclose(vector,x[i],atol=1e-6,rtol=0),(row["seed"],i,"parent feature identity")
            status=native_status(env)
            assert status["setup"]==0 and status["supervisor"]==2
            parent_hash=engine.hash();template=engine.park()
            actual=native_control(engine,template,timeline[origin:origin+horizon],x[i+horizon//2],int(actions[i+horizon//2-1]))
            expected={"features":x[i:i+horizon//2],"action":actions[i:i+horizon//2]} if row["mode"]=="student" else None
            baseline=rollout(env,engine,template,model,recipe,previous,cooldown,horizon,None,hold,
                             expected)
            if expected is not None:
                assert actual==baseline["final_state"],(row["seed"],i,"native versus neural control")
            alternatives=[rollout(env,engine,template,model,recipe,previous,cooldown,horizon,candidate,hold) for candidate in range(18)]
            if hold==2:
                assert alternatives[baseline["actions"][0]//4]["final_state"]==baseline["final_state"]
            assert engine.hash()==parent_hash and env.state()==state
            entry={"row":i,"frame":origin,"stage":int(stages[i]),"features":vector.tolist(),"previous":previous,
                   "cooldown":cooldown,"baseline":baseline,"alternatives":alternatives,
                   "recorded_control_observation_equal":True,"greedy_continuation_equals_recorded":expected is not None,
                   "selection":"ordinary" if i in ordinary_rows else "pre_hit","parent_unchanged":True}
            labels.append(entry);save_json(out/"partial.json",{"source":str(source),"seed":row["seed"],"states":labels})
            print("closed-loop labels",row["seed"],i,"baseline",baseline["danger"],"best",min(item["danger"] for item in alternatives),flush=True)
        if env.frames<len(timeline):env.sequence(timeline[env.frames:])
        final=env.state()
        assert {k:v for k,v in final.items() if k!="stage_generation"}=={k:v for k,v in row["final_state"].items() if k!="stage_generation"}
        audio=env.audio
    result={"source":str(source),"seed":row["seed"],"source_trajectory_sha256":row["trajectory_sha256"],
            "checkpoint_sha256":sha256(checkpoint),"source_mode":row["mode"],"horizon":horizon,"first_action_hold":hold,"states":labels,
            "final_parent_physics_equal":True,"audio":audio,
            "mixed_states":sum(min(v["danger"] for v in item["alternatives"])<max(v["danger"] for v in item["alternatives"]) for item in labels),
            "improvable_baseline":sum(min(v["danger"] for v in item["alternatives"])<item["baseline"]["danger"] for item in labels)}
    save_json(out/"labels.json",result)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    verification=json.loads((args.verification/"verification.json").read_text())
    assert verification["observer_binary_sha256"]==sha256(args.binary) and verification["mismatches"]==0
    plan={"binary_sha256":sha256(args.binary),"checkpoint_sha256":sha256(args.checkpoint),"sources":[str(s) for s in args.sources],
          "horizon":args.horizon,"hold":args.hold,"per_stage_limit":args.limit,"ordinary_per_stage":args.ordinary,
          "purpose":"native counterfactual training labels; never final acceptance",
          "control":"recorded suffix physical observation verified; greedy sources also reproduce every neural action and complete observation; sampled sources use explicit counterfactual greedy continuation"}
    save_json(args.out/"plan.json",plan)
    jobs=[(str(args.binary),str(args.game),str(source),str(args.checkpoint),str(args.out/f"source-{i}"),args.limit,args.horizon,args.hold,args.ordinary,args.allow_sampled_source) for i,source in enumerate(args.sources)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(probe,jobs))
    result={"plan":plan,"reports":rows,"states":sum(len(row["states"]) for row in rows),
            "mixed_states":sum(row["mixed_states"] for row in rows),"improvable_baseline":sum(row["improvable_baseline"] for row in rows)}
    save_json(args.out/"results.json",result)
    print("counterfactual training data",result["states"],result["mixed_states"],result["improvable_baseline"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","checkpoint","verification","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    parser.add_argument("--limit",type=int,default=2)
    parser.add_argument("--horizon",type=int,default=64)
    parser.add_argument("--hold",type=int,default=2)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--ordinary",type=int,default=0)
    parser.add_argument("--allow-sampled-source",action="store_true")
    main(parser.parse_args())
