"""Batched neural campaigns with persistent, read-only native observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,action_mask,load_policy,save_json
from tools.rl.v912_normal_campaign import STAGE_NAMES,cleared,summary
from touhou_rl.training_arena.fast_logic import FastLogicEnv
from touhou_rl.training_arena.logic import sha256


KEYS=("features","action","teacher","log_prob","value","reward","mask","frame","stage","stochastic",
      "native_deaths_delta","native_bombs_spent","native_stage_change")


def initialize(job):
    binary,game,folder,seed,recipe,cap,rng_seed,env_class,*options=job
    prefix_folder=Path(options[0]) if options and options[0] else None
    env=env_class(binary,game,folder)
    try:
        reset=env.reset(seed);state,vector,_=env.observe(2,0,recipe)
        status=env.status()
        assert status["cleared"]==status["practice"]==status["retries"]==0 and state["stage"]==0
        cooldown=0;visited=[0];events=[{"frame":0,"state":dict(state),"native":dict(status),"event":"start"}]
        prefix=None
        if prefix_folder is not None:
            meta=json.loads((prefix_folder/"metadata.json").read_text())
            assert meta["seed"]==seed and meta["binary_sha256"]==sha256(binary)
            assert meta["reset_state"]==reset and meta["reset_hash"]==env.reset_reply["hash"]
            assert sha256(prefix_folder/"prefix.npy")==meta["prefix_sha256"]
            assert sha256(prefix_folder/"expected_observation.npy")==meta["observation_sha256"]
            source=Path(meta["source"])/"episode.json"
            assert sha256(source)==meta["source_record_sha256"]
            record=json.loads(source.read_text())
            inputs=np.load(prefix_folder/"prefix.npy",allow_pickle=False)
            prime=meta.get("prime_tail")
            if prime:
                assert len(inputs)>2 and np.all(inputs[-2:]==prime["mask"])
                assert action_mask(prime["action"])==prime["mask"]
                state,info=env.sequence(inputs[:-2])
                env.observe(prime["previous"],prime["cooldown"],recipe)
                state,_,_,tail_info,_=env.fast_step(prime["action"],prime["mask"],prime["cooldown"],recipe,2)
                assert not tail_info["terminated"]
            else:
                state,info=env.sequence(inputs)
            assert not info["terminated"] and env.frames==meta["frames"] and env.frames<cap
            cooldown=meta["cooldown"]
            state,vector,_=env.observe(meta["previous"],cooldown,recipe)
            status=env.status()
            assert state==meta["state"] and status==meta["native"]
            expected=np.load(prefix_folder/"expected_observation.npy",allow_pickle=False)
            reference_vector=vector
            if len(vector)!=len(expected):
                assert getattr(env,'reference_observation_size',None)==len(expected)==522
                assert env.encoder_label in ('native522-v1+horizon32-risk54-v1','native522-v1+4B5-ps0-6B-mobile-bomb0-horizon32-risk54-v1') and len(vector)==576
                reference_vector=vector[:522]
            assert np.array_equal(reference_vector,expected)
            events=[event for event in record["events"] if event["frame"]<=env.frames]
            visited=[0]+[event["state"]["stage"] for event in events if event["event"]=="stage_enter"]
            assert visited==[0,1,2,4,5,7] and state["stage"]==7
            events.append({"frame":env.frames,"state":dict(state),"native":dict(status),"event":"verified_native_prefix"})
            prefix={"folder":str(prefix_folder),"metadata_sha256":sha256(prefix_folder/"metadata.json"),
                    "frames":env.frames,"source_decisions":meta["source_decisions"],"sequence_seconds":info["seconds"]}
        generator=torch.Generator().manual_seed(rng_seed)
        n=(cap-env.frames+1)//2
        arrays={key:np.empty((n,env.observation_size) if key=="features" else n,dtype=np.float32 if key in ("features","log_prob","value","reward","native_deaths_delta","native_bombs_spent") else np.int64) for key in KEYS}
        return dict(env=env,folder=Path(folder),seed=seed,state=state,vector=vector,status=status,reset=reset,
                    reset_hash=env.reset_reply["hash"],cooldown=cooldown,visited=visited,count=0,arrays=arrays,events=events,
                    warm_prefix=prefix,start_stage=int(state["stage"]),
                    generator=generator,rng_seed=rng_seed,started=time.perf_counter())
    except BaseException:
        env.close();raise


def finish(slot,end,checkpoint,recipe,mode,temperature):
    env=slot["env"];state=slot["state"];status=slot["status"];visited=slot["visited"]
    if cleared(status,visited):end="normal_clear"
    n=slot["count"];arrays={key:value[:n] for key,value in slot["arrays"].items()}
    bonus=100. if end=="normal_clear" else -8. if end!="frame_cap" else 0.
    arrays["reward"][-1]+=bonus
    env.close()
    folder=slot["folder"]
    np.savez_compressed(folder/"trajectory.npz",**arrays)
    result={"seed":slot["seed"],"mode":mode,"end":end,"normal_cleared":end=="normal_clear","cleared":end=="normal_clear",
            "visited_stages":visited,"visited_stage_names":[STAGE_NAMES[s] for s in visited],"frames":env.frames,"decisions":n,
            "deaths":float(state["deaths"]),"lives":state["lives_remaining"],"bombs":state["bombs_remaining"],
            "return":float(arrays["reward"].sum()),"final_state":state,"final_native_status":status,"events":slot["events"],
            "reset_state":slot["reset"],"reset_hash":slot["reset_hash"],"reset_attempts":env.reset_attempts,"audio":env.audio,
            "checkpoint_sha256":sha256(checkpoint),"recipe":asdict(recipe),"start_stage":slot.get("start_stage",0),"observation_features":env.observation_size,
            "decision_frames":2,"custom_lasers_observation":True,"motion_delay_compensation":1,
            "sampling_temperature":temperature,"sample_from_stage":slot.get("sample_from_stage",3),"sampling_rng_seed":slot["rng_seed"],
            "sampling_algorithm":"torch.multinomial with per-episode CPU generator; no draws on deterministic states",
            "stochastic_decisions":int(arrays["stochastic"].sum()),"bootstrap":slot.get("bootstrap",0.),"warm_prefix":slot.get("warm_prefix"),
            "forced_first_action":slot.get("forced_first_action"),
            "forced_action_steps":slot.get("forced_action_steps",0),
            "teacher_fork":slot.get("teacher_fork"),
            "reward_version":"native_progress_death_resource_plus_terminal_v2","action_source":"full-outcome native action probe" if slot.get("forced_first_action") is not None else slot.get('actor_kind','neural policy'),
            "log_prob_semantics":"actual sampling log probability on stochastic rows; zero placeholder on deterministic or forced rows; teacher interventions are not on-policy samples","observation_encoder":env.encoder_label,
            "trajectory_sha256":sha256(folder/"trajectory.npz"),"seconds":time.perf_counter()-slot["started"]}
    save_json(folder/"episode.json",result)
    print("fast campaign end",slot["seed"],end,"frames",env.frames,"deaths",state["deaths"],flush=True)
    return result


def batch_campaigns(binary,game,out,seeds,checkpoint,recipe,mode="student",temperature=.1,cap=180000,rng_offset=0,env_class=FastLogicEnv,sample_from_stage=3,warm_prefixes=None,first_actions=None,forced_steps=1,prepared_teacher_slots=None,inference_threads=1):
    if sample_from_stage not in (3,7):raise ValueError("sampling starts at the late campaign or 6B")
    if inference_threads not in (1,2,4):raise ValueError('explicitly benchmarked inference thread counts only')
    torch.set_num_threads(inference_threads);model=load_policy(checkpoint)
    assert int(model.input_features)==env_class.observation_size and bool(model.uses_custom_lasers) and int(model.motion_delay_frames)==1
    jobs=[(binary,game,Path(out)/f"campaign-{seed}",seed,recipe,cap,91200+seed+rng_offset,env_class) for seed in seeds]
    if warm_prefixes is not None:
        assert mode in ("student","branch_probe") and int(getattr(model,"residual_stage",-1))==7
        references={}
        for seed in seeds:
            folder,reference=warm_prefixes[seed];identity=sha256(reference)
            assert model.prefix_policy_sha256==identity
            if identity not in references:
                frozen=load_policy(reference).state_dict();actual=model.base.state_dict()
                assert frozen.keys()==actual.keys() and all(torch.equal(value,actual[key]) for key,value in frozen.items())
                references[identity]=True
            meta=json.loads((Path(folder)/"metadata.json").read_text())
            if meta.get("teacher_intervention_history"):
                # A teacher may branch from a real earlier intervention's
                # continuation. This is explicitly off-policy teacher data;
                # it must never enter ordinary cached student evaluation.
                assert mode=="branch_probe"
                assert meta["reference_checkpoint_sha256"]==identity
                source_row=json.loads((Path(meta["source"])/"episode.json").read_text())
                assert source_row["mode"]=="branch_probe" and source_row["forced_action_steps"]>0
                assert meta["checkpoint_sha256"]==source_row["checkpoint_sha256"]
            else:
                assert meta["checkpoint_sha256"]==identity
        jobs=[job+(warm_prefixes[job[3]][0],) for job in jobs]
    if first_actions is not None:
        assert mode=="branch_probe" and warm_prefixes is not None
        assert all(seed in first_actions and 0<=first_actions[seed]<72 for seed in seeds)
        assert isinstance(forced_steps,int) and 1<=forced_steps<=16
    slots=[];rows=[]
    try:
        # Retain handles even when another reset fails, so all engines close.
        if prepared_teacher_slots is not None:
            from touhou_rl.training_arena.fork_logic import ForkPhaseEnv
            assert mode=="branch_probe" and warm_prefixes is None and first_actions is None
            slots=list(prepared_teacher_slots)
            assert len(slots)==len(seeds) and [slot['seed'] for slot in slots]==list(seeds)
            for slot in slots:
                assert isinstance(slot['env'],ForkPhaseEnv) and slot.get('teacher_fork')
                assert slot['env'].binary.resolve()==Path(binary).resolve()
                assert slot['state']['stage']==7 and slot['count']==0 and slot['warm_prefix']
                assert 0<=slot.get('forced_action_steps',0)<=16
                assert slot.get('forced_first_action') is None or 0<=slot['forced_first_action']<72
        else:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures=[pool.submit(initialize,job) for job in jobs]
                failures=[]
                for future in futures:
                    try:
                        slot=future.result();slot["sample_from_stage"]=sample_from_stage
                        slot["forced_first_action"]=first_actions[slot["seed"]] if first_actions is not None else None
                        slot["forced_action_steps"]=forced_steps if first_actions is not None else 0
                        slots.append(slot)
                    except BaseException as error:failures.append(error)
                if failures:raise failures[0]
        for slot in slots:slot['actor_kind']=getattr(model,'actor_kind','neural policy')
        active=list(slots)
        while active:
            remaining=[]
            for slot in active:
                env,state,status=slot["env"],slot["state"],slot["status"]
                prefix_count=slot["warm_prefix"]["source_decisions"] if slot.get("warm_prefix") else 0
                if not (slot["count"]+prefix_count)%32 or int(state["stage"])!=slot["visited"][-1]:
                    if status["stage"]!=slot["visited"][-1]:
                        slot["visited"].append(status["stage"])
                        slot["events"].append({"frame":env.frames,"event":"stage_enter","state":dict(state),"native":dict(status)})
                        save_json(slot["folder"]/"progress.json",{"seed":slot["seed"],"visited":slot["visited"],"frame":env.frames})
                    if status["supervisor"]==9 or status["retry_menu"]:
                        rows.append(finish(slot,"normal_clear" if cleared(status,slot["visited"]) else "game_over" if status["retry_menu"] else "ending_without_verified_clear",checkpoint,recipe,mode,temperature));continue
                if env.frames>=cap:
                    with torch.inference_mode():slot["bootstrap"]=float(model(torch.from_numpy(slot["vector"]))[1])
                    np.save(slot["folder"]/"bootstrap_observation.npy",slot["vector"])
                    rows.append(finish(slot,"frame_cap",checkpoint,recipe,mode,temperature));continue
                remaining.append(slot)
            active=remaining
            if not active:break
            vectors=torch.from_numpy(np.stack([s["vector"] for s in active]))
            with torch.inference_mode():
                logits,values=model(vectors)
                # Single-row evaluation resolves batch GEMM rounding near ties.
                top=logits.topk(2,dim=-1).values
                for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[i],values[i]=model(vectors[i])
                sample_logits=logits/temperature;probabilities=sample_logits.softmax(-1);logps=sample_logits.log_softmax(-1)
                actions=logits.argmax(-1).tolist()
                stochastic=[]
                for i,slot in enumerate(active):
                    sampled=mode=="sample" and slot["state"]["stage"]>=sample_from_stage and slot["state"]["player_state"]==0
                    stochastic.append(sampled)
                    if sampled:actions[i]=int(torch.multinomial(probabilities[i],1,generator=slot["generator"]))
                    if slot["count"]<slot.get("forced_action_steps",0) and slot.get("forced_first_action") is not None:actions[i]=slot["forced_first_action"]
            tickets=[]
            for slot,action in zip(active,actions):
                env=slot["env"]
                tickets.append(env.submit_fast_step(action,action_mask(action),slot["cooldown"],recipe,min(2,cap-env.frames)))
            remaining=[]
            for i,(slot,action,ticket) in enumerate(zip(active,actions,tickets)):
                env=slot["env"];before=slot["state"];vector=slot["vector"]
                state,following,cooldown,info,status=env.receive_fast_step(ticket)
                died=max(0,state["deaths"]-before["deaths"]);spent=max(0,before["bombs_remaining"]-state["bombs_remaining"])
                changed=int(state["stage"]!=before["stage"])
                risk=vector[339:393].reshape(18,3);utility=risk[:,0]*16-recipe.aim*risk[:,1]*448-.12*risk[:,2]
                candidate=int(utility.argmax());dangerous=risk[candidate,0]<(recipe.bomb_margin-recipe.margin)/16
                bomb=int(slot["cooldown"]==0 and before["bombs_remaining"]>0 and (before["player_state"]==2 or before["player_state"]==0 and dangerous))
                label=candidate*4+int((before["frame"]//4+1)%24!=0)*2+bomb
                reward=.00001*info["advanced"]-3*died-.03*spent+10*changed
                data=(vector,action,label,float(logps[i,action]) if stochastic[i] else 0.,float(values[i]),reward,action_mask(action),env.frames,int(before["stage"]),stochastic[i],died,spent,changed)
                at=slot["count"]
                for key,value in zip(KEYS,data):slot["arrays"][key][at]=value
                slot.update(count=at+1,state=state,vector=following,cooldown=cooldown,status=status)
                if info["terminated"]:
                    rows.append(finish(slot,"normal_clear" if cleared(status,slot["visited"]) else "game_over" if status["retry_menu"] else "engine_exit",checkpoint,recipe,mode,temperature))
                else:remaining.append(slot)
            active=remaining
        if prepared_teacher_slots is not None:
            # Fork siblings deliberately share one game seed. Their completion
            # order can differ; preserve the caller's actual child identity.
            order={slot['teacher_fork']['child_pid']:i for i,slot in enumerate(slots)}
            return sorted(rows,key=lambda r:order[r['teacher_fork']['child_pid']])
        return sorted(rows,key=lambda r:seeds.index(r["seed"]))
    finally:
        for slot in slots:
            if slot["env"].client is not None:slot["env"].close()


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    env_class=FastLogicEnv
    if args.backend=="phase522":
        from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
        env_class=PhaseLogicEnv
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    plan={"binary":str(args.binary),"binary_sha256":sha256(args.binary),"checkpoint":str(args.checkpoint),"checkpoint_sha256":sha256(args.checkpoint),
          "seeds":args.seeds,"purpose":args.purpose,"mode":args.mode,"temperature":args.temperature,"cap":args.cap,"batch":args.batch,
          "observation_version":env_class.encoder_label,"source_sha256":sha256(__file__),"recipe":asdict(recipe),"natural_start":True,"continues":False,"sample_from_stage":args.sample_from_stage}
    save_json(args.out/"plan.json",plan);rows=[];started=time.perf_counter()
    for index in range(0,len(args.seeds),args.batch):
        rows.extend(batch_campaigns(args.binary,args.game,args.out,args.seeds[index:index+args.batch],args.checkpoint,recipe,args.mode,args.temperature,args.cap,args.rng_offset,env_class=env_class,sample_from_stage=args.sample_from_stage))
        save_json(args.out/"progress.json",{"summary":summary(rows),"seconds":time.perf_counter()-started})
    save_json(args.out/"results.json",{"plan":plan,"episodes":rows,"summary":summary(rows),"seconds":time.perf_counter()-started})
    print("fast campaign panel",summary(rows),"seconds",time.perf_counter()-started,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","checkpoint","out"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--mode",choices=("student","sample"),default="student")
    parser.add_argument("--backend",choices=("native394","phase522"),default="native394")
    parser.add_argument("--purpose",choices=("development","training","parity"),required=True)
    parser.add_argument("--temperature",type=float,default=.1)
    parser.add_argument("--sample-from-stage",type=int,choices=(3,7),default=3)
    parser.add_argument("--rng-offset",type=int,default=0)
    parser.add_argument("--cap",type=int,default=180000)
    main(parser.parse_args())
