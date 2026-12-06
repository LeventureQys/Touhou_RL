"""Long-run candidate-conditioned PPO for stable native Normal clears."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,VELOCITY,save_json
from tools.rl.v912_normal_campaign import episode,summary
from tools.rl.v913_normal_training import rank
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import reserve_panel


class StablePolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    normalize_score: bool

    def __init__(self,foundation,normalize_score=False):
        super().__init__()
        self.input_features=394
        self.base=torch.jit.load(str(foundation),map_location="cpu").eval()
        self.uses_custom_lasers=bool(getattr(self.base,"uses_custom_lasers",False))
        self.motion_delay_frames=int(getattr(self.base,"motion_delay_frames",0))
        self.normalize_score=bool(normalize_score)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.context=nn.Sequential(nn.Linear(339,96),nn.Tanh())
        self.adjustment=nn.Sequential(nn.Linear(103,64),nn.Tanh(),nn.Linear(64,3))
        self.critic=nn.Sequential(nn.Linear(394,128),nn.Tanh(),nn.Linear(128,1))
        self.register_buffer("directions",torch.from_numpy(np.column_stack((VELOCITY/4,np.array([0.]*9+[1.]*9))).astype(np.float32)))
        self.register_buffer("candidate_indices",torch.arange(18))
        nn.init.zeros_(self.adjustment[-1].weight)
        nn.init.zeros_(self.adjustment[-1].bias)
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    @torch.jit.export
    def learning_features(self,features):
        if self.normalize_score:
            result=features.clone()
            result[...,7]=result[...,7]*.01
            return result
        return features

    @torch.jit.export
    def estimate_value(self,features):
        return self.critic(self.learning_features(features)).squeeze(-1)

    def forward(self,features):
        original,_=self.base(features)
        candidates=features[...,339:393].unflatten(-1,(18,3))
        context=self.context(self.learning_features(features)[...,:339]).unsqueeze(-2)+torch.zeros_like(candidates[...,:1])
        directions=self.directions+torch.zeros_like(candidates)
        previous=(self.candidate_indices==(torch.round(features[...,12]*71).long()//4).unsqueeze(-1)).to(features.dtype)
        delta=3*torch.tanh(self.adjustment(torch.cat((context,candidates,directions,previous.unsqueeze(-1)),dim=-1)))
        active=features[...,163:168].sum(-1,keepdim=True)*features[...,8:9]
        delta=delta*active.unsqueeze(-1)
        logits=(original.unflatten(-1,(18,2,2))+delta[...,0].unsqueeze(-1).unsqueeze(-1)+delta[...,1:3].unsqueeze(-2)).flatten(-3)
        return logits,self.estimate_value(features)


def export(model,path):
    scripted=torch.jit.script(model.eval())
    with torch.no_grad():
        for shape in ((394,),(8,394)):
            x=torch.randn(shape)
            assert torch.allclose(model(x)[0],scripted(x)[0],atol=1e-5)
    scripted.save(str(path))


def native_rewards(row,data,bomb_cost=.002,hit_cost=0.):
    rewards=3*data["native_stage_change"].astype(np.float32)-data["native_deaths_delta"].astype(np.float32)-bomb_cost*data["native_bombs_spent"].astype(np.float32)
    if hit_cost:
        after_dying=np.r_[data["features"][1:,10]>.5,row["final_state"]["player_state"]==2]
        observed=(data["features"][:,8]>.5)&after_dying
        rewards-=hit_cost*observed.astype(np.float32)
    rewards[-1]+=30. if row["normal_cleared"] else 0. if row["end"]=="frame_cap" else -3.
    return rewards


def warm_critic(model,prefixes,updates):
    xs,ys=[] ,[]
    for meta in prefixes:
        source=Path(meta["source"])
        record=json.loads((source/"episode.json").read_text())
        assert sha256(source/"trajectory.npz")==meta["source_trajectory_sha256"]
        with np.load(source/"trajectory.npz",allow_pickle=False) as data:
            x=data["features"].copy().astype(np.float32)
            stages=data["stage"].copy()
        after_death=np.r_[x[1:,5]*4,record["final_state"]["deaths"]]
        after_bomb=np.r_[x[1:,3]*8,record["final_state"]["bombs_remaining"]]
        after_stage=np.r_[stages[1:],record["final_state"]["stage"]]
        reward=3*(after_stage!=stages)-np.maximum(0,after_death-x[:,5]*4)-.002*np.maximum(0,x[:,3]*8-after_bomb)
        reward[-1]+=30. if record["normal_cleared"] else -3.
        future=0.
        returns=np.empty(len(x),np.float32)
        for i in range(len(x)-1,-1,-1):
            future=reward[i]+.99995*future
            returns[i]=future
        index=np.arange(meta["source_decisions"],len(x),8)
        xs.append(x[index]);ys.append(returns[index])
    x,y=torch.from_numpy(np.concatenate(xs)),torch.from_numpy(np.concatenate(ys))
    optimizer=torch.optim.AdamW(model.critic.parameters(),lr=.001,weight_decay=.001)
    for _ in range(updates):
        index=torch.randint(len(x),(512,))
        loss=F.smooth_l1_loss(model.estimate_value(x[index]),y[index])
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    return {"native_baseline_rows":len(x),"updates":updates,"last_value_loss":float(loss.detach())}


def warm_current_critic(model,source,rounds,updates,bomb_cost,hit_cost):
    xs=[];ys=[];provenance=[]
    for number in rounds:
        folders=sorted(source.glob(f"sample-{number}-*"))
        for folder in folders:
            row=json.loads((folder/"episode.json").read_text())
            assert row["mode"]=="sample" and row["end"]!="frame_cap"
            assert sha256(folder/"trajectory.npz")==row["trajectory_sha256"]
            with np.load(folder/"trajectory.npz",allow_pickle=False) as data:
                part={key:data[key].copy() for key in ("features","native_stage_change","native_deaths_delta","native_bombs_spent")}
            reward=native_rewards(row,part,bomb_cost,hit_cost)
            future=0.;returns=np.empty(len(reward),np.float32)
            for i in range(len(reward)-1,-1,-1):future=reward[i]+.99995*future;returns[i]=future
            xs.append(part["features"][::8].astype(np.float32));ys.append(returns[::8])
            provenance.append({"path":str(folder/"episode.json"),"sha256":sha256(folder/"episode.json"),
                               "trajectory_sha256":row["trajectory_sha256"],"seed":row["seed"]})
    assert xs
    x=torch.from_numpy(np.concatenate(xs));y=torch.from_numpy(np.concatenate(ys))
    optimizer=torch.optim.AdamW(model.critic.parameters(),lr=.001,weight_decay=.001)
    for _ in range(updates):
        index=torch.randint(len(x),(512,));loss=F.smooth_l1_loss(model.estimate_value(x[index]),y[index])
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    return {"current_native_training_sources":provenance,"rows":len(x),"updates":updates,"last_value_loss":float(loss.detach())}


def update(model,optimizer,folders,temperature,bomb_cost=.002,hit_cost=0.,gae_lambda=.998,anchor_policy=None,reward_objective="native_shaped"):
    if not 0<gae_lambda<=1:raise ValueError("GAE lambda must be in (0,1]")
    if reward_objective not in ("native_shaped","full_clear_probability"):raise ValueError("unsupported reward objective")
    if reward_objective=="full_clear_probability":
        assert bool(getattr(model,"probability_value",False)) and gae_lambda==1.
    parts,advantages,returns=[] ,[],[]
    for folder in folders:
        row=json.loads((folder/"episode.json").read_text())
        assert row["mode"]=="sample" and row["sample_from_stage"]==3 and row["sampling_temperature"]==temperature
        assert sha256(folder/"trajectory.npz")==row["trajectory_sha256"]
        with np.load(folder/"trajectory.npz",allow_pickle=False) as data:
            part={key:data[key].copy() for key in ("features","action","log_prob","value","reward","stochastic","native_deaths_delta","native_bombs_spent","native_stage_change")}
        assert np.isclose(part["reward"].sum(),row["return"])
        if reward_objective=="full_clear_probability":
            assert row["end"]!="frame_cap" and row["bootstrap"]==0.
            from tools.rl.v912_normal_campaign import cleared
            assert row["normal_cleared"]==cleared(row["final_native_status"],row["visited_stages"])
            with torch.no_grad():
                device=next(model.parameters()).device
                values=torch.cat([model.estimate_value(torch.from_numpy(chunk).float().to(device)).cpu() for chunk in np.array_split(part["features"],max(1,len(part["features"])//1024))]).numpy()
            assert np.all((values>=0)&(values<=1))
            part["value"]=values.astype(np.float32)
            adv=np.full(len(values),float(row["normal_cleared"]),np.float32)-part["value"]
        else:
            reward=native_rewards(row,part,bomb_cost,hit_cost)
            future=float(row["bootstrap"]) if row["end"]=="frame_cap" else 0.
            running=0.;adv=np.empty(len(reward),np.float32)
            for i in range(len(reward)-1,-1,-1):
                delta=reward[i]+.99995*future-part["value"][i]
                running=delta+.99995*gae_lambda*running
                adv[i]=running;future=part["value"][i]
        parts.append(part);advantages.append(adv);returns.append(adv+part["value"])
    device=next(model.parameters()).device
    batch={key:torch.from_numpy(np.concatenate([part[key] for part in parts])).to(device) for key in parts[0]}
    x,actions,old=batch["features"].float(),batch["action"].long(),batch["log_prob"].float()
    mask=batch["stochastic"].bool()
    adv=torch.from_numpy(np.concatenate(advantages)).to(device)
    adv=(adv-adv[mask].mean())/adv[mask].std().clamp_min(1e-6)
    targets=torch.from_numpy(np.concatenate(returns)).float().to(device)
    with torch.no_grad():
        reference=model.base if anchor_policy is None else anchor_policy
        prior=torch.cat([(reference(chunk)[0]/temperature).softmax(-1) for chunk in x.split(1024)])
    stats=[]
    for epoch in range(3):
        for cpu_index in torch.randperm(len(x)).split(512):
            index=cpu_index.to(device)
            logits,values=model(x[index]);distribution=Categorical(logits=logits/temperature)
            active=mask[index]
            if active.any():
                ratio=(distribution.log_prob(actions[index])[active]-old[index][active]).exp()
                policy=-torch.minimum(ratio*adv[index][active],ratio.clamp(.9,1.1)*adv[index][active]).mean()
                anchor=F.kl_div((logits[active]/temperature).log_softmax(-1),prior[index][active],reduction="batchmean")
                entropy=distribution.entropy()[active].mean()
            else:
                policy=logits.sum()*0;anchor=policy;entropy=policy
            value=F.smooth_l1_loss(values,targets[index])
            loss=policy+.5*value+.03*anchor-.001*entropy
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.5)
            optimizer.step()
            with torch.no_grad():
                log_ratio=distribution.log_prob(actions[index])[active]-old[index][active]
                old_kl=float((log_ratio.exp()-1-log_ratio).mean()) if active.any() else 0.
            stats.append((float(policy.detach()),float(value.detach()),float(anchor.detach()),old_kl))
        if float(np.mean(stats[-max(1,len(x)//512):],axis=0)[3])>.02:
            break
    means=np.mean(stats,axis=0)
    return {"native_decisions":len(x),"stochastic_on_policy_decisions":int(mask.sum()),"optimizer_steps":len(stats),
            "policy_loss":float(means[0]),"critic_loss":float(means[1]),"anchor_kl":float(means[2]),"old_policy_kl":float(means[3]),"temperature":temperature,"gae_lambda":gae_lambda,"optimization_device":str(device),
            "anchor_reference":"frozen base" if anchor_policy is None else "external frozen policy","reward_objective":reward_objective}


def evaluate(pool,args,label,seeds,recipe,checkpoint):
    jobs=[(str(args.binary),str(args.game),str(args.out/f"{label}-{seed}"),seed,str(checkpoint),"student",recipe,180000,0,2,True) for seed in seeds]
    return list(pool.map(episode,jobs))


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    for filename in ("v942_stable_normal_ppo.py","v912_normal_campaign.py"):
        shutil.copy2(Path(__file__).with_name(filename),args.out/filename)
    execution_sources={}
    for relative in ("touhou_rl/training_arena/logic.py","touhou_rl/training_arena/custom_lasers.py",
                     "touhou_rl/training_arena/phase_risk.py","touhou_rl/training_arena/stability.py"):
        source=ROOT/relative;target=args.out/"sources"/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        execution_sources[relative]=sha256(source)
    torch.set_num_threads(1);torch.manual_seed(942)
    cache=json.loads((args.prefix_cache/"manifest.json").read_text());prefixes=cache["prefixes"]
    protocol=json.loads(Path("configs/normal/stability_protocol.json").read_text())
    development=protocol["development_roots"]
    assert not set(cache["training_roots"]).intersection(development)
    model=StablePolicy(args.foundation,args.normalize_score)
    # Load observation implementations before POSIX worker forks, so this segment
    # cannot import a later on-disk edit midway through its development panel.
    if model.uses_custom_lasers:
        import touhou_rl.training_arena.custom_lasers
    if model.motion_delay_frames:
        import touhou_rl.training_arena.phase_risk
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    resumed=None;offset=0
    if args.resume_state:
        resumed=torch.load(args.resume_state,map_location="cpu",weights_only=True)
        parent=json.loads((args.resume_state.parent/"results.json").read_text())
        assert resumed["plan_sha256"]==sha256(args.resume_state.parent/"plan.json")
        assert parent["plan"]["foundation_sha256"]==sha256(args.foundation)
        assert parent["plan"]["binary_sha256"]==sha256(args.binary)
        assert parent["plan"].get("normalize_score",False)==args.normalize_score
        model.load_state_dict(resumed["model"]);offset=resumed["round"]
        critic={"resumed":str(args.resume_state),"sha256":sha256(args.resume_state)}
    elif args.critic_source:
        critic=warm_current_critic(model,args.critic_source,args.critic_source_rounds,args.critic_updates,args.bomb_cost,args.hit_cost)
    else:
        critic=warm_critic(model,prefixes,args.critic_updates)
    actor_parameters=list(model.context.parameters())+list(model.adjustment.parameters())
    optimizer=torch.optim.AdamW([{"params":actor_parameters,"lr":.00015},{"params":model.critic.parameters(),"lr":.0006}],weight_decay=.001)
    if resumed:
        optimizer.load_state_dict(resumed["optimizer"])
        torch.random.set_rng_state(resumed["rng"])
    plan={"foundation":str(args.foundation),"foundation_sha256":sha256(args.foundation),"binary_sha256":sha256(args.binary),
          "prefix_cache":str(args.prefix_cache),"prefix_manifest_sha256":sha256(args.prefix_cache/"manifest.json"),
          "training_roots":cache["training_roots"],"development":development,"protocol":protocol,
          "teacher_recipe":recipe.__dict__,"temperature":args.temperature,"rounds":args.rounds,"batch":args.batch,
          "gamma":.99995,"gae_lambda":.998,"sampling":"only ALIVE states of stages 4–6; greedy elsewhere",
          "training_reward":{"stage_change":3,"death":-1,"spent_bomb":-args.bomb_cost,"observed_hit_onset":-args.hit_cost,"full_clear":30,"failed_terminal":-3},
          "architecture":"shared action-conditioned bounded residual with risk and motion features; native-state critic",
          "prefix_scope":"old evaluation roots deliberately reclassified as optimization data; final panels remain unexposed",
          "critic_warm_start":critic}
    plan.update(round_offset=offset,uses_custom_lasers=model.uses_custom_lasers,motion_delay_frames=model.motion_delay_frames,
                execution_sources=execution_sources,
                normalize_score=args.normalize_score,normalization_scope="trainable context and critic only; frozen base receives original observations",
                acceptance_registry=str(args.acceptance_registry),source_sha256=sha256(Path(__file__)),
                campaign_source_sha256=sha256(Path(__file__).with_name("v912_normal_campaign.py")),
                sampling_rng="91200 + seed + absolute_round * 1000003; actual seed stored in each episode")
    save_json(args.out/"plan.json",plan)
    current=args.out/"initial.ts";export(model,current)
    rounds=[];qualified_streak=0;final_panels=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        best_rows=evaluate(pool,args,"initial-dev",development,recipe,current);best=current
        if resumed and rank(parent["development"])>rank(best_rows):
            best=Path(parent["selected"]);best_rows=parent["development"]
        print("stable baseline",summary(best_rows),flush=True)
        for number in range(offset+1,offset+args.rounds+1):
            chosen=[prefixes[((number-1)*args.batch+i)%len(prefixes)] for i in range(args.batch)]
            jobs=[];folders=[]
            for i,meta in enumerate(chosen):
                folder=args.out/f"sample-{number}-{meta['seed']}"
                folders.append(folder)
                jobs.append((str(args.binary),str(args.game),str(folder),meta["seed"],str(current),"sample",recipe,180000,0,2,True,args.temperature,3,meta["folder"],91200+meta["seed"]+number*1000003))
            collected=list(pool.map(episode,jobs))
            metrics=update(model,optimizer,folders,args.temperature,args.bomb_cost,args.hit_cost)
            current=args.out/f"policy-{number}.ts";export(model,current)
            torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"rng":torch.random.get_rng_state(),"round":number,
                        "plan_sha256":sha256(args.out/"plan.json")},args.out/f"optimizer-{number}.pt")
            record={"round":number,"collection":summary(collected),"update":metrics,"checkpoint":str(current),"checkpoint_sha256":sha256(current)}
            if number%args.dev_interval==0 or number==offset+args.rounds:
                rows=evaluate(pool,args,f"dev-{number}",development,recipe,current)
                record["development"]=summary(rows)
                if rank(rows)>rank(best_rows):best,best_rows=current,rows
                qualified_streak=qualified_streak+1 if all(row["normal_cleared"] for row in rows) else 0
                if qualified_streak>=2:
                    allocation=reserve_panel(args.acceptance_registry,current,sha256(current),sha256(args.binary))
                    trial=allocation["trial"];seeds=allocation["seeds"]
                    candidate=evaluate(pool,args,f"final-{trial}",seeds,recipe,current)
                    first=sum(row["normal_cleared"] for row in candidate[:32]);second=sum(row["normal_cleared"] for row in candidate[32:])
                    final={"trial":trial,"checkpoint":str(current),"sha256":sha256(current),"episodes":candidate,"batch_clears":[first,second],
                           "passed":first>=30 and second>=30 and first+second>=61}
                    final_panels.append(final);save_json(args.out/f"final-{trial}.json",final)
                    if final["passed"]:
                        best=current;best_rows=rows;record["stable_acceptance_passed"]=True
            record["retained"]=str(best)
            rounds.append(record);save_json(args.out/f"round-{number}.json",record)
            save_json(args.out/"progress.json",{"status":"stable_passed" if record.get("stable_acceptance_passed") else "active",
                      "rounds":rounds,"selected":str(best),"selected_sha256":sha256(best),"selected_development":summary(best_rows)})
            print("stable PPO round",record,flush=True)
            if record.get("stable_acceptance_passed"):break
    result={"plan":plan,"rounds":rounds,"selected":str(best),"selected_sha256":sha256(best),"development":best_rows,
            "final_panels":final_panels,"stable_goal_passed":any(row["passed"] for row in final_panels)}
    save_json(args.out/"results.json",result)
    print("stable training segment",result["stable_goal_passed"],summary(best_rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","foundation","prefix-cache","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=12)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--temperature",type=float,default=.1)
    parser.add_argument("--critic-updates",type=int,default=1600)
    parser.add_argument("--dev-interval",type=int,default=2)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--resume-state",type=Path)
    parser.add_argument("--acceptance-registry",type=Path,default=Path(".tmp_v955_acceptance_registry_20261130"))
    parser.add_argument("--normalize-score",action="store_true")
    parser.add_argument("--bomb-cost",type=float,default=.002)
    parser.add_argument("--hit-cost",type=float,default=0.)
    parser.add_argument("--critic-source",type=Path)
    parser.add_argument("--critic-source-rounds",type=int,nargs="+",default=[1,2,3])
    main(parser.parse_args())
