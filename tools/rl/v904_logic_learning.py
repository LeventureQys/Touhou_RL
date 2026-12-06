"""State-policy exploration and learning on the verified headless stage runtime."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import shutil
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.training_arena.logic import LogicEnv, sha256
from touhou_rl.v400.gym.actions import cand_to_mask
from touhou_rl.v400.teacher.motion import MOVES, step_delta
from touhou_rl.v400.teacher.geometry import SpeedTable, enemy_boxes, laser_hits
from touhou_rl.v400.teacher.engine import ENEMY_FLAG_BOSS
from touhou_rl.spec import BTN_SHOOT

DECISION_FRAMES = 4
NEAREST = 20
SPEEDS = SpeedTable(4., 2.8284270763397217, 2., 1.4142135381698608)
VELOCITY = np.array([step_delta(i, SPEEDS) for i in range(18)], dtype=np.float32)
FEATURES = 20 + NEAREST * 6 + 4 * 5


def save_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def action_mask(action):
    candidate, switches = divmod(int(action), 4)
    shoot, bomb = divmod(switches, 2)
    mask = cand_to_mask(candidate, bomb)
    return mask if shoot else mask & ~BTN_SHOOT


@dataclass(frozen=True)
class Recipe:
    horizon: int = 24
    margin: float = 4.
    aim: float = .08
    target_y: float = 392.
    bomb_margin: float = -1.


def features(state, world, previous):
    player = np.array((state["player_x"], state["player_y"]), dtype=np.float32)
    bullets = [bullet for bullet in world.bullets if bullet.lethal and bullet.half_width is not None]
    positions = np.array([bullet.position[:2] for bullet in bullets], dtype=np.float32).reshape(-1, 2)
    velocity = np.array([bullet.velocity for bullet in bullets], dtype=np.float32).reshape(-1, 2)
    radius = np.array([bullet.half_width for bullet in bullets], dtype=np.float32)
    rows = np.zeros((NEAREST, 6), dtype=np.float32)
    if len(bullets):
        delta = positions - player
        # Include approaching threats within the local planning region.
        near = np.argsort((delta ** 2).sum(axis=1), kind="stable")[:NEAREST]
        rows[:len(near)] = np.column_stack((delta[near] / 192, velocity[near] / 6,
                                           radius[near] / 12, np.ones(len(near))))
    enemies = np.zeros((4, 5), dtype=np.float32)
    targets = sorted(world.enemies, key=lambda enemy: (not bool(enemy.flags1 & ENEMY_FLAG_BOSS),
                                                       -max(0, enemy.life)))
    for i, enemy in enumerate(targets[:4]):
        xy = np.array(enemy.world_position[:2] if enemy.world_position is not None else enemy.position[:2])
        enemies[i] = ((xy[0]-player[0])/384, (xy[1]-player[1])/448,
                      min(max(enemy.life,0),60000)/60000, int(bool(enemy.flags1 & ENEMY_FLAG_BOSS)), 1)
    common = np.array((player[0]/384, player[1]/448, state["lives_remaining"]/4,
                       state["bombs_remaining"]/8, state["player_power"]/128,
                       state["deaths"]/4, min(state["frame"],24000)/24000,
                       state["score"]/1000000, *(float(state["player_state"] == i) for i in range(4)),
                       previous/71, min(len(bullets),500)/500, len(world.lasers)/16,
                       min(len(world.enemies),32)/32,
                       ((state["frame"]//4+1)%24)/24,
                       float((state["frame"]//4+1)%24==0),
                       np.sin(state["frame"]/32),np.cos(state["frame"]/32)), dtype=np.float32)
    return np.concatenate((common, rows.ravel(), enemies.ravel())), (player, positions, velocity, radius)


def teacher_action(state, world, physical, recipe, cooldown):
    player, positions, velocity, radius = physical
    times = np.array((2,4,8,12,16,24,32,48), dtype=np.float32)
    times = times[times <= recipe.horizon]
    paths = player + VELOCITY[:,None] * times[None,:,None]
    paths[:,:,0].clip(8,376,out=paths[:,:,0])
    paths[:,:,1].clip(16,432,out=paths[:,:,1])
    margin = np.full(18,24.,dtype=np.float32)
    if len(positions):
        predicted = positions[None] + times[:,None,None]*velocity
        separation = np.abs(paths[:,:,None] - predicted[None]) - radius[None,None,:,None] - 1.825
        gaps = separation.max(axis=-1)
        margin = gaps.min(axis=(1,2)).clip(-12,24)
    # Actual lethal enemy-body AABBs share the project's collision geometry.
    bodies = enemy_boxes(world.enemies)
    if len(bodies):
        low, high = bodies.mins, bodies.maxs
        gap = np.maximum(low[None,None]-paths[:,:,None], paths[:,:,None]-high[None,None]).max(-1)-1.825
        margin = np.minimum(margin,gap.min(axis=(1,2)))
    for laser in world.lasers:
        for action in range(18):
            if any(laser_hits((laser,), point-1.825, point+1.825).hit for point in paths[action]):
                margin[action] = min(margin[action],-6.)
    bosses = [enemy for enemy in world.enemies if enemy.flags1 & ENEMY_FLAG_BOSS and 0 < enemy.life < 2**31]
    target_x = (bosses[0].world_position or bosses[0].position)[0] if bosses else 192.
    target = np.array((target_x,recipe.target_y))
    distance = (np.abs(paths[:,-1]-target)*np.array((1.,.7))).sum(-1)
    cost = -(margin-recipe.margin).clip(-12,16) + recipe.aim*distance
    cost[:9] += .12
    candidate = int(cost.argmin())
    rescue = state["player_state"]==2
    bomb = int(cooldown==0 and state["bombs_remaining"]>0 and
               (rescue or (state["player_state"]==0 and margin[candidate]<recipe.bomb_margin)))
    # Keep a rising shoot edge for stage messages and transitions.
    shoot = int((state["frame"]//DECISION_FRAMES+1)%24 != 0)
    return candidate*4+shoot*2+bomb


class StatePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(FEATURES,192),nn.Tanh(),nn.Linear(192,128),nn.Tanh())
        self.actor=nn.Linear(128,72)
        self.value=nn.Linear(128,1)

    def forward(self,x):
        z=self.encoder(x)
        return self.actor(z),self.value(z).squeeze(-1)


def load_policy(checkpoint):
    checkpoint = Path(checkpoint)
    if checkpoint.suffix == ".ts":
        return torch.jit.load(str(checkpoint), map_location="cpu").eval()
    model = StatePolicy().eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return model


def episode(job):
    binary,game,folder,seed,mode,checkpoint,recipe,cap=job
    torch.set_num_threads(1)
    torch.manual_seed(seed+904)
    model=None
    if checkpoint:
        model=load_policy(checkpoint)
    directory=Path(folder)
    started=time.perf_counter()
    samples=[]
    previous=2
    cooldown=0
    with LogicEnv(binary,game,directory) as env:
        state=env.reset(seed)
        reset_state=dict(state)
        initial_hash=env.reset_reply["hash"]
        end="frame_cap"
        score=0.
        while env.frames<cap:
            world=env.hazards()
            if world.frame != state["frame"]:
                raise RuntimeError("hazard and state frames differ")
            vector,physical=features(state,world,previous)
            label=teacher_action(state,world,physical,recipe,cooldown)
            if model is None:
                action=label
                logprob=value=0.
            else:
                with torch.inference_mode():
                    logits,predicted=model(torch.from_numpy(vector))
                    distribution=Categorical(logits=logits)
                    action=int(distribution.sample()) if mode=="sample" else int(logits.argmax())
                    logprob=float(distribution.log_prob(torch.tensor(action)))
                    value=float(predicted)
            before=state
            mask=action_mask(action)
            state,info=env.step(mask,min(DECISION_FRAMES,cap-env.frames))
            cooldown=max(0,cooldown-DECISION_FRAMES)
            if action%2 and before["bombs_remaining"]>0:
                cooldown=32
            died=max(0,state["deaths"]-before["deaths"])
            used=max(0,before["bombs_remaining"]-state["bombs_remaining"])
            terminal=info["terminated"]
            clear=info["stage_clear"]
            reward=info["advanced"]*.00002-2*died-.03*used+20*clear-4*(terminal and not clear)
            samples.append((vector,action,label,logprob,value,reward,mask,env.frames))
            score+=reward
            previous=action
            if clear or terminal:
                end="stage_clear" if clear else "game_over"
                break
        bootstrap=0.
        if end=="frame_cap" and model is not None:
            vector,_=features(state,env.hazards(),previous)
            with torch.inference_mode():
                bootstrap=float(model(torch.from_numpy(vector))[1])
        result={"seed":seed,"mode":mode,"end":end,"frames":env.frames,"cleared":end=="stage_clear",
                "deaths":state["deaths"],"lives":state["lives_remaining"],"bombs":state["bombs_remaining"],
                "score":state["score"],"return":score,"decisions":len(samples),"bootstrap":bootstrap,
                "final_state":state,"reset_hash":initial_hash,"audio":env.audio,
                "reset_state":reset_state,"reset_attempts":env.reset_attempts,
                "recipe":asdict(recipe),"checkpoint_sha256":sha256(checkpoint) if checkpoint else None,
                "termination_rule":"native game-over flag or native exit"}
    arrays={key:np.array([row[i] for row in samples]) for i,key in enumerate(
        ("features","action","teacher","log_prob","value","reward","mask","frame"))}
    np.savez_compressed(directory/"trajectory.npz",**arrays)
    result.update(trajectory_sha256=sha256(directory/"trajectory.npz"),seconds=time.perf_counter()-started)
    save_json(directory/"episode.json",result)
    print(seed,mode,end,result["frames"],"deaths",result["deaths"],round(result["seconds"],1),flush=True)
    return result


def summarize(rows):
    return {"clears": sum(row["cleared"] for row in rows), "episodes": len(rows),
            "deaths": sum(row["deaths"] for row in rows),
            "mean_frames": float(np.mean([row["frames"] for row in rows])),
            "mean_return": float(np.mean([row["return"] for row in rows]))}


def policy_rank(rows):
    summary = summarize(rows)
    return summary["clears"], -summary["deaths"], summary["mean_return"]


def collect_panel(pool, args, prefix, seeds, recipe, checkpoint=None, sample=False):
    mode = "sample" if sample else "student" if checkpoint else "teacher"
    jobs = [(str(args.binary), str(args.game), str(args.out/f"{prefix}-{seed}"), seed,
             mode, str(checkpoint) if checkpoint else None, recipe, args.cap) for seed in seeds]
    return list(pool.map(episode, jobs))


def fit_imitation(folders, validation, output, *, parent=None, updates=2400, corrections=()):
    torch.manual_seed(904)
    torch.set_num_threads(1)
    parts = []
    for folder in folders:
        with np.load(folder/"trajectory.npz", allow_pickle=False) as source:
            parts.append((source["features"].astype(np.float32), source["teacher"].astype(np.int64)))
    for folder in corrections:
        with np.load(folder/"trajectory.npz", allow_pickle=False) as source:
            part = source["features"].astype(np.float32), source["teacher"].astype(np.int64)
        parts.extend([part]*3)
    x = torch.from_numpy(np.concatenate([part[0] for part in parts]))
    y = torch.from_numpy(np.concatenate([part[1] for part in parts]))
    held_x, held_y = [], []
    for folder in validation:
        with np.load(folder/"trajectory.npz", allow_pickle=False) as source:
            held_x.append(source["features"].astype(np.float32))
            held_y.append(source["teacher"].astype(np.int64))
    vx, vy = torch.from_numpy(np.concatenate(held_x)), torch.from_numpy(np.concatenate(held_y))
    model = StatePolicy()
    if parent is not None:
        model.load_state_dict(torch.load(parent, weights_only=True, map_location="cpu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    frequency = torch.bincount(y, minlength=72).float()
    weights = (len(y)/frequency.clamp_min(1)).pow(.2).clamp_max(3)
    for _ in range(updates):
        selected = torch.randint(len(x),(256,))
        logits,_ = model(x[selected])
        loss = F.cross_entropy(logits,y[selected],weight=weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        logits = torch.cat([model(part)[0] for part in vx.split(512)])
        metrics = {"training_rows":len(x),"validation_rows":len(vx),
                   "validation_action_accuracy":float((logits.argmax(1)==vy).float().mean()),
                   "validation_log_loss":float(F.cross_entropy(logits,vy))}
    torch.save(model.state_dict(),output)
    return model,metrics


def ppo_update(model, reference, optimizer, records, root):
    arrays, targets = [], []
    for record in records:
        with np.load(root/record["folder"]/"trajectory.npz",allow_pickle=False) as source:
            data = {key:source[key].copy() for key in ("features","action","log_prob","value","reward")}
        future = record["bootstrap"]
        returns = np.empty(len(data["reward"]),dtype=np.float32)
        for i in range(len(returns)-1,-1,-1):
            future = float(data["reward"][i])+.9995*future
            returns[i] = future
        arrays.append(data)
        targets.append(returns)
    batch = {key:torch.from_numpy(np.concatenate([array[key] for array in arrays])) for key in arrays[0]}
    x, actions = batch["features"].float(),batch["action"].long()
    targets = torch.from_numpy(np.concatenate(targets))
    old_values = batch["value"].float()
    old_logprob = batch["log_prob"].float()
    advantage = targets-old_values
    advantage = (advantage-advantage.mean())/advantage.std().clamp_min(1e-5)
    with torch.inference_mode():
        prior = torch.cat([reference(part)[0].softmax(1) for part in x.split(512)])
    statistics = []
    for _ in range(4):
        for selected in torch.randperm(len(x)).split(256):
            logits,values = model(x[selected])
            # Value fitting uses the policy's features without moving the actor encoder.
            values = model.value(model.encoder(x[selected]).detach()).squeeze(-1)
            distribution = Categorical(logits=logits)
            logprob = distribution.log_prob(actions[selected])
            ratio = (logprob-old_logprob[selected]).exp()
            actor_loss = -torch.minimum(ratio*advantage[selected],
                                       ratio.clamp(.8,1.2)*advantage[selected]).mean()
            value_loss = F.smooth_l1_loss(values,targets[selected])
            anchor = F.kl_div(logits.log_softmax(1),prior[selected],reduction="batchmean")
            loss = actor_loss+.3*value_loss+.08*anchor-.01*distribution.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.5)
            optimizer.step()
            statistics.append((float(actor_loss.detach()),float(value_loss.detach()),float(anchor.detach())))
    mean = np.mean(statistics,axis=0)
    return {"samples":len(x),"policy_loss":float(mean[0]),"value_loss":float(mean[1]),
            "imitation_kl":float(mean[2]),"actions_observed":int(actions.unique().numel())}


def train(args):
    started=time.perf_counter()
    train_seeds=list(range(24010,24022))
    development=list(range(24100,24104))
    holdout=list(range(24200,24208))
    random=np.random.default_rng(904)
    recipes=[Recipe()]
    for _ in range(7):
        recipes.append(Recipe(horizon=int(random.choice((16,24,32,48))),
                              margin=float(random.choice((2.,4.,6.))),
                              aim=float(random.choice((.04,.08,.14))),
                              target_y=float(random.choice((368.,392.,412.))),
                              bomb_margin=float(random.choice((-2.,0.,2.)))))
    plan={"binary":str(args.binary),"binary_sha256":sha256(args.binary),"stage":0,"difficulty":"normal",
          "team":0,"natural_resources":True,"actions":72,"decision_frames":4,
          "teacher_recipes":[asdict(recipe) for recipe in recipes],"train_seeds":train_seeds,
          "development_seeds":development,"holdout_seeds":holdout,
          "ppo_iterations":args.iterations,"ppo_episodes_per_iteration":8,
          "reinforcement_seeds":list(range(24300,24300+8*args.iterations)),
          "policy_inputs":"privileged logical state and nearest hazards; no images",
          "selection":"development clears, then fewer deaths, then mean return",
          "reward":{"clear":20,"death":-2,"game_over":-4,"spent_bomb":-.03,"per_frame":.00002}}
    save_json(args.out/"plan.json",plan)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        search=[]
        for i,recipe in enumerate(recipes):
            rows=collect_panel(pool,args,f"search-{i}",train_seeds[:2],recipe)
            search.append(rows)
            save_json(args.out/"search.json",{"recipes":[summarize(rows) for rows in search]})
        ranking=sorted(range(len(recipes)),key=lambda i:policy_rank(search[i]),reverse=True)
        candidates=list(dict.fromkeys((0,*ranking[:2])))
        checked={i:collect_panel(pool,args,f"teacher-dev-{i}",development,recipes[i]) for i in candidates}
        selected=max(checked,key=lambda i:policy_rank(checked[i]))
        recipe=recipes[selected]
        save_json(args.out/"teacher_selection.json",{"selected":selected,"recipe":asdict(recipe),
                  "development":{str(i):rows for i,rows in checked.items()}})
        demonstrations=collect_panel(pool,args,"demonstration",train_seeds,recipe)
        model,bc_metrics=fit_imitation([args.out/f"demonstration-{seed}" for seed in train_seeds],
            [args.out/f"teacher-dev-{selected}-{seed}" for seed in development],args.out/"bc.pt")
        print("imitation",bc_metrics,flush=True)
        reference=StatePolicy().eval()
        reference.load_state_dict(model.state_dict())
        optimizer=torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=.001)
        state=args.out/"bc.pt"
        dev={"bc.pt":collect_panel(pool,args,"bc-dev",development,recipe,state)}
        rounds=[]
        for iteration in range(args.iterations):
            seeds=plan["reinforcement_seeds"][iteration*8:(iteration+1)*8]
            rows=collect_panel(pool,args,f"ppo-{iteration}",seeds,recipe,state,True)
            for row in rows:
                row["folder"]=f"ppo-{iteration}-{row['seed']}"
            statistics=ppo_update(model,reference,optimizer,rows,args.out)
            state=args.out/f"ppo-{iteration+1}.pt"
            torch.save(model.state_dict(),state)
            dev[state.name]=collect_panel(pool,args,f"dev-{iteration+1}",development,recipe,state)
            rounds.append({"iteration":iteration+1,"train":summarize(rows),
                           "development":summarize(dev[state.name]),**statistics})
            save_json(args.out/"progress.json",{"imitation":bc_metrics,"rounds":rounds})
            print("round",rounds[-1],flush=True)
        winner=max(dev,key=lambda key:policy_rank(dev[key]))
        save_json(args.out/"selection.json",{"selected":winner,"sha256":sha256(args.out/winner),
                                            "development":dev})
        panels={"teacher":collect_panel(pool,args,"holdout-teacher",holdout,recipe),
                "bc":collect_panel(pool,args,"holdout-bc",holdout,recipe,args.out/"bc.pt"),
                "learned":collect_panel(pool,args,"holdout-learned",holdout,recipe,args.out/winner)}
    results={"plan":plan,"teacher_recipe":asdict(recipe),"teacher_search":[summarize(r) for r in search],
             "demonstrations":summarize(demonstrations),"imitation":bc_metrics,"rounds":rounds,
             "selected":winner,"selected_sha256":sha256(args.out/winner),"holdout":panels,
             "summary":{key:summarize(rows) for key,rows in panels.items()},
             "seconds":time.perf_counter()-started}
    save_json(args.out/"results.json",results)
    print("final",results["summary"],flush=True)


def dagger(args):
    source=args.source
    parent=json.loads((source/"results.json").read_text())
    recipe=Recipe(**parent["teacher_recipe"])
    roots=parent["plan"]["train_seeds"]
    development=parent["plan"]["development_seeds"]
    demonstrations=[source/f"demonstration-{seed}" for seed in roots]
    corrections=sorted(source.glob("ppo-*-*"))
    selected_teacher=json.loads((source/"teacher_selection.json").read_text())["selected"]
    validation=[source/f"teacher-dev-{selected_teacher}-{seed}" for seed in development]
    first_seed=args.seed_start if args.seed_start is not None else 24500
    holdout=list(range(first_seed+200,first_seed+208)) if args.resume_from else list(range(24600,24608))
    state=source/"bc.pt"
    if args.resume_from:
        resume=json.loads((args.resume_from/"results.json").read_text())
        state=args.resume_from/resume["selected"]
        corrections.extend(sorted(args.resume_from.glob("collect-*-*")))
    plan={"source":str(source),"binary_sha256":sha256(args.binary),"teacher_recipe":asdict(recipe),
          "development":development,"holdout":holdout,"iterations":args.iterations,
          "new_training_roots":list(range(first_seed,first_seed+args.iterations*8)),
          "resume_from":str(args.resume_from) if args.resume_from else None,
          "correction_sources":[str(path) for path in corrections],
          "actions":72,"policy":"unrestricted neural actions, teacher labels used during optimization"}
    save_json(args.out/"plan.json",plan)
    rounds=[]
    choices={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for iteration in range(args.iterations):
            checkpoint=args.out/f"dagger-{iteration+1}.pt"
            _,metrics=fit_imitation(demonstrations,validation,checkpoint,parent=state,
                                    updates=3000,corrections=corrections)
            state=checkpoint
            dev=collect_panel(pool,args,f"dev-{iteration+1}",development,recipe,state)
            choices[state.name]=dev
            seeds=plan["new_training_roots"][iteration*8:(iteration+1)*8]
            fresh=collect_panel(pool,args,f"collect-{iteration+1}",seeds,recipe,state)
            corrections.extend(args.out/f"collect-{iteration+1}-{seed}" for seed in seeds)
            rounds.append({"iteration":iteration+1,"fit":metrics,
                           "development":summarize(dev),"new_onpolicy":summarize(fresh)})
            save_json(args.out/"progress.json",{"rounds":rounds})
            print("dagger",rounds[-1],flush=True)
        winner=max(choices,key=lambda name:policy_rank(choices[name]))
        save_json(args.out/"selection.json",{"selected":winner,"development":choices})
        panels={"teacher":collect_panel(pool,args,"holdout-teacher",holdout,recipe),
                "bc":collect_panel(pool,args,"holdout-original",holdout,recipe,source/"bc.pt"),
                "learned":collect_panel(pool,args,"holdout-learned",holdout,recipe,args.out/winner)}
    save_json(args.out/"results.json",{"plan":plan,"rounds":rounds,"selected":winner,
              "selected_sha256":sha256(args.out/winner),"holdout":panels,
              "summary":{key:summarize(rows) for key,rows in panels.items()}})
    print("dagger final",{key:summarize(rows) for key,rows in panels.items()},flush=True)


def reinforce(args):
    source=args.source
    parent=json.loads((source/"results.json").read_text())
    recipe=Recipe(**parent["plan"]["teacher_recipe"])
    development=list(range(24100,24104))
    first_seed=args.seed_start if args.seed_start is not None else 24800
    holdout=list(range(first_seed+100,first_seed+112))
    seeds=list(range(first_seed,first_seed+args.iterations*8))
    if set(holdout).intersection(parent["plan"].get("holdout",[])):
        raise ValueError("use --seed-start to reserve holdout seeds distinct from the parent")
    initial=source/parent["selected"]
    model=StatePolicy()
    model.load_state_dict(torch.load(initial,weights_only=True,map_location="cpu"))
    reference=StatePolicy().eval()
    reference.load_state_dict(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00008,weight_decay=.001)
    state=args.out/"initial.pt"
    torch.save(model.state_dict(),state)
    plan={"source":str(source),"parent_sha256":sha256(initial),"teacher_recipe":asdict(recipe),
          "reinforcement_seeds":seeds,"development":development,"holdout":holdout,
          "actions":72,"iterations":args.iterations,"termination":"native game_over flag or native exit",
          "critic":"value head trained on detached actor features",
          "binary_sha256":sha256(args.binary)}
    save_json(args.out/"plan.json",plan)
    choices={}
    rounds=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        choices[state.name]=collect_panel(pool,args,"initial-dev",development,recipe,state)
        for iteration in range(args.iterations):
            roots=seeds[iteration*8:(iteration+1)*8]
            rows=collect_panel(pool,args,f"train-{iteration}",roots,recipe,state,True)
            for row in rows:
                row["folder"]=f"train-{iteration}-{row['seed']}"
            statistics=ppo_update(model,reference,optimizer,rows,args.out)
            state=args.out/f"reinforced-{iteration+1}.pt"
            torch.save(model.state_dict(),state)
            choices[state.name]=collect_panel(pool,args,f"dev-{iteration+1}",development,recipe,state)
            rounds.append({"iteration":iteration+1,"train":summarize(rows),
                           "development":summarize(choices[state.name]),**statistics})
            save_json(args.out/"progress.json",{"rounds":rounds})
            print("reinforce",rounds[-1],flush=True)
        winner=max(choices,key=lambda name:policy_rank(choices[name]))
        save_json(args.out/"selection.json",{"selected":winner,"development":choices})
        panels={"teacher":collect_panel(pool,args,"holdout-teacher",holdout,recipe),
                "initial":collect_panel(pool,args,"holdout-initial",holdout,recipe,args.out/"initial.pt"),
                "learned":collect_panel(pool,args,"holdout-learned",holdout,recipe,args.out/winner)}
    save_json(args.out/"results.json",{"plan":plan,"rounds":rounds,"development":choices,"selected":winner,
              "selected_sha256":sha256(args.out/winner),"holdout":panels,
              "summary":{key:summarize(rows) for key,rows in panels.items()}})
    print("reinforce final",{key:summarize(rows) for key,rows in panels.items()},flush=True)


def confirm(args):
    parent=json.loads((args.source/"results.json").read_text())
    recipe=Recipe(**parent["plan"]["teacher_recipe"])
    selected=args.source/parent["selected"]
    start=args.seed_start if args.seed_start is not None else 25300
    seeds=list(range(start,start+args.count))
    used=set(parent["plan"]["development"]+parent["plan"]["holdout"]+
             parent["plan"].get("new_training_roots",[]))
    if used.intersection(seeds):
        raise ValueError("confirmation seeds overlap the source experiment")
    checkpoints={"teacher":None,"baseline":args.baseline,"selected":selected,
                 "reinforced":args.alternative}
    if args.baseline is None or args.alternative is None:
        raise ValueError("confirmation requires both --baseline and --alternative")
    plan={"source":str(args.source),"teacher_recipe":asdict(recipe),"seeds":seeds,
          "checkpoints":{key:{"path":str(path),"sha256":sha256(path)} if path else None
                         for key,path in checkpoints.items()},
          "binary_sha256":sha256(args.binary),"termination":"native game_over flag or native exit"}
    save_json(args.out/"plan.json",plan)
    panels={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key,path in checkpoints.items():
            panels[key]=collect_panel(pool,args,key,seeds,recipe,path)
            save_json(args.out/"progress.json",{"summary":{name:summarize(rows) for name,rows in panels.items()}})
    save_json(args.out/"results.json",{"plan":plan,"episodes":panels,
              "summary":{key:summarize(rows) for key,rows in panels.items()}})
    print("confirmation",{key:summarize(rows) for key,rows in panels.items()},flush=True)


def evaluate(args):
    parent=json.loads((args.source/"results.json").read_text())
    recipe=Recipe(**parent["plan"]["teacher_recipe"])
    checkpoint=Path(parent["selected"])
    if not checkpoint.is_file():
        checkpoint=args.source/checkpoint
    if sha256(checkpoint)!=parent["selected_sha256"]:
        raise ValueError("selected checkpoint identity mismatch")
    save_json(args.out/"plan.json",{"source":str(args.source),"seeds":args.seeds,
              "selected_sha256":sha256(checkpoint),"binary_sha256":sha256(args.binary),
              "termination":"native game_over flag or native exit"})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=collect_panel(pool,args,"eval",args.seeds,recipe,checkpoint)
    save_json(args.out/"results.json",{"episodes":rows,"summary":summarize(rows)})
    print("evaluation",summarize(rows),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("teacher","train","dagger","reinforce","confirm","eval"))
    for key in ("binary","game","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[24001,24002])
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--cap",type=int,default=24000)
    parser.add_argument("--iterations",type=int,default=4)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--resume-from",type=Path)
    parser.add_argument("--seed-start",type=int)
    parser.add_argument("--count",type=int,default=16)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--alternative",type=Path)
    args=parser.parse_args()
    if (not 1<=args.workers<=8 or not 1<=args.iterations<=12 or args.cap<4
            or args.seed_start is not None and not 0<=args.seed_start<=65423
            or not 1<=args.count<=128):
        parser.error("use 1–8 workers, 1–12 iterations and at least four frames")
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    torch.set_num_threads(1)
    if args.mode in ("dagger","reinforce","confirm","eval"):
        if args.source is None:
            parser.error("this training mode requires --source")
        {"dagger":dagger,"reinforce":reinforce,"confirm":confirm,"eval":evaluate}[args.mode](args)
        return
    if args.mode=="train":
        train(args)
        return
    recipe=Recipe()
    save_json(args.out/"plan.json",{"seeds":args.seeds,"recipe":asdict(recipe),
              "binary_sha256":sha256(args.binary),"actions":72,"decision_frames":DECISION_FRAMES})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(episode,[(str(args.binary),str(args.game),str(args.out/f"seed-{seed}"),
                                       seed,"teacher",None,recipe,args.cap) for seed in args.seeds]))
    save_json(args.out/"results.json",{"episodes":results})


if __name__=="__main__":
    main()
