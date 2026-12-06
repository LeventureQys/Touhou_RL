"""Measure short-horizon action safety on hash-matched, student-visited screens."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_cycle import ENGINE,GAME
from touhou_rl.v400.gym.actions import cand_to_mask
from touhou_rl.v400.teacher.engine import TeacherEngine


def candidates(meta,rows,start,seed):
    post={r["frame"]+r["frames_per_decision"]:r for r in rows}
    hits=[f for f,r in post.items() if r["stage"]==start and
          ("PLAYER_DYING_STARTED" in r["events"] or "PLAYER_HIT" in r["events"])]
    available=[i for i,f in enumerate(meta["frame"]) if f>=128 and meta["stage"][i]==start and
               post[int(f)]["player"]["player_state"]==0 and post[int(f)]["player"]["invuln_state"]==0]
    near=[i for i in available if any(0<h-int(meta["frame"][i])<=104 for h in hits)]
    rng=np.random.default_rng(seed)
    chosen=set(rng.choice(near,min(24,len(near)),replace=False).tolist()) if near else set()
    others=sorted(set(available)-chosen)
    chosen.update(rng.choice(others,min(16,len(others)),replace=False).tolist())
    return {int(meta["frame"][i]):i for i in chosen}


def horizon(engine,template,cand,initial_deaths):
    child=engine.spawn(template)
    try:
        for elapsed in range(8,49,8):
            step=engine.child_step(child,cand_to_mask(cand),8)
            if int(step["advanced"])!=8:
                raise RuntimeError(step)
            state=engine.child_state(child)
            if state["deaths"]>initial_deaths or int(state["raw"]["f13"])==2:
                return elapsed
        return None
    finally:
        engine.child_quit(child)


def one(source,out,seed):
    folder=source/"eval"/f"{seed}_flight45_1"
    ep=json.loads((folder/"episode.json").read_text())
    head,*rows=map(json.loads,(folder/"decisions.jsonl").read_bytes().splitlines())
    path=folder/"onpolicy.npz"
    expected=json.loads((folder/"onpolicy.json").read_text())["sha256"]
    if pilot.sha(path)!=expected:
        raise ValueError(path)
    with np.load(path) as d:
        selected=candidates(d,rows,ep["stage_start"],seed)
        digests=d["hash"].tolist()
    game=out/f"game-{seed}"
    pilot.prepare_game(game,GAME)
    (game/"th08.cfg").write_bytes(cfg.build())
    sound=[pilot.audit(game)]
    observations=[]
    with TeacherEngine(ENGINE,game) as engine:
        engine.hello()
        sound.append(pilot.audit(game))
        reset=engine.reset(stage=ep["stage_start"],difficulty=1,team=0,seed=seed)
        if reset["hash"]!=head["reset"]["hash"]:
            raise ValueError(reset)
        for r in rows:
            frame=r["frame"]
            if frame>max(selected,default=-1):
                break
            if frame in selected:
                ix=selected[frame]
                if engine.hash()!=digests[ix]:
                    raise ValueError((seed,frame,"pre-action hash"))
                state=engine.state()
                if state["fields"]["f13"]!=0 or state["fields"]["f1"]!=ep["stage_start"]:
                    raise ValueError((seed,frame,"pre-action state"))
                t=engine.park()
                result=[horizon(engine,t,cand,state["deaths"]) for cand in range(18)]
                if engine.hash()!=digests[ix]:
                    raise ValueError("fork altered parent")
                observations.append({"frame":frame,"ix":ix,"hash":digests[ix],"hit_by":result})
            for mask,g in groupby(r["step_frames"]):
                n=sum(1 for _ in g)
                if int(engine.step(mask,n)["advanced"])!=n:
                    raise ValueError(frame)
    sound.append(pilot.audit(game))
    pilot.atomic_json(out/f"seed{seed}.json",{"seed":seed,"stage":ep["stage_start"],"source_sha":expected,
                      "rows":observations,"audio":sound})
    print(seed,len(observations),sum(any(v is not None for v in r["hit_by"]) for r in observations),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","out"):
        p.add_argument(f"--{name}",required=True,type=Path)
    p.add_argument("--seeds",nargs="+",required=True,type=int)
    a=p.parse_args()
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA: raise ValueError(ENGINE)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/f"seed{s}.json").exists() for s in a.seeds):
        raise FileExistsError("completed branch labels")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda seed:one(a.source,a.out,seed),a.seeds))
