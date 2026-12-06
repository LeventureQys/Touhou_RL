"""Replay armed hit windows and measure the benefit of a single immediate bomb."""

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
from touhou_rl.spec import BTN_BOMB

from touhou_rl.v400.teacher.engine import TeacherEngine


def branch(engine, template, masks, bomb):
    child=engine.spawn(template)
    try:
        actions=list(masks)
        if bomb:
            actions[0] |= BTN_BOMB
        for mask,runs in groupby(actions):
            count=sum(1 for _ in runs)
            result=engine.child_step(child,mask,count)
            if int(result["advanced"])!=count:
                raise ValueError(result)
        state=engine.child_state(child)
        return {"deaths":state["deaths"],"bombs":state["bombs"],"frame":state["frame"]}
    finally:
        engine.child_quit(child)


def trial(source, out, seed, learner=False):
    arm="flight45" if learner else "aimdry"
    folder=source/"eval"/f"{seed}_{arm}_1"
    head,*rows=map(json.loads,(folder/"decisions.jsonl").read_bytes().splitlines())
    start=int(head["reset"]["stage"])
    if learner:
        images=folder/"onpolicy.npz"
        post={r["frame"]+r["frames_per_decision"]:r for r in rows}
        meta={}
        with np.load(images) as d:
            for frame,digest in zip(d["frame"].tolist(),d["hash"].tolist()):
                s=post.get(frame)
                if s and s["stage"]==start and s["player"]["player_state"]==2 and s["bombs"]>0:
                    meta[frame]={"hash":digest,"armed_hit":True,"age":None}
    else:
        images=folder/"hit_images.npy"
        meta={r["frame"]:r for r in json.loads((folder/"hit_labels.json").read_text())}
    masks=[v for row in rows for v in row["step_frames"]]
    data=out/f"game-{seed}"
    pilot.prepare_game(data,GAME)
    (data/"th08.cfg").write_bytes(cfg.build())
    sound=[pilot.audit(data)]
    found=[]
    with TeacherEngine(ENGINE,data) as engine:
        engine.hello()
        sound.append(pilot.audit(data))
        reset=engine.reset(stage=start,team=0,difficulty=1,seed=seed)
        if reset["hash"]!=head["reset"]["hash"]:
            raise ValueError(reset)
        for row in rows:
            frame=row["frame"]
            if learner and frame>max(meta,default=-1):
                break
            label=meta.get(frame)
            if label and label["armed_hit"]:
                if engine.hash()!=label["hash"]:
                    raise ValueError((seed,frame))
                window=masks[frame:frame+80]
                # The policy log can stop at a committed death before the horizon.
                # Both children finish on the same held direction after that point.
                window += [window[-1]]*(80-len(window))
                # Isolate the choice to spend a bomb now. Later policy actions
                # are shared, including any later natural rescue attempt.
                window[0] &= ~BTN_BOMB
                t=engine.park()
                dry=branch(engine,t,window,False)
                wet=branch(engine,t,window,True)
                if engine.hash()!=label["hash"] or dry["frame"]!=frame+80 or wet["frame"]!=frame+80:
                    raise ValueError((seed,frame,"branch boundary"))
                found.append({"frame":frame,"age":label["age"],"dry":dry,"bomb":wet,
                              "saved":wet["deaths"]<dry["deaths"]})
            for mask,items in groupby(row["step_frames"]):
                n=sum(1 for _ in items)
                if int(engine.step(mask,n)["advanced"])!=n:
                    raise ValueError(frame)
    sound.append(pilot.audit(data))
    pilot.atomic_json(out/f"seed{seed}.json",{"rows":found,"source_log":pilot.sha(folder/"decisions.jsonl"),
                    "source_images":pilot.sha(images),"audio":sound})
    print(seed,len(found),sum(r["saved"] for r in found),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","out"):
        p.add_argument(f"--{k}",required=True,type=Path)
    p.add_argument("--learner",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA:
        raise ValueError(ENGINE)
    with ThreadPoolExecutor(max_workers=3) as pool:
        seeds=([s for _,s in json.loads((a.source/"plan.json").read_text())["cells"]]
               if a.learner else range(421,429))
        list(pool.map(lambda seed:trial(a.source,a.out,seed,a.learner),seeds))
