"""Recover targetable enemy positions on already verified real teacher screens."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_cycle import ENGINE, GAME
from touhou_rl.v400.teacher.engine import TeacherEngine


def recover(task, out):
    stage, seed, source = task
    tag = f"s{stage}seed{seed}"
    reference = json.loads((source/f"{tag}.json").read_text())
    shard = ROOT/".tmp_v400_d1/d1/shards"/reference["shard"]
    labels = shard/"labels.jsonl"
    if pilot.sha(labels)!=reference["labels_sha256"]:
        raise ValueError(shard)
    game = out/f"game-{tag}"
    pilot.prepare_game(game,GAME)
    (game/"th08.cfg").write_bytes(cfg.build())
    sound = [pilot.audit(game)]
    frames, indices, centers, nearest = [], [], [], []
    with TeacherEngine(ENGINE,game) as engine, labels.open() as rows:
        engine.hello()
        sound.append(pilot.audit(game))
        reset = engine.reset(stage=stage,difficulty=1,team=0,seed=seed)
        digest = reset["hash"]
        for ix,line in enumerate(rows):
            row=json.loads(line)
            f=row["decision_frame"]
            if f>reference["last"]:
                break
            if row["hash_pre"]!=digest:
                raise ValueError((tag,f,"pre"))
            if f%16==0:
                world=engine.hazards()
                player=engine.player()
                if world.frame!=f or player.frame!=f or world.enemy_count!=len(world.enemies):
                    raise ValueError((tag,f,"world"))
                pos=[]
                for enemy in world.enemies:
                    x,y=(enemy.world_position or enemy.position)[:2]
                    if enemy.has_collision and 0<=x<384 and 0<=y<448:
                        pos.append((x,y))
                target=min(pos,key=lambda xy:(xy[0]-player.position[0])**2+
                           (xy[1]-player.position[1])**2) if pos else (-1.,-1.)
                grid=np.zeros((56,48),dtype=np.uint8)
                for x,y in pos:
                    grid[int(y)//8,int(x)//8]=1
                indices.append(ix)
                frames.append(f)
                centers.append(np.packbits(grid,axis=-1))
                nearest.append(target)
            for mask,items in groupby(row["step_frames"]):
                n=sum(1 for _ in items)
                if int(engine.step(mask,n)["advanced"])!=n:
                    raise ValueError((tag,f,"step"))
            digest=engine.hash()
            if digest!=row["hash_post"]:
                raise ValueError((tag,f,"post"))
    sound.append(pilot.audit(game))
    path=out/f"{tag}.npz"
    np.savez_compressed(path,frame=frames,obs_row=indices,centers=centers,nearest=np.array(nearest,np.float32))
    pilot.atomic_json(out/f"{tag}.json",{"stage":stage,"seed":seed,"shard":shard.name,"rows":len(frames),
                      "sha256":pilot.sha(path),"labels_sha256":reference["labels_sha256"],
                      "play_sha256":reference["play_sha256"],"audio":sound})
    print(tag,len(frames),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("first","second","third","out"):
        p.add_argument(f"--{k}",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA:
        raise ValueError(ENGINE)
    tasks=[(stage,seed,src) for stage,src,seeds in
           ((0,args.first,(1,2,3,6)),(1,args.second,(2,3,4,6)),(2,args.third,(10,11,12,15))) for seed in seeds]
    pilot.atomic_json(args.out/"plan.json",{"cells":[[s,n] for s,n,_ in tasks],"held":[[0,6],[1,6],[2,15]],
                      "rule":"nearest in-field collision-enabled enemy in rendered playfield coordinates"})
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda t:recover(t,args.out),tasks))
