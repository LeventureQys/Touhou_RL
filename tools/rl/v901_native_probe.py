"""Compare a finer color crop with the grayscale crop on identical real student states."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
from tools.rl.v400_student_eval import EnvHarnessClient,SharedBlock
from tools.rl.v901_boss_cycle import ENGINE,GAME
from tools.rl.v901_flight_student import FlightStudent
from touhou_rl.v400.student.obs_spec_v3 import PLAYFIELD_ORIGIN


def cropped(pixels,xy):
    """128 native pixels around the inferred player; black-pad only beyond the field."""
    ox,oy=PLAYFIELD_ORIGIN
    return crop_field(pixels[oy:oy+448,ox:ox+384,:3],xy)


def crop_field(field,xy):
    if field.shape!=(448,384,3):
        raise ValueError("expected the boxed RGB playfield")
    left,top=xy
    x0,y0=max(0,left),max(0,top)
    x1,y1=min(384,left+128),min(448,top+128)
    a=np.zeros((128,128,3),dtype=np.uint8)
    a[y0-top:y1-top,x0-left:x1-left]=field[y0:y1,x0:x1]
    return (a.reshape(64,2,64,2,3).sum((1,3),dtype=np.uint16)//4).astype(np.uint8).transpose(2,0,1)


def local_truth(world,offset):
    occ=np.zeros((64,64),np.uint8)
    flow=np.zeros((2,64,64),np.float16)
    for bullet in world.bullets:
        if not bullet.lethal or bullet.half_width is None: continue
        x,y=np.array(bullet.position[:2])-offset
        r=bullet.half_width
        x0,x1=max(0,int(np.floor((x-r)/2))),min(64,int(np.floor((x+r)/2))+1)
        y0,y1=max(0,int(np.floor((y-r)/2))),min(64,int(np.floor((y+r)/2))+1)
        if x0<x1 and y0<y1:
            occ[y0:y1,x0:x1]=1
            flow[:,y0:y1,x0:x1]=np.array(bullet.velocity)[:,None,None]
    return np.packbits(occ,axis=-1),flow


def collect(source,base,out,seed):
    folder=source/"eval"/f"{seed}_flight45_1"
    path=folder/"onpolicy.npz"
    if pilot.sha(path)!=json.loads((folder/"onpolicy.json").read_text())["sha256"]:
        raise ValueError(path)
    ep=json.loads((folder/"episode.json").read_text())
    head,*steps=map(json.loads,(folder/"decisions.jsonl").read_bytes().splitlines())
    model=FlightStudent().eval()
    weights=base/"flight45_1.pt"
    if pilot.sha(weights)!=ep["checkpoint_sha256"]: raise ValueError(weights)
    model.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"))
    with np.load(path) as src:
        ix=np.flatnonzero((src["stage"]==ep["stage_start"])&(src["frame"]>=128)&(src["frame"]%16==0))
        coords=[]
        images=torch.from_numpy(src["screen"][ix])
        with torch.inference_mode():
            for batch in images.split(24):
                _,entities,_=model.forecast(batch)
                idx=entities[:,0].flatten(1).argmax(1)
                # Align on a four-pixel grid so the grayscale control is exact.
                coords.extend(torch.stack(((idx%48)*8-60,(idx//48)*8-60),dim=1).tolist())
        chosen={int(f):(np.array(xy),h) for f,xy,h in zip(src["frame"][ix],coords,src["hash"][ix])}
    game=out/f"game-{seed}"
    pilot.prepare_game(game,GAME)
    (game/"th08.cfg").write_bytes(cfg.build())
    sound=[pilot.audit(game)]
    name=f"v901_rgb_{os.getpid()}_{seed}"
    client=EnvHarnessClient(str(ENGINE),str(game.resolve()),shm_name=name,timeout=240)
    block=None
    data={k:[] for k in ("rgb","danger","flow","player","state","frame","center","hash")}
    prev=None
    try:
        client.start()
        if client.hello().get("role")!="env":raise ValueError(name)
        sound.append(pilot.audit(game))
        client.attach_shm()
        client.readback(True)
        block=SharedBlock(client.shm_name or name)
        reset=client.reset(stage=ep["stage_start"],team=0,difficulty=1,seed=seed)
        if reset["hash"]!=head["reset"]["hash"]:raise ValueError(reset)
        for row in steps:
            start=row["frame"]
            if start>max(chosen): break
            for offset,mask in enumerate(row["step_frames"],1):
                f=start+offset
                if int(client.step(mask,1)["advanced"])!=1:raise ValueError(f)
                if f+2 in chosen:
                    prev=cropped(block.pixels(),chosen[f+2][0])
                if f in chosen:
                    origin,h=chosen[f]
                    digest,frame=client.state_hash()
                    if prev is None or digest!=h or frame!=f:raise ValueError((seed,f,"source hash"))
                    world=client.hazards()
                    me=client.player()
                    if world.frame!=f or me.frame!=f or world.bullet_count!=len(world.bullets):
                        raise ValueError((seed,f,"label boundary"))
                    danger,flow=local_truth(world,origin)
                    data["rgb"].append(np.concatenate((prev,cropped(block.pixels(),origin)),axis=0))
                    data["danger"].append(danger)
                    data["flow"].append(flow)
                    data["player"].append(np.array(me.position[:2])-origin)
                    data["state"].append(me.player_state)
                    data["frame"].append(f)
                    data["center"].append(origin)
                    data["hash"].append(h)
                    prev=None
    finally:
        if block is not None:block.close()
        client.close()
        for p in Path("/dev/shm").glob(f"{name}*"):p.unlink(missing_ok=True)
    sound.append(pilot.audit(game))
    target=out/f"seed{seed}.npz"
    np.savez_compressed(target,**{k:np.stack(v) for k,v in data.items()})
    pilot.atomic_json(out/f"seed{seed}.json",{"rows":len(data["frame"]),"seed":seed,"stage":ep["stage_start"],
                     "sha256":pilot.sha(target),"coarse_locator_sha":ep["checkpoint_sha256"],"audio":sound})
    print(seed,len(data["frame"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","base","out"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA or any((a.out/f"seed{s}.json").exists() for s in a.seeds):
        raise ValueError(a.out)
    torch.set_num_threads(1)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda seed:collect(a.source,a.base,a.out,seed),a.seeds))
