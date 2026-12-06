"""Distill future teacher positions into a visual navigation target."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_flight_student import FlightStudent


class WaypointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_view=nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(4,16,5,2,2),nn.ReLU(),
             nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.Conv2d(32,32,3,2,1),nn.ReLU(),
             nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.local_view=nn.Sequential(nn.Conv2d(4,16,3,2,1),nn.ReLU(),
             nn.Conv2d(16,24,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten())
        self.delta=nn.Sequential(nn.Linear(730,128),nn.ReLU(),nn.Linear(128,4),nn.Tanh())
        y,x=torch.meshgrid(torch.arange(-24,25,2),torch.arange(-24,25,2),indexing="ij")
        self.register_buffer("offset",torch.stack((x,y),2).float()*4)

    def forward(self,play,xy):
        size=play.new_tensor([384.,448.])
        grid=(xy[:,None,None,:]+self.offset+.5)/size*2-1
        crop=F.grid_sample(play,grid,align_corners=False,padding_mode="border")
        inp=torch.cat((self.global_view(play),self.local_view(crop),xy/size),1)
        return self.delta(inp).reshape(-1,2,2)*96.


class WaypointStudent(FlightStudent):
    def __init__(self):
        super().__init__()
        self.navigator=WaypointNet()
        self.register_buffer("blend",torch.tensor(.7))

    @torch.inference_mode()
    def act(self,play,hud,history):
        bullets,spots,_=self.forecast(play*255.)
        idx=spots[:,0].flatten(1).argmax(1)
        position=torch.stack(((idx%48)*8+3.5,(idx//48)*8+3.5),dim=1)
        horizon=self.navigator(play,position)[0]
        target=position[0]+.35*horizon[0]+.65*horizon[1]
        return self.choose(play,bullets,spots,waypoint=target,blend=self.blend.item())


def data(root,stage2,tail):
    parts=[]
    def add(images,coords,hold):
        # Eight frames between samples. Use the teacher's real 24/64-frame destinations.
        n=len(coords)-8
        delta=np.stack((coords[3:3+n]-coords[:n],coords[8:]-coords[:n]),1)
        parts.append((images[:n],coords[:n].astype(np.float32),delta.astype(np.float32),np.full(n,hold,bool)))
    for stage,src,seeds in ((0,root,range(1,7)),(1,stage2,(2,3,4,5,6,7))):
        for seed in seeds:
            tag=f"s{stage}seed{seed}"
            meta=json.loads((src/f"{tag}.json").read_text())
            path=src/f"{tag}.npz"
            pixels=ROOT/".tmp_v400_d1/d1/shards"/meta["shard"]/"obs/play96x112.npy"
            if pilot.sha(path)!=meta["sha256"] or pilot.sha(pixels)!=meta["play_sha256"]:
                raise ValueError(path)
            with np.load(path) as d:
                if not np.all(np.diff(d["frame"])==8):
                    raise ValueError(tag)
                add(np.load(pixels,mmap_mode="r")[d["obs_row"]],d["player"],seed==6)
    for seed in (2,3):
        folder=tail/f"seed{seed}"
        meta=json.loads((folder/"render.json").read_text())
        if pilot.sha(folder/"tail.npz")!=meta["sha256"]:
            raise ValueError(folder)
        with np.load(folder/"tail.npz") as d:
            add(d["screen"],d["player"],seed==3)
    return tuple(torch.from_numpy(np.concatenate(cols)) for cols in zip(*parts))


def fit(root,stage2,tail,base,out):
    out.mkdir(parents=True,exist_ok=False)
    pilot.atomic_json(out/"plan.json",{"stages":[0,1],"supervision":"actual 24- and 64-frame teacher displacement",
                      "holdout":"root 6 on both main segments; seed 3 on late segment",
                      "late_train":2,"updates":2000,"blend":[.50,.85],"base":str(base)})
    torch.manual_seed(906)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x,xy,delta,hold=(v.to(device) for v in data(root,stage2,tail))
    net=WaypointStudent().to(device)
    parent=base/"flight45_1.pt"
    meta=json.loads((base/"training.json").read_text())
    if pilot.sha(parent)!=next(r["sha256"] for r in meta["models"] if r["arm"]=="flight45"):
        raise ValueError(parent)
    missing,extra=net.load_state_dict(torch.load(parent,weights_only=True,map_location=device),strict=False)
    if extra or any(k!="blend" and not k.startswith("navigator.") for k in missing):
        raise ValueError((missing,extra))
    train=torch.where(~hold)[0]
    valid=torch.where(hold)[0][::2]
    opt=torch.optim.AdamW(net.navigator.parameters(),lr=.0007)
    for _ in range(2000):
        ix=train[torch.randint(len(train),(40,),device=device)]
        batch=x[ix].float()/255
        pos=xy[ix].clone()
        target=delta[ix].clone()
        if torch.rand(())<.5:
            batch=batch.flip(-1)
            pos[:,0]=383-pos[:,0]
            target[:,:,0]*=-1
        pred=net.navigator(batch,pos+torch.randn_like(pos)*4.)
        loss=F.smooth_l1_loss(pred/24,target/24,beta=.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p=torch.cat([net.navigator(x[ix].float()/255,xy[ix]) for ix in valid.split(48)])
        metrics={"samples":len(valid),"median_error_px":(p-delta[valid]).norm(dim=2).median(0).values.tolist(),
                 "mae_distance_px":(p-delta[valid]).norm(dim=2).mean(0).tolist(),
                 "stationary_mae_distance_px":delta[valid].norm(dim=2).mean(0).tolist()}
    models=[]
    for name,blend in (("way50",.5),("way85",.85)):
        net.blend.fill_(blend)
        path=out/f"{name}_1.pt"
        torch.save(net.state_dict(),path)
        models.append({"arm":name,"init":1,"sha256":pilot.sha(path)})
    pilot.atomic_json(out/"training.json",{"architecture":"waypoint_student","models":models,
                      "training_rows":len(train),"validation":metrics})
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("truth","stage2","tail","base","out"):
        p.add_argument(f"--{k}",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    fit(a.truth,a.stage2,a.tail,a.base,a.out)
