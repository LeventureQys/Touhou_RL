"""Aim at ordinary enemies from the boxed field, using real enemy centers for training."""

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
from tools.rl.v901_rescue_student import RescueStudent


class EnemyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine=nn.Sequential(nn.Conv2d(5,20,5,2,2),nn.ReLU(),nn.Conv2d(20,20,3,padding=1),nn.ReLU())
        self.context=nn.Sequential(nn.Conv2d(20,32,3,2,1),nn.ReLU(),nn.Conv2d(32,32,3,padding=2,dilation=2),
                                   nn.ReLU(),nn.Conv2d(32,32,3,padding=3,dilation=3),nn.ReLU())
        self.output=nn.Sequential(nn.Conv2d(52,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,1,1))

    def forward(self,play):
        fine=self.fine(torch.cat((play,play[:,-1:]-play[:,:1]),1))
        ctx=F.interpolate(self.context(fine),scale_factor=2,mode="bilinear",align_corners=False)
        return self.output(torch.cat((fine,ctx),1))


def closest(score,players):
    n,_,height,width=score.shape
    y,x=torch.meshgrid(torch.arange(height,device=score.device),torch.arange(width,device=score.device),indexing="ij")
    xy=torch.stack((x*8+3.5,y*8+3.5),-1)
    prob=score[:,0].sigmoid()
    maxima=(F.max_pool2d(prob[:,None],5,1,2)[:,0]==prob)&(prob>.50)
    distance=(xy-players[:,None,None]).norm(dim=-1)+(1-prob)*18
    idx=distance.masked_fill(~maxima,1e6).reshape(n,-1).argmin(1)
    return xy.reshape(-1,2)[idx],maxima.reshape(n,-1).any(1)


class EnemyStudent(RescueStudent):
    def __init__(self):
        super().__init__()
        self.enemies=EnemyDetector()
        self.register_buffer("target_mix",torch.tensor(1.))

    def wave_target_x(self,play,player):
        target,visible=closest(self.enemies(play),player[None])
        return player[0].lerp(target[0,0],self.target_mix) if visible.item() else player[0]


def data(source,references):
    plan=json.loads((source/"plan.json").read_text())
    parts=[]
    for stage,seed in plan["cells"]:
        tag=f"s{stage}seed{seed}"
        r=json.loads((source/f"{tag}.json").read_text())
        pixels=ROOT/".tmp_v400_d1/d1/shards"/r["shard"]/"obs/play96x112.npy"
        labels=source/f"{tag}.npz"
        ref=references[stage]/f"{tag}.npz"
        meta=json.loads((references[stage]/f"{tag}.json").read_text())
        if pilot.sha(labels)!=r["sha256"] or pilot.sha(pixels)!=r["play_sha256"] or pilot.sha(ref)!=meta["sha256"]:
            raise ValueError(tag)
        with np.load(labels) as d,np.load(ref) as reference:
            ix=np.searchsorted(reference["frame"],d["frame"])
            if not np.array_equal(reference["obs_row"][ix],d["obs_row"]):
                raise ValueError((tag,"player alignment"))
            parts.append((np.load(pixels,mmap_mode="r")[d["obs_row"]],np.unpackbits(d["centers"],axis=-1),
                          reference["player"][ix],d["nearest"],np.full(len(ix),[stage,seed] in plan["held"])))
    return [torch.from_numpy(np.concatenate(cols)) for cols in zip(*parts)]


def fit(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(909)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base=args.base/"rescue_1.pt"
    expected=next(m["sha256"] for m in json.loads((args.base/"training.json").read_text())["models"] if m["arm"]=="rescue")
    if pilot.sha(base)!=expected:
        raise ValueError(base)
    pilot.atomic_json(args.out/"plan.json",{"parent":expected,"sources":str(args.source),
                      "validation":[[0,6],[1,6],[2,15]],"updates":2000,
                      "wave_target":"nearest detected enemy; stay on current x if none is visible"})
    net=EnemyStudent().to(device)
    missing,extra=net.load_state_dict(torch.load(base,map_location=device,weights_only=True),strict=False)
    if extra or any(k!="target_mix" and not k.startswith("enemies.") for k in missing):
        raise ValueError((missing,extra))
    x,centers,players,targets,hold=(t.to(device) for t in data(args.source,[args.first,args.second,args.third]))
    train=torch.where(~hold)[0]
    val=torch.where(hold)[0]
    opt=torch.optim.AdamW(net.enemies.parameters(),lr=.0008)
    for step in range(2000):
        ix=train[torch.randint(len(train),(40,),device=device)]
        batch=x[ix].float()/255.
        y=centers[ix,None].float()
        if torch.rand(())<.5:
            batch,y=batch.flip(-1),y.flip(-1)
        # Neighbouring cells are ambiguous at the engine/render alignment boundary.
        soft=torch.maximum(y,F.max_pool2d(y,3,1,1)*.35)
        logits=net.enemies(batch)
        prob=logits.sigmoid()
        loss=(F.binary_cross_entropy_with_logits(logits,soft,reduction="none")*
              (1+30*soft)*(prob-soft).abs().pow(1.2)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        outputs=[closest(net.enemies(x[ix].float()/255.),players[ix]) for ix in val.split(64)]
        pts,seen=(torch.cat(t) for t in zip(*outputs))
        truth=targets[val,0]>=0
        predicted=torch.where(seen,pts[:,0],players[val,0])
        mae=(predicted[truth]-targets[val,0][truth]).abs().mean().item()
        baseline=(players[val,0][truth]-targets[val,0][truth]).abs().mean().item()
        metrics={"screens":len(val),"true_present":int(truth.sum()),"tp":int((truth&seen).sum()),
                 "fp":int((~truth&seen).sum()),"tn":int((~truth&~seen).sum()),"fn":int((truth&~seen).sum()),
                 "nearest_x_mae":mae,"stay_x_mae":baseline}
    results=[]
    for name,blend in (("enemyhalf",.50),("enemyfull",1.)):
        net.target_mix.fill_(blend)
        path=args.out/f"{name}_1.pt"
        torch.save(net.state_dict(),path)
        results.append({"arm":name,"init":1,"sha256":pilot.sha(path)})
    pilot.atomic_json(args.out/"training.json",{"architecture":"enemy_student","models":results,
                      "train_rows":len(train),"validation":metrics})
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","first","second","third","base","out"):
        p.add_argument(f"--{arg}",required=True,type=Path)
    torch.set_num_threads(1)
    fit(p.parse_args())
