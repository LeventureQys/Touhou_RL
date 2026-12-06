"""Learn a visual movement-risk correction from actual alternative engine outcomes."""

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


class ActionStudent(FlightStudent):
    def __init__(self):
        super().__init__()
        self.action_risk=nn.Sequential(nn.Linear(65,48),nn.LayerNorm(48),nn.ReLU(),
                                      nn.Linear(48,32),nn.ReLU(),nn.Linear(32,3))
        self.register_buffer("intervene",torch.tensor(.45))

    def features(self,logits,entities):
        b=len(logits)
        idx=entities.flatten(2).argmax(2)
        players=torch.stack(((idx[:,0]%48)*8+3.5,(idx[:,0]//48)*8+3.5),1)
        times=logits.new_tensor([2.,6.,10.,14.,18.,22.,28.])
        path=players[:,None,None,:]+self.velocities[None,:,None,:]*times[None,None,:,None]
        path[:,:,:,0].clamp_(8,376)
        path[:,:,:,1].clamp_(16,432)
        grid=(path+.5)/logits.new_tensor([384.,448.])*2-1
        prob=logits.sigmoid()
        maps=torch.cat((prob,F.max_pool2d(prob,3,1,1)),1)
        sampled=F.grid_sample(maps,grid,align_corners=False).transpose(1,2).flatten(2)
        start=players[:,None].expand(b,18,2)/logits.new_tensor([384.,448.])
        end=path[:,:,-1]/logits.new_tensor([384.,448.])
        velocity=self.velocities[None].expand(b,18,2)/4
        focus=(torch.arange(18,device=logits.device)>=9)[None,:,None].expand(b,18,1)
        border=torch.minimum(end,1-end)
        return torch.cat((sampled,start,end,velocity,focus,border),2)

    @torch.inference_mode()
    def act(self,play,hud,history):
        bullets,spots,_=self.forecast(play*255.)
        prior,bomb=self.choose(play,bullets,spots)
        probabilities=self.action_risk(self.features(bullets,spots))[0].sigmoid()
        danger=probabilities@play.new_tensor([.45,.35,.20])
        if danger[prior]>self.intervene:
            distance=(self.velocities-self.velocities[prior]).norm(dim=1)
            best=(danger+.025*distance).argmin().item()
            if danger[best]+.13<danger[prior]:
                self.heading=best
                return best,bomb
        return prior,bomb


def fit(source,trials,base,out):
    out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((source/"plan.json").read_text())
    pilot.atomic_json(out/"plan.json",{"training_source":str(trials),"validation":plan["validation"],
                     "horizons":[16,32,48],"thresholds":[.35,.55],"correction":"movement only",
                     "base":str(base),"metrics":"held-out action outcomes and natural stage transitions"})
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(905)
    net=ActionStudent().to(device)
    parent=base/"flight45_1.pt"
    meta=json.loads((base/"training.json").read_text())
    if pilot.sha(parent)!=next(r["sha256"] for r in meta["models"] if r["arm"]=="flight45"):
        raise ValueError(parent)
    missing,extra=net.load_state_dict(torch.load(parent,weights_only=True,map_location=device),strict=False)
    if extra or any(k!="intervene" and not k.startswith("action_risk.") for k in missing):
        raise ValueError((missing,extra))
    all_features,all_hits,groups=[],[],[]
    mirror=torch.tensor([0,1,8,7,6,5,4,3,2,9,10,17,16,15,14,13,12,11],device=device)
    for _,seed in plan["cells"]:
        labels=json.loads((trials/f"seed{seed}.json").read_text())
        path=source/"eval"/f"{seed}_flight45_1/onpolicy.npz"
        if labels["source_sha"]!=pilot.sha(path):
            raise ValueError(path)
        rows=labels["rows"]
        with np.load(path) as d:
            ix=[r["ix"] for r in rows]
            if d["hash"][ix].tolist()!=[r["hash"] for r in rows]:
                raise ValueError((seed,"screen alignment"))
            x=torch.from_numpy(d["screen"][ix]).to(device)
        first=torch.tensor([[1000 if hit is None else hit for hit in r["hit_by"]] for r in rows],device=device)
        for flip in ((False,True) if seed not in plan["validation"] else (False,)):
            actual=first[:,mirror] if flip else first
            with torch.no_grad():
                features=[]
                for batch in x.split(16):
                    logits,spots,_=net.forecast(batch.flip(-1) if flip else batch)
                    features.append(net.features(logits,spots))
            all_features.append(torch.cat(features))
            all_hits.append((actual[:,:,None]<=actual.new_tensor([16,32,48])).float())
            groups.extend([seed]*len(rows))
    features,hits=torch.cat(all_features),torch.cat(all_hits)
    valid=torch.tensor([s in plan["validation"] for s in groups],device=device)
    train=torch.where(~valid)[0]
    opt=torch.optim.AdamW(net.action_risk.parameters(),lr=.001)
    for _ in range(1000):
        ix=train[torch.randint(len(train),(32,),device=device)]
        raw=net.action_risk(features[ix])
        loss=F.binary_cross_entropy_with_logits(raw,hits[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        truth=hits[valid].bool()
        prob=net.action_risk(features[valid]).sigmoid()
        pred=prob>.5
        choice=prob[:,:,1].argmin(1)
        mixed=truth[:,:,1].any(1)&(~truth[:,:,1]).any(1)
        row=torch.arange(len(choice),device=device)
        metrics={"states":len(choice),"mixed_at_32":int(mixed.sum()),
                 "safe_choices_on_mixed":int((mixed&~truth[row,choice,1]).sum()),
                 "tp":(pred&truth).sum((0,1)).tolist(),"fp":(pred&~truth).sum((0,1)).tolist(),
                 "fn":(~pred&truth).sum((0,1)).tolist(),"tn":(~pred&~truth).sum((0,1)).tolist()}
    models=[]
    for name,threshold in (("risk35",.35),("risk55",.55)):
        net.intervene.fill_(threshold)
        path=out/f"{name}_1.pt"
        torch.save(net.state_dict(),path)
        models.append({"arm":name,"init":1,"sha256":pilot.sha(path)})
    pilot.atomic_json(out/"training.json",{"architecture":"action_student","models":models,
                      "validation":metrics,"training_states_including_mirror":len(train)})
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","trials","base","out"):
        p.add_argument(f"--{name}",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    fit(a.source,a.trials,a.base,a.out)
