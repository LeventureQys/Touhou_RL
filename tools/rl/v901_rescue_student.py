"""Learn the visible hit window in which paired engine branches verified a rescue."""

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


class HitDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(5,20,5,stride=2,padding=2),nn.ReLU(),
                                  nn.Conv2d(20,24,3,padding=1),nn.ReLU(),
                                  nn.Conv2d(24,32,5,padding=4,dilation=2),nn.ReLU(),
                                  nn.Conv2d(32,24,5,padding=4,dilation=2),nn.ReLU(),
                                  nn.Conv2d(24,1,1))

    def forward(self,play):
        return self.layers(torch.cat((play,2*(play[:,-1:]-play[:,:1])),1))[:,0]


class RescueStudent(FlightStudent):
    def __init__(self):
        super().__init__()
        self.hit_detector=HitDetector()
        self.rescue_delay=0

    @torch.inference_mode()
    def act(self,play,hud,history):
        move,bomb=super().act(play,hud,history)
        self.rescue_delay=max(0,self.rescue_delay-1)
        if self.rescue_delay==0 and self.hit_detector(play).amax().sigmoid().item()>=.90:
            bomb=1
            self.rescue_delay=20
        return move,bomb


def fit(source,trials,base,out,learner=None,learner_trials=None):
    out.mkdir(parents=True,exist_ok=False)
    if (learner is None)!=(learner_trials is None):
        raise ValueError("learner images and paired outcomes must be supplied together")
    validation=[427,428]
    if learner is not None:
        validation.extend(json.loads((learner/"plan.json").read_text())["validation"])
    pilot.atomic_json(out/"plan.json",{"train":list(range(421,427)),"validation":[427,428],
        "learner_source":str(learner) if learner else None,"all_validation_roots":validation,
        "threshold":.90,"positive":"paired branches verify fewer deaths after 80 frames",
        "arms":{"reserve":"bomb on visible confirmed hit signature","rescue":"also allow flight45 ordinary bombs"}})
    torch.manual_seed(904)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    screens,labels,xy,groups=[],[],[],[]
    for seed in range(421,429):
        folder=source/"eval"/f"{seed}_aimdry_1"
        trial=json.loads((trials/f"seed{seed}.json").read_text())
        if pilot.sha(folder/"hit_images.npy")!=trial["source_images"]:
            raise ValueError(folder)
        saved={r["frame"]:r["saved"] for r in trial["rows"]}
        meta=json.loads((folder/"hit_labels.json").read_text())
        imgs=np.load(folder/"hit_images.npy")
        if len(meta)!=len(imgs):
            raise ValueError(seed)
        screens.append(imgs)
        labels.extend(saved.get(r["frame"],False) for r in meta)
        xy.extend(r["xy"] for r in meta)
        groups.extend([seed]*len(meta))
    if learner is not None:
        for stage,seed in json.loads((learner/"plan.json").read_text())["cells"]:
            folder=learner/"eval"/f"{seed}_flight45_1"
            trial=json.loads((learner_trials/f"seed{seed}.json").read_text())
            path=folder/"onpolicy.npz"
            if pilot.sha(path)!=trial["source_images"]:
                raise ValueError(path)
            saved={r["frame"]:r["saved"] for r in trial["rows"]}
            post={r["frame"]+r["frames_per_decision"]:r for r in
                  map(json.loads,(folder/"decisions.jsonl").read_bytes().splitlines()[1:])}
            with np.load(path) as d:
                selected=[]
                for ix,frame in enumerate(d["frame"].tolist()):
                    state=post.get(frame)
                    if state is None or state["stage"]!=stage:
                        continue
                    # Unqueried hit windows may still accept a rescue.
                    if state["player"]["player_state"]==2 and frame not in saved:
                        continue
                    selected.append(ix)
                    labels.append(saved.get(frame,False))
                    groups.append(seed)
                screens.append(d["screen"][selected])
                xy.extend(d["player"][selected].tolist())
    x=torch.from_numpy(np.concatenate(screens)).to(device)
    y=torch.tensor(labels,device=device)
    pos=torch.tensor(xy,device=device)
    seeds=torch.tensor(groups,device=device)
    net=RescueStudent().to(device)
    parent=base/"flight45_1.pt"
    meta=json.loads((base/"training.json").read_text())
    if pilot.sha(parent)!=next(r["sha256"] for r in meta["models"] if r["arm"]=="flight45"):
        raise ValueError(parent)
    missing,extra=net.load_state_dict(torch.load(parent,weights_only=True,map_location=device),strict=False)
    if extra or any(not k.startswith("hit_detector.") for k in missing):
        raise ValueError((missing,extra))
    held=torch.isin(seeds,seeds.new_tensor(validation))
    positives=torch.where(~held&y)[0]
    negatives=torch.where(~held&~y)[0]
    valid=torch.where(held)[0]
    opt=torch.optim.AdamW(net.hit_detector.parameters(),lr=.0007)
    gy,gx=torch.meshgrid(torch.arange(56,device=device),torch.arange(48,device=device),indexing="ij")
    for _ in range(1200):
        ix=torch.cat((positives[torch.randint(len(positives),(12,),device=device)],
                      negatives[torch.randint(len(negatives),(28,),device=device)]))
        batch=x[ix].float()/255
        target=pos[ix[:12]].clone()
        if torch.rand(())<.5:
            batch=batch.flip(-1)
            target[:,0]=383-target[:,0]
        shift=torch.randint(-3,4,(2,)).tolist()
        batch=batch.roll((shift[1],shift[0]),(2,3))
        target+=target.new_tensor(shift)*4
        target=(target-3.5)/8
        dist=(gx-target[:,0,None,None])**2+(gy-target[:,1,None,None])**2
        output=net.hit_detector(batch)
        near=output[:12].masked_fill(dist>9,-30).flatten(1).amax(1)
        far=output[:12].masked_fill(dist<36,-30).flatten(1).amax(1)
        background=output[12:].flatten(1).topk(4).values
        loss=F.softplus(-near).mean()+F.softplus(background).mean()+.35*F.softplus(far).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        pred=torch.cat([net.hit_detector(x[ix].float()/255).flatten(1).amax(1) for ix in valid.split(40)]).sigmoid()>=.90
        truth=y[valid]
        metrics={"tp":int((pred&truth).sum()),"tn":int((~pred&~truth).sum()),
                 "fp":int((pred&~truth).sum()),"fn":int((~pred&truth).sum())}
    models=[]
    for arm,threshold in (("reserve",2.),("rescue",.45)):
        net.bomb_risk.fill_(threshold)
        path=out/f"{arm}_1.pt"
        torch.save(net.state_dict(),path)
        models.append({"arm":arm,"init":1,"sha256":pilot.sha(path)})
    pilot.atomic_json(out/"training.json",{"architecture":"rescue_student","models":models,
                     "validation":metrics,"positive_training_rows":len(positives),
                     "negative_training_rows":len(negatives)})
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","trials","base","out"):
        p.add_argument(f"--{k}",required=True,type=Path)
    p.add_argument("--learner",type=Path)
    p.add_argument("--learner-trials",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    fit(a.source,a.trials,a.base,a.out,a.learner,a.learner_trials)
