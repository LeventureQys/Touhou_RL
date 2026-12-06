"""Use a visual stage classifier to carry two frozen policies through one game."""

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
from tools.rl.v901_action_student import ActionStudent


def reduce_screen(frames):
    return F.avg_pool2d(torch.cat((frames[:,-1:],frames[:,-1:]-frames[:,:1]),1),2)


class RoutedStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.opening=RescueStudent()
        self.second=ActionStudent()
        self.scene=nn.Sequential(nn.Conv2d(2,16,5,2,2),nn.ReLU(),nn.Conv2d(16,24,3,2,1),nn.ReLU(),
                                 nn.Conv2d(24,32,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
                                 nn.Flatten(),nn.Linear(512,64),nn.ReLU(),nn.Linear(64,1))
        self.streak=0
        self.switched=False

    @torch.inference_mode()
    def act(self,play,hud,history):
        if not self.switched:
            score=self.scene(reduce_screen(play)).item()
            self.streak=self.streak+1 if score>4.6 else 0
            self.switched=self.streak>=16
        policy=self.second if self.switched else self.opening
        return policy.act(play,hud,history)


def data(root,stage2,learner):
    samples,stages,held,segments=[],[],[],[]
    def add(x,y,v):
        parts=[]
        for batch in torch.from_numpy(x).split(64):
            parts.append(reduce_screen(batch.float()/255.))
        samples.append(torch.cat(parts))
        stages.append(torch.tensor(y,dtype=torch.float32))
        held.append(torch.full((len(x),),v,dtype=torch.bool))
        segments.append(len(x))
    for stage,src,seeds in ((0,root,range(1,7)),(1,stage2,(2,3,4,5,6,7))):
        for seed in seeds:
            tag=f"s{stage}seed{seed}"
            meta=json.loads((src/f"{tag}.json").read_text())
            px=ROOT/".tmp_v400_d1/d1/shards"/meta["shard"]/"obs/play96x112.npy"
            if pilot.sha(px)!=meta["play_sha256"]:raise ValueError(px)
            with np.load(src/f"{tag}.npz") as d:
                ix=d["obs_row"][::2]
                add(np.load(px,mmap_mode="r")[ix],np.full(len(ix),stage),seed==6)
    plan=json.loads((learner/"plan.json").read_text())
    for _,seed in plan["cells"]:
        folder=learner/"eval"/f"{seed}_flight45_1"
        path=folder/"onpolicy.npz"
        if pilot.sha(path)!=json.loads((folder/"onpolicy.json").read_text())["sha256"]:
            raise ValueError(path)
        with np.load(path) as d:
            add(d["screen"][::2],d["stage"][::2],seed in plan["validation"])
    return torch.cat(samples),torch.cat(stages),torch.cat(held),segments


def load_parent(module,root,name):
    path=root/f"{name}_1.pt"
    meta=json.loads((root/"training.json").read_text())
    digest=pilot.sha(path)
    if digest!=next(r["sha256"] for r in meta["models"] if r["arm"]==name):
        raise ValueError(path)
    module.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return digest


def fit(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(907)
    net=RoutedStudent()
    first=load_parent(net.opening,args.first,"rescue")
    second=load_parent(net.second,args.second,"risk55")
    pilot.atomic_json(out/"plan.json",{"parents":[first,second],"routing":"16 consecutive visual votes above logit 4.6",
                     "training_labels":"stage counter from real screen corpus","held_out":[6,446,454],
                     "external_panel":"carrydev before any new-seed promotion"})
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.scene.to(device)
    x,y,hold,segments=data(args.truth,args.stage2,args.learner)
    x,y,hold=(t.to(device) for t in (x,y,hold))
    train=torch.where(~hold)[0]
    opt=torch.optim.AdamW(net.scene.parameters(),lr=.0008)
    for _ in range(1400):
        ix=train[torch.randint(len(train),(64,),device=device)]
        batch=x[ix]
        if torch.rand(())<.5:batch=batch.flip(-1)
        loss=F.binary_cross_entropy_with_logits(net.scene(batch).flatten(),y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits=torch.cat([net.scene(b).flatten() for b in x.split(128)])
        pred=logits[hold]>4.6
        truth=y[hold].bool()
        # Held-out sources are sampled every 16 game frames here.
        held_runs=[]
        offset=0
        for length in segments:
            sl=slice(offset,offset+length)
            if hold[offset]:
                high=(logits[sl]>4.6).tolist()
                labels=y[sl].tolist()
                streak=0
                longest=0
                for candidate,label in zip(high,labels):
                    streak=streak+1 if candidate and label==0 else 0
                    longest=max(longest,streak)
                held_runs.append(longest)
            offset+=length
        metrics={"tp":int((pred&truth).sum()),"tn":int((~pred&~truth).sum()),
                 "fp":int((pred&~truth).sum()),"fn":int((~pred&truth).sum()),
                 "longest_false_positive_streak_by_held_segment_16f":held_runs}
    path=out/"routed_1.pt"
    torch.save(net.cpu().state_dict(),path)
    pilot.atomic_json(out/"training.json",{"architecture":"routed_student","training_rows":len(train),
                      "models":[{"arm":"routed","init":1,"sha256":pilot.sha(path)}],"validation":metrics})
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("truth","stage2","learner","first","second","out"):
        p.add_argument(f"--{k}",required=True,type=Path)
    torch.set_num_threads(1)
    fit(p.parse_args())
