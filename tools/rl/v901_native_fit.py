"""Measure bullet segmentation, velocity and player localization on matched native crops."""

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


class LocalVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine=nn.Sequential(nn.Conv2d(9,20,3,padding=1),nn.ReLU(),nn.Conv2d(20,20,3,padding=1),nn.ReLU())
        self.context=nn.Sequential(nn.Conv2d(20,32,3,stride=2,padding=1),nn.ReLU(),
                    nn.Conv2d(32,32,3,padding=2,dilation=2),nn.ReLU(),
                    nn.Conv2d(32,32,3,padding=3,dilation=3),nn.ReLU())
        self.head=nn.Sequential(nn.Conv2d(52,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,4,1))

    def forward(self,frames):
        frames=frames.float()/255
        fine=self.fine(torch.cat((frames,frames[:,3:]-frames[:,:3]),1))
        ctx=F.interpolate(self.context(fine),scale_factor=2,mode="bilinear",align_corners=False)
        y=self.head(torch.cat((fine,ctx),1))
        return y[:,0],y[:,1:3]*4,y[:,3]


def gray_pair(screen,origin):
    x,y=origin//4
    x0,y0=max(0,x),max(0,y)
    x1,y1=min(96,x+32),min(112,y+32)
    data=np.zeros((2,32,32),np.uint8)
    data[:,y0-y:y1-y,x0-x:x1-x]=screen[[1,3],y0:y1,x0:x1]
    return data.repeat(3,0).repeat(2,1).repeat(2,2)


def load(source,raw,seeds,device):
    items=[]
    for seed in seeds:
        path=raw/f"seed{seed}.npz"
        meta=json.loads((raw/f"seed{seed}.json").read_text())
        if pilot.sha(path)!=meta["sha256"]:raise ValueError(path)
        folder=source/"eval"/f"{seed}_flight45_1"
        with np.load(folder/"onpolicy.npz") as ref,np.load(path) as d:
            ix=np.searchsorted(ref["frame"],d["frame"])
            if not np.array_equal(ref["hash"][ix],d["hash"]):raise ValueError((seed,"gray matching"))
            controls=np.stack([gray_pair(screen,origin) for screen,origin in zip(ref["screen"][ix],d["center"])])
            coords=d["player"].astype(np.float32)
            visible=np.isin(d["state"],[0,3]) & np.all((coords>=0)&(coords<128),axis=1)
            items.append((d["rgb"],controls,np.unpackbits(d["danger"],axis=-1),d["flow"],
                          coords,visible,np.full(len(ix),seed)))
    return [torch.from_numpy(np.concatenate(c)).to(device) for c in zip(*items)]


def fit(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    roots=(441,449,442,450,443,451,446,454)
    pilot.atomic_json(out/"plan.json",{"roots":roots,"held":[446,454],"inputs":["two native RGB 2px crops",
                      "two matched grayscale 4px crops"],"crop_source":"frozen visual locator",
                      "targets":["lethal bullet occupancy","bullet velocity","player location"],"steps":1600})
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rgb,gray,occ,velocity,positions,visible,seeds=load(args.source,args.raw,roots,device)
    held=(seeds==446)|(seeds==454)
    train=torch.where(~held)[0]
    val=torch.where(held)[0]
    gy,gx=torch.meshgrid(torch.arange(64,device=device),torch.arange(64,device=device),indexing="ij")
    models={}
    for arm,x in (("gray",gray),("rgb",rgb)):
        torch.manual_seed(908)
        net=LocalVision().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.0009)
        for _ in range(1600):
            ix=train[torch.randint(len(train),(32,),device=device)]
            batch=x[ix]
            mask=occ[ix].float()
            flow=velocity[ix].float()
            xy=positions[ix].clone()
            if torch.rand(())<.5:
                batch,mask,flow=batch.flip(-1),mask.flip(-1),flow.flip(-1)
                flow[:,0]*=-1
                xy[:,0]=127-xy[:,0]
            score,pred_flow,loc=net(batch)
            prob=score.sigmoid()
            focal=(F.binary_cross_entropy_with_logits(score,mask,reduction="none")*
                   (mask*5+1)*(mask-prob).abs().pow(1.5)).mean()
            dice=1-(2*(prob*mask).sum()+1)/((prob+mask).sum()+1)
            flow_loss=(F.smooth_l1_loss(pred_flow,flow,reduction="none")*mask[:,None]).sum()/(2*mask.sum()).clamp_min(1)
            xy=(xy-.5)/2
            ds=(gx-xy[:,0,None,None])**2+(gy-xy[:,1,None,None])**2
            heat=(-ds.flatten(1)/2).softmax(1)
            player_ce=-(heat*loc.flatten(1).log_softmax(1)).sum(1)
            player_loss=(player_ce*visible[ix]).sum()/visible[ix].sum().clamp_min(1)
            loss=3*focal+dice+.12*flow_loss+.12*player_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            sums=torch.zeros(5,device=device)
            errs=[]
            for ix in val.split(48):
                score,flow,loc=net(x[ix])
                pred=score>0
                truth=occ[ix].bool()
                sums+=torch.stack(((pred&truth).sum(),pred.sum(),truth.sum(),
                    ((flow-velocity[ix]).norm(dim=1)*truth).sum(),truth.sum()))
                cell=loc.flatten(1).argmax(1)
                xy=torch.stack(((cell%64)*2+.5,(cell//64)*2+.5),1)
                errs.append((xy-positions[ix]).norm(dim=1)[visible[ix]])
            errors=torch.cat(errs)
            precision=(sums[0]/sums[1].clamp_min(1)).item()
            recall=(sums[0]/sums[2].clamp_min(1)).item()
            metrics={"precision":precision,"recall":recall,"f1":2*precision*recall/max(1e-9,precision+recall),
                     "velocity_error_px_per_frame":(sums[3]/sums[4].clamp_min(1)).item(),
                     "player_median_px":errors.median().item(),"player_p90_px":errors.quantile(.9).item()}
        path=out/f"{arm}.pt"
        torch.save(net.cpu().state_dict(),path)
        models[arm]={"sha256":pilot.sha(path),"metrics":metrics}
        print(arm,metrics,flush=True)
    pilot.atomic_json(out/"probe.json",{"training_rows":len(train),"validation_rows":len(val),"models":models})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","raw","out"):
        p.add_argument(f"--{k}",required=True,type=Path)
    torch.set_num_threads(1)
    fit(p.parse_args())
