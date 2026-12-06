"""Forecast actual projectile occupancy and select short evasive moves from pixels."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_aim import AimStudent


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,3,stride=stride,padding=1),nn.ReLU(),
                         nn.Conv2d(cout,cout,3,padding=1),nn.ReLU())


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = block(5,16)
        self.mid = block(16,24,2)
        self.coarse = block(24,40,2)
        self.context = nn.Sequential(nn.Conv2d(40,40,3,dilation=2,padding=2),nn.ReLU())
        self.decode_mid = block(64,24)
        self.decode_fine = block(40,16)
        self.occupancy = nn.Conv2d(16,4,1)
        self.entities = nn.Conv2d(24,2,1)
        self.motion = nn.Sequential(nn.AdaptiveAvgPool2d((7,6)),nn.Flatten(),
                                    nn.Linear(40*7*6,128),nn.ReLU(),nn.Linear(128,18))

    def forward(self, screen):
        x = screen.float()/255
        fine = self.fine(torch.cat((x, (x[:,-1:]-x[:,:1])*2),dim=1))
        middle = self.mid(fine)
        deep = self.context(self.coarse(middle))
        mid = self.decode_mid(torch.cat((middle,F.interpolate(deep,scale_factor=2,mode="nearest")),1))
        output = self.decode_fine(torch.cat((fine,F.interpolate(mid,scale_factor=2,mode="nearest")),1))
        return self.occupancy(output),self.entities(mid),self.motion(deep)


def dataset(root, seeds, stage=0):
    parts = []
    for seed in seeds:
        prefix = f"s{stage}seed{seed}"
        meta = json.loads((root/f"{prefix}.json").read_text())
        shard = ROOT/".tmp_v400_d1/d1/shards"/meta["shard"]
        pixels = shard/"obs/play96x112.npy"
        if (pilot.sha(root/f"{prefix}.npz") != meta["sha256"] or pilot.sha(pixels)!=meta["play_sha256"]
                or pilot.sha(shard/"labels.jsonl")!=meta["labels_sha256"]):
            raise ValueError(shard)
        with np.load(root/f"{prefix}.npz") as d:
            ids = d["obs_row"][:-3]
            frames = d["frame"]
            if not np.all(np.diff(frames)==8):
                raise ValueError("discontinuous future occupancy")
            packed = d["danger"]
            truth = np.stack([packed[k:k+len(ids)] for k in range(4)],1)
            action = np.array([json.loads(line)["chosen_plan"]["first_action"]
                               for line in (shard/"labels.jsonl").read_text().splitlines()])
            pts = np.stack((d["player"][:-3],d["boss"][:-3]),1)
            parts.append((np.load(pixels,mmap_mode="r")[ids], truth, pts, action[ids], np.full(len(ids),seed)))
    return tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*parts))


def learner_data(root):
    plan=json.loads((root/"plan.json").read_text())
    parts=[]
    for start,seed in plan["cells"]:
        folder=root/"eval"/f"{seed}_flight45_1"
        path=folder/"onpolicy.npz"
        meta=json.loads((folder/"onpolicy.json").read_text())
        episode=json.loads((folder/"episode.json").read_text())
        if pilot.sha(path)!=meta["sha256"] or episode["checkpoint_sha256"]!=plan["policy_sha"]:
            raise ValueError(folder)
        with np.load(path) as sample:
            stages,frames=sample["stage"],sample["frame"]
            if stages[0]!=start or not np.all(np.diff(frames)==8) or len(frames)!=meta["rows"]:
                raise ValueError(folder)
            # Future targets spanning a stage load belong to different playfields.
            ix=np.flatnonzero(stages[:-3]==stages[3:])
            packed=sample["danger"]
            later=np.stack([packed[ix+k] for k in range(4)],axis=1)
            positions=np.stack((sample["player"][ix],sample["boss"][ix]),1).astype(np.float32)
            # Student actions have no expert labels; use ignore_index for those rows.
            split=6 if seed in plan["validation"] else 1
            parts.append((sample["screen"][ix],later,positions,np.full(len(ix),-100),np.full(len(ix),split)))
    return tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*parts))


def teacher_tail(root):
    parts=[]
    for path in sorted(root.glob("seed*/render.json")):
        meta=json.loads(path.read_text())
        archive=path.parent/"tail.npz"
        if pilot.sha(archive)!=meta["sha256"]:
            raise ValueError(archive)
        with np.load(archive) as d:
            n=len(d["frame"])-3
            if n<=0 or len(d["frame"])!=meta["rows"] or not np.all(np.diff(d["frame"])==8):
                raise ValueError(path)
            danger=np.stack([d["danger"][k:k+n] for k in range(4)],1)
            positions=np.stack((d["player"][:n],d["boss"][:n]),1).astype(np.float32)
            # Use the same root assignment as the source stage's D1 prefixes.
            seed=int(path.parent.name.removeprefix("seed"))
            parts.append((d["screen"][:n],danger,positions,d["action"][:n],np.full(n,6 if seed in (6,15) else 1)))
    if not parts:
        raise ValueError(root)
    return tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*parts))


def training_data(root, next_stage, onpolicy=None, third_stage=None, tails=()):
    first=dataset(root,range(1,7))
    sources=[first]
    if next_stage is not None:
        second=dataset(next_stage,(2,3,4,5,7,6),stage=1)
        ids=torch.where(second[-1]==6,6,1)
        sources.append((*second[:-1],ids))
    if onpolicy is not None:
        sources.append(learner_data(onpolicy))
    if third_stage is not None:
        third=dataset(third_stage,range(10,16),stage=2)
        sources.append((*third[:-1],torch.where(third[-1]==15,6,1)))
    sources.extend(teacher_tail(folder) for folder in tails)
    return tuple(torch.cat(chunks) for chunks in zip(*sources))


class ShieldStudent(AimStudent):
    def __init__(self):
        super().__init__()
        self.forecast = Forecaster()
        self.register_buffer("threshold",torch.tensor(.55))
        # 18 TH08 actions in native world pixels per game frame.
        dx = torch.tensor([0,0,1,1,1,0,-1,-1,-1],dtype=torch.float32)
        dy = torch.tensor([0,-1,-1,0,1,1,1,0,-1],dtype=torch.float32)
        v = torch.stack((dx,dy),1)
        v = v/v.norm(dim=1,keepdim=True).clamp_min(1)
        self.register_buffer("velocities",torch.cat((4*v,2*v)))
        self.used_encounter = False
        self.evading = 0
        self.last_evade = 0

    @torch.inference_mode()
    def act(self, play, hud, history):
        prior,bomb = super().act(play,hud,history)
        logits,spots,move = self.forecast(play*255)
        if self.remaining:
            self.used_encounter = True
        elif self.used_encounter:
            prior = move.argmax().item()
        idx = spots[0,0].argmax().item()
        player = play.new_tensor([(idx%48)*8+3.5,(idx//48)*8+3.5])
        t = play.new_tensor([4.,8.,12.,16.,20.,24.])
        path = player[None,None,:]+self.velocities[:,None,:]*t[None,:,None]
        path[:,:,0].clamp_(8,376)
        path[:,:,1].clamp_(16,432)
        # Convert game coordinates to the 4-pixel-cell occupancy plane.
        grid = (path+.5)/play.new_tensor([384.,448.])*2-1
        maps = F.max_pool2d(logits.sigmoid(),3,1,1)
        values = F.grid_sample(maps,grid[None],align_corners=False)[0]
        point_risk = torch.stack(((values[0,:,0]+values[1,:,0])/2,values[1,:,1],
                                  (values[1,:,2]+values[2,:,2])/2,values[2,:,3],
                                  (values[2,:,4]+values[3,:,4])/2,values[3,:,5]),dim=1)
        risk = (point_risk*play.new_tensor([1,1,.95,.9,.82,.75])).amax(1)
        if self.evading:
            self.evading -= 1
            if risk[self.last_evade] < risk[prior]-.08:
                return self.last_evade,bomb
        if risk[prior] >= self.threshold:
            cost = risk + .025*(self.velocities-self.velocities[prior]).norm(dim=1)
            cand = cost.argmin().item()
            if risk[cand] < risk[prior]-.12:
                self.last_evade,self.evading = cand,2
                return cand,bomb
        return prior,bomb


def fit(root, aim, out, steps, next_stage=None, warm=None, onpolicy=None, third_stage=None, tails=()):
    out.mkdir(parents=True,exist_ok=False)
    pilot.atomic_json(out/"plan.json",{"source":str(root),"train_seeds":[1,2,3,4,5],"validation_seed":6,
                      "stage2_source":str(next_stage) if next_stage else None,
                      "onpolicy_source":str(onpolicy) if onpolicy else None,
                      "stage3_source":str(third_stage) if third_stage else None,
                      "stage3_validation":[15] if third_stage else [],"teacher_tails":[str(f) for f in tails],
                      "stage2_train":[2,3,4,5,7] if next_stage else [],"warm_start":str(warm) if warm else None,
                      "decision": "compare natural Stage 1 progression at identical resources",
                      "updates":steps,"horizons_frames":[0,8,16,24],"shields":[2,.55,.75],
                      "occupancy":"lethal bullets only; laser and enemy body risk excluded"})
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(902)
    torch.backends.cudnn.deterministic=True
    x,masks,positions,actions,seeds=training_data(root,next_stage,onpolicy,third_stage,tails)
    x,masks,positions,actions,seeds=(v.to(device) for v in (x,masks,positions,actions,seeds))
    bits=torch.arange(7,-1,-1,device=device,dtype=torch.uint8)
    def unpack(p):
        return ((p.unsqueeze(-1)>>bits)&1).flatten(-2).float()
    net=ShieldStudent().to(device)
    state=torch.load(aim/"aimstock_1.pt",map_location=device,weights_only=True)
    missing,extra=net.load_state_dict(state,strict=False)
    if extra or any(not(k.startswith("forecast.") or k in ("threshold","velocities")) for k in missing):
        raise ValueError("incompatible base")
    if warm:
        parent=warm/"shield55_1.pt"
        meta=json.loads((warm/"training.json").read_text())
        if pilot.sha(parent)!=next(r["sha256"] for r in meta["models"] if r["arm"]=="shield55"):
            raise ValueError(parent)
        net.load_state_dict(torch.load(parent,map_location=device,weights_only=True))
    opt=torch.optim.AdamW(net.forecast.parameters(),lr=.0007)
    train=torch.where(seeds<6)[0]
    val=torch.where(seeds==6)[0][::3]
    ygrid,xgrid=torch.meshgrid(torch.arange(56,device=device),torch.arange(48,device=device),indexing="ij")
    reflect=torch.tensor([0,1,8,7,6,5,4,3,2,9,10,17,16,15,14,13,12,11],device=device)
    for step in range(steps):
        ix=train[torch.randint(len(train),(24,),device=device)]
        batch,truth,pts,moves=x[ix],unpack(masks[ix]),positions[ix].clone(),actions[ix]
        valid=pts[:,:,0]>=0
        if torch.rand(())<.5:
            batch,truth=batch.flip(-1),truth.flip(-1)
            pts[:,:,0]=383-pts[:,:,0]
            moves=torch.where(moves>=0,reflect[moves.clamp_min(0)],moves)
        logit,loc,move=net.forecast(batch)
        # Focal loss keeps the large background region from dominating.
        prob=logit.sigmoid()
        bce=F.binary_cross_entropy_with_logits(logit,truth,reduction="none")
        focal=(bce*(truth*6+1)*(truth-prob).abs().pow(1.5)).mean()
        overlap=(2*(prob*truth).sum((0,2,3))+1)/((prob+truth).sum((0,2,3))+1)
        pos=(pts[valid]-3.5)/8
        sq=(xgrid[None]-pos[:,0,None,None])**2+(ygrid[None]-pos[:,1,None,None])**2
        target=(-sq.flatten(1)/1.5).softmax(1)
        detection=-(loc[valid].flatten(1).log_softmax(1)*target).sum(1).mean()
        motion_loss=F.cross_entropy(move,moves,reduction="sum")/(moves>=0).sum().clamp_min(1)
        loss=4*focal+(1-overlap.mean())+.12*detection+.07*motion_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%400==0:
            print(step+1,"loss",round(loss.item(),4),flush=True)
    with torch.inference_mode():
        tally=torch.zeros((4,3),device=device)
        errs=[]
        for ix in val.split(24):
            logit,loc,_=net.forecast(x[ix])
            yes,truth=logit>0,unpack(masks[ix]).bool()
            tally+=torch.stack(((yes&truth).sum((0,2,3)),yes.sum((0,2,3)),truth.sum((0,2,3))),1)
            idx=loc[:,0].flatten(1).argmax(1)
            xy=torch.stack(((idx%48)*8+3.5,(idx//48)*8+3.5),1)
            errs.append((xy-positions[ix,0]).norm(dim=1))
        e=torch.cat(errs)
        metrics={"samples":len(val),"precision":(tally[:,0]/tally[:,1].clamp_min(1)).tolist(),
                 "recall":(tally[:,0]/tally[:,2].clamp_min(1)).tolist(),
                 "player_error_median":e.median().item(),"player_error_p90":e.quantile(.9).item()}
    results=[]
    for arm,threshold in (("shieldoff",2.),("shield55",.55),("shield75",.75)):
        net.threshold.fill_(threshold)
        path=out/f"{arm}_1.pt"
        torch.save(net.state_dict(),path)
        results.append({"arm":arm,"init":1,"sha256":pilot.sha(path)})
    report={"architecture":"shield_student","models":results,"training_rows":len(train),"validation":metrics}
    pilot.atomic_json(out/"training.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("truth","aim","out"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--stage2",type=Path)
    p.add_argument("--warm",type=Path)
    p.add_argument("--onpolicy",type=Path)
    p.add_argument("--stage3",type=Path)
    p.add_argument("--tails",type=Path,nargs="*",default=[])
    a=p.parse_args()
    torch.set_num_threads(1)
    fit(a.truth,a.aim,a.out,a.steps,a.stage2,a.warm,a.onpolicy,a.stage3,a.tails)
