"""Train a full-stage visual boss detector and fly using predicted bullet occupancy."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_pixel_hazards import ShieldStudent, training_data


class FlightStudent(ShieldStudent):
    def __init__(self):
        super().__init__()
        self.present = nn.Sequential(nn.Conv2d(2,12,5,stride=3,padding=2),nn.ReLU(),
                                     nn.Conv2d(12,20,3,stride=2,padding=1),nn.ReLU(),
                                     nn.AdaptiveAvgPool2d((4,8)),nn.Flatten(),nn.Linear(640,1))
        self.register_buffer("bomb_risk",torch.tensor(.55))
        self.register_buffer("movement_cost",torch.tensor(.10))
        self.cooldown = 0
        self.heading = 9
        self.vote = 0.

    def visible(self, frames):
        x = frames.float()/255.
        return self.present(torch.cat((x[:,-1:], x[:,-1:]-x[:,:1]),1)).flatten()

    def wave_target_x(self,play,player):
        return play.new_tensor(192.)

    @torch.inference_mode()
    def act(self, play, hud, history):
        x = play*255.
        bullets,entities,_ = self.forecast(x)
        return self.choose(play,bullets,entities)

    def choose(self, play, bullets, entities, *, waypoint=None, blend=0.):
        x = play*255.
        idx = entities[0].flatten(1).argmax(1)
        xy = torch.stack(((idx%48)*8+3.5,(idx//48)*8+3.5),dim=1)
        self.vote = .7*self.vote + .3*self.visible(x).sigmoid().item()
        player, boss = xy
        # Keep a low firing position. Moving toward horizontal center between waves
        # preserves space to move in either direction on the next attack.
        aim_x = boss[0] if self.vote>.65 else self.wave_target_x(play,player)
        target = torch.stack((aim_x,play.new_tensor(401.)))
        if waypoint is not None:
            weight = blend*.35 if self.vote>.65 else blend
            target = target.lerp(waypoint,weight)
        times = play.new_tensor([2.,4.,8.,12.,16.,20.,24.])
        paths = player + self.velocities[:,None]*times[None,:,None]
        paths[:,:,0].clamp_(8,376)
        paths[:,:,1].clamp_(16,432)
        grid = (paths+.5)/play.new_tensor([384.,448.])*2-1
        # Use nearby cells to account for uncertainty in player localization.
        maps = F.max_pool2d(bullets.sigmoid(),3,1,1)
        sample = F.grid_sample(maps,grid[None],align_corners=False)[0]
        at = torch.arange(len(times))
        k = (times/8).long()
        q = times/8-k
        risk = (sample[k,:,at]*(1-q[:,None])+
                sample[(k+1).clamp_max(3),:,at]*q[:,None]).T
        urgency = play.new_tensor([1.,1.,1.,.93,.84,.76,.68])
        danger = (risk*urgency).amax(1) + .22*(risk*urgency).mean(1)
        # Score displacement at two lookahead distances, so a target close to the
        # current position does not cause alternating full-speed overshoots.
        distance = ((paths[:,[2,4]]-target).abs()*play.new_tensor([1.,.75])).sum(2).mean(1)
        turn = .015*(self.velocities-self.velocities[self.heading]).norm(dim=1)
        cost = danger + self.movement_cost*distance/48 + turn
        cost[:9] += .018
        cand = cost.argmin().item()
        self.heading = cand
        self.cooldown = max(self.cooldown-1,0)
        danger_now = risk[cand,:3].max().item()
        bomb = int(self.cooldown==0 and danger_now>self.bomb_risk.item())
        if bomb:
            self.cooldown = 80
        return cand,bomb


def fit(root, base, out, stage2=None, onpolicy=None, stage3=None, tails=()):
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(903)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pilot.atomic_json(out/"plan.json",{"source":str(root),"train":[1,2,3,4,5],"validation":[6],
        "input":"four consecutive playfield frames","panels":["stagepulse","stagefresh"],
        "stage2_source":str(stage2) if stage2 else None,"stage2_train":[2,3,4,5,7] if stage2 else [],
        "onpolicy_source":str(onpolicy) if onpolicy else None,
        "stage3_source":str(stage3) if stage3 else None,"stage3_validation":[15] if stage3 else [],
        "teacher_tails":[str(f) for f in tails],
        "bomb":"threshold on chosen path, 80-decision spacing, natural engine inventory",
        "arms":{"flight45":[.45,.10],"flight70":[.70,.10]}})
    x,_,positions,_,seeds=training_data(root,stage2,onpolicy,stage3,tails)
    x,y,seeds=x.to(device),(positions[:,1,0]>=0).float().to(device),seeds.to(device)
    valid=torch.where(seeds==6)[0]
    train=torch.where(seeds<6)[0]
    net=FlightStudent().to(device)
    src=base/"shield55_1.pt"
    meta=json.loads((base/"training.json").read_text())
    if pilot.sha(src)!=next(r["sha256"] for r in meta["models"] if r["arm"]=="shield55"):
        raise ValueError(src)
    missing,extra=net.load_state_dict(torch.load(src,weights_only=True,map_location=device),strict=False)
    if extra or any(k not in ("movement_cost","bomb_risk") and not k.startswith("present.") for k in missing):
        raise ValueError((missing,extra))
    opt=torch.optim.AdamW(net.present.parameters(),lr=.001)
    for _ in range(1000):
        ix=train[torch.randint(len(train),(48,),device=device)]
        xs=x[ix]
        if torch.rand(())<.5:
            xs=xs.flip(-1)
        loss=F.binary_cross_entropy_with_logits(net.visible(xs),y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        pred=torch.cat([net.visible(x[ix]) for ix in valid.split(64)])>0
        truth=y[valid].bool()
        metrics={"tp":int((pred & truth).sum()),"fp":int((pred & ~truth).sum()),
                 "tn":int((~pred & ~truth).sum()),"fn":int((~pred & truth).sum())}
    results=[]
    for arm,bomb in (("flight45",.45),("flight70",.70)):
        net.bomb_risk.fill_(bomb)
        path=out/f"{arm}_1.pt"
        torch.save(net.state_dict(),path)
        results.append({"arm":arm,"init":1,"sha256":pilot.sha(path)})
    pilot.atomic_json(out/"training.json",{"architecture":"flight_student","models":results,
                      "validation":metrics,"training_rows":len(train)})
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("truth","base","out"):
        p.add_argument(f"--{key}",required=True,type=Path)
    p.add_argument("--stage2",type=Path)
    p.add_argument("--onpolicy",type=Path)
    p.add_argument("--stage3",type=Path)
    p.add_argument("--tails",type=Path,nargs="*",default=[])
    args=p.parse_args()
    torch.set_num_threads(1)
    fit(args.truth,args.base,args.out,args.stage2,args.onpolicy,args.stage3,args.tails)
