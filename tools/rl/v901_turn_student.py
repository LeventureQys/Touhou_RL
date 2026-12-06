"""Plan two successive moves against visually predicted bullets and retain a rescue bomb."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_rescue_student import RescueStudent


class TurnStudent(RescueStudent):
    def __init__(self):
        super().__init__()
        self.register_buffer("anchor_x", torch.tensor(64.))

    def choose(self, play, bullets, entities):
        indices = entities[0].flatten(1).argmax(1)
        player, boss = torch.stack(((indices % 48)*8+3.5, (indices//48)*8+3.5), dim=1)
        self.vote = .7*self.vote + .3*self.visible(play*255.).sigmoid().item()
        x = boss[0] if self.vote > .65 else self.anchor_x
        target = torch.stack((x, play.new_tensor(416.)))
        times = play.new_tensor([2., 4., 8., 12., 16., 20., 24.])
        # The player may hit a wall on the first leg and move away on the second.
        lower, upper = play.new_tensor([8.,16.]), play.new_tensor([376.,432.])
        first_leg = (player + self.velocities[:,None]*times.clamp(max=8)[None,:,None]).clamp(lower,upper)
        paths = (first_leg[:,None] + self.velocities[None,:,None]*(times-8).clamp_min(0)[None,None,:,None]).clamp(lower,upper)
        grid = ((paths+.5)/play.new_tensor([384.,448.])*2-1).reshape(1,324,-1,2)
        maps = F.max_pool2d(bullets.sigmoid(),3,1,1)
        sampled = F.grid_sample(maps,grid,align_corners=False)[0]
        index = torch.arange(len(times),device=play.device)
        lo = (times/8).long()
        mix = (times/8-lo)[:,None]
        risk = (sampled[lo,:,index]*(1-mix) + sampled[(lo+1).clamp_max(3),:,index]*mix).T.reshape(18,18,-1)
        weighted = risk*play.new_tensor([1.,1.,1.,.95,.90,.83,.76])
        hazard = weighted.amax(-1) + .22*weighted.mean(-1)
        distance = ((paths[:,:,[2,4,6]]-target).abs()*play.new_tensor([1.,.75])).sum(-1).mean(-1)
        switch = (self.velocities[:,None]-self.velocities[None,:]).norm(dim=-1)
        prior_turn = (self.velocities-self.velocities[self.heading]).norm(dim=-1)
        cost = hazard + self.movement_cost*distance/48 + .012*switch + .012*prior_turn[:,None]
        cost[:9] += .015
        best = int(cost.argmin())
        first, second = divmod(best,18)
        self.heading = first
        self.cooldown = max(0,self.cooldown-1)
        # A necessary turn may rescue a dangerous straight path without a bomb.
        best_risk = risk[first,second,:4].max().item()
        bomb = int(self.cooldown==0 and best_risk > self.bomb_risk.item())
        if bomb:
            self.cooldown = 80
        return first, bomb


def package(base, out):
    parent = base/"rescue_1.pt"
    digest = pilot.sha(parent)
    models = json.loads((base/"training.json").read_text())["models"]
    if digest != next(m["sha256"] for m in models if m["arm"]=="rescue"):
        raise ValueError(parent)
    out.mkdir(parents=True,exist_ok=False)
    pilot.atomic_json(out/"plan.json",{"parent":str(parent),"sha256":digest,"turn_after_frames":8,
                      "lookahead_frames":24,"anchor_x":[64,192],"outside_boss_y":416,
                      "selection":"natural Stage 2 development starts; evaluate winning policy on unseen roots"})
    net = TurnStudent()
    missing, extra = net.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True),strict=False)
    if list(missing)!=["anchor_x"] or extra:
        raise ValueError((missing,extra))
    result = []
    for name, x in (("turnside",64.),("turncenter",192.)):
        net.anchor_x.fill_(x)
        net.bomb_risk.fill_(.62)
        path = out/f"{name}_1.pt"
        torch.save(net.state_dict(),path)
        result.append({"arm":name,"init":1,"sha256":pilot.sha(path)})
    pilot.atomic_json(out/"training.json",{"architecture":"turn_student","models":result})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    package(args.base,args.out)
