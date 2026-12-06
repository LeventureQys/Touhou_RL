"""Ablate measured delay and laser motion on identical real training prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import episode,summary
from touhou_rl.training_arena.logic import sha256


class PhasePolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int

    def __init__(self,foundation,custom):
        super().__init__()
        self.input_features=394;self.uses_custom_lasers=custom;self.motion_delay_frames=1
        self.base=torch.jit.load(str(foundation),map_location="cpu").eval()

    def forward(self,features):return self.base(features)


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    for source in (Path(__file__),ROOT/"touhou_rl/training_arena/phase_risk.py",Path(__file__).with_name("v912_normal_campaign.py")):
        shutil.copy2(source,args.out/source.name)
    torch.set_num_threads(1)
    cache=json.loads((args.cache/"manifest.json").read_text());by_seed={row["seed"]:row for row in cache["prefixes"]}
    latency=json.loads((args.latency/"verification.json").read_text())
    assert len(latency["branches"])==18 and all(row["first_uses_previous_action"] for row in latency["branches"])
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    checkpoints={}
    for custom in (False,True):
        name="phase-ecl" if custom else "phase"
        path=args.out/f"{name}.ts"
        torch.jit.script(PhasePolicy(args.foundation,custom).eval()).save(str(path));checkpoints[name]=path
    plan={"foundation":str(args.foundation),"foundation_sha256":sha256(args.foundation),"binary_sha256":sha256(args.binary),
          "latency_verification_sha256":sha256(args.latency/"verification.json"),"seeds":args.seeds,
          "arms":{name:sha256(path) for name,path in checkpoints.items()},"scope":"training roots; observation correction, frozen actor; no gradient update",
          "changes":["measured one-frame action delay","one-frame bullet sample","laser motion estimated from past current-state observations","optional native ECL rectangles"]}
    save_json(args.out/"plan.json",plan)
    jobs=[(str(args.binary),str(args.game),str(args.out/f"{name}-{seed}"),seed,str(checkpoint),"student",recipe,180000,0,2,True,1.,3,by_seed[seed]["folder"])
          for name,checkpoint in checkpoints.items() for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:outputs=list(pool.map(episode,jobs))
    n=len(args.seeds);panels={name:outputs[i*n:(i+1)*n] for i,name in enumerate(checkpoints)}
    save_json(args.out/"results.json",{"plan":plan,"panels":panels,"summaries":{name:summary(rows) for name,rows in panels.items()}})
    print("phase screen",{name:summary(rows) for name,rows in panels.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","foundation","cache","latency","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[28800,28801,28802,28803])
    parser.add_argument("--workers",type=int,default=2)
    main(parser.parse_args())
