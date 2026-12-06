"""Evaluate an ECL-aware observation upgrade with the frozen trained actor."""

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


class ObservedPolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool

    def __init__(self,foundation):
        super().__init__()
        self.input_features=394
        self.uses_custom_lasers=True
        self.base=torch.jit.load(str(foundation),map_location="cpu").eval()

    def forward(self,features):
        return self.base(features)


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    torch.set_num_threads(1)
    checkpoint=args.out/"ecl-observed.ts"
    torch.jit.script(ObservedPolicy(args.foundation).eval()).save(str(checkpoint))
    verification=json.loads((args.verification/"verification.json").read_text())
    assert verification["observer_binary_sha256"]==sha256(args.binary) and verification["mismatches"]==0
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    cache=json.loads((args.cache/"manifest.json").read_text());by_seed={row["seed"]:row for row in cache["prefixes"]}
    plan={"binary_sha256":sha256(args.binary),"foundation":str(args.foundation),"foundation_sha256":sha256(args.foundation),
          "checkpoint_sha256":sha256(checkpoint),"observer_verification_sha256":sha256(args.verification/"verification.json"),
          "seeds":args.seeds,"scope":"training roots with verified native prefixes; observation upgrade, no new gradient update",
          "custom_lasers":"actual ECL collision rectangles plus motion estimated from previous observations; no native future branches"}
    save_json(args.out/"plan.json",plan)
    jobs=[(str(args.binary),str(args.game),str(args.out/f"campaign-{seed}"),seed,str(checkpoint),"student",recipe,180000,0,2,True,1.,3,by_seed[seed]["folder"]) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(episode,jobs))
    save_json(args.out/"results.json",{"plan":plan,"episodes":rows,"summary":summary(rows),"selected":str(checkpoint),"selected_sha256":sha256(checkpoint)})
    print("ECL observed training-root screen",summary(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","foundation","verification","cache","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[28800,28801,28802,28803,29400,29401,29402,29403])
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args())
