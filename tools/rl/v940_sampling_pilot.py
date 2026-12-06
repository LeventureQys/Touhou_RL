"""Paired native campaigns compare exploration temperatures after stage three."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import episode,summary
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    shutil.copy2(Path(__file__).with_name("v912_normal_campaign.py"),args.out/"campaign_source.py")
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    choices=[("greedy",1.),("sample",1.),("sample",.25),("sample",.1)]
    plan={"checkpoint":str(args.foundation),"checkpoint_sha256":sha256(args.foundation),
          "binary_sha256":sha256(args.binary),"development_roots":[31000,31001],
          "arms":[{"mode":mode,"temperature":temp} for mode,temp in choices],
          "exploration":"categorical only in native ALIVE states in stages 4–6; otherwise frozen greedy policy",
          "teacher_recipe":recipe.__dict__,"scope":"paired sampler diagnostic, not independent final validation"}
    save_json(args.out/"plan.json",plan)
    jobs=[(str(args.binary),str(args.game),str(args.out/f"arm-{i}-{seed}"),seed,str(args.foundation),
           mode,recipe,180000,0,2,True,temp,3) for i,(mode,temp) in enumerate(choices) for seed in plan["development_roots"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(episode,jobs))
    panels={str(i):rows[i*2:(i+1)*2] for i in range(len(choices))}
    save_json(args.out/"results.json",{"plan":plan,"episodes":panels,"summary":{key:summary(rows) for key,rows in panels.items()}})
    print("sampler pilot",{key:summary(rows) for key,rows in panels.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","foundation","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args())
