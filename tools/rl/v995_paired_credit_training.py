"""Compare two GAE spans on identical fresh native on-policy episodes."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v942_stable_normal_ppo import StablePolicy,export,update
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    for name in ("v995_paired_credit_training.py","v942_stable_normal_ppo.py","v985_fast_campaign.py"):
        shutil.copy2(Path(__file__).with_name(name),args.out/name)
    protocol=json.loads(Path("configs/normal/stability_expanded_protocol.json").read_text())
    seeds=list(range(32000,32008));folders=[args.source/"sample-1"/f"campaign-{seed}" for seed in seeds]
    started=time.monotonic()
    while not all((folder/"episode.json").exists() for folder in folders):
        if time.monotonic()-started>1800:raise TimeoutError("fresh on-policy episodes not completed")
        print("paired credit waiting for first eight native training episodes",sum((folder/"episode.json").exists() for folder in folders),flush=True)
        time.sleep(30)
    parent=json.loads((args.source/"plan.json").read_text());initial=args.source/"initial.ts"
    assert parent["binary_sha256"]==sha256(args.binary)
    assert parent["foundation_sha256"]==sha256(args.foundation)
    records=[]
    for folder in folders:
        row=json.loads((folder/"episode.json").read_text())
        assert row["checkpoint_sha256"]==sha256(initial) and row["mode"]=="sample" and row["warm_prefix"] is None
        assert sha256(folder/"trajectory.npz")==row["trajectory_sha256"]
        records.append({"folder":str(folder),"seed":row["seed"],"trajectory_sha256":row["trajectory_sha256"]})
    initial_state=torch.jit.load(str(initial),map_location="cpu").state_dict()
    plan={"parent_plan_sha256":sha256(args.source/"plan.json"),"initial_sha256":sha256(initial),"foundation_sha256":sha256(args.foundation),
          "binary_sha256":sha256(args.binary),"training":records,"development":protocol["development_roots"],
          "lambdas":[.998,.9999],"controlled":"identical initial actor, critic, data, optimizer hyperparameters, batch permutations, reward and temperature; only GAE lambda differs",
          "scope":"one update per arm then full 32-root development; not final acceptance or proof of 95% stability"}
    save_json(args.out/"plan.json",plan)
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    arms=[];torch.set_num_threads(1)
    for label,lam in (("control",.998),("long",.9999)):
        folder=args.out/label;folder.mkdir()
        torch.manual_seed(995);model=StablePolicy(args.foundation,True);model.load_state_dict(initial_state)
        optimizer=torch.optim.AdamW([{"params":list(model.context.parameters())+list(model.adjustment.parameters()),"lr":.0001},
                                    {"params":model.critic.parameters(),"lr":.0006}],weight_decay=.001)
        # Reset after module construction: both arms use identical update draws.
        torch.manual_seed(995)
        metrics=update(model,optimizer,folders,.1,.02,.05,gae_lambda=lam)
        state=model.state_dict()
        assert all(torch.equal(initial_state[k],v) for k,v in state.items() if k.startswith("base."))
        assert any(not torch.equal(initial_state[k],v) for k,v in state.items() if k.startswith("adjustment."))
        checkpoint=folder/"policy.ts";export(model,checkpoint)
        torch.save({"model":state,"optimizer":optimizer.state_dict(),"rng":torch.random.get_rng_state(),"plan_sha256":sha256(args.out/"plan.json")},folder/"optimizer.pt")
        record={"label":label,"gae_lambda":lam,"update":metrics,"checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),
                "frozen_base_equal":True,"actor_changed":True}
        save_json(folder/"update.json",record);arms.append(record)
        print("paired credit trained",label,metrics,flush=True)
        del model,optimizer
    for record in arms:
        folder=args.out/record["label"];rows=[];seeds=protocol["development_roots"]
        for index in range(0,len(seeds),args.batch):
            rows.extend(batch_campaigns(args.binary,args.game,folder/"development",seeds[index:index+args.batch],record["checkpoint"],recipe))
            save_json(folder/"progress.json",{"summary":summary(rows)})
        record["development"]=summary(rows);record["episodes"]=rows
        save_json(folder/"results.json",record)
        print("paired credit development",record["label"],record["development"],flush=True)
    save_json(args.out/"results.json",{"plan":plan,"arms":arms,"goal_complete":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","source","foundation","out"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--batch",type=int,default=8)
    main(parser.parse_args())
