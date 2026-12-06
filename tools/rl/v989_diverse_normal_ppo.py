"""Fresh-root full-campaign PPO with a larger fixed development panel."""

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
from tools.rl.v913_normal_training import rank
from tools.rl.v942_stable_normal_ppo import StablePolicy,export,update,warm_current_critic
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256


def collect(args,checkpoint,seeds,label,mode,recipe,round_number=0):
    rows=[]
    for index in range(0,len(seeds),args.batch):
        group=seeds[index:index+args.batch]
        rows.extend(batch_campaigns(args.binary,args.game,args.out/label,group,checkpoint,recipe,mode,args.temperature,180000,round_number*1000003))
        save_json(args.out/f"{label}-progress.json",{"episodes":rows,"summary":summary(rows)})
    return rows


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    sources={}
    for relative in ("tools/rl/v989_diverse_normal_ppo.py","tools/rl/v985_fast_campaign.py","tools/rl/v942_stable_normal_ppo.py",
                     "touhou_rl/training_arena/fast_logic.py","touhou_rl/training_arena/logic.py"):
        source=ROOT/relative;target=args.out/"sources"/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);sources[relative]=sha256(source)
    protocol=json.loads(args.protocol.read_text());development=protocol["development_roots"]
    first=protocol["training_seed_start"];count=protocol["training_seed_count"]
    roots=list(range(first,first+count))
    assert len(set(development))==32 and not set(roots).intersection(development)
    assert args.rounds*args.episodes<=len(roots),"fresh roots per round must not wrap"
    verification=json.loads(args.verification.read_text())
    assert verification["all_action_and_hash_equal"] and verification["binary_sha256"]==sha256(args.binary)
    assert all(case["max_base_error"]<1e-6 and case["max_risk_error"]<3e-6 for case in verification["cases"])
    torch.set_num_threads(1);torch.manual_seed(989)
    model=StablePolicy(args.foundation,True)
    critic=warm_current_critic(model,args.critic_source,args.critic_rounds,args.critic_updates,.02,.05)
    optimizer=torch.optim.AdamW([{"params":list(model.context.parameters())+list(model.adjustment.parameters()),"lr":.0001},
                                {"params":model.critic.parameters(),"lr":.0006}],weight_decay=.001)
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    plan={"foundation":str(args.foundation),"foundation_sha256":sha256(args.foundation),"binary":str(args.binary),"binary_sha256":sha256(args.binary),
          "protocol":protocol,"protocol_sha256":sha256(args.protocol),"verification":str(args.verification),"verification_sha256":sha256(args.verification),
          "rounds":args.rounds,"episodes_per_round":args.episodes,"batch":args.batch,"temperature":args.temperature,
          "development":development,"training_roots":roots[:args.rounds*args.episodes],"critic_warm":critic,"sources":sources,
          "reward":{"stage_change":3,"death":-1,"spent_bomb":-.02,"observed_hit_onset":-.05,"native_clear":30,"failed_terminal":-3},
          "resources":"natural start, no continues, no warm prefixes; trainable residual active only ALIVE in stages4–6",
          "final_acceptance":"not run by this trainer; freeze candidate, reserve a new panel and independently audit all native endings"}
    save_json(args.out/"plan.json",plan)
    checkpoint=args.out/"initial.ts";export(model,checkpoint);started=time.perf_counter()
    best_rows=collect(args,checkpoint,development,"initial-dev","student",recipe);best=checkpoint
    print("diverse PPO initial development",summary(best_rows),flush=True)
    rounds=[]
    for number in range(1,args.rounds+1):
        seeds=roots[(number-1)*args.episodes:number*args.episodes]
        rows=collect(args,checkpoint,seeds,f"sample-{number}","sample",recipe,number)
        folders=[args.out/f"sample-{number}"/f"campaign-{seed}" for seed in seeds]
        metrics=update(model,optimizer,folders,args.temperature,.02,.05)
        checkpoint=args.out/f"policy-{number}.ts";export(model,checkpoint)
        torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"rng":torch.random.get_rng_state(),"round":number,
                    "plan_sha256":sha256(args.out/"plan.json")},args.out/f"optimizer-{number}.pt")
        record={"round":number,"training":summary(rows),"training_roots":seeds,"update":metrics,"checkpoint":str(checkpoint),"sha256":sha256(checkpoint)}
        if number%args.dev_interval==0 or number==args.rounds:
            dev=collect(args,checkpoint,development,f"dev-{number}","student",recipe)
            record["development"]=summary(dev)
            if rank(dev)>rank(best_rows):best,best_rows=checkpoint,dev
        rounds.append(record);save_json(args.out/f"round-{number}.json",record)
        save_json(args.out/"progress.json",{"status":"active","rounds":rounds,"selected":str(best),"selected_sha256":sha256(best),
                  "selected_development":summary(best_rows),"seconds":time.perf_counter()-started,"goal_complete":False})
        print("diverse PPO round",record,"retained",best,flush=True)
    save_json(args.out/"results.json",{"plan":plan,"rounds":rounds,"selected":str(best),"selected_sha256":sha256(best),
              "development":best_rows,"seconds":time.perf_counter()-started,"goal_complete":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","foundation","out","protocol","verification","critic-source"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--critic-rounds",type=int,nargs="+",default=[4,5,6])
    parser.add_argument("--critic-updates",type=int,default=1600)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--episodes",type=int,default=32)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--dev-interval",type=int,default=2)
    parser.add_argument("--temperature",type=float,default=.1)
    main(parser.parse_args())
