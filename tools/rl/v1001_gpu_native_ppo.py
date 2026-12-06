"""GPU optimizer continuation with frozen native observation semantics."""

import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import cleared,summary
from tools.rl.v913_normal_training import rank
from tools.rl.v942_stable_normal_ppo import StablePolicy,export,update
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256


def class_source(path):
    source=path.read_text()
    return ast.get_source_segment(source,next(node for node in ast.parse(source).body if isinstance(node,ast.ClassDef) and node.name=="StablePolicy"))


def collect(args,checkpoint,seeds,label,mode,recipe,number=0):
    rows=[]
    for start in range(0,len(seeds),args.batch):
        rows.extend(batch_campaigns(args.binary,args.game,args.out/label,seeds[start:start+args.batch],checkpoint,recipe,mode,.1,180000,number*1000003))
        save_json(args.out/f"{label}-progress.json",{"summary":summary(rows),"episodes":rows})
    return rows


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    sources={}
    for relative in ("tools/rl/v1001_gpu_native_ppo.py","tools/rl/v942_stable_normal_ppo.py","tools/rl/v985_fast_campaign.py",
                     "touhou_rl/training_arena/fast_logic.py","touhou_rl/training_arena/logic.py"):
        source=ROOT/relative;target=args.out/"sources"/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);sources[relative]=sha256(source)
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(1001)
    parent=json.loads((args.parent/"plan.json").read_text());initial=args.parent/"initial.ts"
    gpu_check=json.loads(args.gpu_verification.read_text())
    assert gpu_check["initial_sha256"]==sha256(initial) and gpu_check["frozen_base_equal"] and gpu_check["cpu_export_parameters_equal"]
    assert gpu_check["metrics"]["optimization_device"].startswith("cuda") and gpu_check["actor_squared_parameter_change"]>0
    assert parent["foundation_sha256"]==sha256(args.foundation) and parent["binary_sha256"]==sha256(args.binary)
    assert class_source(Path("tools/rl/v942_stable_normal_ppo.py"))==class_source(args.parent/"sources/tools/rl/v942_stable_normal_ppo.py")
    initial_state=torch.jit.load(str(initial),map_location="cpu").state_dict()
    model=StablePolicy(args.foundation,True);model.load_state_dict(initial_state)
    assert all(torch.equal(initial_state[k],v) for k,v in model.state_dict().items())
    protocol=json.loads(Path("configs/normal/stability_expanded_protocol.json").read_text());development=protocol["development_roots"]
    baseline=[]
    for seed in development:
        path=args.parent/"initial-dev"/f"campaign-{seed}"/"episode.json";row=json.loads(path.read_text())
        assert row["checkpoint_sha256"]==sha256(initial) and row["mode"]=="student" and row["warm_prefix"] is None
        assert row["normal_cleared"]==cleared(row["final_native_status"],row["visited_stages"])
        baseline.append(row)
    roots=list(range(33000,33000+args.rounds*args.episodes))
    assert len(roots)<=512 and not set(roots).intersection(development) and not set(roots).intersection(parent["training_roots"])
    plan={"parent_initial":str(initial),"parent_initial_sha256":sha256(initial),"parent_plan_sha256":sha256(args.parent/"plan.json"),
          "foundation_sha256":sha256(args.foundation),"binary_sha256":sha256(args.binary),"sources":sources,
          "training_roots":roots,"development":development,"rounds":args.rounds,"episodes_per_round":args.episodes,"batch":args.batch,
          "gae_lambda":args.gae_lambda,"temperature":.1,"optimization_device":torch.cuda.get_device_name(),"tf32":False,
          "gpu_update_verification_sha256":sha256(args.gpu_verification),
          "sampling":"CPU neural policy, native394-v1 frozen binary; full natural starts and resources; CUDA used only for optimizer",
          "baseline_reuse":"exact tensor and StablePolicy source equality to parent initial model; same frozen binary and CPU inference; no new independent success claim",
          "baseline":summary(baseline),"final_acceptance":"new frozen panel and native backend required; not legacy Python observation sorting"}
    save_json(args.out/"plan.json",plan)
    checkpoint=args.out/"initial.ts";export(model,checkpoint);best=checkpoint;best_rows=baseline
    model.cuda()
    optimizer=torch.optim.AdamW([{"params":list(model.context.parameters())+list(model.adjustment.parameters()),"lr":.0001},
                                {"params":model.critic.parameters(),"lr":.0006}],weight_decay=.001)
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.);rounds=[];started=time.perf_counter()
    for number in range(1,args.rounds+1):
        seeds=roots[(number-1)*args.episodes:number*args.episodes]
        rows=collect(args,checkpoint,seeds,f"sample-{number}","sample",recipe,number)
        folders=[args.out/f"sample-{number}"/f"campaign-{seed}" for seed in seeds]
        before=time.perf_counter()
        metrics=update(model,optimizer,folders,.1,.02,.05,gae_lambda=args.gae_lambda)
        torch.cuda.synchronize();metrics["optimizer_seconds_including_load"]=time.perf_counter()-before
        state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        cpu_model=StablePolicy(args.foundation,True);cpu_model.load_state_dict(state)
        checkpoint=args.out/f"policy-{number}.ts";export(cpu_model,checkpoint)
        del cpu_model
        torch.cuda.empty_cache()
        assert all(torch.equal(initial_state[k],v) for k,v in state.items() if k.startswith("base."))
        torch.save({"model":state,"optimizer":optimizer.state_dict(),"rng":torch.random.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"round":number,
                    "plan_sha256":sha256(args.out/"plan.json")},args.out/f"optimizer-{number}.pt")
        record={"round":number,"training":summary(rows),"update":metrics,"checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),"base_equal":True}
        if number%args.dev_interval==0 or number==args.rounds:
            dev=collect(args,checkpoint,development,f"dev-{number}","student",recipe);record["development"]=summary(dev)
            if rank(dev)>rank(best_rows):best,best_rows=checkpoint,dev
        rounds.append(record);save_json(args.out/f"round-{number}.json",record)
        save_json(args.out/"progress.json",{"status":"active","rounds":rounds,"selected":str(best),"selected_sha256":sha256(best),
                  "selected_development":summary(best_rows),"seconds":time.perf_counter()-started,"goal_complete":False})
        print("GPU native PPO round",record,"retained",best,flush=True)
    save_json(args.out/"results.json",{"plan":plan,"rounds":rounds,"selected":str(best),"development":best_rows,"goal_complete":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","foundation","parent","out","gpu-verification"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=16)
    parser.add_argument("--episodes",type=int,default=32)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--dev-interval",type=int,default=2)
    parser.add_argument("--gae-lambda",type=float,default=.9999)
    main(parser.parse_args())
