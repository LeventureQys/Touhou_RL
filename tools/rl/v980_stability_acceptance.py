"""Evaluate a frozen policy on reserved, previously unexposed Normal seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import episode,cleared
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import reserve_panel


def main(args):
    config=json.loads(args.config.read_text())
    checkpoint=Path(config["checkpoint"]);binary=Path(config["binary"])
    assert sha256(checkpoint)==config["checkpoint_sha256"]
    assert sha256(binary)==config["binary_sha256"]
    for relative,expected in config["observation_source_sha256"].items():assert sha256(ROOT/relative)==expected,relative
    audit=json.loads((args.development_audit/"verification.json").read_text())
    assert audit["checkpoint_sha256"]==sha256(checkpoint)
    assert audit["summary"]["normal_clears"]>=7 and len(audit["episodes"])==8
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/"runner_source.py")
    shutil.copy2(args.config,args.out/"frozen_config.json")
    for relative in config["observation_source_sha256"]:
        target=args.out/"sources"/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    # Load observation implementations before POSIX worker forks.
    import touhou_rl.training_arena.phase_risk
    import touhou_rl.training_arena.custom_lasers
    protocol=json.loads(Path("configs/normal/stability_protocol.json").read_text())
    allocation=reserve_panel(args.registry,checkpoint,sha256(checkpoint),sha256(binary))
    seeds=allocation["seeds"];assert len(seeds)==len(set(seeds))==64
    assert not set(seeds).intersection(protocol["development_roots"])
    accepted=protocol["acceptance"]
    plan={"allocation":allocation,"config_sha256":sha256(args.config),"frozen_config":config,
          "acceptance":accepted,"development_audit_sha256":sha256(args.development_audit/"verification.json"),
          "qualification":"7/8 real full-campaign development plus independent action audit; final criterion remains 61/64",
          "early_stop":"stop scheduling when at least four total losses or three in either panel make the frozen criterion impossible; allocated roots stay exposed",
          "scope":"actual final acceptance; full natural online campaigns, no continues, no prefix replay"}
    save_json(args.out/"plan.json",plan)
    recipe=Recipe(**config["recipe"]);records=[];technical=[];pending={};next_index=0;impossible=False
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while next_index<len(seeds) or pending:
            while not impossible and next_index<len(seeds) and len(pending)<args.workers:
                seed=seeds[next_index]
                job=(str(binary),str(args.game),str(args.out/f"campaign-{seed}"),seed,str(checkpoint),"student",recipe,config["cap"],0,config["decision_frames"],True)
                future=pool.submit(episode,job);pending[future]=(next_index,seed);next_index+=1
            if not pending:break
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                index,seed=pending.pop(future)
                try:
                    row=future.result()
                    assert row["checkpoint_sha256"]==config["checkpoint_sha256"]
                    assert row["warm_prefix"] is None and row["start_stage"]==0 and row["mode"]=="student"
                    assert row["normal_cleared"]==cleared(row["final_native_status"],row["visited_stages"])
                    records.append({"index":index,"panel":index//32,"episode":row})
                except Exception:
                    technical.append({"index":index,"seed":seed,"traceback":traceback.format_exc()})
                    impossible=True
            losses=[sum(not item["episode"]["normal_cleared"] for item in records if item["panel"]==panel) for panel in (0,1)]
            impossible=impossible or sum(losses)>3 or max(losses)>2
            save_json(args.out/"progress.json",{"status":"criterion_impossible" if impossible else "evaluating","completed":len(records),
                      "losses":losses,"technical_errors":technical,"scheduled":next_index,"records":sorted(records,key=lambda row:row["index"])})
            print("stable acceptance",len(records),"observed; losses",losses,"criterion_impossible",impossible,flush=True)
    counts=[sum(item["episode"]["normal_cleared"] for item in records if item["panel"]==panel) for panel in (0,1)]
    passed=(len(records)==64 and not technical and min(counts)>=accepted["minimum_clears_per_batch"] and sum(counts)>=accepted["minimum_total_clears"])
    unchanged=sha256(checkpoint)==config["checkpoint_sha256"] and sha256(binary)==config["binary_sha256"]
    unchanged=unchanged and all(sha256(ROOT/name)==expected for name,expected in config["observation_source_sha256"].items())
    assert unchanged,"frozen inference identity changed during acceptance"
    result={"plan":plan,"episodes":sorted(records,key=lambda row:row["index"]),"batch_clears":counts,"observed":len(records),
            "technical_errors":technical,"unrun_but_retired_roots":[seeds[i] for i in range(next_index,len(seeds))],
            "passed":passed,"status":"passed_pending_independent_audit" if passed else "failed" if not technical else "technical_failure",
            "goal_complete":False,"next":"independent full action and native result audit required before goal completion" if passed else "retire allocated panel and continue training; next candidate must reserve new roots"}
    save_json(args.out/"results.json",result)
    print("frozen stable acceptance result",passed,"observed",len(records),"batch_clears",counts,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("config","game","development-audit","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--registry",type=Path,default=Path(".tmp_v955_acceptance_registry_20261130"))
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args())
