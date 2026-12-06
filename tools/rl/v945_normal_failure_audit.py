"""Locate native deaths, unused rescue resources and prediction misses."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    manifest=json.loads((args.cache/"manifest.json").read_text())
    episodes=[];all_hits=[];all_deaths=[]
    for meta in manifest["prefixes"]:
        source=Path(meta["source"])
        row=json.loads((source/"episode.json").read_text())
        assert sha256(source/"trajectory.npz")==meta["source_trajectory_sha256"]
        with np.load(source/"trajectory.npz",allow_pickle=False) as data:
            x,action,stage,frame=[data[key].copy() for key in ("features","action","stage","frame")]
        after=np.r_[x[1:,5]*4,row["final_state"]["deaths"]]
        death_rows=np.flatnonzero(after>x[:,5]*4)
        onset=np.flatnonzero((x[:,10]>.5)&np.r_[True,x[:-1,10]<=.5])
        local_hits=[]
        for i in onset:
            history=[]
            for offset in (1,2,4,8):
                j=i-offset
                if j<0 or stage[j]!=stage[i]:continue
                candidate=int(action[j]//4)
                history.append({"frames_before_hit":int(frame[i]-frame[j]),
                                "chosen_predicted_margin":float(x[j,339+candidate*3]*16+4),
                                "best_predicted_margin":float(x[j,339:393:3].max()*16+4),
                                "native_alive":bool(x[j,8]>.5)})
            hit={"seed":meta["seed"],"row":int(i),"frame":int(frame[i]-row["decision_frames"]),
                 "stage":int(stage[i]),"bomb_stock":float(x[i,3]*8),"bomb_action":bool(action[i]%2),
                 "cooldown":float(x[i,393]*32),"before_hit":history}
            local_hits.append(hit);all_hits.append(hit)
        deaths=[]
        for i in death_rows:
            entry={"seed":meta["seed"],"stage":int(stage[i]),"frame":int(frame[i]),
                   "bomb_stock_before_commit":float(x[i,3]*8),"power_before_commit":float(x[i,4]*128)}
            deaths.append(entry);all_deaths.append(entry)
        episodes.append({"source":str(source),"seed":meta["seed"],"trajectory_sha256":row["trajectory_sha256"],
                         "normal_cleared":row["normal_cleared"],"hits":local_hits,"deaths":deaths})
    stages={}
    for stage in sorted(set(row["stage"] for row in all_hits)):
        hits=[row for row in all_hits if row["stage"]==stage]
        deaths=[row for row in all_deaths if row["stage"]==stage]
        stages[str(stage)]={"native_hits":len(hits),"native_deaths":len(deaths),
                            "hits_with_bomb_stock":sum(row["bomb_stock"]>0 for row in hits),
                            "hits_with_stock_and_no_bomb_action":sum(row["bomb_stock"]>0 and not row["bomb_action"] for row in hits),
                            "deaths_with_unused_bombs":sum(row["bomb_stock_before_commit"]>0 for row in deaths)}
    result={"scope":"20 historical greedy trajectories now training data; no new evaluation",
            "manifest_sha256":sha256(args.cache/"manifest.json"),"stages":stages,"episodes":episodes}
    save_json(args.out/"audit.json",result)
    print("native failure audit",stages,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
