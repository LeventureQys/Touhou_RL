"""Replay real hits to distinguish missing threat information from poor actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import campaign_features
from tools.rl.v915_normal_risk import action_observations
from touhou_rl.training_arena.logic import LogicEnv,sha256


def probe(job):
    binary,game,meta,folder,limit=job
    source=Path(meta["source"])
    original=json.loads((source/"episode.json").read_text())
    assert sha256(source/"trajectory.npz")==meta["source_trajectory_sha256"]
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:
        x,actions,masks,frames,stages=[data[key].copy() for key in ("features","action","mask","frame","stage")]
    starts=np.r_[0,frames[:-1]]
    timeline=np.repeat(masks,frames-starts).astype(np.int64)
    hits=np.flatnonzero((x[1:,10]>.5)&(x[:-1,8]>.5)&(stages[:-1]>=3))
    # Cover each late stage instead of taking only the final deaths.
    selected=sorted({int(i) for stage in (4,5,7) for i in hits[stages[hits]==stage][:limit]})
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    records=[]
    with LogicEnv(binary,game,folder) as env:
        state=env.reset(meta["seed"])
        assert env.reset_reply["hash"]==meta["reset_hash"]
        for i in selected:
            origin=int(starts[i])
            if origin>env.frames:
                state,_=env.sequence(timeline[env.frames:origin])
            world=env.hazards()
            previous=int(actions[i-1]) if i else 2
            vector,physical=campaign_features(state,world,previous)
            extra,_=action_observations(state,world,physical,recipe,int(round(x[i,393]*32)))
            assert np.allclose(np.r_[vector,extra],x[i],atol=1e-6,rtol=0),(meta["seed"],origin)
            before=dict(state);before_bullets={b.slot:b for b in world.bullets}
            player=asdict(env.client.player())
            nearby=sorted(world.bullets,key=lambda b:(b.position[0]-state["player_x"])**2+(b.position[1]-state["player_y"])**2)[:32]
            during=[]
            for _ in range(int(frames[i]-starts[i])):
                state,_=env.step(int(masks[i]),1)
                next_world=env.hazards()
                p=np.array([state["player_x"],state["player_y"]])
                bullets=[]
                for b in next_world.bullets:
                    if b.half_width is None:continue
                    gap=float(np.max(np.abs(np.array(b.position[:2])-p)-b.half_width-1.825))
                    if gap<12:
                        prior=before_bullets.get(b.slot)
                        bullets.append({"gap_at_observed_player":gap,"after":asdict(b),"before":asdict(prior) if prior else None})
                during.append({"state":dict(state),"near_bullets":bullets,
                               "enemies":[asdict(enemy) for enemy in next_world.enemies],
                               "lasers":[dict(asdict(b),carries_hitbox=b.carries_hitbox) for b in next_world.lasers]})
            assert state["player_state"]==2,(meta["seed"],origin,state)
            records.append({"row":i,"frame":origin,"stage":int(stages[i]),"action":int(actions[i]),
                            "predicted_margin":float(extra[(actions[i]//4)*3]*16+4),
                            "before":before,"native_player":player,"before_bullets":[asdict(b) for b in nearby],
                            "before_enemies":[asdict(enemy) for enemy in world.enemies],
                            "lasers":[dict(asdict(b),carries_hitbox=b.carries_hitbox) for b in world.lasers],
                            "during":during})
        result={"seed":meta["seed"],"source":str(source),"source_trajectory_sha256":original["trajectory_sha256"],
                "hits":records,"audio":env.audio}
    save_json(Path(folder)/"diagnostics.json",result)
    print("hit diagnostics",meta["seed"],len(records),flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    cache=json.loads((args.cache/"manifest.json").read_text())
    plan={"cache_manifest_sha256":sha256(args.cache/"manifest.json"),"binary_sha256":sha256(args.binary),
          "purpose":"real two-frame hit transitions; no state edits; training roots only", "per_stage_limit":args.limit}
    save_json(args.out/"plan.json",plan)
    jobs=[(str(args.binary),str(args.game),meta,str(args.out/f"seed-{meta['seed']}"),args.limit)
          for meta in cache["prefixes"] if args.seeds is None or meta["seed"] in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(probe,jobs))
    save_json(args.out/"results.json",{"plan":plan,"episodes":rows,"native_hit_transitions":sum(len(row["hits"]) for row in rows)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","cache","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--limit",type=int,default=3)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--seeds",type=int,nargs="+")
    main(parser.parse_args())
