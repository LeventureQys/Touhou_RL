"""Extend a real Stage 2 teacher demonstration beyond its historical frame cap."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_cycle import ENGINE,GAME
from touhou_rl.v400.teacher.config import get_config
from touhou_rl.v400.teacher.decide import decide
from touhou_rl.v400.teacher.engine import TeacherEngine
from touhou_rl.v400.teacher.shoot import commit_block,release_due


def extend(out,seed,stage=1,cap=32000):
    shard,=(ROOT/".tmp_v400_d1/d1/shards").glob(f"d1-s{stage}d1-*-seed{seed}-shard")
    meta=json.loads((shard/"shard.json").read_text())
    source=shard/"labels.jsonl"
    if meta["stop_reason"]!="max_frames" or pilot.sha(source)!=meta["labels"]["sha256"]:
        raise ValueError(shard)
    folder=out/f"seed{seed}"
    folder.mkdir()
    game=folder/"game"
    pilot.prepare_game(game,GAME)
    (game/"th08.cfg").write_bytes(cfg.build())
    sound=[pilot.audit(game)]
    config=get_config("full")
    with TeacherEngine(ENGINE,game) as engine,source.open() as tape:
        engine.hello()
        sound.append(pilot.audit(game))
        reset=engine.reset(stage=stage,difficulty=1,team=0,seed=seed)
        if not engine.probe_child_hazards()["available"]:
            raise ValueError("child hazard export")
        for line in tape:
            row=json.loads(line)
            if engine.hash()!=row["hash_pre"]:
                raise ValueError((seed,row["decision_frame"],"prefix"))
            for mask,g in groupby(row["step_frames"]):
                n=sum(1 for _ in g)
                if int(engine.step(mask,n)["advanced"])!=n:
                    raise ValueError((seed,n))
            if engine.hash()!=row["hash_post"]:
                raise ValueError((seed,row["decision_frame"],"post-prefix"))
        state=engine.state()
        start=state["frame"]
        if start!=meta["frames"] or state["fields"]["f1"]!=stage:
            raise ValueError(state)
        commits=row["chosen_plan"]["slots"][:config.replan_decisions]
        with (folder/"extension.jsonl").open("x") as stream:
            while state["fields"]["f1"]==stage and state["frame"]<cap and not (state["deaths"]>=3 and state["lives"]<=0):
                f=state["frame"]
                pre=engine.hash()
                release=release_due(f//4,config.shoot_pulse_period)
                vote=decide(engine,config,committed=commits,frame=f,stage=stage,difficulty=1,
                            record_source="child",shoot_release=release)
                if vote.chosen is None or engine.hash()!=pre:
                    raise ValueError((seed,f,"teacher query"))
                commits=list(vote.chosen.slots[:config.replan_decisions])
                block=commit_block(commits,bomb=int(vote.label.bomb),
                                   decision_frames=config.decision_frames,release_shoot=release)
                masks=[]
                for mask,n in block:
                    if int(engine.step(mask,n)["advanced"])!=n:
                        raise ValueError((seed,f,"commit"))
                    masks.extend([mask]*n)
                state=engine.state()
                stream.write(json.dumps({"frame":f,"hash_pre":pre,"hash_post":engine.hash(),
                             "step_frames":masks,"action":commits[0],"verified":vote.chosen.verified,
                             "stage":state["fields"]["f1"],"deaths":state["deaths"]})+"\n")
                if state["frame"]%512==0:
                    stream.flush()
                    print(seed,state["frame"],flush=True)
    sound.append(pilot.audit(game))
    summary={"seed":seed,"start":start,"end":state["frame"],"stage_start":stage,"stage_end":state["fields"]["f1"],
             "deaths":state["deaths"],"lives":state["lives"],"bombs":state["bombs"],
             "prefix_sha256":pilot.sha(source),"tail_sha256":pilot.sha(folder/"extension.jsonl"),
             "reset":reset,"engine_sha256":pilot.ENGINE_SHA,"audio":sound}
    pilot.atomic_json(folder/"summary.json",summary)
    print(seed,"finished",state["frame"],state["fields"]["f1"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--stage",type=int,default=1)
    p.add_argument("--cap",type=int,default=32000)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA:
        raise ValueError(ENGINE)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda seed:extend(a.out,seed,a.stage,a.cap),a.seeds))
