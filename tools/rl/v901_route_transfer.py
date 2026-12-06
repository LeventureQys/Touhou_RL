"""Measure how far unmodified teacher input recordings transfer to new training roots."""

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
from touhou_rl.v400.teacher.engine import TeacherEngine
from touhou_rl.v400.teacher.shoot import commit_frames,release_due


def try_route(out, demo, seed):
    source=ROOT/".tmp_v400_d1/d1/shards"
    shard,=source.glob(f"d1-s0d1-*-seed{demo}-shard")
    lines=shard/"labels.jsonl"
    data=out/f"game-{demo}-{seed}"
    pilot.prepare_game(data,GAME)
    (data/"th08.cfg").write_bytes(cfg.build())
    sound=[pilot.audit(data)]
    deaths=[]
    final=None
    with TeacherEngine(ENGINE,data) as engine,lines.open() as stream:
        engine.hello()
        sound.append(pilot.audit(data))
        reset=engine.reset(stage=0,difficulty=1,team=0,seed=seed)
        for line in stream:
            row=json.loads(line)
            if row["decision_frame"] != (final["frame"] if final else 0):
                raise ValueError("source timeline mismatch")
            for mask,group in groupby(row["step_frames"]):
                n=sum(1 for _ in group)
                step=engine.step(mask,n)
                if int(step["advanced"])!=n:
                    raise ValueError(step)
            final=engine.state()
            if demo==seed and row["hash_post"]!=engine.hash():
                raise ValueError("source control diverged")
            if final["deaths"]>len(deaths):
                deaths.append(final["frame"])
            if final["fields"]["f1"]>0 or (final["deaths"]>=3 and final["lives"]<=0):
                break
        # D1 drops the cross-stage image and label. Keep shooting after the last
        # recorded action to observe the transition on the engine stage counter.
        for _ in range(375):
            if final["fields"]["f1"]>0 or (final["deaths"]>=3 and final["lives"]<=0):
                break
            for mask,n in commit_frames(9,decision_frames=4,
                                        release_shoot=release_due(final["frame"]//4,24)):
                check_step=engine.step(mask,n)
                if int(check_step["advanced"])!=n:
                    raise ValueError(check_step)
            final=engine.state()
            if final["deaths"]>len(deaths):
                deaths.append(final["frame"])
    sound.append(pilot.audit(data))
    result={"source":demo,"seed":seed,"reset_hash":reset["hash"],"deaths":deaths,
            "stage_end":final["fields"]["f1"],"frames":final["frame"],"lives":final["lives"],
            "source_sha256":pilot.sha(lines),"engine_sha256":pilot.ENGINE_SHA,"audio":sound}
    pilot.atomic_json(out/f"d{demo}s{seed}.json",result)
    print(demo,seed,result["stage_end"],result["frames"],deaths,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA:
        raise ValueError(ENGINE)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    cells=[(d,s) for d in (1,2,3,4,5) for s in (d,401,402,403,404)]
    pilot.atomic_json(a.out/"plan.json",{"cells":cells,"role":"shadow","controller":"fixed training demonstration",
                      "tail":"up to 1500 frames idle focused fire, release every 96 frames",
                      "selection":"most natural stage advances, then longest mean survival on four transferred roots"})
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(lambda pair:try_route(a.out,*pair),cells))
    pilot.atomic_json(a.out/"results.json",rows)
