"""Render the Stage 2 teacher extension, checking every recorded state boundary."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain,groupby
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
from tools.rl.v400_student_eval import EnvHarnessClient, SharedBlock, FLAG_PIXELS_VALID
from tools.rl.v901_boss_cycle import ENGINE,GAME
from tools.rl.v901_hazard_dataset import paint
from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v400.teacher.engine import ENEMY_FLAG_BOSS


def render(source,out,seed):
    demo=source/f"seed{seed}"
    summary=json.loads((demo/"summary.json").read_text())
    stage=summary.get("stage_start",1)
    shard,=(ROOT/".tmp_v400_d1/d1/shards").glob(f"d1-s{stage}d1-*-seed{seed}-shard")
    prefix=shard/"labels.jsonl"
    extension=demo/"extension.jsonl"
    if pilot.sha(prefix)!=summary["prefix_sha256"] or pilot.sha(extension)!=summary["tail_sha256"]:
        raise ValueError(demo)
    folder=out/f"seed{seed}"
    folder.mkdir()
    game=folder/"game"
    pilot.prepare_game(game,GAME)
    (game/"th08.cfg").write_bytes(cfg.build())
    sound=[pilot.audit(game)]
    name=f"v901_late_{os.getpid()}_{seed}"
    client=EnvHarnessClient(str(ENGINE),str(game),shm_name=name,timeout=240)
    block=None
    data={k:[] for k in ("screen","danger","player","boss","frame","action","hash")}
    ring=obs_spec_v3.ObservationBufferV3()
    checked=0
    stage_boundary=None
    try:
        client.start()
        if client.hello().get("role")!="env":
            raise ValueError("renderer role")
        sound.append(pilot.audit(game))
        client.attach_shm()
        client.readback(True)
        block=SharedBlock(client.shm_name or name)
        reset=client.reset(stage=stage,difficulty=1,team=0,seed=seed)
        if reset["hash"]!=summary["reset"]["hash"] or not block.header()["flags"]&FLAG_PIXELS_VALID:
            raise ValueError(reset)
        client.readback(False)
        previous=reset["hash"]
        with prefix.open() as a,extension.open() as b:
            for line in chain(a,b):
                r=json.loads(line)
                f=r.get("decision_frame",r["frame"])
                if previous!=r["hash_pre"]:
                    raise RuntimeError((seed,f,"pre"))
                if f>=summary["start"] and r["stage"]!=stage:
                    # The new scene is asynchronously loaded. As in D1, retain
                    # the previous stage's fully matched rows and exclude the
                    # decision whose post-state belongs to the next stage.
                    if f+len(r["step_frames"])!=summary["end"]:
                        raise RuntimeError("unanticipated cross-stage row")
                    stage_boundary={"frame":f,"pre_hash":previous,"teacher_post_stage":r["stage"]}
                    break
                if f==summary["start"]-4:
                    client.readback(True)
                if f>=summary["start"] and f%8==0:
                    world=client.hazards()
                    player=client.player()
                    if (world.frame!=f or player.frame!=f or len(world.bullets)!=world.bullet_count
                            or len(world.enemies)!=world.enemy_count):
                        raise ValueError(f)
                    bosses=[e for e in world.enemies if e.flags1&ENEMY_FLAG_BOSS and 0<e.life<2**31]
                    data["screen"].append(ring.stack().copy())
                    data["danger"].append(np.packbits(paint(world),axis=-1))
                    data["player"].append(player.position[:2])
                    data["boss"].append(bosses[0].position[:2] if bosses else (-1000,-1000))
                    data["frame"].append(f)
                    data["action"].append(r["action"])
                    data["hash"].append(previous)
                if f<summary["start"]-4:
                    for mask,items in groupby(r["step_frames"]):
                        n=sum(1 for _ in items)
                        if int(client.step(mask,n)["advanced"])!=n:
                            raise RuntimeError((seed,f))
                else:
                    for mask in r["step_frames"]:
                        if int(client.step(mask,1)["advanced"])!=1:
                            raise RuntimeError((seed,f))
                        ring.push(*obs_spec_v3.encode_planes_v3(block.pixels()))
                previous,boundary=client.state_hash()
                if previous!=r["hash_post"] or boundary!=f+len(r["step_frames"]):
                    raise RuntimeError((seed,f,"post"))
                checked+=1
    finally:
        if block is not None:
            block.close()
        client.close()
        for p in Path("/dev/shm").glob(f"{name}*"):
            p.unlink(missing_ok=True)
    sound.append(pilot.audit(game))
    path=folder/"tail.npz"
    np.savez_compressed(path,**{k:np.stack(v) for k,v in data.items()})
    pilot.atomic_json(folder/"render.json",{"rows":len(data["frame"]),"checked":checked,"sha256":pilot.sha(path),
                     "teacher_end_stage":summary["stage_end"],"excluded_boundary":stage_boundary,"audio":sound})
    print(seed,"rendered",len(data["frame"]),"verified decisions",checked,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","out"):
        p.add_argument(f"--{k}",required=True,type=Path)
    p.add_argument("--seeds",nargs="+",required=True,type=int)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA: raise ValueError(ENGINE)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda s:render(a.source,a.out,s),a.seeds))
