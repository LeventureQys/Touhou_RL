"""Attach dense projectile occupancy to existing real D1 pixel demonstrations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_cycle import ENGINE, GAME
from touhou_rl.v400.teacher.engine import TeacherEngine, ENEMY_FLAG_BOSS


def paint(world):
    """An occupied cell intersects a lethal bullet's box; 4 game pixels per cell."""
    occupancy = np.zeros((112,96), np.uint8)
    for bullet in world.bullets:
        if not bullet.lethal or bullet.half_width is None:
            continue
        x, y = bullet.position[:2]
        rad = max(0.5, bullet.half_width)
        x0, x1 = max(0,int(np.floor((x-rad)/4))), min(96,int(np.floor((x+rad)/4))+1)
        y0, y1 = max(0,int(np.floor((y-rad)/4))), min(112,int(np.floor((y+rad)/4))+1)
        if x1>x0 and y1>y0:
            occupancy[y0:y1,x0:x1] = 1
    return occupancy


def collect(stage, seed, out, cap):
    tag = f"s{stage}seed{seed}"
    matches = list((ROOT / ".tmp_v400_d1/d1/shards").glob(f"d1-s{stage}d1-*-seed{seed}-shard"))
    if len(matches) != 1:
        raise ValueError(matches)
    shard = matches[0]
    header = json.loads((shard / "shard.json").read_text())
    if (not header["complete"] or header["engine_shadow"]["sha256"] != pilot.ENGINE_SHA
            or header["reset_command"] != f"RESET {stage} 1 0 {seed} 0"):
        raise ValueError(shard)
    if (out / f"{tag}.json").exists():
        raise FileExistsError(tag)
    data = out / f"game-{tag}"
    pilot.prepare_game(data, GAME)
    (data / "th08.cfg").write_bytes(cfg.build())
    sound = [pilot.audit(data)]
    indices, planes, positions, targets, frames = [], [], [], [], []
    laser_rows = 0
    differing_stage_fields = 0
    repeated_hash = None
    with TeacherEngine(ENGINE, data) as engine, (shard / "labels.jsonl").open() as stream:
        engine.hello()
        sound.append(pilot.audit(data))
        reset=engine.reset(stage=stage, difficulty=1, team=0, seed=seed)
        if reset["stage"]!=str(stage) or reset["difficulty"]!="1" or reset["seed"]!=str(seed):
            raise ValueError(reset)
        for ix, line in enumerate(stream):
            row = json.loads(line)
            frame = row["decision_frame"]
            if frame >= cap:
                break
            differing_stage_fields += int(row["stage"] != stage)
            if (row["obs"]["row"] != ix or row["obs"]["shard"] != shard.name or
                    row["hash_pre"] != (repeated_hash if repeated_hash is not None else engine.hash())):
                raise RuntimeError(f"{tag}: D1 pre-action hash mismatch at {ix}/{frame}")
            if frame % 8 == 0:
                world = engine.hazards()
                player = engine.player()
                if (engine.state()["fields"]["f1"] != stage or world.frame != frame
                        or player.frame != frame or len(world.bullets) != world.bullet_count
                        or len(world.enemies) != world.enemy_count):
                    raise RuntimeError("misaligned or truncated world")
                frames.append(frame)
                indices.append(ix)
                positions.append(player.position[:2])
                bosses = [e for e in world.enemies if e.flags1 & ENEMY_FLAG_BOSS and 0 < e.life < 2**31]
                targets.append(bosses[0].position[:2] if bosses else (-1000,-1000))
                planes.append(paint(world))
                laser_rows += int(world.laser_count>0)
            for mask, items in groupby(row["step_frames"]):
                count = sum(1 for _ in items)
                step = engine.step(mask,count)
                if int(step["advanced"]) != count:
                    raise ValueError(step)
            repeated_hash = engine.hash()
            if row["hash_post"] != repeated_hash:
                raise RuntimeError(f"{tag}: D1 post-action hash mismatch at {ix}/{frame}")
    sound.append(pilot.audit(data))
    path = out / f"{tag}.npz"
    np.savez_compressed(path, frame=frames, obs_row=indices, player=np.array(positions,np.float32),
                        boss=np.array(targets,np.float32), danger=np.packbits(np.stack(planes),axis=-1))
    meta = {"shard":shard.name,"seed":seed,"stage":stage,"rows":len(frames),"first":frames[0],
            "last":frames[-1],"laser_rows":laser_rows,"labels":"lethal bullet boxes only",
            "rows_with_nonmatching_historical_stage_field":differing_stage_fields,
            "sha256":pilot.sha(path),"labels_sha256":pilot.sha(shard / "labels.jsonl"),
            "play_sha256":pilot.sha(shard / "obs/play96x112.npy"), "audio":sound}
    pilot.atomic_json(out / f"{tag}.json",meta)
    print(tag,len(frames),frames[-1],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",type=int,default=0)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cap",type=int,default=14000)
    args=p.parse_args()
    if pilot.sha(ENGINE)!=pilot.ENGINE_SHA:
        raise ValueError(ENGINE)
    os.environ["SDL_AUDIODRIVER"]="dummy"
    args.out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda s:collect(args.stage,s,args.out,args.cap),args.seeds))
