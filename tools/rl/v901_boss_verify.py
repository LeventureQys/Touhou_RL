"""Audit actual button sequences and independently replay a recorded TH08 episode."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot, v400_make_cfg as cfg
from tools.rl.v901_boss_cycle import ENGINE, GAME
from tools.rl.v901_stage_eval import NATIVE_SPEC, NATIVE_DIGEST, obs_spec_v3
from touhou_rl.v400.gym.actions import mask_to_cand
from touhou_rl.v400.teacher.engine import TeacherEngine, ENEMY_FLAG_BOSS
from touhou_rl.v400.teacher.shoot import commit_frames, release_due


def check(ok, where):
    if not ok:
        raise ValueError(str(where))


def audit(folder, plan, replay_dest=None):
    raw = folder / "decisions.jsonl"
    ep = json.loads((folder / "episode.json").read_text())
    head, *rows = map(json.loads, raw.read_bytes().splitlines())
    spec = ep["obs_spec_version"]
    contracts = {obs_spec_v3.OBS_SPEC_VERSION: obs_spec_v3.obs_spec_v3_digest(),
                 NATIVE_SPEC: NATIVE_DIGEST}
    check(spec in contracts and head["obs_spec_version"] == spec and
          head["obs_spec_digest"] == ep["obs_spec_digest"] == contracts[spec],folder)
    seed = ep["seed"]
    reset = head["reset"]
    start=plan.get("start_stage",0)
    check(reset["mode"] == "cold" and reset["ready"] == "1" and reset["frames"] == "0" and
          (reset["stage"],reset["team"],reset["difficulty"],reset["seed"]) == (str(start),"0","1",str(seed)),folder)
    check(ep["checkpoint_sha256"] == head["checkpoint_sha256"] == plan["weight_sha256"] ==
          pilot.sha(ROOT/ep["checkpoint"]) and ep["engine_sha256"] == pilot.ENGINE_SHA,folder)
    for mute in (ep["audio_before"],head["audio_after_start"],ep["audio_after"]):
        check(mute["muted"] and all(mute[k]==0 for k in ("musicMode","playSounds","musicVolume","sfxVolume")),folder)
    track = json.loads((folder / "boss.json").read_text())
    check([t["frame"] for t in track] == [r["frame"] for r in rows if r["frame"]>=2700],folder)
    by_frame = {t["frame"]:t["boss"] for t in track}
    arrivals = []
    defeats = []
    last = None
    current_frame = 0
    spent = 0
    pulses = 0
    prev_stock = ep["bombs_start"]
    period = plan.get("shoot_pulse_decisions",0)
    check(ep.get("shoot_pulse_decisions",0) == period,folder)
    transitions=[]
    stage=start
    for i,row in enumerate(rows):
        cand,bomb = mask_to_cand(row["mask"])
        check(cand == row["cand"] and row["seed"] == seed and row["decision"] == i and
              row["frame"] == current_frame and row["frames_per_decision"] in (1,2), (seed,i))
        n = row["frames_per_decision"]
        requested = min(2,plan["cap"]-current_frame)
        wanted = [m for m,k in commit_frames(cand,bomb=bomb,decision_frames=requested,
                  release_shoot=release_due(i,period)) for _ in range(k)][:n]
        masks = row.get("step_frames",[row["mask"]]*n)
        check(wanted == masks,(seed,i,"step_frames"))
        pulses += int(bomb)
        current_frame += n
        if row["stage"] != stage:
            check(row["stage"]>stage,(seed,i,"nonmonotonic stage"))
            transitions.append({"frame_by":current_frame,"stage":row["stage"],"deaths":row["deaths"],
                                "lives":row["lives"],"bombs":row["bombs"]})
            stage=row["stage"]
        check(row["player"]["frame"] == current_frame and row["enemies"]["available"],(seed,i))
        spent += max(0,prev_stock-row["bombs"])
        prev_stock = row["bombs"]
        if current_frame not in by_frame:
            continue
        b = by_frame[current_frame]
        enemy = row["enemies"]
        if enemy["boss_slots"] == [1]:
            check(b is not None and (int(b["life"]) & 0xffffffff) == enemy["boss_life"],(seed,i,"ENEMIES"))
        if b and last is None:
            arrivals.append({"frame":current_frame,"hp":b["life"],"deaths":row["deaths"]})
        if (b and last and b["life"] == 0 and last["life"] > 0 and len(arrivals)==1 and not defeats
                and (start!=0 or arrivals[0]["hp"]==6000)):
            defeats.append({"frame":current_frame,"previous_hp":last["life"],"hp":0,
                           "deaths":row["deaths"],"score":row["score"]})
        last = b
    check(current_frame==ep["frames"] and len(rows)==ep["steps"] and ep["error"] is None and
          (rows[-1]["end"] or "frame_cap")==ep["end"] and ep["stage_end"]==rows[-1]["stage"] and
          ep["stage_start"]==start and ep["cleared"]==(ep["stage_end"]>start),folder)
    result = {"seed":seed,"frames":current_frame,"end":ep["end"],"deaths":ep["deaths"],
              "arrivals":arrivals,"first_midboss_zero":defeats,"stage_end":ep["stage_end"],
              "stage_start":start,"transitions":transitions,
              "obs_spec_version":spec,"obs_spec_digest":contracts[spec],
              "spent_stock":spent,"bomb_decisions":pulses,"decision_log_sha256":pilot.sha(raw),
              "boss_track_sha256":pilot.sha(folder/"boss.json"),"weight_sha256":plan["weight_sha256"]}
    if replay_dest:
        replay_dest.mkdir(parents=True,exist_ok=False)
        data = replay_dest/"game"
        pilot.prepare_game(data,GAME)
        (data/"th08.cfg").write_bytes(cfg.build())
        os.environ["SDL_AUDIODRIVER"]="dummy"
        sound=[pilot.audit(data)]
        with TeacherEngine(ENGINE,data) as engine:
            engine.hello()
            sound.append(pilot.audit(data))
            check(engine.reset(stage=start,team=0,difficulty=1,seed=seed)["hash"]==reset["hash"],seed)
            for row in rows:
                frame = row["frame"]+row["frames_per_decision"]
                for mask in row.get("step_frames",[row["mask"]]*row["frames_per_decision"]):
                    check(int(engine.step(mask,1)["advanced"])==1,(seed,frame))
                state = engine.state()
                check(state["frame"]==frame and state["deaths"]==row["deaths"] and
                      state["fields"]["f1"]==row["stage"] and
                      max(abs(a-b) for a,b in zip((state["px"],state["py"]),row["player"]["position"]))<.001,
                      (seed,frame,"shadow STATE",state["frame"],state["fields"]["f1"],state["deaths"],
                       state["px"],state["py"],row["stage"],row["deaths"],row["player"]["position"]))
                if frame in by_frame:
                    world=engine.hazards()
                    bosses=[e for e in world.enemies if e.slot==1 and e.flags1 & ENEMY_FLAG_BOSS]
                    b=by_frame[frame]
                    check(world.frame==frame and bool(bosses)==bool(b) and (not bosses or
                          bosses[0].life==(b["life"] & 0xffffffff)),(seed,frame,"shadow HP"))
        sound.append(pilot.audit(data))
        result["replay"]={"verified_decisions":len(rows),"verified_hp_frames":len(track),
                          "engine_sha256":pilot.sha(ENGINE),"audio":sound}
        pilot.atomic_json(replay_dest/"verified.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--replay-seed",type=int)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    plan=json.loads((args.run/"plan.json").read_text())
    check(pilot.sha(ENGINE)==pilot.ENGINE_SHA,ENGINE)
    if args.replay_seed is not None:
        check(args.replay_seed in plan["roots"],"invalid replay seed")
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[audit(args.run/"eval"/f"{s}_{plan['arm']}_{plan['init']}",plan,
                args.out/f"replay-{s}" if s==args.replay_seed else None) for s in plan["roots"]]
    official=json.loads((args.run/"scores.json").read_text())
    check(len(official)==len(rows),args.run)
    for obs,calc in zip(official,rows):
        for key,seq in (("arrived","arrivals"),("defeated","first_midboss_zero")):
            first=calc[seq][0] if calc[seq] else None
            if seq=="arrivals" and first and calc["stage_start"]==0 and first["hp"]!=6000:
                first=None
            check(obs["seed"]==calc["seed"] and obs[key]==(first["frame"] if first else None),obs)
    pilot.atomic_json(args.out/"verified.json",rows)
    print("episodes",len(rows),"midboss defeats",sum(bool(r["first_midboss_zero"]) for r in rows),
          "stage clear",sum(r["stage_end"]>r["stage_start"] for r in rows),flush=True)
