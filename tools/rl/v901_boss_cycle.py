"""Real TH08 opening and midboss panels, with optional pre-action student data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from touhou_rl.v400.teacher.engine import ENEMY_FLAG_BOSS

PARENT = ROOT / ".tmp_v900_th08_pixel_recovery_20261129"
PARENT_SHA = "5d04fcb0a2ec25a2eb2337f2bb926db7c6cbf6153df4b0c5b841a595d77bb372"
ENGINE = Path("/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern")
GAME = Path("/root/v400-data/game")
PANELS = {"train": (301, 302, 303, 304, 305, 306, 307, 308),
          "dev": (1000, 1001, 1003, 1005, 1007, 1010, 1016, 1019),
          "check": tuple(range(1052, 1068)), "stage": (1000, 1001, 1003, 1005),
          "stagepulse": (1000, 1001, 1003, 1005), "stagefresh": tuple(range(1100,1108)),
          "carry": (1003,), "carrydev": (1000,1001,1003,1005),"carryfresh": tuple(range(1132,1140)),
          "campaigncheck": tuple(range(1180,1188)), "thirdcarry": (1000,1001,1003,1005),
          "campaigntrain": tuple(range(480,492)),
          "stage2dev": (1000,1001,1003,1005), "stage2fresh": tuple(range(1152,1160)),
          "stage3dev": (1000,1001,1003,1005), "stageproof": (1003,)}
CAP = 4500


class Observer:
    def __init__(self, folder, collect):
        self.folder = folder
        self.collect = collect
        self.images = []
        self.samples = []
        self.track = []

    def capture(self, client, frame, buffer):
        boss = None
        if frame >= 2700:
            world = client.hazards()
            if world.frame != frame or world.enemy_count != len(world.enemies):
                raise ValueError(f"incomplete HAZARDS at {frame}")
            bosses = [e for e in world.enemies if e.slot == 1 and e.flags1 & ENEMY_FLAG_BOSS]
            if bosses:
                e = bosses[0]
                signed_life = e.life if e.life < 2**31 else e.life - 2**32
                boss = {"slot": e.slot, "flags": e.flags1, "life": signed_life,
                        "position": e.position, "timer": e.timer}
            self.track.append({"frame": frame, "boss": boss})
        if self.collect and (frame % 64 == 0 or (frame >= 2700 and frame % 8 == 0)):
            state_hash, observed_frame = client.state_hash()
            if observed_frame != frame:
                raise ValueError((observed_frame, frame))
            self.images.append(buffer.stack().copy())
            self.samples.append({"frame": frame, "hash": state_hash, "boss": boss is not None})

    def finish(self):
        pilot.atomic_json(self.folder / "boss.json", self.track)
        if self.collect:
            np.save(self.folder / "images.npy", np.stack(self.images), allow_pickle=False)
            pilot.atomic_json(self.folder / "samples.json", self.samples)


def score(folder):
    record = json.loads((folder / "episode.json").read_text())
    track = json.loads((folder / "boss.json").read_text())
    arrived = defeated = minimum = None
    previous = None
    vanished = False
    first_seen_hp = None
    for row in track:
        boss = row["boss"]
        if boss is None:
            if arrived is not None:
                vanished = True
            continue
        if vanished:
            continue
        if arrived is None:
            first_seen_hp = boss["life"]
            if record["stage_start"] == 0 and first_seen_hp != 6000:
                break
            arrived = row["frame"]
        if previous is not None and previous > 0 and boss["life"] == 0 and defeated is None:
            defeated = row["frame"]
        previous = boss["life"]
        minimum = previous if minimum is None else min(minimum, previous)
    return {"seed": record["seed"], "end": record["end"], "frames": record["frames"],
            "arrived": arrived, "defeated": defeated, "min_life": minimum,
            "deaths": record["deaths"], "stage_clear": record["cleared"],
            "bombs_start": record["bombs_start"], "bombs_end": record["bombs_end"],
            "disappeared_without_zero": vanished and defeated is None,
            "weight_sha256": record["checkpoint_sha256"], "first_observed_hp": first_seen_hp}


def run(args):
    from tools.rl.v900_th08_pixel_transfer import Student
    from tools.rl.v901_boss_student import BossStudent
    from tools.rl.v901_boss_aim import AimStudent
    from tools.rl.v901_pixel_hazards import ShieldStudent
    from tools.rl.v901_flight_student import FlightStudent
    from tools.rl.v901_rescue_student import RescueStudent
    from tools.rl.v901_action_student import ActionStudent
    from tools.rl.v901_waypoint_student import WaypointStudent
    from tools.rl.v901_stage_router import RoutedStudent
    from tools.rl.v901_native_student import NativeStudent
    from tools.rl.v901_turn_student import TurnStudent
    from tools.rl.v901_enemy_student import EnemyStudent
    name, init = args.arm, args.init
    digest = pilot.sha(args.weights / f"{name}_{init}.pt")
    if name == "rehearsal" and digest != PARENT_SHA:
        raise ValueError("incorrect opening parent")
    roots = PANELS[args.panel]
    out = args.out.resolve()
    campaign_training = args.panel=="campaigntrain"
    carry = args.panel in ("carry","carrydev","carryfresh","campaigncheck","thirdcarry","campaigntrain")
    target = 3 if args.panel=="thirdcarry" or campaign_training else 2 if carry else 1
    start_stage = 2 if args.panel=="stage3dev" else int(args.panel in ("stage2dev","stage2fresh"))
    stage_panel = args.panel in ("stage","stagepulse","stagefresh","stageproof") or carry or bool(start_stage)
    pulse = 48 if stage_panel and args.panel!="stage" else 0
    cap = 75000 if target==3 else 40000 if carry else 32000 if start_stage else 19887 if stage_panel else CAP
    plan = {"roots": list(roots), "panel": args.panel, "cap": cap, "arm": name, "init": init,
            "weight_sha256": digest, "engine_sha256": pilot.ENGINE_SHA,
            "primary": ("natural Stage 1->2 with no continue; standard runner stops at death with stock <=0"
                        if stage_panel else "alive through same first boss life 6000->0; report disappearing boss separately"),
            "secondary": "arrival, first death, survival to cap, minimum observed life",
            "training_input": args.panel == "train", "collection": "pre-action four-frame screen stacks"}
    if pulse:
        plan["shoot_pulse_decisions"] = pulse
    if carry:
        plan["primary"] = ("natural Stage 1->2->3->4 in one run, no reset or continue" if target==3
                           else "natural Stage 1->2->3 in one run, no reset or continue")
        plan["stages_to_clear"] = target
    if start_stage:
        plan["primary"] = f"direct Normal Stage {start_stage+1} start to Stage {start_stage+2}, no continue"
        plan["start_stage"] = start_stage
    if campaign_training:
        plan.update(training_input=True, collection="same-process screens and hazard targets every 8 frames",
                    held_out=[490,491])
    out.mkdir(parents=True, exist_ok=True)
    plan_file = out / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("conflicting plan")
    pilot.atomic_json(plan_file, plan)
    architecture = json.loads((args.weights / "training.json").read_text()).get("architecture")
    factory = {None: Student, "boss_student": BossStudent, "aim_student": AimStudent,
               "shield_student": ShieldStudent, "flight_student": FlightStudent,
               "rescue_student": RescueStudent,"action_student":ActionStudent,
               "waypoint_student":WaypointStudent,"routed_student":RoutedStudent,
               "native_student":NativeStudent,"turn_student":TurnStudent,"enemy_student":EnemyStudent}[architecture]
    def observer(folder):
        monitor = Observer(folder, args.panel=="train")
        if not campaign_training:
            return monitor
        from tools.rl.v901_onpolicy_hazards import Capture
        training = Capture(folder)
        class CampaignObserver:
            def capture(self, client, frame, buffer):
                monitor.capture(client,frame,buffer)
                training.capture(client,frame,buffer)

            def finish(self):
                monitor.finish()
                training.finish()
        return CampaignObserver()
    def worker(index):
        pilot.evaluate(out, ENGINE, GAME, dev=roots[index::args.workers], weights=args.weights,
                       arms=(name,), inits=(init,), constant=False, max_frames=cap, stop_on_death=not stage_panel,
                       model_factory=factory, game_folder=f"game-{index}", shoot_pulse_decisions=pulse,
                       stages_to_clear=target, start_stage=start_stage,
                       observer_factory=observer)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(worker, range(args.workers)))
    rows = [score(out / "eval" / f"{seed}_{name}_{init}") for seed in roots]
    pilot.atomic_json(out / "scores.json", rows)
    print("arrived", sum(r["arrived"] is not None for r in rows), "defeated",
          sum(r["defeated"] is not None for r in rows), "of", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=PARENT)
    p.add_argument("--arm", default="rehearsal")
    p.add_argument("--init", type=int, default=1)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    torch.set_num_threads(1)
    run(p.parse_args())
