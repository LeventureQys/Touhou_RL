"""Recompute paired TH08 opening outcomes from the evaluator's decision logs."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from touhou_rl.v400.gym.actions import cand_to_mask


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_episode(folder, seed, name, digest, engine):
    record = json.loads((folder / "episode.json").read_text())
    raw = (folder / "decisions.jsonl").read_bytes()
    header, *rows = map(json.loads, raw.splitlines())
    reset = header["reset"]
    require(reset["frames"] == "0" and reset["stage"] == "0" and reset["difficulty"] == "1"
            and reset["team"] == "0" and reset["seed"] == str(seed) and reset["ready"] == "1", folder)
    require(record["engine_sha256"] == engine and record["checkpoint_sha256"] == digest
            and header["checkpoint_sha256"] == digest and record["stop_on_death"]
            and record["error"] is None and record["seed"] == seed and record["max_frames"] == 3200, folder)
    logical_name = ("constant" if record["init"] is None else
                    f"{record['model_arm']}_{record['init']}")
    require(logical_name == name, folder)
    for sound in (record["audio_before"], header["audio_after_start"], record["audio_after"]):
        require(sound["muted"] and all(sound[k] == 0 for k in
                ("playSounds", "musicMode", "musicVolume", "sfxVolume")), folder)
    frame = record["pixels_warmup_frames"]
    require(frame == 0, folder)
    histogram = Counter()
    first_boss = None
    for i, row in enumerate(rows):
        require(row["seed"] == seed and row["decision"] == i and row["frame"] == frame
                and row["frames_per_decision"] in (1, 2) and row["stage"] == 0, folder)
        frame += row["frames_per_decision"]
        histogram[row["cand"]] += 1
        require(row["mask"] == cand_to_mask(row["cand"], bomb=0), folder)
        if name == "constant":
            require(row["cand"] == 12, folder)
        require(row["enemies"]["available"] and row["player"]["frame"] == frame, folder)
        if i < len(rows) - 1:
            require(row["deaths"] == 0 and not row["end"], folder)
        enemy = row["enemies"]
        if first_boss is None and enemy["boss_count"] and row["deaths"] == 0:
            require(1 in enemy["boss_slots"] and enemy["boss_life"] == 6000, folder)
            first_boss = frame
    end = rows[-1]["end"] or "frame_cap"
    require(len(rows) == record["steps"] and frame == record["frames"] and end == record["end"]
            and [histogram[i] for i in range(18)] == record["action_histogram"], folder)
    require((end == "death_stop" and rows[-1]["deaths"] == 1)
            or (end == "frame_cap" and rows[-1]["deaths"] == 0 and frame == 3200), folder)
    return {"policy": name, "seed": seed, "frames": frame, "decisions": len(rows),
            "first_boss_alive_frame": first_boss, "end": end, "reset_hash": reset["hash"],
            "decision_log_sha256": hashlib.sha256(raw).hexdigest(), "weight_sha256": digest}


def verify(folder):
    plan = json.loads((folder / "plan.json").read_text())
    weights = folder / plan.get("weights_dir", ".")
    raw = (weights / "training.json").read_bytes()
    if "training_sha256" in plan:
        require(hashlib.sha256(raw).hexdigest() == plan["training_sha256"], weights)
    trained = json.loads(raw)
    arms = list(plan["arms"])
    inits = plan.get("initializations", list(range(3)))
    cells = {f"{m['arm']}_{m['init']}": m["sha256"] for m in trained["models"]
             if m["arm"] in arms and m["init"] in inits}
    require(set(cells) == {f"{arm}_{init}" for arm in arms for init in inits}, folder)
    for name, digest in cells.items():
        require(hashlib.sha256((weights / f"{name}.pt").read_bytes()).hexdigest() == digest, name)
    seeds = plan.get("dev_seeds", plan.get("dev"))
    if plan.get("constant", "scratch" in arms):
        cells["constant"] = ""
    engine = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"
    rows = [audit_episode(folder / "eval" / f"{s}_{k}", s, k, v, engine)
            for s in seeds for k, v in cells.items()]
    for seed in seeds:
        require(len({r["reset_hash"] for r in rows if r["seed"] == seed}) == 1, seed)
    summary = {}
    for arm in arms + (["constant"] if "constant" in cells else []):
        selected = [r for r in rows if r["policy"].split("_")[0] == arm]
        summary[arm] = {"episodes": len(selected), "mean_frames": mean(r["frames"] for r in selected),
                        "arrived": sum(r["first_boss_alive_frame"] is not None for r in selected),
                        "max_frames": max(r["frames"] for r in selected)}
    result = {"rows": rows, "summary": summary, "frames": sum(r["frames"] for r in rows),
              "decisions": sum(r["decisions"] for r in rows)}
    target = folder / "verified.json"
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    print(json.dumps(summary))


def replay_boss(episode, engine, game):
    """Replay the observed masks in the shadow engine to cross-check the boss identity."""
    from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
    from touhou_rl.v400.teacher.engine import TeacherEngine, ENEMY_FLAG_BOSS
    raw = (episode / "decisions.jsonl").read_bytes()
    header, *rows = map(json.loads, raw.splitlines())
    reference = json.loads((episode / "episode.json").read_text())
    require(reference["engine_sha256"] == pilot.sha(engine) == pilot.ENGINE_SHA, engine)
    data = episode / "replay/game"
    pilot.prepare_game(data, game)
    (data / "th08.cfg").write_bytes(cfg.build())
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    sound = [pilot.audit(data)]
    arrivals = []
    with TeacherEngine(str(engine), str(data)) as runner:
        runner.hello()
        sound.append(pilot.audit(data))
        reset = runner.reset(stage=0, difficulty=1, team=0, seed=header["seed"])
        require(reset["hash"] == header["reset"]["hash"], reset)
        for row in rows:
            result = runner.step(row["mask"], row["frames_per_decision"])
            frame = row["frame"] + row["frames_per_decision"]
            state = runner.state()
            require(int(result["advanced"]) == row["frames_per_decision"] and state["frame"] == frame
                    and state["deaths"] == row["deaths"], frame)
            require(max(abs(a-b) for a,b in zip((state["px"], state["py"]),
                    row["player"]["position"])) < 0.001, frame)
            hazards = runner.hazards()
            require(hazards.frame == frame and len(hazards.enemies) == hazards.enemy_count, frame)
            bosses = [e for e in hazards.enemies if e.flags1 & ENEMY_FLAG_BOSS and e.slot == 1]
            if bosses and not arrivals:
                enemy = bosses[0]
                require(enemy.life == 6000 and state["deaths"] == 0, frame)
                arrivals.append({"frame": frame, "slot": enemy.slot, "flags1": enemy.flags1,
                                 "life": enemy.life, "deaths": state["deaths"]})
        require(frame == reference["frames"] and len(arrivals) == 1, episode)
    sound.append(pilot.audit(data))
    result = {"first_boss": arrivals[0], "verified_decision_boundaries": len(rows),
              "final_frame": frame, "engine_sha256": pilot.ENGINE_SHA, "seed": header["seed"],
              "decision_log_sha256": hashlib.sha256(raw).hexdigest(), "audio": sound}
    pilot.atomic_json(episode / "replay/verified.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--replay-boss", action="store_true")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--game", type=Path)
    args = parser.parse_args()
    if args.replay_boss:
        if not args.engine or not args.game:
            parser.error("replay requires --engine and --game")
        replay_boss(args.run.resolve(), args.engine.resolve(), args.game.resolve())
    else:
        verify(args.run)
