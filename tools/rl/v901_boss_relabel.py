"""Query the privileged teacher only at hash-matched, recorded learner states."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v400_make_cfg as cfg, v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_cycle import ENGINE, GAME, PANELS
from touhou_rl.v400.teacher.config import get_config
from touhou_rl.v400.teacher.decide import decide
from touhou_rl.v400.teacher.engine import TeacherEngine


def label_one(folder, output):
    header, *rows = map(json.loads, (folder / "decisions.jsonl").read_bytes().splitlines())
    seed = header["seed"]
    if seed not in PANELS["train"]:
        raise ValueError("training roots only")
    observations = json.loads((folder / "samples.json").read_text())
    by_frame = {s["frame"]: i for i, s in enumerate(observations)}
    data = output / f"game-{seed}"
    pilot.prepare_game(data, GAME)
    (data / "th08.cfg").write_bytes(cfg.build())
    sound = [pilot.audit(data)]
    targets = []
    last = []
    with TeacherEngine(ENGINE, data) as engine:
        engine.hello()
        sound.append(pilot.audit(data))
        reset = engine.reset(stage=0, difficulty=1, team=0, seed=seed)
        if reset["hash"] != header["reset"]["hash"]:
            raise RuntimeError("reset mismatch")
        if not engine.probe_child_hazards()["available"]:
            raise RuntimeError("teacher lacks child hazards")
        for row in rows:
            frame = row["frame"]
            ix = by_frame.get(frame)
            if ix is not None:
                s = observations[ix]
                if engine.hash() != s["hash"] or engine.frame() != frame:
                    raise RuntimeError(f"pre-action state mismatch at {seed}/{frame}")
                if frame >= 2700:
                    vote = decide(engine, get_config("full"), frame=frame, stage=0,
                                  difficulty=1, committed=last, record_source="child")
                    chosen = vote.chosen
                    usable = (chosen is not None and chosen.verified and
                              "survive" in vote.label.events and int(vote.label.bomb) == 0)
                    targets.append({"obs_row": ix, "frame": frame, "hash": s["hash"],
                                    "teacher_cand": int(chosen.first_action) if usable else None,
                                    "student_cand": row["cand"], "teacher_bomb": int(vote.label.bomb),
                                    "events": list(vote.label.events)})
                    if engine.hash() != s["hash"]:
                        raise RuntimeError("teacher changed the authoritative state")
            step = engine.step(row["mask"], row["frames_per_decision"])
            if int(step["advanced"]) != row["frames_per_decision"]:
                raise RuntimeError(f"replay stalled at {frame}")
            last = [row["cand"]]
        if engine.state()["deaths"] != rows[-1]["deaths"]:
            raise RuntimeError("terminal death counter mismatch")
    sound.append(pilot.audit(data))
    payload = {"seed": seed, "engine": pilot.ENGINE_SHA, "teacher": "full",
               "source_log_sha256": pilot.sha(folder / "decisions.jsonl"),
               "source_image_sha256": pilot.sha(folder / "images.npy"),
               "source_samples_sha256": pilot.sha(folder / "samples.json"),
               "audio": sound, "rows": targets}
    pilot.atomic_json(output / f"seed{seed}.json", payload)
    print(seed, "queries", len(targets), "usable", sum(t["teacher_cand"] is not None for t in targets),
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    args = p.parse_args()
    if pilot.sha(ENGINE) != pilot.ENGINE_SHA or not set(args.seeds) <= set(PANELS["train"]):
        p.error("engine or seed mismatch")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    def work(seed):
        if (args.out / f"seed{seed}.json").exists():
            raise FileExistsError(seed)
        label_one(args.source / "eval" / f"{seed}_rehearsal_1", args.out)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(work, args.seeds))
