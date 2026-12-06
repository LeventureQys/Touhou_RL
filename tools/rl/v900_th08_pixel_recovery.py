"""Compare continued imitation with rehearsal plus historical TH08 student corrections."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot

SEEDS = tuple(range(2040, 2046))
ARMS = ("rehearsal", "corrections")
UPDATES = 600


def load_corrections():
    xs, ys, sources = [], [], []
    for seed in SEEDS:
        folder = ROOT / f".tmp_v410_wp05_round3/shards/dagger-s0d1seed{seed}"
        pixels = np.load(folder / "obs/play96x112.npy", mmap_mode="r")
        indices, labels = [], []
        with (folder / "labels.jsonl").open() as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                if row["frame"] >= 3200:
                    break
                if not (row["obs_row"] == index and row["frame"] == index * 2
                        and row["stage"] == 0 and row["difficulty"] == 1 and row["seed"] == seed
                        and row["hashes_equal_pre"] and row["hashes_equal_post"]):
                    raise ValueError(f"invalid row {folder}:{index}")
                if (row["chosen_verified"] and row["resources"]["deaths"] == 0
                        and row["chosen"] == row["teacher_cand"] and row["bomb"] == 0):
                    indices.append(index)
                    labels.append(row["chosen"])
        raw = pixels[indices]
        xs.append(torch.cat([pilot.resize(batch) for batch in torch.from_numpy(raw).split(96)]))
        ys.extend(labels)
        sources.append({"seed": seed, "rows": len(labels), "labels_file_sha256": pilot.sha(folder / "labels.jsonl"),
                        "selected_pixels_sha256": hashlib.sha256(raw).hexdigest()})
    return torch.cat(xs), torch.tensor(ys), sources


def train(parent, out):
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    models = [c for c in json.loads((parent / "training.json").read_text())["models"] if c["arm"] == "arena"]
    if sorted(c["init"] for c in models) != list(pilot.INIT):
        raise ValueError("incomplete parent set")
    pilot.atomic_json(out / "plan.json", {"parent": str(parent.name), "checkpoints": models,
                      "updates": UPDATES, "batch": 64, "lr": 0.0001, "dev": pilot.DEV,
                      "starting_weights": "same arena-initialized TH08 parent within each pair",
                      "correction_seeds": SEEDS, "train_seeds": pilot.TRAIN,
                      "arms": {"rehearsal": "64 demonstrations", "corrections": "32 demonstrations + 32 corrections"},
                      "target": "alive at observed first boss; secondary capped first-death frames",
                      "advance": "boss on both development seeds for a frozen model; otherwise retain only diagnostic results",
                      "script_sha256": pilot.sha(Path(__file__)), "pilot_sha256": pilot.sha(Path(pilot.__file__))})
    demo, demo_y, _ = pilot.load_openings()
    extra, extra_y, sources = load_corrections()
    demo, demo_y, extra, extra_y = (t.to(device) for t in (demo, demo_y, extra, extra_y))
    cells = []
    for c in models:
        init = c["init"]
        path = parent / f"arena_{init}.pt"
        if pilot.sha(path) != c["sha256"]:
            raise ValueError(path)
        for arm in ARMS:
            model = pilot.Student().to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
            rng = torch.Generator(device=device).manual_seed(4500 + init)
            for _ in range(UPDATES):
                ix = torch.randint(len(demo), (64,), device=device, generator=rng)
                iy = torch.randint(len(extra), (32,), device=device, generator=rng)
                if arm == "corrections":
                    x = torch.cat((demo[ix[:32]], extra[iy]))
                    y = torch.cat((demo_y[ix[:32]], extra_y[iy]))
                else:
                    x, y = demo[ix], demo_y[ix]
                loss = F.cross_entropy(model(x), y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            weight = out / f"{arm}_{init}.pt"
            torch.save(model.state_dict(), weight)
            cells.append({"arm": arm, "init": init, "sha256": pilot.sha(weight)})
            pilot.atomic_json(out / "training.json", {"demo_rows": len(demo), "correction_rows": len(extra),
                              "sources": sources, "models": cells})
            print(cells[-1], flush=True)


def validate_candidate(parent, out, engine, game, screen=None):
    candidate = "rehearsal_1"
    digest = "5d04fcb0a2ec25a2eb2337f2bb926db7c6cbf6153df4b0c5b841a595d77bb372"
    if pilot.sha(parent / f"{candidate}.pt") != digest:
        raise ValueError("candidate digest mismatch")
    # None of these eight starts was opened for this candidate during selection.
    seeds = (1001, 1003, 1005, 1007, 1010, 1012, 1016, 1018)
    workers = 1
    decision = "6 of 8 for expansion to broader evaluation; all eight reported"
    if screen is not None:
        screened = json.loads((screen / "verified.json").read_text())["rows"]
        if (sorted(r["seed"] for r in screened) != list(seeds)
                or any(r["weight_sha256"] != digest for r in screened)
                or sum(r["first_boss_alive_frame"] is not None for r in screened) < 6):
            raise ValueError("expansion condition not met")
        seeds = tuple(range(1020, 1052))
        workers = 4
        decision = "24/32 for this single frozen model; report every start and stop this batch"
    out.mkdir(parents=True, exist_ok=False)
    pilot.atomic_json(out / "plan.json", {"arms": ["rehearsal"], "initializations": [1],
                      "dev_seeds": seeds, "constant": False, "cap": 3200, "candidate_sha256": digest,
                      "weights_dir": os.path.relpath(parent, out).replace(os.sep, "/"),
                      "training_sha256": pilot.sha(parent / "training.json"),
                      "primary": "first live boss, slot 1 and life 6000; natural Normal Stage 1",
                      "screen": decision, "workers": workers,
                      "script_sha256": pilot.sha(Path(__file__)), "pilot_sha256": pilot.sha(Path(pilot.__file__))})
    if workers == 1:
        pilot.evaluate(out, engine, game, dev=seeds, weights=parent,
                       arms=("rehearsal",), inits=(1,), constant=False)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(pilot.evaluate, out, engine, game, dev=seeds[i::workers],
                                weights=parent, arms=("rehearsal",), inits=(1,), constant=False,
                                game_folder=f"game-{i}") for i in range(workers)]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval", "validate", "expand"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--game", type=Path)
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "train" and args.parent:
        train(args.parent, args.out)
    elif args.mode == "validate" and args.parent and args.engine and args.game:
        validate_candidate(args.parent.resolve(), args.out.resolve(), args.engine.resolve(), args.game.resolve())
    elif args.mode == "expand" and args.parent and args.engine and args.game and args.screen:
        validate_candidate(args.parent.resolve(), args.out.resolve(), args.engine.resolve(),
                           args.game.resolve(), args.screen.resolve())
    elif args.mode == "eval" and args.engine and args.game:
        pilot.evaluate(args.out.resolve(), args.engine.resolve(), args.game.resolve(), arms=ARMS, constant=False)
    else:
        parser.error("train requires --parent; eval requires --engine and --game")
