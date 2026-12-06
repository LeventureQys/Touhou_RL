"""Paired test of arena visual pretraining on real TH08 opening demonstrations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v900_pixel_distill import PixelPolicy, atomic_json

SOURCE = ROOT / ".tmp_v900_pixel_edge_ppo_extended_20261129"
CORPUS = ROOT / ".tmp_v420_data/T02c/rebuild"
TRAIN = (10, 11, 12)
DEV = (1000, 1019)
ENGINE_SHA = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"
INIT = (0, 1, 2)
ARMS = ("scratch", "arena")
UPDATES = 800


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resize(play):
    return F.interpolate(play.float(), size=(72, 64), mode="area")


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = PixelPolicy().playfield
        self.head = nn.Sequential(nn.Linear(32 * 9 * 8, 128), nn.ReLU(), nn.Linear(128, 18))

    def forward(self, play):
        return self.head(self.visual((play - 18) / 237))

    @torch.inference_mode()
    def act(self, play, hud, history):
        return self(resize(play * 255)).argmax(dim=1).item(), 0


def load_openings():
    images, labels, sources = [], [], []
    for seed in TRAIN:
        part = CORPUS / f"d1-s0d1-n3300-seed{seed}-shard/2f"
        plane = np.load(part / "obs/play96x112.npy", mmap_mode="r")
        with (part / "slots.jsonl").open() as stream:
            for ix, line in enumerate(stream):
                row = json.loads(line)
                frame = row["decision_frame"]
                if frame >= 3200:
                    break
                if (row["episode_seed"] != seed or row["corpus"]["obs_row"] != ix
                        or row["last_visible_render_frame"] != frame - 1
                        or frame != 16 + 2 * ix or row["bomb"] != 0):
                    raise ValueError(f"misaligned demonstration at {part}:{ix}")
                labels.append(row["cand"])
            else:
                raise ValueError("short opening")
        raw = np.array(plane[:ix])
        if raw.shape != (1592, 4, 112, 96):
            raise ValueError(raw.shape)
        images.append(torch.cat([resize(x) for x in torch.from_numpy(raw).split(96)]))
        sources.append({"seed": seed, "shard": part.parent.name, "rows": ix,
                        "opening_pixels_sha256": hashlib.sha256(raw).hexdigest(),
                        "slots_sha256": sha(part / "slots.jsonl")})
    return torch.cat(images), torch.tensor(labels), sources


def train(out):
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    source = json.loads((SOURCE / "results.json").read_text())
    parents = {row["init"]: row["checkpoint"] for row in source["visual"]}
    plan = {"source": str(SOURCE.name), "parents": parents, "training_seeds": TRAIN,
            "dev_seeds": DEV, "initializations": INIT, "arms": ARMS, "updates": UPDATES,
            "batch": 64, "lr": 0.0003, "cap": 3200, "natural_start": True,
            "objective": "first boss observed alive, then first-death frames (capped)",
            "scope": "development pilot; common early geometry, no independent-root inference",
            "input": "four playfield frames only", "label": "executed movement/focus",
            "transfer": "four convolution layers; identical new action head and batches",
            "device": str(device), "torch": str(torch.__version__), "script_sha256": sha(Path(__file__))}
    atomic_json(out / "plan.json", plan)
    x, y, sources = load_openings()
    x, y = x.to(device), y.to(device)
    results = []
    for init in INIT:
        parent = SOURCE / parents[init]["file"]
        if sha(parent) != parents[init]["sha256"]:
            raise ValueError("parent digest mismatch")
        for arm in ARMS:
            torch.manual_seed(init)
            model = Student()
            if arm == "arena":
                frozen = PixelPolicy()
                frozen.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True))
                model.visual.load_state_dict(frozen.playfield.state_dict())
            model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=plan["lr"])
            generator = torch.Generator(device=device).manual_seed(900 + init)
            for _ in range(UPDATES):
                ids = torch.randint(len(x), (64,), generator=generator, device=device)
                loss = F.cross_entropy(model(x[ids]), y[ids])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                actions = torch.cat([model(batch).argmax(1) for batch in x.split(128)])
            path = out / f"{arm}_{init}.pt"
            torch.save(model.state_dict(), path)
            results.append({"arm": arm, "init": init, "sha256": sha(path),
                            "train_match": (actions == y).float().mean().item()})
            atomic_json(out / "training.json", {"shards": sources, "rows": len(x),
                                                "models": results})
            print(results[-1], flush=True)


def audit(data):
    from tools.rl.v431_audio_cfg_audit import decode
    result = decode(data / "th08.cfg")
    if not result.get("muted") or any(result[k] for k in
            ("musicMode", "playSounds", "musicVolume", "sfxVolume")):
        raise ValueError(result)
    return result


def prepare_game(data, game):
    data.mkdir(parents=True, exist_ok=True)
    for name in ("th08.dat", "thbgm.dat"):
        src = (game / name).resolve(strict=True)
        dest = data / name
        if not dest.exists():
            dest.symlink_to(src)
        if dest.resolve(strict=True) != src:
            raise ValueError(dest)
    for name in ("score.dat", "modern-files.txt"):
        if (game / name).is_file() and not (data / name).exists():
            shutil.copyfile(game / name, data / name)


def evaluate(out, engine, game, *, dev=DEV, arms=ARMS, constant=True, weights=None, inits=INIT,
             game_folder="game", max_frames=3200, model_factory=Student, observer_factory=None,
             stop_on_death=True, shoot_pulse_decisions=0, stages_to_clear=1, start_stage=0):
    from tools.rl import v400_make_cfg as cfg, v400_student_eval as runner
    run_episode = runner.run_episode
    if observer_factory is not None or shoot_pulse_decisions or start_stage or stages_to_clear != 1:
        from tools.rl.v901_stage_eval import run_episode
    if sha(engine) != ENGINE_SHA:
        raise ValueError("unexpected engine")
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    weights = weights or out
    results = json.loads((weights / "training.json").read_text())["models"]
    expected = {(arm, init) for arm in arms for init in inits}
    results = [c for c in results if (c["arm"], c["init"]) in expected]
    if len(results) != len(expected) or {(c["arm"], c["init"]) for c in results} != expected:
        raise ValueError("incomplete training")
    data = out / "eval" / game_folder
    prepare_game(data, game)

    class Log(runner.DecisionLog):
        def write(self, row):
            if row["schema"] == runner.DECISION_LOG_SCHEMA:
                row["audio_after_start"] = audit(data)
            return super().write(row)

    controls = [{"arm": "constant", "init": None}] if constant else []
    for seed in dev:
        for cell in controls + results:
            arm, init = cell["arm"], cell["init"]
            name = arm if init is None else f"{arm}_{init}"
            folder = out / "eval" / f"{seed}_{name}"
            if (folder / "episode.json").is_file():
                continue
            folder.mkdir(exist_ok=True)
            path = weights / f"{name}.pt"
            model = None
            if arm != "constant":
                if sha(path) != cell["sha256"]:
                    raise ValueError(path)
                model = model_factory().eval()
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            (data / "th08.cfg").write_bytes(cfg.build())
            pre = audit(data)
            # Keep failed attempts separate when restarting an incomplete cell.
            log_path = folder / "decisions.jsonl"
            if log_path.exists():
                raise FileExistsError(f"incomplete attempt already recorded at {log_path}")
            observer = observer_factory(folder) if observer_factory is not None else None
            with Log(log_path) as log:
                record = run_episode(
                    engine=str(engine), data_dir=str(data), model=model, checkpoint_path=str(path),
                    seed=seed, stage=start_stage, difficulty="normal", max_frames=max_frames,
                    shm_name=f"v900_real_{os.getpid()}_{seed}_{name}", stop_on_death=stop_on_death,
                    obs_v3=True, decision_log=log, arm="constant" if model is None else "policy",
                    constant_cand=12, **({"decision_observer": observer} if observer is not None else {}),
                    **({"stages_to_clear": stages_to_clear} if stages_to_clear != 1 else {}),
                    **({"shoot_pulse_decisions": shoot_pulse_decisions} if shoot_pulse_decisions else {}))
            if shoot_pulse_decisions:
                record["shoot_pulse_decisions"] = shoot_pulse_decisions
            if stages_to_clear != 1:
                record["stages_to_clear"] = stages_to_clear
            record.update(audio_before=pre, audio_after=audit(data), model_arm=arm, init=init)
            valid_ends = ("death_stop", "frame_cap", "stage_clear") if stop_on_death else ("game_over", "frame_cap", "stage_clear")
            if record["end"] not in valid_ends:
                atomic_json(folder / "error.json", record)
                raise RuntimeError(str(record.get("error")) + " " + record["end"])
            if observer is not None:
                observer.finish()
            atomic_json(folder / "episode.json", record)
            print(seed, name, record["end"], record["frames"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval", "replicate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--game", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "train":
        train(args.out.resolve())
    elif args.mode == "replicate" and args.parent and args.engine and args.game:
        weights = args.parent.resolve()
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        panel = (1004, 1009, 1014)
        atomic_json(out / "plan.json", {"arms": ARMS, "dev_seeds": panel,
                    "weights_dir": os.path.relpath(weights, out).replace(os.sep, "/"),
                    "training_sha256": sha(weights / "training.json"),
                    "constant": False, "script_sha256": sha(Path(__file__)),
                    "decision": "keep visual pretraining as a candidate if mean paired survival gain is positive for at least two of three model initializations; first-boss arrival scored separately"})
        evaluate(out, args.engine, args.game, weights=weights, dev=panel, constant=False)
    elif args.mode == "eval" and args.engine and args.game:
        evaluate(args.out.resolve(), args.engine.resolve(), args.game.resolve())
    else:
        parser.error("eval requires --engine and --game")


if __name__ == "__main__":
    main()
