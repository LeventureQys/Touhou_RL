"""A pixel phase detector and a movement specialist trained on the real midboss."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v900_th08_pixel_transfer as pilot
from tools.rl.v901_boss_cycle import PARENT, PARENT_SHA, PANELS


class BossStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.opening = pilot.Student()
        self.expert = pilot.Student()
        self.detector = nn.Sequential(
            nn.Conv2d(1, 12, 5, stride=2), nn.ReLU(),
            nn.Conv2d(12, 16, 3, stride=2), nn.ReLU(), nn.AdaptiveAvgPool2d((5, 6)),
            nn.Flatten(), nn.Linear(480, 32), nn.ReLU(), nn.Linear(32, 1))
        self.streak = 0

    def phase(self, x):
        return self.detector(x[:, -1:] / 255).flatten()

    @torch.inference_mode()
    def act(self, play, hud, history):
        x = pilot.resize(play * 255)
        self.streak = self.streak + 1 if self.phase(x).item() > 4.0 else 0
        net = self.expert if self.streak >= 2 else self.opening
        return net(x).argmax(1).item(), 0


def demonstrations():
    images, actions, gates = [], [], []
    for seed in pilot.TRAIN:
        part = pilot.CORPUS / f"d1-s0d1-n3300-seed{seed}-shard/2f"
        frames = np.load(part / "obs/play96x112.npy", mmap_mode="r")
        ids = []
        with (part / "slots.jsonl").open() as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                frame = row["decision_frame"]
                if frame >= 4500:
                    break
                if (frame < 2700 and i % 8) or (2700 <= frame < 2936) or row["bomb"]:
                    continue
                if row["episode_seed"] != seed or row["corpus"]["obs_row"] != i or row["last_visible_render_frame"] != frame-1:
                    raise ValueError((part, i))
                ids.append(i)
                actions.append(row["cand"])
                # Script timing is used to sample teacher demos only. The detector is
                # supervised by actual enemy flags on learner states below.
                gates.append(frame >= 2936)
        images.append(torch.cat([pilot.resize(b) for b in torch.from_numpy(frames[ids]).split(128)]))
    return torch.cat(images), torch.tensor(actions), torch.tensor(gates)


def student_data(source, labels):
    images, gates, actions, roots = [], [], [], []
    for seed in PANELS["train"]:
        folder = source / "eval" / f"{seed}_rehearsal_1"
        meta = json.loads((labels / f"seed{seed}.json").read_text())
        if (meta["source_image_sha256"] != pilot.sha(folder / "images.npy")
                or meta["source_samples_sha256"] != pilot.sha(folder / "samples.json")
                or meta["source_log_sha256"] != pilot.sha(folder / "decisions.jsonl")):
            raise ValueError(f"label source mismatch at seed {seed}")
        samples = json.loads((folder / "samples.json").read_text())
        pixels = torch.from_numpy(np.load(folder / "images.npy"))
        if len(pixels) != len(samples):
            raise ValueError("image count mismatch")
        images.append(pilot.resize(pixels))
        targets = [-1] * len(samples)
        for row in meta["rows"]:
            ix = row["obs_row"]
            if row["hash"] != samples[ix]["hash"] or row["frame"] != samples[ix]["frame"]:
                raise ValueError("shifted teacher label")
            if row["teacher_cand"] is not None:
                targets[ix] = row["teacher_cand"]
        gates.extend(int(s["boss"]) for s in samples)
        actions.extend(targets)
        roots.extend([seed] * len(samples))
    return torch.cat(images), torch.tensor(gates), torch.tensor(actions), torch.tensor(roots)


def train(source, labels, out):
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(901)
    torch.backends.cudnn.deterministic = True
    parent = PARENT / "rehearsal_1.pt"
    if pilot.sha(parent) != PARENT_SHA:
        raise ValueError("incorrect parent")
    pilot.atomic_json(out / "plan.json", {"parent": PARENT_SHA, "gating": "two consecutive pixel logits above 4",
          "detector_validation": [307, 308], "expert_updates": 900, "detector_updates": 600,
          "arms": ["bossdemo", "bossquery"], "query_fraction": 0.375, "train_panel": PANELS["train"],
          "dev_panel": PANELS["dev"], "selection": "most kills, then lowest mean remaining boss HP (non-arrival 6000), then mean capped frames",
          "script_sha256": pilot.sha(Path(__file__))})
    x, gate, action, roots = (t.to(device) for t in student_data(source, labels))
    dx, dy, is_late = (t.to(device) for t in demonstrations())
    sample_rng = torch.Generator(device=device).manual_seed(91)
    def draw(n, count):
        return torch.randint(n, (count,), generator=sample_rng, device=device)
    model = BossStudent().to(device)
    state = torch.load(parent, map_location=device, weights_only=True)
    model.opening.load_state_dict(state)
    usable = roots < 307
    pos = x[usable & (gate == 1)]
    neg = torch.cat((x[usable & (gate == 0)], dx[~is_late]))
    opt = torch.optim.Adam(model.detector.parameters(), lr=0.001)
    for _ in range(600):
        xx = torch.cat((pos[draw(len(pos), 32)], neg[draw(len(neg), 32)]))
        yy = torch.cat((torch.ones(32, device=device), torch.zeros(32, device=device)))
        loss = F.binary_cross_entropy_with_logits(model.phase(xx), yy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        truth = gate[~usable].bool()
        pred = model.phase(x[~usable]) > 4.0
        detector = {"tp": int((truth & pred).sum()), "fp": int((~truth & pred).sum()),
                    "fn": int((truth & ~pred).sum()), "tn": int((~truth & ~pred).sum())}
    xx, yy = dx[is_late], dy[is_late]
    eligible = (gate == 1) & (action >= 0)
    qx, qy = x[eligible], action[eligible]
    results = []
    for arm in ("bossdemo", "bossquery"):
        sample_rng.manual_seed(99)
        model.expert.load_state_dict(state)
        opt = torch.optim.Adam(model.expert.parameters(), lr=0.00015)
        for _ in range(900):
            ii, jj = draw(len(xx), 64), draw(len(qx), 24)
            bx, by = xx[ii], yy[ii]
            if arm == "bossquery":
                bx, by = torch.cat((bx[:40], qx[jj])), torch.cat((by[:40], qy[jj]))
            loss = F.cross_entropy(model.expert(bx), by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        path = out / f"{arm}_1.pt"
        torch.save(model.state_dict(), path)
        results.append({"arm": arm, "init": 1, "sha256": pilot.sha(path)})
    result = {"models": results, "architecture": "boss_student", "gate_holdout": detector,
              "late_demo_rows": len(xx), "boss_query_rows": len(qx), "student_rows": len(x)}
    pilot.atomic_json(out / "training.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "labels", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    train(args.source, args.labels, args.out)
