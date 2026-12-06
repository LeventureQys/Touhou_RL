"""Learn player and boss localization from TH08 screens, then test aimed fire."""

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
from tools.rl.v901_boss_student import BossStudent
from tools.rl.v901_boss_cycle import PANELS


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(5, 24, 5, stride=2, padding=2), nn.ReLU(),
                                  nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 5, dilation=2, padding=4), nn.ReLU(),
                                  nn.Conv2d(32, 2, 3, padding=1))
        y, x = torch.meshgrid(torch.linspace(-1, 1, 112), torch.linspace(-1, 1, 96), indexing="ij")
        self.register_buffer("xy", torch.stack((x, y))[None])

    def forward(self, frames):
        f = frames.float() / 255.0
        return self.conv(torch.cat((f[:, -1:], f[:, -1:]-f[:, :1], f[:, 2:3],
                                    self.xy.expand(len(f), -1, -1, -1)), 1))

    def positions(self, frames):
        idx = self(frames).flatten(2).argmax(2)
        return torch.stack(((idx % 48)*8+3.5, (idx // 48)*8+3.5), dim=2)


class AimStudent(BossStudent):
    def __init__(self):
        super().__init__()
        self.locator = Locator()
        self.register_buffer("bombs_allowed", torch.tensor(0))
        self.register_buffer("pulse_spacing", torch.tensor(104))
        self.encounter_age = 0
        self.remaining = 0
        self.last_press = -10000
        self.presses = 0

    @torch.inference_mode()
    def act(self, play, hud, history):
        native = play * 255
        x = pilot.resize(native)
        bar = (native[0, -1, 1, 3:60] - native[0, -1, 3, 3:60] > 45).float().mean().item()
        self.streak = self.streak + 1 if self.phase(x).item() > 4.0 or bar > 0.5 else 0
        if self.streak >= 2:
            self.remaining = 100
        if not self.remaining:
            self.encounter_age = 0
            return self.opening(x).argmax(1).item(), 0
        self.remaining -= 1
        self.encounter_age += 1
        player, boss = self.locator.positions(native)[0].tolist()
        error = boss[0] - player[0]
        # Align horizontally; keep a stationary focused shot while on target.
        if abs(error) > 45:
            cand = 3 if error > 0 else 7
        elif abs(error) > 12:
            cand = 12 if error > 0 else 16
        else:
            cand = 9
        # Wait for the visible health bar and issue separate game button presses.
        bomb = int(self.presses < self.bombs_allowed.item() and self.encounter_age >= 4
                   and self.encounter_age - self.last_press >= self.pulse_spacing.item())
        if bomb:
            self.last_press = self.encounter_age
            self.presses += 1
        return cand, bomb


def load(source):
    imgs, pos, roots = [], [], []
    for seed in PANELS["train"]:
        folder = source / "eval" / f"{seed}_rehearsal_1"
        _, *rows = map(json.loads, (folder / "decisions.jsonl").read_bytes().splitlines())
        players = {r["player"]["frame"]: r["player"]["position"] for r in rows}
        bosses = {r["frame"]: r["boss"] for r in json.loads((folder / "boss.json").read_text())}
        samples = json.loads((folder / "samples.json").read_text())
        raw = np.load(folder / "images.npy")
        if len(raw) != len(samples):
            raise ValueError(folder)
        for ix, s in enumerate(samples):
            frame = s["frame"]
            if frame not in players:
                if frame != 0:
                    raise ValueError((seed, frame))
                continue
            b = bosses.get(frame)
            pos.append((players[frame], b["position"][:2] if b is not None else [-1000, -1000]))
            imgs.append(raw[ix])
            roots.append(seed)
    return torch.from_numpy(np.stack(imgs)), torch.tensor(pos), torch.tensor(roots)


def fit(source, experts, out):
    out.mkdir(parents=True, exist_ok=False)
    pilot.atomic_json(out / "plan.json", {"inputs": "four consecutive game-area frames, screen-inferred encounter age",
                      "locator_training": list(PANELS["train"][:6]), "locator_validation": [307,308],
                      "arms": {"aimdry":0, "aimstock":3}, "shoot": "on", "pulse_spacing_decisions":104,
                      "resource_scope":"up to 3 bomb button presses with natural inventory",
                      "comparison":"same weights, navigation, starts and shot timing; bomb cap only differs",
                      "check":"evaluate new roots if any new dev kill; report all roots, net stock and observed uses"})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(9011)
    torch.backends.cudnn.deterministic = True
    model = AimStudent().to(device)
    meta = json.loads((experts / "training.json").read_text())
    parent = experts / "bossdemo_1.pt"
    if pilot.sha(parent) != next(r["sha256"] for r in meta["models"] if r["arm"] == "bossdemo"):
        raise ValueError(parent)
    base = BossStudent()
    base.load_state_dict(torch.load(parent, weights_only=True, map_location="cpu"))
    model.opening.load_state_dict(base.opening.state_dict())
    model.detector.load_state_dict(base.detector.state_dict())
    model.expert.load_state_dict(base.expert.state_dict())
    images, pos, roots = (v.to(device) for v in load(source))
    train = roots < 307
    opt = torch.optim.AdamW(model.locator.parameters(), lr=.0008)
    gy, gx = torch.meshgrid(torch.arange(56,device=device), torch.arange(48,device=device), indexing="ij")
    positive = torch.where(train & (pos[:,1,0] >= 0))[0]
    available = torch.where(train)[0]
    for _ in range(1100):
        ix = torch.cat((positive[torch.randint(len(positive),(12,),device=device)],
                        available[torch.randint(len(available),(20,),device=device)]))
        x, target = images[ix], pos[ix].clone()
        mask = target[:,:,0] >= 0
        if torch.rand(()) < 0.5:
            x = x.flip(-1)
            target[:,:,0] = 383-target[:,:,0]
        shift = torch.randint(-5,6,(2,)).tolist()
        x = x.roll((shift[1],shift[0]),dims=(2,3))
        target[:,:,0] += shift[0]*4
        target[:,:,1] += shift[1]*4
        mask &= ((target[:,:,0]>=0)&(target[:,:,0]<384)&(target[:,:,1]>=0)&(target[:,:,1]<448))
        heat = model.locator(x)[mask].flatten(1)
        coord = (target[mask]-3.5)/8
        dist2 = (gx[None]-coord[:,0,None,None])**2 + (gy[None]-coord[:,1,None,None])**2
        target_heat = (-dist2.flatten(1)/1.5).softmax(1)
        loss = -(heat.log_softmax(1)*target_heat).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model.locator.positions(images[~train])
        truth = pos[~train]
        metrics = {}
        for i, entity in enumerate(("player", "boss")):
            mask = truth[:,i,0]>=0
            e = (pred[mask,i]-truth[mask,i]).norm(dim=1)
            metrics[entity] = {"rows": len(e), "median_px":e.median().item(),
                               "p90_px": e.quantile(.9).item()}
    results = []
    for arm, bombs in (("aimdry",0),("aimstock",3)):
        model.bombs_allowed.fill_(bombs)
        path = out / f"{arm}_1.pt"
        torch.save(model.state_dict(), path)
        results.append({"arm":arm,"init":1,"sha256":pilot.sha(path)})
    payload = {"architecture":"aim_student","models":results,"locator_validation":metrics}
    pilot.atomic_json(out / "training.json",payload)
    print(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","experts","out"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    fit(args.source,args.experts,args.out)
