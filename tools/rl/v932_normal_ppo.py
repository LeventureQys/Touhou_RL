"""Fine-tune a Normal campaign policy using actual on-policy native rewards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import episode, summary
from tools.rl.v913_normal_training import rank
from touhou_rl.training_arena.logic import sha256


class NormalPPOPolicy(nn.Module):
    input_features: int

    def __init__(self, foundation):
        super().__init__()
        self.input_features = 394
        self.base = torch.jit.load(str(foundation), map_location="cpu").eval()
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.encoder = nn.Sequential(nn.Linear(339, 96), nn.Tanh())
        self.adapter = nn.Linear(96, 20)
        self.critic = nn.Sequential(nn.Linear(339, 96), nn.Tanh(), nn.Linear(96, 1))
        nn.init.zeros_(self.adapter.weight)
        nn.init.zeros_(self.adapter.bias)
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    def forward(self, features):
        original, _ = self.base(features)
        changes = torch.tanh(self.adapter(self.encoder(features[..., :339])))
        active = features[..., 163:168].sum(-1, keepdim=True)*features[..., 8:9]
        motion = changes[..., :18]*active
        bomb = changes[..., 18:20]*active
        shaped = original.unflatten(-1, (18, 2, 2))
        adjusted = (shaped + motion.unsqueeze(-1).unsqueeze(-1) + bomb.unsqueeze(-2).unsqueeze(-2)).flatten(-3)
        value = self.critic(features[..., :339]).squeeze(-1)
        return adjusted, value


def export(model, path):
    scripted = torch.jit.script(model.eval())
    with torch.no_grad():
        for shape in ((394,), (8,394)):
            x = torch.randn(shape)
            assert torch.allclose(model(x)[0], scripted(x)[0], atol=1e-5)
    scripted.save(str(path))


def panel(pool, args, prefix, seeds, recipe, checkpoint, mode="student"):
    jobs = [(str(args.binary), str(args.game), str(args.out / f"{prefix}-{seed}"), seed,
             str(checkpoint), mode, recipe, 180000, 0, 2, True) for seed in seeds]
    return list(pool.map(episode, jobs))


def update(model, optimizer, folders):
    parts, all_advantages, all_returns = [], [], []
    for folder in folders:
        row = json.loads((folder / "episode.json").read_text())
        assert row["mode"] == "sample" and row["reward_version"].endswith("v2")
        assert sha256(folder / "trajectory.npz") == row["trajectory_sha256"]
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            part = {key:data[key].copy() for key in ("features","action","log_prob","value","reward")}
        assert np.isclose(part["reward"].sum(),row["return"])
        advantage, future_value, running = np.empty(len(part["reward"]),np.float32), 0., 0.
        if row["end"] == "frame_cap":
            raise RuntimeError("PPO frame caps require an explicit bootstrap observation")
        for i in range(len(advantage)-1,-1,-1):
            delta = part["reward"][i]+.99995*future_value-part["value"][i]
            running = delta+.99995*.995*running
            advantage[i] = running
            future_value = part["value"][i]
        all_advantages.append(advantage)
        all_returns.append(advantage+part["value"])
        parts.append(part)
    batch = {key:torch.from_numpy(np.concatenate([part[key] for part in parts])) for key in parts[0]}
    x, actions = batch["features"].float(), batch["action"].long()
    old = batch["log_prob"].float()
    advantage, returns = torch.from_numpy(np.concatenate(all_advantages)), torch.from_numpy(np.concatenate(all_returns)).float()
    advantage = (advantage-advantage.mean())/advantage.std().clamp_min(1e-6)
    with torch.no_grad():
        prior = torch.cat([model.base(part)[0].softmax(-1) for part in x.split(1024)])
    losses = []
    for _ in range(3):
        for index in torch.randperm(len(x)).split(512):
            logits, values = model(x[index])
            distribution = Categorical(logits=logits)
            ratio = (distribution.log_prob(actions[index])-old[index]).exp()
            policy = -torch.minimum(ratio*advantage[index], ratio.clamp(.8,1.2)*advantage[index]).mean()
            value = F.smooth_l1_loss(values, returns[index])
            anchor = F.kl_div(logits.log_softmax(-1),prior[index],reduction="batchmean")
            loss = policy+.3*value+.1*anchor-.003*distribution.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], .5)
            optimizer.step()
            losses.append((float(policy.detach()),float(value.detach()),float(anchor.detach())))
    means=np.mean(losses,axis=0)
    return {"on_policy_decisions":len(x),"epochs":3,"optimizer_steps":len(losses),
            "policy_loss":float(means[0]),"critic_loss":float(means[1]),"anchor_kl":float(means[2])}


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__,args.out/"runner_source.py")
    shutil.copy2(Path(__file__).with_name("v912_normal_campaign.py"),args.out/"campaign_source.py")
    torch.set_num_threads(1)
    torch.manual_seed(932)
    model = NormalPPOPolicy(args.foundation)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.001)
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    training=list(range(29500,29500+args.rounds*4))
    development=list(range(29600,29604))
    validation=list(range(29700,29708))
    plan={"foundation":str(args.foundation),"foundation_sha256":sha256(args.foundation),
          "binary_sha256":sha256(args.binary),"training_roots":training,"development":development,
          "validation":validation,"teacher_recipe":recipe.__dict__,"algorithm":"PPO on complete native campaigns",
          "reward":{"normal_clear":100,"game_over_or_failed_ending":-8,"stage_change":10,"death":-3,"spent_bomb":-.03},
          "adapter":"bounded one-logit residuals in active player states of stages 4–6; first three stages preserved",
          "rounds":args.rounds,"gamma":.99995,"gae_lambda":.995,"epochs":3}
    save_json(args.out/"plan.json",plan)
    current=args.out/"initial.ts"
    export(model,current)
    rounds=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        best_rows=panel(pool,args,"initial-dev",development,recipe,current)
        best=current
        for number in range(1,args.rounds+1):
            seeds=training[(number-1)*4:number*4]
            rollouts=panel(pool,args,f"sample-{number}",seeds,recipe,current,"sample")
            metrics=update(model,optimizer,[args.out/f"sample-{number}-{seed}" for seed in seeds])
            current=args.out/f"ppo-{number}.ts"
            export(model,current)
            rows=panel(pool,args,f"dev-{number}",development,recipe,current)
            if rank(rows)>rank(best_rows):
                best,best_rows=current,rows
            rounds.append({"round":number,"rollouts":summary(rollouts),"update":metrics,
                           "development":summary(rows),"selected":str(best)})
            save_json(args.out/"progress.json",{"rounds":rounds})
            print("Normal PPO",rounds[-1],flush=True)
        save_json(args.out/"selection.json",{"selected":str(best),"selected_sha256":sha256(best),"development":best_rows})
        rows=panel(pool,args,"campaign",validation,recipe,best)
    save_json(args.out/"results.json",{"plan":plan,"rounds":rounds,"selected":str(best),"selected_sha256":sha256(best),
              "episodes":rows,"summary":summary(rows)})
    print("Normal PPO final",summary(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("binary","game","foundation","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args())
