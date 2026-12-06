#!/usr/bin/env python3
"""Fact checks for the numbers quoted in RUN.md (no engine)."""
from __future__ import annotations

import json
import pathlib
import sys

import torch

REPO = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
WORK = REPO / ".tmp_v710_adapt"


def rows(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> int:
    audit = json.loads((WORK / "audio_audit.json").read_text(encoding="utf-8"))
    print("audio counts:", audit["counts"], "all_muted:", audit["all_muted"],
          "roots:", {k: v for k, v in list(audit["by_root"].items())[:8]})

    # grad norms + entropy over every adaptation episode
    grad_max, ent_min, ent_max = 0.0, None, None
    nan = 0
    updates = 0
    for seed in (0, 1, 2):
        for row in rows(WORK / "adapt" / f"adapt_seed{seed}.jsonl"):
            if row.get("kind") != "episode":
                continue
            update = row.get("update") or {}
            if not update:
                continue
            updates += 1
            grad_max = max(grad_max, float(update["grad_norm"]))
            ent = float(update["entropy_mean"])
            ent_min = ent if ent_min is None else min(ent_min, ent)
            ent_max = ent if ent_max is None else max(ent_max, ent)
            for key in ("loss", "policy_loss", "g_mean", "g_std"):
                value = float(update[key])
                if value != value or value in (float("inf"), float("-inf")):
                    nan += 1
    print(f"adapt updates={updates} grad_norm_max={grad_max:.6f} "
          f"entropy_min={ent_min:.6f} entropy_max={ent_max:.6f} nonfinite={nan}")

    # ckpt finiteness + parameter drift from round2
    reference = torch.load(str(REPO / ".tmp_v450_cf/ckpt/seed0/round2.pt"),
                           map_location="cpu", weights_only=True)
    worst = 0.0
    nonfinite = []
    for seed in (0, 1, 2):
        for window in (11, 12, 17, 18):
            state = torch.load(str(WORK / "ckpt" / f"seed{seed}" / f"w{window}.pt"),
                               map_location="cpu", weights_only=True)
            for key, tensor in state.items():
                if not bool(torch.isfinite(tensor.float()).all()):
                    nonfinite.append((seed, window, key))
            delta = max(float((state[k].float()
                               - torch.load(str(REPO / f".tmp_v450_cf/ckpt/seed{seed}/round2.pt"),
                                            map_location="cpu",
                                            weights_only=True)[k].float()).abs().max())
                        for k in state)
            worst = max(worst, delta)
            print(f"seed{seed} w{window}: max|w - round2| = {delta:.6f}")
    print(f"nonfinite tensors: {nonfinite}  worst |delta| = {worst:.6f}")

    # post s0 w18 detail (the "long but never finishes" cell)
    post = [row for row in rows(WORK / "post" / "eval_post_seed0.jsonl")
            if row.get("kind") == "episode" and int(row["window"]) == 18]
    offsets = sorted(int(row["first_death_offset"]) for row in post
                     if row["first_death_offset"] is not None)
    returns = sorted(float(row["return_decisions"]) for row in post)
    print(f"post s0 w18: n={len(post)} survived={sum(1 for r in post if r['survived'])} "
          f"return median={returns[len(returns)//2]} "
          f"offset median={offsets[len(offsets)//2]} "
          f"mean_return={sum(returns)/len(returns):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
