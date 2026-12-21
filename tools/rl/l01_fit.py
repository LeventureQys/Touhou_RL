"""Fit the frozen stage-five handoff gate from independently audited native pairs.

Additive entry point for the 2026-12-09 stability work. It reads sweep directories
produced by `tools/rl/l01_sweep.py` (Phi + fixed arms, each independently replayed),
builds the age-85 opportunity table, fits the same linear `GateScorer` that the
deployed actor uses, and reports leave-one-root-out cross-validation so a small
table cannot be mistaken for a validated selector.
"""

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

from tools.rl.l01_seeds import check as check_seeds
from tools.rl.normal_l01_audit import CLOCK, read_arm
from tools.rl.normal_l01_gate import FEATURES, L2, STEP_SIZE, STEPS, THRESHOLD_LOGIT, GateScorer, _features
from tools.rl.v1541_west8_trigger_endings import REFERENCE
from touhou_rl.training_arena.logic import sha256

LABELS = {(True, True): "both_win", (True, False): "baseline_only",
          (False, True): "candidate_only", (False, False): "both_lose"}
WEIGHTS = {"candidate_only": 1.0, "baseline_only": 2.0, "both_win": 0.5, "both_lose": 0.5}


def read(path):
    return json.loads(Path(path).read_bytes())


def table_rows(sweeps, seeds):
    """Collect audited rows: current-state vector at the age-85 opportunity plus outcome label."""
    reference = torch.jit.load(str(REFERENCE), map_location="cpu").eval()
    rows = []
    for out in sweeps:
        plan = read(out / "plan.json")
        hashes = plan["checkpoints_sha256"]
        for seed in seeds:
            if seed not in plan["seeds"]:
                continue
            arms, traces = {}, {}
            for arm in ("Phi", "fixed"):
                arms[arm], traces[arm] = read_arm(out, arm, seed, hashes[arm])
            for arm in ("Phi", "fixed"):
                if not arms[arm]["audited"]:
                    raise ValueError(f"{out}/{arm}/{seed}: missing independent replay")
                if arms[arm]["terminal"] not in ("clear", "defeat"):
                    raise ValueError(f"{out}/{arm}/{seed}: unexpected terminal {arms[arm]['terminal']}")
            opportunity = arms["Phi"]["opportunity_frame"]
            if opportunity is None:
                continue
            if arms["fixed"]["opportunity_frame"] != opportunity:
                raise ValueError(f"{seed}: arms disagree on the opportunity frame")
            with np.load(out / "Phi" / f"campaign-{seed}" / "trajectory.npz", allow_pickle=False) as trace:
                times = trace["state3_age"]
                index = int(np.flatnonzero(times == CLOCK)[0])
                vector = trace["features"][index].copy()
                truth = int(trace["reference_action"][index])
            with torch.inference_mode():
                prior = reference(torch.from_numpy(vector[:522]))[0]
            if int(prior.argmax()) != truth:
                raise ValueError(f"{seed}: Phi prior disagrees with the recorded reference action")
            phi_win = arms["Phi"]["terminal"] == "clear"
            fixed_win = arms["fixed"]["terminal"] == "clear"
            label = LABELS[(phi_win, fixed_win)]
            rows.append({"seed": seed, "sweep": str(out), "index": index,
                         "opportunity_frame": opportunity, "opportunity_position":
                             arms["Phi"]["opportunity_position"],
                         "phi_terminal": arms["Phi"]["terminal"], "fixed_terminal": arms["fixed"]["terminal"],
                         "label": label, "target": float(fixed_win), "weight": WEIGHTS[label],
                         "phi_entry_6b": arms["Phi"]["entry_6b"], "fixed_entry_6b": arms["fixed"]["entry_6b"],
                         "phi_final_resources": arms["Phi"]["final_resources"],
                         "fixed_final_resources": arms["fixed"]["final_resources"],
                         "first_changed_input_frame": arms["fixed"].get("first_changed_input_frame"),
                         "vector": vector, "prior": prior.numpy()})
    return rows


def fit(rows, excluded=()):
    keep = [row for row in rows if row["seed"] not in excluded]
    if not keep:
        raise ValueError("no rows left to fit")
    x = torch.from_numpy(np.stack([row["vector"] for row in keep]))
    prior = torch.from_numpy(np.stack([row["prior"] for row in keep]))
    features = _features(x, prior).to(torch.float64)
    center = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False).clamp_min(.1)
    standardized = (features - center) / scale
    target = torch.tensor([row["target"] for row in keep], dtype=torch.float64)
    weight = torch.tensor([row["weight"] for row in keep], dtype=torch.float64)
    coefficients = nn.Parameter(torch.zeros_like(center))
    bias = nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.SGD((coefficients, bias), lr=STEP_SIZE)
    losses = []
    for _ in range(STEPS):
        scores = standardized @ coefficients + bias
        loss = F.binary_cross_entropy_with_logits(scores, target, weight=weight, reduction="sum")
        loss = loss / weight.sum() + L2 * coefficients.square().sum() / 2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    gate = {"features": list(FEATURES), "center": center.tolist(), "scale": scale.tolist(),
            "weight": coefficients.tolist(), "bias": bias.item(), "threshold_logit": THRESHOLD_LOGIT}
    return gate, losses, keep


def margins_of(gate, rows):
    if not rows:
        return []
    x = torch.from_numpy(np.stack([row["vector"] for row in rows]))
    prior = torch.from_numpy(np.stack([row["prior"] for row in rows]))
    with torch.inference_mode():
        return GateScorer(gate)(x, prior).tolist()


def score(rows, margins):
    """What the gate would have decided, and the resulting per-root outcome."""
    cells = {name: 0 for name in LABELS.values()}
    detail = []
    for row, margin in zip(rows, margins):
        select = margin > 0
        chosen = row["fixed_terminal"] if select else row["phi_terminal"]
        cells[row["label"]] += 1
        detail.append({"seed": row["seed"], "label": row["label"], "margin": margin,
                       "select_fixed": select, "would_clear": chosen == "clear"})
    return {"rows": len(rows), "clears_if_gated": sum(entry["would_clear"] for entry in detail),
            "clears_phi": sum(row["phi_terminal"] == "clear" for row in rows),
            "clears_fixed": sum(row["fixed_terminal"] == "clear" for row in rows),
            "interventions": sum(entry["select_fixed"] for entry in detail),
            "rescues_taken": sum(1 for entry in detail if entry["select_fixed"] and entry["label"] == "candidate_only"),
            "regressions_taken": sum(1 for entry in detail if entry["select_fixed"] and entry["label"] == "baseline_only"),
            "cells": cells, "detail": detail}


def main(args):
    seeds = [int(seed) for seed in args.seeds] if args.seeds else None
    sweeps = [Path(path) for path in args.sweeps]
    for sweep in sweeps:
        if not (sweep / "results.json").is_file():
            raise ValueError(f"{sweep}: incomplete sweep")
    if seeds is None:
        seeds = sorted({seed for sweep in sweeps for seed in read(sweep / "plan.json")["seeds"]})
    check_seeds(seeds, args.role)
    rows = table_rows(sweeps, seeds)
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("duplicate root in the training table")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    gate, losses, kept = fit(rows)
    # Leave-one-root-out: the selection rule is re-fitted without the scored root.
    cv = []
    for seed in sorted({row["seed"] for row in kept}):
        fold_gate, _, _ = fit(rows, excluded=(seed,))
        held = [row for row in kept if row["seed"] == seed]
        cv.extend(score(held, margins_of(fold_gate, held))["detail"])
    report = {"rows": len(kept), "roots": sorted({row["seed"] for row in kept}),
              "cells": {name: sum(row["label"] == name for row in kept) for name in LABELS.values()},
              "loss_first": losses[0], "loss_last": losses[-1], "optimizer_steps": len(losses),
              "learning_rate": STEP_SIZE, "L2": L2, "features": list(FEATURES),
              "Phi_sha256": sha256(REFERENCE), "fit_sweeps": [str(sweep) for sweep in sweeps],
              "seed_check": check_seeds(seeds, args.role), "role": args.role,
              "in_sample": score(kept, margins_of(gate, kept)),
              "leave_one_root_out": cv,
              "leave_one_root_out_clears": sum(entry["would_clear"] for entry in cv),
              "leave_one_root_out_interventions": sum(entry["select_fixed"] for entry in cv),
              "leave_one_root_out_rescues": sum(1 for entry in cv if entry["select_fixed"] and entry["label"] == "candidate_only"),
              "leave_one_root_out_regressions": sum(1 for entry in cv if entry["select_fixed"] and entry["label"] == "baseline_only"),
              "goal_complete": False, "not_final_acceptance": True}
    with (out / "gate.json").open("x") as stream:
        json.dump(gate, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with (out / "table.json").open("x") as stream:
        json.dump([{key: value for key, value in row.items() if key not in ("vector", "prior")} for row in kept],
                  stream, indent=2, allow_nan=False)
    report["gate_sha256"] = sha256(out / "gate.json")
    with (out / "fit.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"gate fit rows={report['rows']} cells={report['cells']} "
          f"in_sample={report['in_sample']['clears_if_gated']} "
          f"looro={report['leave_one_root_out_clears']} interventions={report['leave_one_root_out_interventions']} "
          f"phantom={report['in_sample']['regressions_taken']}", flush=True)
    print(json.dumps({key: report[key] for key in ('cells', 'leave_one_root_out_rescues',
                                                   'leave_one_root_out_regressions')}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sweeps", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--role", default="training", choices=("training", "development", "final"))
    arguments = parser.parse_args()
    assert not arguments.out.exists(), f"refusing to reuse {arguments.out}"
    main(arguments)
