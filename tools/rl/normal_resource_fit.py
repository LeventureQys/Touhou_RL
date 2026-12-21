"""Fit a phase-local movement actor on audited, outcome-paired Normal campaigns."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tools.rl.l01_seeds import check as check_seeds
from tools.rl.normal_resource_policy import PhaseMovementStudent, movement_logits, movement_window
from tools.rl.v904_logic_learning import load_policy
from tools.rl.v1010_native_acceptance import natural_start
from touhou_rl.training_arena.logic import require_muted, sha256


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def load_panel(directory, checkpoint, seeds):
    plan_path = directory / "plan.json"
    plan = read(plan_path)
    result = read(directory / "results.json")
    assert plan["group"] == "fit" and plan["cap"] == 180000
    assert result["plan_sha256"] == sha256(plan_path)
    assert tuple(plan["seeds"]) == tuple(result_row["seed"] for result_row in result["episodes"]) == seeds
    assert plan["checkpoint_sha256"] == result["checkpoint_sha256"] == checkpoint
    return plan, {row["seed"]: row for row in result["episodes"]}


def episode(directory, row, checkpoint):
    source = directory / f"campaign-{row['seed']}"
    record = source / "episode.json"
    archive = source / "trajectory.npz"
    end = read(record)
    natural_start(end)
    assert end["seed"] == row["seed"] and end["end"] in ("normal_clear", "game_over", "ending_without_verified_clear")
    assert end["checkpoint_sha256"] == checkpoint and end["observation_features"] == 522
    assert sha256(record) == row["audit"]["record_sha256"]
    assert sha256(archive) == end["trajectory_sha256"] == row["trajectory_sha256"]
    assert row["audit"]["deterministic_actions_checked"] == end["decisions"]
    assert row["audit"]["native_flags_valid"] and row["audit"]["reward_recomputed"]
    require_muted(source / "game")
    with np.load(archive, allow_pickle=False) as data:
        return end, {key: data[key] for key in ("features", "frame", "mask", "action")}


def entries(record):
    return {e["state"]["stage"]: e["state"] for e in record["events"] if e["event"] == "stage_enter"}


def reserve(state):
    return tuple(int(state.get(field, -1)) for field in ("lives_remaining", "bombs_remaining", "player_power"))


def quality(record):
    stage = entries(record)
    early, late = reserve(stage.get(5, {})), reserve(stage.get(7, {}))
    return (int(record["normal_cleared"]), late[0], early[0], late[1], early[1])


def beneficial(candidate, baseline):
    return candidate[0] > baseline[0] or (candidate[0] == baseline[0] and candidate[1] > baseline[1])


def aligned(source, match, include_lead):
    early, variant = source[1], match[1]
    assert source[0]["reset_hash"] == match[0]["reset_hash"]
    assert source[0]["reset_state"] == match[0]["reset_state"]
    count = min(len(early["mask"]), len(variant["mask"]))
    different = np.flatnonzero(early["mask"][:count] != variant["mask"][:count])
    stop = int(different[0]) if len(different) else count
    assert np.array_equal(early["frame"][:stop], variant["frame"][:stop])
    assert np.array_equal(early["features"][:stop], variant["features"][:stop])
    if stop == count:
        assert len(early["mask"]) == len(variant["mask"])
        assert source[0]["final_native_status"] == match[0]["final_native_status"]
        return None
    assert np.array_equal(early["features"][stop], variant["features"][stop])
    assert bool(movement_window(torch.from_numpy(early["features"][stop]), include_lead))
    assert early["action"][stop] % 4 == variant["action"][stop] % 4
    return {"decision": stop, "frame": int(early["frame"][stop]) - 2,
            "phi_action": int(early["action"][stop]), "teacher_action": int(variant["action"][stop])}


def examples(base, trajectory):
    features = torch.from_numpy(trajectory["features"])
    active = movement_window(features, True)
    sample = features[active]
    actions = torch.from_numpy(trajectory["action"])[active]
    with torch.inference_mode():
        batches = []
        for part in sample.split(1024):
            logits = base(part)[0]
            top = logits.topk(2, dim=-1).values
            close = (top[:, 0] - top[:, 1] < 1e-4).nonzero().flatten()
            for index in close.tolist():
                logits[index] = base(part[index])[0]
            batches.append(logits)
        logits = torch.cat(batches)
    scores = movement_logits(logits)
    target = actions // 4
    original = logits.argmax(-1)
    assert torch.equal(actions % 4, original % 4)
    corrected = target != original // 4
    # Give each root equal weight and retain the surrounding Phi behavior.
    weights = torch.where(corrected, 8., 1.)
    weights /= weights.sum()
    return sample, scores, target, weights, corrected


def freeze(out, student, baseline_proof, features, scores, target, corrections):
    final = out / "policy.ts"
    student.eval()
    torch.jit.script(student).save(str(final))
    reference = load_policy(final)
    with torch.inference_mode():
        output, estimate = reference(features)
        original, original_estimate = student.base(features)
        expected, expected_estimate = student(features)
        baseline_logits, baseline_value = reference(baseline_proof)
        pure_logits, pure_value = student.base(baseline_proof)
    assert torch.equal(expected, output) and torch.equal(expected_estimate, estimate)
    assert torch.equal(output.argmax(-1) % 4, original.argmax(-1) % 4)
    assert torch.equal(estimate, original_estimate)
    assert torch.equal(baseline_logits, pure_logits) and torch.equal(baseline_value, pure_value)
    prediction = output.argmax(-1) // 4
    return {"checkpoint": str(final), "sha256": sha256(final), "outside_scope_exact": len(baseline_proof),
            "within_scope_rows": len(features), "serialized_outputs_exact": True,
            "movement_matches": int((prediction == target).sum()),
            "baseline_movement_matches": int((scores.argmax(-1) == target).sum()),
            "corrections_learned": int(((prediction == target) & corrections).sum()),
            "corrections_available": int(corrections.sum()),
            "changed_moves": int((prediction != original.argmax(-1) // 4).sum())}


def add_cohort(cohort, teacher_root, base, base_sha, pairings, datasets, outside, wins):
    manifest_path = teacher_root / "policies" / "teachers.json"
    manifest = read(manifest_path)
    assert base_sha == manifest["assets"]["phi"]["sha256"]
    seeds = tuple(read(cohort / "plan.json")["seeds"])
    assert seeds and len(seeds) == len(set(seeds))
    check_seeds(seeds, "training")
    assert not set(seeds).intersection(datasets), "repeated fitting root"
    base_plan, base_rows = load_panel(cohort, base_sha, seeds)
    pools = {}
    for name, controller in manifest["teachers"].items():
        controller_sha = sha256(controller["file"])
        assert controller["sha256"] == controller_sha
        folder = teacher_root / name
        plan, rows = load_panel(folder, controller_sha, seeds)
        for key in ("assets", "acceptance_registry", "recipe", "host"):
            assert plan[key] == base_plan[key], (name, key)
        pools[name] = (folder, rows, controller_sha, 55 in controller["phase"])
    for seed in seeds:
        baseline = episode(cohort, base_rows[seed], base_sha)
        original_quality = best_quality = quality(baseline[0])
        best_name, best = "Phi", baseline
        row = {"seed": seed, "Phi": original_quality, "arms": {}}
        wins["Phi"] += original_quality[0]
        for name, (folder, records, digest, lead) in pools.items():
            variant = episode(folder, records[seed], digest)
            divergence = aligned(baseline, variant, lead)
            outcome = quality(variant[0])
            wins[name] += outcome[0]
            row["arms"][name] = {"outcome": outcome, "first_changed_input": divergence,
                                 "trajectory_sha256": variant[0]["trajectory_sha256"]}
            if beneficial(outcome, original_quality) and outcome > best_quality:
                assert divergence is not None
                best_name, best, best_quality = name, variant, outcome
        row["selected"] = best_name
        row["selected_trajectory_sha256"] = best[0]["trajectory_sha256"]
        pairings.append(row)
        if seed == seeds[0]:
            x = torch.from_numpy(baseline[1]["features"])
            outside.append(x[~movement_window(x, True)][::31])
        datasets[seed] = examples(base, best[1])
    return {"baseline": str(cohort), "baseline_results_sha256": sha256(cohort / "results.json"),
            "teacher_manifest_sha256": sha256(manifest_path), "seeds": seeds}


def calibration_report(student, data):
    features, original, target, _, corrected = data
    with torch.inference_mode():
        scores = torch.cat([student.supported_scores(x, prior) for x, prior in
                            zip(features.split(1024), original.split(1024))])
    current = original.argmax(-1)
    gap = scores.amax(-1) - scores.gather(1, current[:, None]).squeeze(1)
    eligible = scores.argmax(-1) != current
    correct = (scores.argmax(-1) == target) & corrected
    results = []
    for margin in (0., .02, .05, .1, .18, .25, .35, .50, .75, 1., 1.5, 2., 3.):
        changed = eligible & (gap > margin)
        hits = int((changed & correct).sum())
        errors = int((changed & ~correct).sum())
        results.append({"margin": margin, "correct_changes": hits, "other_changes": errors})
    viable = [row for row in results if row["correct_changes"] and row["other_changes"] <= 3 * row["correct_changes"]]
    winner = max(viable, key=lambda row: (row["correct_changes"], -row["other_changes"], row["margin"]), default=None)
    return {"rows": len(features), "positive_rows": int(corrected.sum()), "tested_margins": results, "selected": winner}, winner


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(6210)
    args.out.mkdir()
    base_sha = sha256(args.phi)
    base = load_policy(args.phi)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    pairings, outside, datasets = [], [], {}
    wins = Counter()
    cohorts = [add_cohort(phi, teachers, base, base_sha, pairings, datasets, outside, wins)
               for phi, teachers in [(args.baseline, args.teachers), *(args.cohort or [])]]
    pairs = {"wins": dict(wins), "roots": pairings,
             "arm_root_counts": dict(Counter(name for row in pairings for name in row["arms"])),
             "objective_order": ["native_clear", "6B_entry_lives", "5_entry_lives", "6B_entry_bombs", "5_entry_bombs"],
             "best_available_clears": sum(max([row["Phi"][0]] + [arm["outcome"][0] for arm in row["arms"].values()])
                                          for row in pairings)}
    write(args.out / "paired.json", pairs)
    print("fit pairing", wins, "coverage", pairs["best_available_clears"],
          "selected", Counter(row["selected"] for row in pairings), flush=True)

    fit_seeds = [seed for seed in datasets if not args.calibrate or seed % 4 != 0]
    features, scores, target, weights, corrections = [torch.cat(column) for column in
                                                    zip(*(datasets[s] for s in fit_seeds))]
    if not int(corrections.sum()):
        write(args.out / "training.json", {"status": "no_improving_movement_examples", "updates": 0,
                                            "rows": len(features), "cohorts": cohorts})
        return
    advisors = [load_policy(path) for path in (args.advisor or [])]
    student = PhaseMovementStudent(base, include_lead=True, advisors=advisors)
    optimizer = torch.optim.AdamW(student.head.parameters(), lr=.001)
    out_of_scope = torch.cat(outside)
    with torch.inference_mode():
        base_sample, _ = base(out_of_scope)
    original_head = {k: v.detach().clone() for k, v in student.head.state_dict().items()}
    losses, updates = [], 0
    for _ in range(args.epochs):
        weighted_loss = 0.
        for ix in torch.randperm(len(features)).split(256):
            proposed = scores[ix] + student.correction(features[ix])
            if args.calibrate:
                labels = target[ix, None]
                label_score = proposed.gather(1, labels).squeeze(1)
                rival = proposed.scatter(1, labels, -1.e9).amax(1)
                margin = torch.where(corrections[ix], .15, .02)
                loss = (rival - label_score + margin).relu()
            else:
                loss = F.cross_entropy(proposed, target[ix], reduction="none")
            weighted = (loss * weights[ix]).sum()
            objective = weighted / weights[ix].sum()
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            weighted_loss += float(weighted.detach())
            updates += 1
        losses.append(weighted_loss / float(weights.sum()))
    with torch.inference_mode():
        assert torch.equal(base_sample, student.base(out_of_scope)[0])
    assert any(not torch.equal(v, original_head[k]) for k, v in student.head.state_dict().items())
    proof = {"status": "trained", "updates": updates, "loss": losses, "epochs": args.epochs,
             "fit_seeds": fit_seeds, "cohorts": cohorts, "baseline_checkpoint_sha256": base_sha,
             "advisor_sha256": {str(path): sha256(path) for path in (args.advisor or [])}}
    if args.calibrate:
        calibration_seeds = [seed for seed in datasets if seed % 4 == 0]
        calibration = [torch.cat(column) for column in zip(*(datasets[s] for s in calibration_seeds))]
        report, chosen = calibration_report(student, calibration)
        proof.update(calibration_seeds=calibration_seeds, calibration=report)
        if chosen is None:
            proof.update(status="trained_no_supported_calibration_margin")
        else:
            student.minimum_override_margin = chosen["margin"]
    torch.save({"head": student.head.state_dict(), "optimizer": optimizer.state_dict(), "fit": proof},
               args.out / "state.pt")
    if proof["status"] == "trained":
        proof.update(freeze(args.out, student, out_of_scope, features, scores, target, corrections))
    write(args.out / "training.json", proof)
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phi", "baseline", "teachers", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cohort", action="append", nargs=2, type=Path, metavar=("PHI_PANEL", "TEACHER_DIR"))
    parser.add_argument("--advisor", action="append", type=Path)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--epochs", type=int, default=8, choices=range(1, 17))
    run(parser.parse_args())
