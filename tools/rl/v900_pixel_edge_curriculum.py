"""Train the same pure-visual edge policy through all three arena difficulties."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_pixel_distill as distill
from tools.rl import v900_pixel_edge_level2 as level2
from tools.rl.v900_edge_route_teacher import EdgeRouteTeacher

FAMILIES = ("train", "holdout")
DIFFICULTIES = (1, 2, 3)
EVAL_ROOTS = list(range(102800, 102848))
SCREEN_ROOTS = list(range(102000, 102012))
DEMO_ROOTS = {level: list(range(102100 + 100 * level, 102136 + 100 * level))
              for level in DIFFICULTIES}
ON_POLICY_ROOTS = {level: list(range(102500 + 64 * level, 102520 + 64 * level))
                   for level in (2, 3)}
EVAL = {f"l{level}_{family}_{'mixed' if prefix else 'normal'}": (EVAL_ROOTS, family, level, prefix)
        for level in DIFFICULTIES for family in FAMILIES for prefix in (False, "mixed")}
STAGE_UPDATES = {"recovery": 1500, "all_levels": 1800, "student_rollouts": 950}
STAGE_LR = {"recovery": .00028, "all_levels": .00026, "student_rollouts": .00018}
REHEARSAL_ROWS = 15_000


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def screen_teachers(initial):
    teachers = {"state": level2.load_teacher(initial),
                "corridor": level2.corridor_policy(91, 94),
                "route": EdgeRouteTeacher()}
    plan = {f"{family}_{'mixed' if prefix else 'normal'}": (SCREEN_ROOTS, family, 1, prefix)
            for family in FAMILIES for prefix in (False, "mixed")}
    chosen, evidence = {}, {}
    for level in DIFFICULTIES:
        cells = {name: (roots, family, level, prefix)
                 for name, (roots, family, _, prefix) in plan.items()}
        evidence[str(level)] = {name: distill.evaluate(cells, state_policy=policy)
                                for name, policy in teachers.items()}
        score = {name: level2.counts(rows) for name, rows in evidence[str(level)].items()}
        chosen[level] = max(score, key=lambda name: (
            min(score[name][f"{family}_normal"] for family in FAMILIES),
            sum(score[name][f"{family}_mixed"] for family in FAMILIES)))
        print("Teacher screen", level, score, "selected", chosen[level], flush=True)
    return chosen, {level: teachers[name] for level, name in chosen.items()}, evidence


def demonstrations(level, teacher):
    samples, evidence = {}, {}
    for family in FAMILIES:
        for prefix in (False, True):
            rows, labeled, _ = distill.rollout(DEMO_ROOTS[level], family, level, state_policy=teacher,
                                              label_policy=teacher, forced_prefix=prefix,
                                              label_start=8 if prefix else 0)
            key = (family, prefix)
            samples[key] = labeled
            evidence[f"{family}_{'perturbed' if prefix else 'normal'}"] = {
                "rows": rows, "labeled_decisions": len(labeled)}
    return samples, evidence


def draw(dataset, count, generator):
    return [dataset[i] for i in generator.choice(len(dataset), count, replace=count > len(dataset))]


def balanced_pool(datasets, shares, seed):
    random = np.random.default_rng(seed)
    pool = []
    for level, share in shares.items():
        groups = datasets[level]
        rows = int(REHEARSAL_ROWS * share) // len(groups)
        for group in groups.values():
            pool.extend(draw(group, rows, random))
    return pool


def update(model, pool, stage, init, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=STAGE_LR[stage])
    rng = torch.Generator(device=device).manual_seed(3000 + init + STAGE_UPDATES[stage])
    return distill.fit(model, optimizer, rng, pool, STAGE_UPDATES[stage], device)


def student_samples(model, teachers, device):
    samples, evidence = {}, {}
    for level in (2, 3):
        samples[level], evidence[str(level)] = {}, {}
        for family in FAMILIES:
            for prefix in (False, True):
                rows, labeled, _ = distill.rollout(
                    ON_POLICY_ROOTS[level], family, level, pixels_policy=distill.pixel_actions(model, device),
                    label_policy=teachers[level], forced_prefix=prefix, label_start=8 if prefix else 0)
                samples[level][(family, prefix)] = labeled
                evidence[str(level)][f"{family}_{'perturbed' if prefix else 'normal'}"] = {
                    "rows": rows, "labeled_decisions": len(labeled)}
    return samples, evidence


def freeze_and_evaluate(out, model, tag, init, device):
    checkpoint = distill.save_policy(out, f"{tag}_{init}", model)
    model = distill.load_pixels(out / checkpoint["file"], device)
    return checkpoint, distill.evaluate(EVAL, pixels_policy=distill.pixel_actions(model, device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True, type=Path)
    parser.add_argument("--level2", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    source = json_read(args.level2 / "results.json")
    inits = [cell["init"] for cell in source["visual"]]
    if inits != [0, 1, 2]:
        raise ValueError("the three level-two DAgger checkpoints are required")
    train_roots = sum([*DEMO_ROOTS.values(), *ON_POLICY_ROOTS.values()], [])
    assert len(set(train_roots + EVAL_ROOTS + SCREEN_ROOTS)) == len(train_roots + EVAL_ROOTS + SCREEN_ROOTS)
    source_weights = [cell["dagger"]["checkpoint"] for cell in source["visual"]]
    for checkpoint in source_weights:
        if digest(args.level2 / checkpoint["file"]) != checkpoint["sha256"]:
            raise ValueError(f"starting checkpoint is different: {checkpoint['file']}")
    plan = {"schema": "v900.edge_pixel_curriculum/1", "identity": level2.plan_identity(device),
            "curriculum_sha256": digest(Path(__file__)), "route_teacher_sha256": digest(
                REPO / "tools/rl/v900_edge_route_teacher.py"),
            "initial": str(args.initial), "level2": str(args.level2), "source_weights": source_weights,
            "demo_roots": DEMO_ROOTS, "student_roots": ON_POLICY_ROOTS,
            "teacher_screen_roots": SCREEN_ROOTS, "evaluation": EVAL, "updates": STAGE_UPDATES,
            "learning_rates": STAGE_LR, "initializations": inits, "rehearsal_rows": REHEARSAL_ROWS,
            "training_families": FAMILIES, "train_prefix": "single direction for 8 decisions",
            "eval_prefix": "two distinct directions, 4 decisions each",
            "real_engine_episodes": 0, "arena_audio": "none"}
    distill.atomic_json(args.out / "plan.json", plan)
    chosen, teachers, screen = screen_teachers(args.initial)
    result = {**plan, "teachers": chosen, "teacher_screen": screen, "visual": []}
    distill.atomic_json(args.out / "results.json", result)
    teacher_eval = {}
    for panel, (roots, family, level, prefix) in EVAL.items():
        teacher_eval[panel] = distill.rollout(roots, family, level, state_policy=teachers[level], forced_prefix=prefix)[0]
    result["teacher_eval"] = teacher_eval
    print("Frozen teacher scores", level2.counts(teacher_eval), flush=True)

    datasets, training_rows = {}, {}
    for level in DIFFICULTIES:
        datasets[level], training_rows[str(level)] = demonstrations(level, teachers[level])
        print("Collected demos", level, {str(k): len(v) for k, v in datasets[level].items()}, flush=True)
    result["teacher_rollouts"] = training_rows
    distill.atomic_json(args.out / "results.json", result)
    recovery_pool = balanced_pool(datasets, {1: .40, 2: .60}, 900)
    all_levels_pool = balanced_pool(datasets, {1: .23, 2: .32, 3: .45}, 901)

    for init, checkpoint in zip(inits, source_weights, strict=True):
        student = distill.load_pixels(args.level2 / checkpoint["file"], device)
        frozen = distill.evaluate(EVAL, pixels_policy=distill.pixel_actions(student, device))
        stages = {"frozen": {"assessment": frozen}}
        for stage, pool in (("recovery", recovery_pool), ("all_levels", all_levels_pool)):
            fit = update(student, pool, stage, init, device)
            saved, scores = freeze_and_evaluate(args.out, student, stage, init, device)
            stages[stage] = {"fit": fit, "checkpoint": saved, "assessment": scores}
            print(stage, init, level2.counts(scores), flush=True)
        on_policy, rows = student_samples(student, teachers, device)
        pool = (balanced_pool(datasets, {1: .19, 2: .20, 3: .21}, 902)
                + balanced_pool(on_policy, {2: .12, 3: .28}, 903 + init))
        fit = update(student, pool, "student_rollouts", init, device)
        saved, scores = freeze_and_evaluate(args.out, student, "student_rollouts", init, device)
        stages["student_rollouts"] = {"fit": fit, "checkpoint": saved, "assessment": scores}
        print("student_rollouts", init, level2.counts(scores), "frozen", level2.counts(frozen), flush=True)
        for stage in ("recovery", "all_levels", "student_rollouts"):
            cells = stages[stage]["assessment"]
            stages[stage]["vs_frozen"] = {panel: distill.paired(score, frozen[panel])
                                          for panel, score in cells.items()}
        result["visual"].append({"init": init, "student_rollouts_data": rows, **stages})
        result["seconds"] = time.perf_counter() - started
        distill.atomic_json(args.out / "results.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
