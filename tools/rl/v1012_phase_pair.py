"""Paired four-cell comparison of two deterministic student result panels.

Reads two ``results.json`` documents produced by a student-mode campaign panel
(``mode="student"``, argmax actions, two-frame decisions, one episode per seed),
verifies that both panels are the same kind of evidence on the same seed set but
from different checkpoints, and reports the paired outcome per root seed plus the
aggregate four-cell table:

    both_win / candidate_only / reference_only / both_loss

plus each side's numerator/denominator and the net gain
(``candidate_only - reference_only``), and the per-root ``end`` and
``visited_stages`` differences between the two sides.

This tool only reads the two input JSON documents and writes one JSON report (and
stdout).  It never starts the game, a collector or an evaluation.

Minimal input contract (top-level object):
    plan.seeds                 non-empty list of unique integer root seeds
    plan.checkpoint_sha256     64-hex sha256 of the evaluated checkpoint
    plan.decision_frames       2, or (when plan omits the field, as
                               ``v985_fast_campaign.py`` panels do) every episode
                               record carries ``decision_frames: 2``
    plan.mode                 "student" (or document "mode", or every episode row);
                               "sample" (stochastic) panels are rejected
    episodes                   non-empty list of episode records; a record may be
                               flat or wrapped as {"episode": {...}}; it must carry
                               seed, normal_cleared, and (for the difference report)
                               end and visited_stages

The report records which decision-frame evidence was actually used in
``decision_frame_evidence`` (plan-level or per-episode), so a pass on a v985
panel (no ``plan.decision_frames``) is distinguishable from a pass on a panel
that states the field at the plan level.
Optional per-episode (or per-plan) ``root`` / ``panel`` / ``group`` groups the
four-cell report; without it every seed is reported in one ``all`` root.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HEX64 = re.compile(r"^[0-9a-f]{64}$")
OUTCOMES = ("both_win", "candidate_only", "reference_only", "both_loss")
ROOT_KEYS = ("root", "panel", "group")


def fail(message):
    raise SystemExit(f"v1012-pair: {message}")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def normalize_episodes(episodes, role):
    rows = []
    for index, item in enumerate(episodes):
        if not isinstance(item, dict):
            fail(f"{role}: episodes[{index}] is not an object")
        row = item["episode"] if isinstance(item.get("episode"), dict) else item
        rows.append(row)
    return rows


def mode_evidence(document, plan, rows, role):
    evidence = []
    if "mode" in document:
        evidence.append(("document.mode", document["mode"]))
    if "mode" in plan:
        evidence.append(("plan.mode", plan["mode"]))
    row_modes = [row["mode"] for row in rows if "mode" in row]
    if row_modes:
        if len(row_modes) != len(rows):
            fail(f"{role}: only {len(row_modes)}/{len(rows)} episode records carry mode")
        if any(value != "student" for value in row_modes):
            fail(f"{role}: episode rows are not all mode='student': {sorted(set(map(str, row_modes)))}")
        evidence.append(("episodes[].mode", "student"))
    if not evidence:
        fail(f"{role}: no mode field (document.mode / plan.mode / episodes[].mode); "
             "expected 'student' evidence")
    for name, value in evidence:
        if value == "sample":
            fail(f"{role}: {name} is 'sample'; a paired comparison needs a deterministic "
                 "student panel (argmax actions, no sampling)")
        if value != "student":
            fail(f"{role}: {name} is {value!r}, expected 'student'")
    return [name for name, _ in evidence]


def decision_frame_evidence(plan, rows, role):
    """Return the evidence labels proving two-frame decisions.

    Older/current campaign panels disagree on where the evidence lives:
    v1005/v1011/v1012-shaped panels state ``plan.decision_frames == 2``, while
    ``v985_fast_campaign.py --mode student`` never writes the plan-level field and
    instead records ``decision_frames: 2`` on every episode row.  Either form is
    accepted, but the report records which one was used; when the plan field is
    absent, *every* episode must carry the field so the two-frame claim covers
    the whole panel.
    """
    if "decision_frames" in plan:
        value = plan["decision_frames"]
        if value != 2:
            fail(f"{role}: plan.decision_frames is {value!r}, expected 2")
        for row in rows:
            if "decision_frames" in row and row["decision_frames"] != 2:
                fail(f"{role}: episode seed {row.get('seed')} decision_frames is "
                     f"{row['decision_frames']}, expected 2")
        return ["plan.decision_frames==2"]
    present = [row for row in rows if "decision_frames" in row]
    if not present:
        fail(f"{role}: no decision-frame evidence: plan.decision_frames is absent and no "
             "episode record carries decision_frames; expected two-frame decisions")
    if len(present) != len(rows):
        fail(f"{role}: plan.decision_frames is absent and only {len(present)}/{len(rows)} "
             "episode records carry decision_frames; every episode must record it")
    for row in rows:
        if row["decision_frames"] != 2:
            fail(f"{role}: episode seed {row.get('seed')} decision_frames is "
                 f"{row['decision_frames']}, expected 2")
    return [f"episodes[].decision_frames==2 ({len(rows)}/{len(rows)})"]


def checkpoint_sha(plan, role):
    value = plan.get("checkpoint_sha256")
    if not isinstance(value, str) or not HEX64.match(value.strip().lower()):
        fail(f"{role}: plan.checkpoint_sha256 must be a 64-hex sha256, got {value!r}")
    return value.strip().lower()


def plan_seeds(plan, role):
    value = plan.get("seeds")
    if not isinstance(value, list) or not value:
        fail(f"{role}: plan.seeds must be a non-empty list")
    seeds = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            fail(f"{role}: plan.seeds entry {item!r} is not an integer seed")
        seeds.append(item)
    if len(set(seeds)) != len(seeds):
        duplicate = sorted({seed for seed in seeds if seeds.count(seed) > 1})
        fail(f"{role}: plan.seeds contains duplicates: {duplicate}")
    return seeds


def episode_cleared(row, role):
    seed = row["seed"]
    if "normal_cleared" not in row:
        fail(f"{role}: episode seed {seed} has no normal_cleared")
    value = row["normal_cleared"]
    if not isinstance(value, (bool, int)) or value not in (0, 1):
        fail(f"{role}: episode seed {seed} normal_cleared is {value!r}, expected bool")
    return bool(value)


def root_value(row, plan):
    for key in ROOT_KEYS:
        if key in row and row[key] is not None:
            return row[key]
    for key in ROOT_KEYS:
        if key in plan and plan[key] is not None:
            return plan[key]
    return "all"


def canonical_root(value):
    return json.dumps(value, sort_keys=True, default=str)


def load_panel(path, role):
    if not path.is_file():
        fail(f"{role} results.json is missing: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        fail(f"cannot read {role} results.json {path}: {error}")
    if not isinstance(document, dict):
        fail(f"{role} results.json is not a JSON object: {path}")
    plan = document.get("plan")
    if not isinstance(plan, dict):
        fail(f"{role} results.json has no plan object")
    episodes = document.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        fail(f"{role} results.json has no non-empty episodes list")
    rows = normalize_episodes(episodes, role)
    evidence = mode_evidence(document, plan, rows, role)
    frame_evidence = decision_frame_evidence(plan, rows, role)
    stochastic_seen = [row for row in rows if "stochastic_decisions" in row]
    if stochastic_seen:
        if len(stochastic_seen) != len(rows):
            fail(f"{role}: only {len(stochastic_seen)}/{len(rows)} episode records carry stochastic_decisions")
        for row in rows:
            value = row["stochastic_decisions"]
            if isinstance(value, bool) or not isinstance(value, int) or value != 0:
                fail(f"{role}: episode seed {row.get('seed')} stochastic_decisions is {value!r}; "
                     "a deterministic student panel must record zero")
        evidence.append("episodes[].stochastic_decisions==0")
    seeds = plan_seeds(plan, role)
    checkpoint = checkpoint_sha(plan, role)
    by_seed = {}
    for row in rows:
        if "seed" not in row:
            fail(f"{role}: an episode record has no seed")
        seed = row["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            fail(f"{role}: episode seed {seed!r} is not an integer")
        if seed in by_seed:
            fail(f"{role}: duplicate episode seed {seed}")
        by_seed[seed] = row
    if set(by_seed) != set(seeds):
        missing = sorted(set(seeds) - set(by_seed))
        extra = sorted(set(by_seed) - set(seeds))
        fail(f"{role}: episode seeds do not match plan.seeds (missing {missing}, extra {extra})")
    if len(rows) != len(seeds):
        fail(f"{role}: {len(rows)} episode records for {len(seeds)} plan.seeds")
    cleared = {seed: episode_cleared(by_seed[seed], role) for seed in seeds}
    roots = {seed: root_value(by_seed[seed], plan) for seed in seeds}
    return {
        "role": role,
        "path": str(path),
        "sha256": sha256_file(path),
        "mode_evidence": evidence,
        "decision_frames": 2,
        "decision_frame_evidence": frame_evidence,
        "checkpoint_sha256": checkpoint,
        "seeds": seeds,
        "rows": by_seed,
        "cleared": cleared,
        "roots": roots,
    }


def outcome_of(candidate_cleared, reference_cleared):
    if candidate_cleared and reference_cleared:
        return "both_win"
    if candidate_cleared:
        return "candidate_only"
    if reference_cleared:
        return "reference_only"
    return "both_loss"


def difference_record(candidate_row, reference_row, field, seed):
    candidate_value = candidate_row.get(field)
    reference_value = reference_row.get(field)
    if candidate_value is None or reference_value is None:
        return None, {"seed": seed, "missing": True,
                      "candidate": candidate_value, "reference": reference_value}
    if candidate_value != reference_value:
        return {"seed": seed, "candidate": candidate_value, "reference": reference_value}, None
    return None, None


def aggregate(pairs, root_label):
    counts = {name: 0 for name in OUTCOMES}
    end_differences, end_missing = [], []
    visited_differences, visited_missing = [], []
    cleared_candidate = cleared_reference = 0
    for pair in pairs:
        counts[pair["outcome"]] += 1
        cleared_candidate += int(pair["candidate_cleared"])
        cleared_reference += int(pair["reference_cleared"])
        if pair["end_differs"] is None:
            end_missing.append({"seed": pair["seed"], "candidate": pair["candidate_end"],
                                "reference": pair["reference_end"]})
        elif pair["end_differs"]:
            end_differences.append({"seed": pair["seed"], "candidate": pair["candidate_end"],
                                    "reference": pair["reference_end"]})
        if pair["visited_stages_differ"] is None:
            visited_missing.append({"seed": pair["seed"],
                                    "candidate": pair["candidate_visited_stages"],
                                    "reference": pair["reference_visited_stages"]})
        elif pair["visited_stages_differ"]:
            visited_differences.append({"seed": pair["seed"],
                                        "candidate": pair["candidate_visited_stages"],
                                        "reference": pair["reference_visited_stages"]})
    total = len(pairs)
    record = {
        "root": root_label,
        "seeds": [pair["seed"] for pair in pairs],
        "episodes": total,
        "counts": counts,
        "candidate": {"cleared": cleared_candidate, "total": total,
                      "rate": cleared_candidate / total if total else 0.0},
        "reference": {"cleared": cleared_reference, "total": total,
                      "rate": cleared_reference / total if total else 0.0},
        "net_gain": counts["candidate_only"] - counts["reference_only"],
        "end_differences": end_differences,
        "end_missing": end_missing,
        "visited_stage_differences": visited_differences,
        "visited_stage_missing": visited_missing,
    }
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new JSON report path (must not exist)")
    args = parser.parse_args(argv)

    out = args.out.resolve()
    if out.exists():
        fail(f"output already exists (refusing to overwrite): {out}")
    candidate = load_panel(args.candidate.resolve(), "candidate")
    reference = load_panel(args.reference.resolve(), "reference")
    if candidate["checkpoint_sha256"] == reference["checkpoint_sha256"]:
        fail("candidate and reference plan.checkpoint_sha256 are identical; "
             "a paired comparison needs two different checkpoints")
    if set(candidate["seeds"]) != set(reference["seeds"]):
        missing = sorted(set(candidate["seeds"]) - set(reference["seeds"]))
        extra = sorted(set(reference["seeds"]) - set(candidate["seeds"]))
        fail(f"candidate and reference plan.seeds differ (missing {missing}, extra {extra}); "
             "paired comparison needs the same seed set")
    root_mismatch = [seed for seed in candidate["seeds"]
                     if canonical_root(candidate["roots"][seed]) != canonical_root(reference["roots"][seed])]
    if root_mismatch:
        fail(f"candidate and reference disagree on the root group of {root_mismatch}")

    pairs = []
    for seed in candidate["seeds"]:
        candidate_row = candidate["rows"][seed]
        reference_row = reference["rows"][seed]
        candidate_cleared = candidate["cleared"][seed]
        reference_cleared = reference["cleared"][seed]
        end_difference, end_missing = difference_record(candidate_row, reference_row, "end", seed)
        visited_difference, visited_missing = difference_record(
            candidate_row, reference_row, "visited_stages", seed)
        pairs.append({
            "seed": seed,
            "root": candidate["roots"][seed],
            "candidate_cleared": candidate_cleared,
            "reference_cleared": reference_cleared,
            "outcome": outcome_of(candidate_cleared, reference_cleared),
            "candidate_end": candidate_row.get("end"),
            "reference_end": reference_row.get("end"),
            "end_differs": None if end_missing is not None else end_difference is not None,
            "candidate_visited_stages": candidate_row.get("visited_stages"),
            "reference_visited_stages": reference_row.get("visited_stages"),
            "visited_stages_differ": None if visited_missing is not None else visited_difference is not None,
        })

    groups = {}
    for pair in pairs:
        key = canonical_root(pair["root"])
        groups.setdefault(key, {"label": pair["root"], "pairs": []})["pairs"].append(pair)
    root_reports = [aggregate(groups[key]["pairs"], groups[key]["label"])
                    for key in sorted(groups)]
    overall_pairs = pairs
    overall = aggregate(overall_pairs, "ALL")
    overall["roots"] = len(root_reports)

    report = {
        "command": "pair",
        "scope": "paired four-cell comparison of two deterministic student panels; "
                 "read-only inputs, no game, collection or evaluation",
        "candidate": {"path": candidate["path"], "sha256": candidate["sha256"],
                      "mode_evidence": candidate["mode_evidence"],
                      "decision_frame_evidence": candidate["decision_frame_evidence"],
                      "checkpoint_sha256": candidate["checkpoint_sha256"],
                      "seeds": len(candidate["seeds"])},
        "reference": {"path": reference["path"], "sha256": reference["sha256"],
                      "mode_evidence": reference["mode_evidence"],
                      "decision_frame_evidence": reference["decision_frame_evidence"],
                      "checkpoint_sha256": reference["checkpoint_sha256"],
                      "seeds": len(reference["seeds"])},
        "validation": {
            "mode": "student",
            "deterministic": True,
            "decision_frames": 2,
            "decision_frame_evidence": {
                "candidate": candidate["decision_frame_evidence"],
                "reference": reference["decision_frame_evidence"],
            },
            "same_seed_set": True,
            "different_checkpoints": True,
            "per_episode_seed_and_normal_cleared": True,
            "end_and_visited_stages_fields": {
                "candidate": sum(1 for row in candidate["rows"].values()
                                 if "end" in row and "visited_stages" in row),
                "reference": sum(1 for row in reference["rows"].values()
                                 if "end" in row and "visited_stages" in row),
                "episodes": len(pairs),
            },
        },
        "outcome_legend": {
            "both_win": "candidate and reference both cleared the root seed",
            "candidate_only": "only the candidate cleared the root seed",
            "reference_only": "only the reference cleared the root seed",
            "both_loss": "neither side cleared the root seed",
            "net_gain": "candidate_only - reference_only",
        },
        "overall": overall,
        "roots": root_reports,
        "pairs": pairs,
        "source_sha256": sha256_file(Path(__file__).resolve()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)

    header = (f"{'root':<14}{'n':>4}{'both':>6}{'cand':>6}{'ref':>6}{'loss':>6}"
              f"{'cand_num':>10}{'ref_num':>9}{'net':>6}")
    print("pair four-cell (student, deterministic, two frames)")
    print(f"candidate {candidate['checkpoint_sha256']} seeds={len(candidate['seeds'])} "
          f"decision_frames_via={candidate['decision_frame_evidence']}")
    print(f"reference {reference['checkpoint_sha256']} seeds={len(reference['seeds'])} "
          f"decision_frames_via={reference['decision_frame_evidence']}")
    print(header)
    for record in root_reports + [overall]:
        label = "ALL" if record is overall else str(record["root"])
        counts = record["counts"]
        print(f"{label:<14}{record['episodes']:>4}{counts['both_win']:>6}"
              f"{counts['candidate_only']:>6}{counts['reference_only']:>6}"
              f"{counts['both_loss']:>6}"
              f"{str(record['candidate']['cleared']) + '/' + str(record['candidate']['total']):>10}"
              f"{str(record['reference']['cleared']) + '/' + str(record['reference']['total']):>9}"
              f"{record['net_gain']:>+6}")
        if record["end_differences"]:
            print(f"  end differs: {[(item['seed'], item['candidate'], item['reference']) for item in record['end_differences']]}")
        if record["visited_stage_differences"]:
            print(f"  visited_stages differ: {[(item['seed'], item['candidate'], item['reference']) for item in record['visited_stage_differences']]}")
        if record["end_missing"] or record["visited_stage_missing"]:
            print(f"  missing end/visited fields: end={len(record['end_missing'])} "
                  f"visited={len(record['visited_stage_missing'])}")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
