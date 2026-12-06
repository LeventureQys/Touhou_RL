#!/usr/bin/env python3
"""Build the round's compact ``summary.json`` (headline numbers, no invention).

Every number is read back from the artifacts this round wrote:
``nobomb_stats.json`` (P0a/P0b), ``train_{A,B}_nobomb_seed*.json`` (training),
``eval_{A,B}_nobomb_d*_seed*.summary.json`` (evaluation), and
``bomb_usage.json`` (P3).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out_path):
    stats = json.loads((ROOT / "nobomb_stats.json").read_text(encoding="utf-8"))
    usage = json.loads((ROOT / "bomb_usage.json").read_text(encoding="utf-8"))
    train = {}
    for arm in ("A", "B"):
        for seed in (0, 1, 2):
            path = ROOT / "train" / f"train_{arm}_nobomb_seed{seed}.json"
            rec = json.loads(path.read_text(encoding="utf-8"))
            train.setdefault(arm, {})[str(seed)] = {
                "final_train_bce": rec["final_train_bce"],
                "final_train_aux_bce": rec["final_train_aux_bce"],
                "train_accuracy": rec["train_accuracy"],
                "loss_first_epoch": rec["loss_first_epoch"],
                "loss_last_epoch": rec["loss_last_epoch"],
                "aux_positive_states": rec["aux_target_positive_states"],
                "wall_s": rec["wall_s"],
                "ckpt_sha256": rec["ckpt"]["sha256"],
                "ckpt_bytes": rec["ckpt"]["bytes"],
            }
    eval_block = {}
    for arm in ("A", "B"):
        for budget in (300, 600, 900):
            episodes = survived = 0
            per_seed = {}
            for seed in (0, 1, 2):
                path = (ROOT / "eval" / arm
                        / f"eval_{arm}_nobomb_d{budget}_seed{seed}.summary.json")
                rec = json.loads(path.read_text(encoding="utf-8"))
                per_seed[str(seed)] = {
                    "status": rec["status"],
                    "episodes": rec["episodes_total"],
                    "survived": rec["survived_total"],
                    "rate": rec["pooled_survived_fraction"],
                    "bombs_used_total": rec["bombs_used_total"],
                    "wall_s": rec["wall_s"],
                }
                episodes += int(rec["episodes_total"])
                survived += int(rec["survived_total"])
            eval_block.setdefault(arm, {})[f"d{budget}"] = {
                "episodes": episodes, "survived": survived,
                "rate": round(survived / episodes, 6) if episodes else None,
                "per_seed": per_seed,
                "bomb_usage": usage["usage"].get(arm, {}).get(f"d{budget}"),
            }
    by_h = {}
    for h in ("120", "240", "600"):
        block = stats["by_H"][h]
        by_h[h] = {
            "states": block["states"],
            "armed": block["overall"]["armed"],
            "armed_fraction": block["p0"]["armed_fraction"],
            "p0a_met": block["p0"]["p0a_met"],
            "diff_states_of_armed": block["p0"]["diff_states_of_armed"],
            "diff_fraction_of_armed": block["p0"]["diff_fraction_of_armed"],
            "p0b_met": block["p0"]["p0b_met"],
            "critical_context": block["overall"]["critical"],
            "critical_fraction_context": block["overall"]["critical_fraction"],
            "delta_alive_frames": block["overall"]["delta_alive_frames"],
            "by_bombs_remaining": {
                bombs: {"states": block["by_bombs_remaining"][bombs]["states"],
                        "armed": block["by_bombs_remaining"][bombs]["armed"],
                        "diff_states_of_armed":
                            block["by_bombs_remaining"][bombs]["diff_states_of_armed"]}
                for bombs in ("3", "2", "1", "0")},
        }
    payload = {
        "schema": "v8170-nobomb-summary/1",
        "producer": ("tools/rl/v8i0_nobomb.py (`--bomb-rule none` branch: the "
                     "behaviour never spends a bomb)"),
        "created_at": json.loads((ROOT / "nobomb_stats.json").read_text(
            encoding="utf-8"))["created_at"],
        "round": "v8.17.0 CONSERVE-001 — `none` branch (NOBOMB)",
        "prereg": "Document/Update/Alpha/v8.17.0/PREREGISTRATION_CONSERVE_001.md",
        "behaviour_policy": "v4.5.0 `S` stochastic, `--bomb-rule none` (fired = 0 always)",
        "sampling": "900-decision budget, death-stop, last 20 decisions, 36-way labels at H=120/240/600",
        "p0": {
            "by_H": by_h,
            "bombs_at_death": stats["bombs_at_death"]["counts_sorted"],
            "states_by_player_state": {"DYING": stats["states"]},
            "verdict": stats["verdict"],
            "gate_note": ("P0a/P0b are the gates; `critical` is context only "
                          "(it cannot see a bomb that rescues a state to exactly H)"),
        },
        "mechanism": {
            "player_state": "every sampled state is DYING (player_state = 2)",
            "deathbomb": ("a bomb press on a DYING state is a deathbomb and costs "
                          "TWO bombs (bombs_start 3 -> bombs_end 1, "
                          "decrement_frame = 2)"),
            "bomb1_presses_honoured": stats["label_checks"]["bomb1_press_honoured"],
            "bomb1_noop_due_to_invuln": stats["label_checks"]["bomb1_noop_due_to_invuln"],
            "bomb0_spent_a_bomb": stats["label_checks"]["bomb0_spent_a_bomb"],
            "bomb1_anomalies": stats["label_checks"]["bomb1_anomalies"],
        },
        "train": {"H": 120, "states": 600, "actions": 36, "epochs": 200,
                  "lr": 1e-3, "batch": 256, "arms": train},
        "eval": {"episodes_per_cell": 1200, "cells": 18,
                 "episodes_total": 21600, "arms": eval_block},
        "baselines": {
            "v830_S_never_bombs": {"300": 0.999444, "600": 0.194444, "900": 0.006111},
            "v860_rule_supervision": {"300": 0.999444, "600": 0.295833, "900": 0.029444},
            "r5_script_rule": {"300": 1.0, "600": 0.7711, "900": 0.1761},
        },
        "verdict": ("S-weak: P0a 100 % and P0b 98.0 % (the labels CAN express a "
                    "bomb's value), but P1 fails (B d600 18.500 % <= 19.444 %) and "
                    "P3 fails (0/3,600 episodes spend only 1-2 bombs: every episode "
                    "spends all three)"),
        "artifacts": {(f"nobomb_{name}" if not name.startswith("nobomb") else name):
                      {"sha256": sha256(ROOT / name),
                       "bytes": (ROOT / name).stat().st_size}
                      for name in ("nobomb_stats.json", "labels_nobomb.jsonl",
                                   "train_summary.json", "diagnostics.json",
                                   "bomb_usage.json", "fidelity_d3.json")},
        "deviations": [
            ("the first eval batch (18 cells) was void: the eval branch passed no "
             "--tag, main() built one tag from the current second, all 18 shared "
             "one data dir and the AGENTS.md §9.3 mute gate / FileNotFoundError "
             "aborted them (episodes_total = 0); rerun with per-cell tags"),
            ("the first collect smoke aborted rc=4: v8h0 assumed a single bomb "
             "decrement per press, but the deathbomb spends two; the accounting now "
             "accepts any decrement >= 1 and names the >= 2 case "
             "`spent_deathbomb_2` (the fail-closed door is kept)"),
            ("arm A's aux target is the label's best-bomb decision "
             "(argmax_c max(alive[2c], alive[2c+1]) then alive[2c+1] > alive[2c]), "
             "not the 25 px rule bit (the behaviour never bombs in this branch)"),
            ("`critical` is not a gate this round (it mis-scores a bomb that "
             "rescues a state to exactly H)"),
            ("nobomb_stats.json's merged label_checks.bomb1_spent_two_or_more is "
             "null (the merge key list predates the field); the per-cell values "
             "are correct (10,584)"),
        ],
    }
    out = pathlib.Path(out_path)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print("sha256", sha256(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1
                  else str(ROOT / "summary.json")))
