#!/usr/bin/env python3
"""Read-only helper for the v8.3.0 BOMBPOL-001 round (no engine, no writes)."""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent


def load(name: str):
    path = ROOT / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def show_preflight() -> None:
    rec = load("preflight.json")
    print("preflight all_pass", rec["all_pass"], "pins", rec["pins"]["all_match"])
    recount = rec["v600_recount"]
    print("states", recount["states"], "groups", recount["groups"],
          "windows", recount["windows"], "seeds", recount["seeds"],
          "rounds", recount["rounds"])


def show_assert(name: str = "ckpt_assertions.json") -> None:
    rec = load(name)
    print(name, "all_pass", rec["all_pass"], "phase", rec["phase"])
    print("engine", rec["engine"].get("match"), rec["engine"].get("sha256", "")[:16])
    for seed, ckpt in rec["ckpts"].items():
        print("  ckpt seed", seed, ckpt["match"], (ckpt["sha256"] or "")[:16])
    print("  labels", rec["v600_labels"]["match"])


def show_fidelity() -> None:
    rec = load("fidelity_d3.json")
    print("D3 all_pass", rec["all_pass"])
    for key, value in rec["assertions"].items():
        print("  ", key, value["passed"])


def show_selfcheck() -> None:
    rec = load("labeller_selfcheck.json")
    print("selfcheck all_pass", rec["all_pass"])
    print("  gate1", rec["gate1"]["matched"], "/", 18, "at H=", rec["H_gate1"])
    g2 = rec["gate2"]
    print("  gate2 labels", g2["actions_labelled"], "complete", g2["complete"],
          "bomb1 spent", g2["bomb1_paths_that_spent_a_bomb"], "/", g2["bomb1_paths"],
          "bomb0 spent", g2["bomb0_paths_that_spent_a_bomb"],
          "decrement", g2["decrement_frames"])
    print("  gate2 bomb0 safe", g2["bomb0_safe"], "bomb1 safe", g2["bomb1_safe"])
    print("  collected", rec["collected_file"])


def show_equiv() -> None:
    rec = load("equiv_check.json")
    print("equiv all_pass", rec["all_pass"], "error", rec.get("error"))
    for entry in rec["episodes_compared"]:
        print("  w%s ep%s actions=%s identical=%s diffs=%s"
              % (entry["window"], entry["episode"], entry["actions_compared"],
                 entry["identical"], entry["field_differences"]))


def show_merge() -> None:
    rec = load("merge.json")
    if rec is None:
        print("merge.json missing")
        return
    stats = rec["label_stats"]
    print("merge rows", rec["rows"], "labels", rec["labels_total"],
          "all_pass", rec["all_pass"])
    for side in ("bomb0", "bomb1"):
        block = stats[side]
        print(" ", side, "labels", block["labels"], "safe_rate", block["safe_rate"],
              "alive_mean", block["alive_frames"]["mean"],
              "alive_median", block["alive_frames"]["median"],
              "bomb_labels_with_a_bomb", block["bomb_labels_that_spent_a_bomb"])
    print("  contrast", stats["contrast"])


def show_train() -> None:
    rec = load("train_summary.json")
    if rec is None:
        print("train_summary.json missing")
        return
    print("train_summary all_pass", rec["all_pass"], "missing", rec["missing"])
    for seed, block in sorted(rec["seeds"].items()):
        print("  seed", seed, "loss %.6f -> %.6f" % (block["loss_first_epoch"],
                                                     block["loss_last_epoch"]),
              "bce %.6f" % block["final_train_bce"],
              "acc %.6f" % block["train_accuracy"],
              "ckpt", block["ckpt"]["sha256"][:16])


def show_diag() -> None:
    rec = load("diagnostics.json")
    if rec is None:
        print("diagnostics.json missing")
        return
    print("diagnostics all_pass", rec["all_pass"], "missing", rec["missing"])
    for budget, block in sorted(rec["budgets"].items(), key=lambda kv: int(kv[0])):
        alive = block["alive_frames"]
        bomb = block["bomb"]
        print(" d%s: %d/%d = %.4f%% mean %.4f median %.1f"
              % (budget, block["survived"], block["episodes"],
                 100.0 * block["survived_fraction"], alive["mean"],
                 alive["median"]))
        print("      bombs/ep mean %s median %s max %s; exhausted %.4f%%; "
              "pressed %d; never %d"
              % (bomb["bombs_used_per_episode"]["mean"],
                 bomb["bombs_used_per_episode"]["median"],
                 bomb["bombs_used_per_episode"]["max"],
                 100.0 * bomb["exhaustion_fraction"],
                 bomb["episodes_that_pressed_bomb"],
                 bomb["episodes_never_bombed"]))
        print("      bombs_used_histogram", bomb["bombs_used_histogram"])
        print("      first_bomb_decision", bomb["first_bomb_decision_histogram"])


def show_smoke() -> None:
    rec = load("smoke.json")
    if rec is None:
        print("smoke.json missing")
        return
    print("smoke all_pass", rec["all_pass"], "checks", rec["checks"])
    for row in rec["rows"]:
        print("  w%s ep%s frames=%s survived=%s emits=%s spent=%s first=%s"
              % (row["window"], row["episode"], row["frames"], row["survived"],
                 row["bomb_emits"], row["bombs_used"],
                 row["first_bomb_decision"]))


def show_row() -> None:
    """First row of the first partial label file (used while collecting)."""
    paths = sorted(ROOT.glob("labels/seed*/labels_round*.jsonl.partial"))
    if not paths:
        print("no partial label file yet")
        return
    line = paths[0].read_text(encoding="utf-8").splitlines()[0]
    row = json.loads(line)
    print("path", paths[0])
    print("key", row["seed"], row["round"], row["window"], row["decision"],
          row["frame"])
    print("labels", len(row["safe"]), len(row["alive_frames"]),
          len(row["bombs_used"]))
    print("state_equal_v600", row["state_equal_v600"],
          "differ", row["state_keys_differ"],
          "keys", len(row["state_keys_compared"]))
    print("features_match_v600", row["features_match_v600"])
    print("bomb1 safe", sum(row["safe"][a] for a in range(36) if a % 2 == 1),
          "bomb0 safe", sum(row["safe"][a] for a in range(36) if a % 2 == 0))
    print("bombs_used by bomb bit",
          {b: sum(row["bombs_used"][a] for a in range(36) if a % 2 == b)
           for b in (0, 1)})


def show_status() -> None:
    for name in ("preflight.json", "ckpt_assertions.json", "fidelity_d3.json",
                 "labeller_selfcheck.json", "equiv_check.json", "merge.json",
                 "train_summary.json", "smoke.json", "diagnostics.json",
                 "audio_audit.json", "process_residue.json"):
        exists = (ROOT / name).is_file()
        print("%-28s %s" % (name, "yes" if exists else "-"))


def main() -> int:
    what = sys.argv[1] if len(sys.argv) > 1 else "status"
    table = {"preflight": show_preflight, "assert": show_assert,
             "fidelity": show_fidelity, "selfcheck": show_selfcheck,
             "equiv": show_equiv, "merge": show_merge, "train": show_train,
             "diag": show_diag, "status": show_status, "row": show_row,
             "smoke": show_smoke}
    action = table.get(what)
    if action is None:
        print("usage: show.py [%s]" % "|".join(sorted(table)))
        return 64
    action()
    return 0


if __name__ == "__main__":
    sys.exit(main())
