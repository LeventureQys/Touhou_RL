#!/usr/bin/env python3
"""Compact tables out of .tmp_v800_bomb/diagnostics.json (for RUN.md / reporting)."""
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                    else "/mnt/d/WorkShop/Touhou_RL/.tmp_v800_bomb")
diag = json.loads((root / "diagnostics.json").read_text())

print("== pooled (4 windows x 3 seeds x 300 episodes = 3600)")
head = ("arm", "rule", "thr", "n", "alive_mean", "alive_med", "alive_q1", "alive_q3",
        "full600", "full600_frac", "ret_mean", "emits", "used", "bombed_eps",
        "exhausted", "exh_frac")
print("\t".join(head))
for arm in ("A0", "A1", "A2", "A3"):
    p = diag["pooled"][arm]
    print("\t".join(str(v) for v in (
        arm, diag["arms"][arm]["bomb_rule"], diag["arms"][arm]["threshold_px"],
        p["episodes"], p["alive_frames"]["mean"], p["alive_frames"]["median"],
        p["alive_frames"]["q1"], p["alive_frames"]["q3"],
        p["survived"], p["survived_fraction"], p["return_decisions"]["mean"],
        p["bomb_emits_total"], p["bombs_used_total"], p["episodes_that_bombed"],
        p["episodes_exhausted"], p["episodes_exhausted_fraction"])))

print("\n== per (seed, window): alive_frames mean / median / full600")
for arm in ("A0", "A1", "A2", "A3"):
    for seed, block in sorted(diag["arms"][arm]["seeds"].items(), key=lambda kv: int(kv[0])):
        for window, cell in sorted(block["per_window"].items(), key=lambda kv: int(kv[0])):
            print(f"{arm}\ts{seed}\tw{window}\tn={cell['episodes']}\t"
                  f"mean={cell['alive_frames']['mean']}\tmedian={cell['alive_frames']['median']}\t"
                  f"full600={cell['survived']}\temits={cell['bomb_emits_total']}\t"
                  f"used={cell['bombs_used_total']}\texhausted={cell['episodes_exhausted']}")

print("\n== per arm x seed pooled")
for arm in ("A0", "A1", "A2", "A3"):
    for seed, block in sorted(diag["arms"][arm]["seeds"].items(), key=lambda kv: int(kv[0])):
        print(f"{arm}\ts{seed}\tn={block['episodes']}\t"
              f"mean={block['alive_frames']['mean']}\tmedian={block['alive_frames']['median']}\t"
              f"full600={block['survived']}\tfrac={block['survived_fraction']}")

print("\n== A0 vs frozen v4.5.0 stochastic dev eval")
for seed, entry in diag["a0_vs_v450"].items():
    print(f"s{seed}: identical={entry.get('identical')} "
          f"compared={entry.get('compared')} diffs={entry.get('episodes_with_differences')} "
          f"same_len={entry.get('same_length')} first={entry.get('first_difference')}")

audit = json.loads((root / "bomb_audit.json").read_text())
print("\n== bomb audit per arm")
print("\t".join(("arm", "rule", "eps", "emits", "decremented", "used", "emits_ignored",
                 "bombed_eps", "exhausted", "exh_frac", "emits/ep mean", "used/ep mean",
                 "used/ep max", "latency_frames", "all_pass")))
for arm in ("A0", "A1", "A2", "A3"):
    b = audit["arms"][arm]
    print("\t".join(str(v) for v in (
        arm, b["bomb_rule"], b["episodes"], b["emits"], b["decremented"], b["used"],
        b["emits_without_decrement"], b["episodes_that_bombed"], b["episodes_exhausted"],
        b["fractions"]["episodes_exhausted"], b["emits_per_episode_stats"]["mean"],
        b["used_per_episode_stats"]["mean"], b["used_per_episode_stats"]["max"],
        json.dumps(b["latency_frames"]), b["all_pass"])))
print("\n== bomb audit smoke")
print(json.dumps(audit["smoke"]["checks"], ensure_ascii=False, indent=1))
print("\n== used-per-episode histogram per arm")
for arm in ("A1", "A2", "A3"):
    print(arm, json.dumps(audit["arms"][arm]["used_per_episode"]["counts"]))
print("\n== emits-per-episode histogram per arm")
for arm in ("A1", "A2", "A3"):
    print(arm, json.dumps(audit["arms"][arm]["emits_per_episode"]["counts"]))
