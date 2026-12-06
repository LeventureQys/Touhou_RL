import json
import pathlib

p = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/diagnostics_train_only.json")
d = json.loads(p.read_text())
for entry in d["training"]["per_seed"]:
    stats = entry["stats"]
    print(f"== seed {entry['policy_seed']}: successes "
          f"{stats['success_survived_flag']}/{stats['n']} "
          f"({stats['success_rate']*100:.3f}%), mean {stats['return']['mean']}, "
          f"median {stats['return']['median']}")
    for block in stats["curve"]:
        print(f"   {block['episodes']:>9s} n={block['n']:4d} succ={block['successes']:3d}"
              f" ({block['success_rate']*100:6.3f}%) mean={block['mean_return']:8.3f}"
              f" median={block['median_return']:7.1f}")
print("== pooled curve")
for block in d["training"]["pooled_curve"]:
    print(f"   {block['episodes']:>9s} n={block['n']:5d} succ={block['successes']:4d}"
          f" ({block['success_rate']*100:6.3f}%) mean={block['mean_return']:8.3f}"
          f" per_seed={block['per_seed_successes']}")
print("== batch-level degenerate per seed")
for entry in d["training"]["per_seed"]:
    print("  seed", entry["policy_seed"],
          entry["stats"].get("batch_level_degenerate"))
print("== pooled batch-level", d["training"]["pooled"].get("batch_level_degenerate"))
print("== live summary terminal counters")
for entry in d["training"]["per_seed"]:
    live = (entry.get("live_summary") or {}).get("terminal") or {}
    print("  seed", entry["policy_seed"], {k: live.get(k) for k in
          ("successes", "failures", "degenerate_episodes", "episodes_standardised",
           "degenerate_fraction", "ema_b_last", "ema_b_min", "ema_b_max",
           "gnorm_abs_max", "g_std_min", "g_std_max", "gnorm_b_used_min",
           "gnorm_b_used_max")})
