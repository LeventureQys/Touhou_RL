#!/usr/bin/env python3
"""The exact numbers quoted in RUN.md, printed once for copy/paste."""
import json
import pathlib

root = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v800_bomb")
diag = json.loads((root / "diagnostics.json").read_text())
audit = json.loads((root / "bomb_audit.json").read_text())

print("### pooled")
for arm in ("A0", "A1", "A2", "A3"):
    p = diag["pooled"][arm]
    a = diag["arms"][arm]
    print(f"{arm} rule={a['bomb_rule']} thr={a['threshold_px']} n={p['episodes']} "
          f"alive_mean={p['alive_frames']['mean']} alive_median={p['alive_frames']['median']} "
          f"alive_q1={p['alive_frames']['q1']} alive_q3={p['alive_frames']['q3']} "
          f"alive_min={p['alive_frames']['min']} alive_max={p['alive_frames']['max']} "
          f"frames_mean={p['frames']['mean']} ret_mean={p['return_decisions']['mean']} "
          f"full600={p['survived']} frac={p['survived_fraction']} "
          f"failed={p['failed']} emits={p['bomb_emits_total']} used={p['bombs_used_total']} "
          f"exhausted={p['episodes_exhausted']} exh_frac={p['episodes_exhausted_fraction']}")

print("\n### audit extras")
for arm in ("A1", "A2", "A3"):
    b = audit["arms"][arm]
    print(f"{arm} emits/ep mean={b['emits_per_episode_stats']['mean']} "
          f"median={b['emits_per_episode_stats']['median']} "
          f"min={b['emits_per_episode_stats']['min']} max={b['emits_per_episode_stats']['max']} "
          f"used/ep mean={b['used_per_episode_stats']['mean']} "
          f"median={b['used_per_episode_stats']['median']} "
          f"max={b['used_per_episode_stats']['max']} "
          f"first_emit_decision(mean/median/min/max)="
          f"{b['first_emit_decision_stats']['mean']}/"
          f"{b['first_emit_decision_stats']['median']}/"
          f"{b['first_emit_decision_stats']['min']}/"
          f"{b['first_emit_decision_stats']['max']} "
          f"ignored_presses={b['emits_without_decrement']} latency={b['latency_frames']}")
a0 = audit["arms"]["A0"]
print(f"A0 invariants={a0['invariants']} all_pass={a0['all_pass']}")
for arm in ("A1", "A2", "A3"):
    print(f"{arm} invariants={audit['arms'][arm]['invariants']} "
          f"all_pass={audit['arms'][arm]['all_pass']}")

print("\n### per-cell (seed,window) alive mean / full600")
for arm in ("A0", "A1", "A2", "A3"):
    cells = []
    for seed, block in sorted(diag["arms"][arm]["seeds"].items(), key=lambda kv: int(kv[0])):
        for window, cell in sorted(block["per_window"].items(), key=lambda kv: int(kv[0])):
            cells.append(f"s{seed}w{window}:{cell['alive_frames']['mean']}/{cell['survived']}")
    print(arm, " ".join(cells))

print("\n### a0 vs v450")
print(json.dumps(diag["a0_vs_v450"], ensure_ascii=False)[:800])

print("\n### per-window pooled over seeds (mean of the 3 seeds' means, full600 sum)")
for arm in ("A0", "A1", "A2", "A3"):
    for window in ("11", "12", "17", "18"):
        means, full = [], 0
        for seed, block in diag["arms"][arm]["seeds"].items():
            cell = block["per_window"][window]
            means.append(cell["alive_frames"]["mean"])
            full += cell["survived"]
        print(f"{arm} w{window} mean_over_seeds={round(sum(means)/len(means),4)} full600={full}/900")
