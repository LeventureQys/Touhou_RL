import json
import pathlib

W = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term")
DOC = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v4.4.0/evidence/TERM")

print("=== commands.tsv")
for line in (W / "commands.tsv").read_text().splitlines():
    parts = line.split("\t")
    print(f"  {parts[0]:26s} rc={parts[1]} wall={parts[2]:>9s}")
print("=== ab.tsv")
for line in (W / "ab.tsv").read_text().splitlines():
    parts = line.split("\t")
    print(f"  {parts[0]:22s} rc={parts[2]} wall={parts[3]:>8s} sha={parts[4][:12]}")

d = json.loads((W / "diagnostics.json").read_text())
print("\n=== dev per (seed,window)")
for cell in d["dev"]["per_seed_window"]:
    print(f"  seed{cell['policy_seed']} w{cell['window']}: "
          f"succ={cell['successes']:3d}/300 mean={cell['return']['mean']:8.3f} "
          f"median={cell['return']['median']:7.1f} distinct={cell['distinct_return_decisions']}")
print("=== dev per seed / per window / pooled")
for entry in d["dev"]["per_seed"]:
    s = entry["stats"]
    print(f"  seed{entry['policy_seed']}: {s['success_survived_flag']}/1200 "
          f"mean={s['return']['mean']} median={s['return']['median']} distinct={s['return']['distinct']}")
for cell in d["dev"]["per_window"]:
    print(f"  w{cell['window']}: {cell['successes']}/900 "
          f"mean={cell['return']['mean']} median={cell['return']['median']}")
p = d["dev"]["pooled"]
print(f"  pooled: {p['success_survived_flag']}/{p['n']} rate={p['success_rate']} "
      f"mean={p['return']['mean']} median={p['return']['median']} "
      f"q1={p['return']['q1']} q3={p['return']['q3']}")
print("=== references")
for key, ref in d["references"].items():
    print(f"  {key}: {json.dumps({k: v for k, v in ref.items() if k not in ('files', 'sha256', 'file', 'cand12_dev_by_window', 'deployable_rule')}, ensure_ascii=False)[:260]}")
print("\n=== training curve pooled")
for block in d["training"]["pooled_curve"]:
    print(f"  {block['episodes']:>9s} succ={block['successes']:4d}/{block['n']} "
          f"({block['success_rate']*100:6.3f}%) mean={block['mean_return']:8.3f}")
print("=== degenerate reading A / B")
for entry in d["training"]["per_seed"]:
    s = entry["stats"]
    print(f"  seed{entry['policy_seed']}: A={s['degenerate_std_lt_1e8']}/4000 "
          f"({s['degenerate_fraction']*100:.3f}%) B={s['batch_level_degenerate']['blocks_all_one_label']}"
          f"/{s['batch_level_degenerate']['blocks']}")
print("\n=== evidence dir")
for path in sorted(DOC.glob("*")):
    if path.is_file():
        print(f"  {path.stat().st_size:>9d}  {path.name}")
print("\n=== RUN.md published == .tmp:", 
      (DOC / "RUN.md").read_bytes() == (W / "RUN.md").read_bytes())
