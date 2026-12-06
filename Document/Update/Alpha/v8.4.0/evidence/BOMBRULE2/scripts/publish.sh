#!/usr/bin/env bash
# v8.4.0 BOMBRULE2-001: publish the round's raw data into
# Document/Update/Alpha/v8.4.0/evidence/BOMBRULE2/ (idempotent; safe to re-run).
set -u
REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v840_bomb
EV=$REPO/Document/Update/Alpha/v8.4.0/evidence/BOMBRULE2
PY=/root/v400-venv/bin/python
V800=$REPO/tools/rl/v800_bomb.py

mkdir -p "$EV/arms" "$EV/smoke" "$EV/ab" "$EV/logs" "$EV/scripts" "$EV/refs"

# -- 1. raw episode rows: eval_R{0..5}_d600_seed{k}.jsonl (+ .summary.json) -----
for arm in R0 R1 R2 R3 R4 R5; do
  for seed in 0 1 2; do
    for ext in jsonl jsonl.summary.json; do
      src=$WORK/arms/eval_${arm}_d600_seed${seed}.${ext}
      dst=$EV/arms/eval_${arm}_d600_seed${seed}.${ext}
      [ -f "$src" ] && cp -f "$src" "$dst"
    done
  done
done

# -- 2. the 900-decision run of the best arm (prereg §4: eval_best_d900_seed{k}) -
for src in "$WORK"/arms/eval_R*_d900_seed*.jsonl; do
  [ -f "$src" ] || continue
  base=$(basename "$src")
  best=$(echo "$base" | sed -E 's/^eval_(R[0-5])_d900_seed([0-9])\.jsonl$/\1/')
  seed=$(echo "$base" | sed -E 's/^eval_(R[0-5])_d900_seed([0-9])\.jsonl$/\2/')
  cp -f "$src" "$EV/arms/eval_best_d900_seed${seed}.jsonl"
  [ -f "$WORK/arms/eval_${best}_d900_seed${seed}.summary.json" ] && \
    cp -f "$WORK/arms/eval_${best}_d900_seed${seed}.summary.json" \
          "$EV/arms/eval_best_d900_seed${seed}.summary.json"
done

# -- 3. smoke blocks, A/B rows, gates -----------------------------------------
cp -f "$WORK"/smoke/bomb_smoke_R*.json "$EV/smoke/" 2>/dev/null
for f in "$WORK"/ab/before/eval_r80_d600_seed0.*; do
  [ -f "$f" ] || continue
  b=$(basename "$f")
  cp -f "$f" "$EV/ab/before_${b#eval_}"
done
for f in "$WORK"/ab/after/eval_r80_d600_seed0.*; do
  [ -f "$f" ] || continue
  b=$(basename "$f")
  cp -f "$f" "$EV/ab/after_${b#eval_}"
done
cp -f "$WORK/ab_check.json" "$EV/ab_check.json" 2>/dev/null
cp -f "$WORK/ab/repro_before_check.json" "$EV/refs/repro_before_check.json" 2>/dev/null
cp -f "$WORK/fidelity_d3.json" "$EV/fidelity_d3.json" 2>/dev/null
cp -f "$WORK/ckpt_assertions_start.json" "$EV/ckpt_assertions_start.json" 2>/dev/null
cp -f "$WORK/ckpt_assertions_final.json" "$EV/ckpt_assertions_final.json" 2>/dev/null
cp -f "$WORK/audio_audit.json" "$EV/audio_audit.json" 2>/dev/null
cp -f "$WORK/process_residue.json" "$EV/process_residue.json" 2>/dev/null
cp -f "$WORK/v840_patch_vs_pre.diff" "$EV/refs/v840_patch_vs_pre.diff" 2>/dev/null
cp -f "$WORK/ab/v800_bomb_pre.py" "$EV/refs/v800_bomb.pre_v840.py.txt" 2>/dev/null
cp -f "$V800" "$EV/refs/v800_bomb.used.py" 2>/dev/null
cp -f "$WORK/inspect.py" "$EV/scripts/inspect.py" 2>/dev/null
cp -f "$WORK/rulecheck.py" "$EV/scripts/rulecheck.py" 2>/dev/null
cp -f "$WORK/repro_before.py" "$EV/scripts/repro_before.py" 2>/dev/null
if [ -f "$WORK/rulecheck.txt" ]; then cp -f "$WORK/rulecheck.txt" "$EV/refs/rulecheck.txt"; fi

# -- 4. logs ----------------------------------------------------------------
for f in "$WORK"/logs/*.out; do
  [ -f "$f" ] || continue
  cp -f "$f" "$EV/logs/"
done

# -- 5. commands.tsv: main + per-cell + per-smoke, sorted by start time -------
{
  printf 'label\texit\twall_s\tstarted\tfinished\targv\n'
  for f in "$WORK"/commands.tsv "$WORK"/commands-*.tsv; do
    [ -f "$f" ] || continue
    grep -h -v '^label' "$f"
  done | sort -t$'\t' -k4,4
} > "$EV/commands.tsv"

# -- 6. diagnostics + bomb audit --------------------------------------------
BEST=${1:-}
ARGS=(--arms "$EV/arms" --smoke "$EV/smoke"
      --ref-v810 "$REPO/Document/Update/Alpha/v8.1.0/evidence/BOMBFAR"
      --out-diagnostics "$EV/diagnostics.json" --out-audit "$EV/bomb_audit.json")
[ -n "$BEST" ] && ARGS+=(--best "$BEST")
"$PY" "$EV/scripts/analyze.py" "${ARGS[@]}" || echo "ANALYZE rc=$?"

echo "published to $EV"
ls -1 "$EV" | sed 's/^/  /'
