#!/usr/bin/env bash
# .tmp_v440_term/mtime_check.sh — did this round touch the frozen v4.3.1/2/3 trees?
cd /mnt/d/WorkShop/Touhou_RL || exit 90
echo "now: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "--- mtimes of frozen-tree files this round must not have written:"
for p in \
  Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json \
  Document/Update/Alpha/v4.3.1/README_INDEX.md \
  Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json \
  Document/Update/Alpha/v4.3.2/evidence/FORK/eval_cfair.jsonl \
  Document/Update/Alpha/v4.3.3/evidence/REPAIR/RUN.md \
  Document/Update/Alpha/v4.3.3/evidence/REPAIR/train_seed0.jsonl \
  Document/Update/Alpha/v4.4.0/PREREGISTRATION_TERM_001.md ; do
  printf '%s  %s\n' "$(stat -c '%y' "$p" 2>/dev/null)" "$p"
done
echo "--- files in the frozen trees modified in the last 8 hours:"
find Document/Update/Alpha/v4.3.1 Document/Update/Alpha/v4.3.2 \
     Document/Update/Alpha/v4.3.3 touhou_rl -type f -mmin -480 2>/dev/null | head -20
echo "--- count: $(find Document/Update/Alpha/v4.3.1 Document/Update/Alpha/v4.3.2 Document/Update/Alpha/v4.3.3 touhou_rl -type f -mmin -480 2>/dev/null | wc -l)"
echo "--- sample git diff of a v4.3.1 file (should be pre-existing, not mine):"
git diff -- Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json | head -10
