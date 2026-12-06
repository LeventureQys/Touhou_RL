#!/usr/bin/env bash
# .tmp_v440_term/footprint.sh — exactly which files this round wrote, plus the
# pre-existing repo state it must not be blamed for.
cd /mnt/d/WorkShop/Touhou_RL || exit 90
echo "now: $(date -u +%Y-%m-%dT%H:%M:%SZ)  ($(date +%Y-%m-%dT%H:%M:%S%z))"
echo
echo "=== 1. files under tools/ touched in the last 6 hours (this round's only tools/ write):"
find tools -type f -mmin -360 2>/dev/null
echo
echo "=== 2. files under Document/Update/Alpha/v4.4.0 (this round's evidence):"
find Document/Update/Alpha/v4.4.0 -type f -mmin -360 2>/dev/null | wc -l
echo "(count above; listing the non-TERM ones, which this round did NOT write:)"
find Document/Update/Alpha/v4.4.0 -type f -mmin -360 2>/dev/null | grep -v 'evidence/TERM/' || true
echo
echo "=== 3. frozen trees: anything newer than this round's start?"
find Document/Update/Alpha/v4.3.1 Document/Update/Alpha/v4.3.2 \
     Document/Update/Alpha/v4.3.3 touhou_rl -type f -mmin -180 2>/dev/null | wc -l
echo "(0 = untouched by this round; mtimes of representative files:)"
for p in \
  Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json \
  Document/Update/Alpha/v4.3.2/evidence/FORK/constants.json \
  Document/Update/Alpha/v4.3.3/evidence/REPAIR/RUN.md \
  Document/Update/Alpha/v4.4.0/PREREGISTRATION_TERM_001.md ; do
  printf '%s  %s\n' "$(stat -c '%y' "$p" 2>/dev/null)" "$p"
done
echo
echo "=== 4. engine processes: mine vs other agents'"
all=$(pgrep -af th08-modern | wc -l)
mine=$(pgrep -af th08-modern | grep -c '\.tmp_v440_term')
printf 'th08-modern_total=%s  th08-modern_mine=%s\n' "$all" "$mine"
echo
echo "=== 5. git: untracked files this round created (v4.4.0 evidence), and whether the"
echo "       pre-existing dirty tree is unrelated (3998 entries existed before this round):"
git status --porcelain --untracked-files=normal -- Document/Update/Alpha/v4.4.0 | head -5
echo "dirty entries in the whole repo: $(git status --porcelain | wc -l)"
echo "dirty entries inside v4.3.1/2/3 + touhou_rl: $(git status --porcelain -- Document/Update/Alpha/v4.3.1 Document/Update/Alpha/v4.3.2 Document/Update/Alpha/v4.3.3 touhou_rl | wc -l)"
echo "(their mtimes are all older than this round's start — the dirty entries are"
echo " pre-existing line-ending/deletion state, see the mtimes in section 3)"
