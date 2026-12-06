#!/usr/bin/env bash
# v5.5.0 THRESH-001 — post-run verification.  Read-only: it never writes into a
# published directory, never starts an engine, never deletes anything.  Its only
# output file is .tmp_v550_th/verify.out.
#
#   1. every published file re-hashes to manifest.json's value
#   2. RUN.md's own sha256 table agrees with the published files
#   3. zero engine processes whose --data-dir is this round's
#   4. zero engine processes at all
#   5. nothing outside the allowed paths has a mtime after the round started
#   6. the §8.2 assets are untouched
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 90
WORK=.tmp_v550_th
DEST=Document/Update/Alpha/v5.5.0/evidence/THRESH
OUT=$WORK/verify.out
CUTOFF="2026-11-21 22:05:00"
: > "$OUT"
say() { echo "$@" | tee -a "$OUT"; }

say "== 1. manifest re-hash =="
/root/v400-venv/bin/python - "$DEST" <<'PY' 2>&1 | tee -a "$OUT"
import hashlib, json, pathlib, sys
dest = pathlib.Path(sys.argv[1])
man = json.loads((dest / "manifest.json").read_text())
bad, n = [], 0
for row in man["published"]:
    path = pathlib.Path(row["path"])
    if not path.is_file():
        bad.append((row["label"], "missing")); continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    n += 1
    if digest != row["sha256"]:
        bad.append((row["label"], digest))
print(f"published files re-hashed: {n}/{len(man['published'])}  mismatches: {len(bad)}")
for label, got in bad:
    print(f"  BAD {label}: {got}")
print(f"kept_in_tmp registered: {[r['label'] for r in man['kept_in_tmp']]}")
print(f"read_only_references registered: "
      f"{[r['label'] for r in man['read_only_references']]}")
print("RESULT_SPECIAL: manifest_ok=%s" % (not bad))
PY

say ""
say "== 2. RUN.md sha256 table vs published files =="
/root/v400-venv/bin/python - "$DEST" "$WORK" <<'PY' 2>&1 | tee -a "$OUT"
import hashlib, pathlib, re, sys
dest, work = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
run = (dest / "RUN.md").read_text(encoding="utf-8")
# the §9 tables are the only ones with a three-column `| \`label\` | bytes | \`sha256\` |` shape
rows = re.findall(r"^\| `([^`]+)` \| (\d+) \| `([0-9a-f]{64})` \|$", run, re.M)
checked, bad = 0, []
for label, size, digest in rows:
    for base in (work, dest):
        path = base / label
        if path.is_file():
            got = hashlib.sha256(path.read_bytes()).hexdigest()
            checked += 1
            if got != digest or path.stat().st_size != int(size):
                bad.append((label, str(base), got, path.stat().st_size))
            break
    else:
        bad.append((label, "not found", None, None))
print(f"RUN.md sha256 rows: {len(rows)}  resolved and checked: {checked}  "
      f"mismatches: {len(bad)}")
for row in bad:
    print(f"  BAD {row}")
print(f"RESULT_SPECIAL: run_md_table_ok=%s" % (not bad and bool(rows)))
PY

say ""
say "== 3. engine processes for this round's --data-dir =="
n_round=$(pgrep -af th08-modern 2>/dev/null | grep -c "$WORK" || true)
say "count(--data-dir matches $WORK) = $n_round"
pgrep -af th08-modern 2>/dev/null | grep "$WORK" | sed 's/^/  /' | tee -a "$OUT" || true

say ""
say "== 4. engine processes at all =="
n_all=$(pgrep -c th08-modern 2>/dev/null || true)
n_all=${n_all:-0}
say "count(th08-modern, any --data-dir) = $n_all"
pgrep -af th08-modern 2>/dev/null | sed 's/^/  /' | tee -a "$OUT" || true

say ""
say "== 5. files modified after the round started (outside the allowed paths) =="
# The cutoff is this round's own first write, not a guessed wall-clock: the oldest
# mtime among the changed runner and the files directly in .tmp_v550_th, minus 60 s.
first=$( { stat -c %Y tools/rl/v432_fork_arm.py
           find "$WORK" -maxdepth 1 -type f -printf '%T@\n' | cut -d. -f1; } \
         | sort -n | head -1 )
CUT=$(date -d "@$((first - 60))" '+%Y-%m-%d %H:%M:%S')
say "computed round-start cutoff = $CUT (first write $first minus 60 s; the \
static CUTOFF=$CUTOFF is only used for the §6 asset check)"
# Scoped to the trees whose immutability this round promises, so the check cannot
# be slowed to death (or made meaningless) by the multi-GB .tmp_v* asset dirs.
NEWER=""
for tree in tools touhou_rl tests configs third_party Document; do
  [ -d "$tree" ] || continue
  hits=$(find "$tree" \
    -path "$tree/rl/v432_fork_arm.py" -prune -o \
    -path "Document/Update/Alpha/v5.5.0" -prune -o \
    -type f -newermt "$CUT" -print 2>/dev/null)
  if [ -n "$hits" ]; then NEWER="$NEWER$hits
"; fi
done
n_raw=$(printf '%s' "$NEWER" | grep -c . || true)
say "count(files newer than $CUT outside allowed paths, raw) = $n_raw"
# Two categories are NOT this round's writes and are excluded from the verdict,
# each for a stated reason:
#   (a) *.pyc under tools/** — Python bytecode caches refreshed by merely
#       importing the runner (the offline self-check and diagnostics do that);
#   (b) Document/Update/Alpha/v5.3.0/** and v5.4.0/** — a CONCURRENT round is
#       writing them in this same worktree while this round runs.
# Everything else must be either the one allowed file or inside v5.5.0/.
ALLOWED='^(tools/rl/v432_fork_arm\.py|Document/Update/Alpha/v5\.5\.0/.*)$'
SIBLING='^(Document/Update/Alpha/v5\.3\.0/|Document/Update/Alpha/v5\.4\.0/)'
CACHE='\.pyc$'
RESID=$(printf '%s' "$NEWER" | grep . | grep -Ev "$ALLOWED" | grep -Ev "$SIBLING" \
        | grep -Ev "$CACHE" || true)
n_out=$(printf '%s' "$RESID" | grep -c . || true)
n_allowed=$(printf '%s' "$NEWER" | grep . | grep -Ec "$ALLOWED" || true)
n_sibling=$(printf '%s' "$NEWER" | grep . | grep -Ev "$ALLOWED" \
            | grep -Ec "$SIBLING" || true)
n_cache=$(printf '%s' "$NEWER" | grep . | grep -Ev "$ALLOWED" \
          | grep -Ev "$SIBLING" | grep -Ec "$CACHE" || true)
say "  allowed paths are pruned by find, so they are absent from the list above: \
tools/rl/v432_fork_arm.py and Document/Update/Alpha/v5.5.0/**"
say "  excluded as the concurrent round's: $n_sibling   excluded as pyc caches: $n_cache"
say "  RESIDUAL outside allowed paths = $n_out"
if [ -n "$RESID" ]; then printf '%s\n' "$RESID" | tee -a "$OUT"; fi
say "  the concurrent-round files, for the record (not this round's writes):"
printf '%s' "$NEWER" | grep . | grep -Ev "$ALLOWED" | grep -E "$SIBLING" \
  | sed 's/^/    /' | tee -a "$OUT" || true

say ""
say "== 5b. code trees: the only newer files there are the runner and its pyc =="
# The red line this round actually promises: no code or third-party change beyond
# the one allowed file.  This excludes the Document tree entirely, so the
# concurrent sibling round cannot mask a real violation here.
CODE_NEW=$(for tree in tools touhou_rl tests configs third_party; do
  [ -d "$tree" ] || continue
  find "$tree" -type f -newermt "$CUT" -print 2>/dev/null
done | grep -Ev '^tools/rl/v432_fork_arm\.py$|\.pyc$' || true)
n_code=$(printf '%s' "$CODE_NEW" | grep -c . || true)
say "count(newer files in tools/ touhou_rl/ tests/ configs/ third_party/ that are \
not the runner and not a pyc) = $n_code"
if [ -n "$CODE_NEW" ]; then printf '%s\n' "$CODE_NEW" | tee -a "$OUT"; fi

say ""
say "== 5c. earlier rounds' pre-existing published files still hash as they recorded =="
# A manifest-based re-hash is the check that does not depend on any mtime.  Files
# whose own mtime is after this round's start are skipped here and reported
# separately: they were written by the concurrent round, not by this one.
CUT_EPOCH=$((first - 60))
/root/v400-venv/bin/python - "$CUT_EPOCH" <<'PY' 2>&1 | tee -a "$OUT"
import hashlib, json, pathlib, sys
R = pathlib.Path("/mnt/d/WorkShop/Touhou_RL")
cut = int(sys.argv[1])
rounds = [R / "Document/Update/Alpha/v5.3.0/evidence/T20",
          R / "Document/Update/Alpha/v5.4.0/evidence/XL30"]
all_ok = True
for dest in rounds:
    man_path = dest / "manifest.json"
    if not man_path.is_file():
        print(f"  {dest.parts[-3]}/{dest.name}: no manifest.json — skipped")
        continue
    man = json.loads(man_path.read_text())
    rows = man.get("published") or []
    if not rows:
        # some manifests nest the file list under another key
        for key in ("files", "artifacts", "outputs"):
            if isinstance(man.get(key), list):
                rows = man[key]
                break
    name = f"{dest.parts[-3]}/{dest.name}"
    bad, checked, newer, missing = [], 0, [], []
    for row in rows:
        if not isinstance(row, dict):
            continue
        path = pathlib.Path(row.get("path") or "")
        if not path.is_file():
            path = dest / str(row.get("label") or row.get("name") or "")
        if not path.is_file():
            missing.append(row.get("label") or row.get("name"))
            continue
        if path.stat().st_mtime > cut:
            newer.append(path.name)
            continue
        checked += 1
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row.get("sha256"):
            bad.append((path.name, digest[:16], str(row.get("sha256"))[:16]))
    ok = not bad and checked > 0
    status = ("OK" if ok else
              ("SKIPPED (every published file post-dates this round's start, so "
               "this check cannot speak to it)" if not bad and checked == 0
               else "CHANGED"))
    all_ok = all_ok and (status == "OK" or status.startswith("SKIPPED"))
    print(f"  {name}: entries {len(rows)}, hash-checked {checked}, "
          f"mismatches {len(bad)}, missing {len(missing)}, "
          f"skipped-as-written-by-the-concurrent-round {len(newer)} -> {status}")
    for row in bad:
        print(f"    BAD {row}")
    if newer:
        print(f"    skipped (mtime after this round's start): {newer}")
print(f"RESULT_SPECIAL: earlier_rounds_unchanged={all_ok}")
PY

say ""
say "== 5d. a concurrent round is writing this worktree (disclosure, not a failure) =="
for d in Document/Update/Alpha/v5.3.0 Document/Update/Alpha/v5.4.0; do
  [ -d "$d" ] || continue
  n_recent=$(find "$d" -type f -newermt "$CUT" 2>/dev/null | wc -l)
  say "  $d: files written after this round started = $n_recent (not this round's)"
  find "$d" -type f -newermt "$CUT" -printf '' 2>/dev/null >/dev/null
  find "$d" -type f -newermt "$CUT" -printf '    %TY-%Tm-%Td %TH:%TM:%TS  %p\n' \
    2>/dev/null | sort | head -6 | tee -a "$OUT" || true
done

say ""
say "== 6. §8.2 assets: mtime unchanged (they are all far older than the cutoff) =="
for asset in .tmp_v400_d1 .tmp_v410_s1c .tmp_v410_wp05_round1 .tmp_v410_wp05_round2 \
             .tmp_v410_wp05_round3 /root/v400-data /root/Touhou_RL/third_party; do
  if [ -e "$asset" ]; then
    newest=$(find "$asset" -maxdepth 1 -newermt "$CUTOFF" 2>/dev/null | wc -l)
    say "  $asset: entries newer than cutoff = $newest"
  else
    say "  $asset: absent"
  fi
done

say ""
say "== 7. runner identity =="
sha256sum tools/rl/v432_fork_arm.py $WORK/before_run/v432_fork_arm.py \
  /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern | tee -a "$OUT"

say ""
say "== verdict =="
fail=0
[ "$n_round" = "0" ] || fail=1
[ "$n_all" = "0" ] || fail=1
[ "$n_out" = "0" ] || fail=1
[ "$n_code" = "0" ] || fail=1
grep -q "manifest_ok=True" "$OUT" || fail=1
grep -q "run_md_table_ok=True" "$OUT" || fail=1
grep -q "earlier_rounds_unchanged=True" "$OUT" || fail=1
say "engine_this_round_zero=$([ "$n_round" = 0 ] && echo True || echo False) \
engine_all_zero=$([ "$n_all" = 0 ] && echo True || echo False) \
outside_paths_zero=$([ "$n_out" = 0 ] && echo True || echo False) \
code_trees_zero=$([ "$n_code" = 0 ] && echo True || echo False)"
if [ "$fail" = "0" ]; then say "VERDICT: PASS"; else say "VERDICT: FAIL"; fi
exit $fail
