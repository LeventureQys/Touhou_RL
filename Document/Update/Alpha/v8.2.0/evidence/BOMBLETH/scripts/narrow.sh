#!/usr/bin/env bash
# v8.2.0 — narrow the round to {L1,L2} x {600,1200} (parent's re-scope).
# Stops ONLY this round's cells (explicit PIDs, filtered on `.tmp_v820_bomb`),
# keeping the 12 cells in the keep set.  Never uses `pkill -f`.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
KEEP="L1-600 L2-600 L1-1200 L2-1200"

keep_tag() {
  local tag=$1
  for k in $KEEP; do
    case "$tag" in
      "v820-${k}-s"*) return 0;;
    esac
  done
  return 1
}

# 1. python cells that must go
drop_py=$(ps -eo pid,args | grep '[v]800_bomb.py' | grep tmp_v820_bomb \
          | grep 'mode eval' | awk '{print $1, $NF}' | while read -r pid tag; do
              keep_tag "$tag" || echo "$pid"
            done)
echo "dropping cells: $(echo $drop_py | wc -w)"
# 2. their engine children (data dir contains the tag)
drop_eng=""
for tag in $(ps -eo args | grep '[t]h08-modern' | grep .tmp_v820_bomb \
             | sed 's/.*--data-dir //' | awk '{print $1}' | sort -u); do
  base=$(basename "$(dirname "$tag")")   # .../data/<tag>/w<NN>
  keep_tag "v820-${base#v820-}" && continue
  drop_eng="$drop_eng $(ps -eo pid,args | grep '[t]h08-modern' | grep -F "$tag" | awk '{print $1}')"
done
echo "dropping engines: $(echo $drop_eng | wc -w)"
[ -n "$drop_eng" ] && kill -TERM $drop_eng 2>/dev/null
sleep 3
[ -n "$drop_py" ] && kill -TERM $drop_py 2>/dev/null
sleep 3
echo "left cells  : $(ps -eo args | grep '[v]800_bomb.py' | grep tmp_v820_bomb | grep -c 'mode eval' || true)"
echo "left engines: $(ps -eo args | grep '[t]h08-modern' | grep -c .tmp_v820_bomb || true)"
echo "other round engines: $(ps -eo args | grep '[t]h08-modern' | grep -vc .tmp_v820_bomb || true)"
ps -eo args | grep '[v]800_bomb.py' | grep tmp_v820_bomb | grep 'mode eval' | sed 's/.*--tag //' | sort
