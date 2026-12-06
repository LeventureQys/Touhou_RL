#!/usr/bin/env bash
# Publish the read-only helper scripts into the evidence dir and regenerate the
# manifest (which must exclude itself).  Idempotent.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
E=Document/Update/Alpha/v8.0.0/evidence/BOMB
W=.tmp_v800_bomb
PY=/root/v400-venv/bin/python

mkdir -p "$E/scripts"
for f in exec.sh status.sh finalize.sh tables.py numbers.py inspect_smoke.py show.py; do
  cp -f "$W/scripts/$f" "$E/scripts/$f" || exit 1
done
"$PY" tools/rl/v800_bomb.py --mode manifest --dir "$E" --out "$E/manifest.json" || exit 1

echo "--- evidence files"
find "$E" -type f | sort
echo "--- verify every manifest hash"
"$PY" - "$E" <<'EOF'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
bad = []
for rel, entry in manifest["files"].items():
    path = root / rel
    if not path.is_file():
        bad.append((rel, "missing"))
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        bad.append((rel, "sha256 mismatch"))
    if path.stat().st_size != entry["bytes"]:
        bad.append((rel, "size mismatch"))
print(f"manifest: {manifest['file_count']} files, {manifest['total_bytes']} bytes, "
      f"{len(bad)} problem(s)")
for item in bad:
    print("  PROBLEM", item)
sys.exit(1 if bad else 0)
EOF
