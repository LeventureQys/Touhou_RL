#!/usr/bin/env python3
"""Print a compact view of a JSON file (avoids inline python quoting pain)."""
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
data = json.loads(path.read_text())
if len(sys.argv) > 3:
    for key in sys.argv[3].split("."):
        data = data[key]
print(json.dumps(data, ensure_ascii=False, indent=1)[:limit])
