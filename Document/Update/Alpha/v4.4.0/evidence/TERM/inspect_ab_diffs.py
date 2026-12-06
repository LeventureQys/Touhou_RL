import json
import pathlib

d = json.loads(pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab_compare.json")
               .read_text())
for key in ("frozen", "repair"):
    rec = d["pairs"][key]["records"]
    print(key, "field_diffs:", rec["field_diffs"])
    for row in rec["differing"][:2]:
        print(json.dumps(row, indent=1)[:1500])
