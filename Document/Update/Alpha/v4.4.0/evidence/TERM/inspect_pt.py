import difflib
import pathlib
import zipfile

W = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term/ab")
for learner in ("frozen", "repair"):
    a = W / f"ab_before_{learner}.pt"
    b = W / f"ab_after_{learner}.pt"
    print(f"== {learner}: {a.stat().st_size} vs {b.stat().st_size} bytes")
    za, zb = zipfile.ZipFile(a), zipfile.ZipFile(b)
    na = {i.filename: i.file_size for i in za.infolist()}
    nb = {i.filename: i.file_size for i in zb.infolist()}
    print("  entries before:", na)
    print("  entries after :", nb)
    pa = za.read([n for n in na if n.endswith("data.pkl")][0])
    pb = zb.read([n for n in nb if n.endswith("data.pkl")][0])
    print(f"  data.pkl: {len(pa)} vs {len(pb)} bytes, identical={pa == pb}")
    if pa != pb:
        for line in difflib.unified_diff(
                repr(pa).split("\\n"), repr(pb).split("\\n"), lineterm="", n=1):
            print("   ", line[:200])
    for suffix in sorted({n.split("/", 1)[1] for n in na}):
        da = za.read([n for n in na if n.split("/", 1)[1] == suffix][0])
        db = zb.read([n for n in nb if n.split("/", 1)[1] == suffix][0])
        print(f"  payload {suffix}: {len(da)} vs {len(db)} bytes, "
              f"identical={da == db}")

# and the raw bytes of the two files, first difference
for learner in ("frozen", "repair"):
    a = (W / f"ab_before_{learner}.pt").read_bytes()
    b = (W / f"ab_after_{learner}.pt").read_bytes()
    diff = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
    print(f"{learner}: first byte diff at {diff[0] if diff else None}, "
          f"diff bytes {len(diff)} of {min(len(a), len(b))}")
