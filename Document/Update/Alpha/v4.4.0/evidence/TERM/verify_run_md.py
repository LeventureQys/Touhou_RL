import json
import pathlib
import re

W = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/.tmp_v440_term")
DOC = pathlib.Path("/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v4.4.0/evidence/TERM")
text = (W / "RUN.md").read_text()

# 1) markdown table shape check
lines = text.splitlines()
bad = []
i = 0
while i < len(lines):
    if lines[i].startswith("|") and i + 1 < len(lines) and set(
            lines[i + 1].replace("|", "").replace("-", "").strip()) == set():
        header = lines[i]
        ncol = header.count("|") - 1
        j = i + 1
        while j < len(lines) and lines[j].startswith("|"):
            if lines[j].count("|") - 1 != ncol:
                bad.append((j + 1, lines[j][:160]))
            j += 1
        i = j
        continue
    i += 1
print(f"table rows with wrong column count: {len(bad)}")
for row in bad[:10]:
    print("   line", row[0], row[1])

# 2) key sections
def section(title):
    start = text.index(title)
    nxt = text.find("\n## ", start + 1)
    return text[start:nxt if nxt > 0 else len(text)]

for title in ("## 12. 落盘文件与 sha256", "## 13. 偏差清单"):
    body = section(title)
    print(f"\n===== {title} ({len(body.splitlines())} lines)")
    print("\n".join(body.splitlines()[:8]))

# 3) evidence dir listing + manifest cross-check
manifest = json.loads((DOC / "MANIFEST.json").read_text())
import hashlib
mismatch = []
for row in manifest["files"]:
    target = pathlib.Path(row["target"])
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != row["sha256"] or not row["copied_verbatim"]:
        mismatch.append(row["name"])
print(f"\nmanifest files: {len(manifest['files'])}, missing: {manifest['files_missing']}, "
      f"sha mismatches now: {mismatch}")
print("checkpoints registered:", [(p['path'].split('/')[-1], p['sha256'][:12])
                                   for p in manifest["checkpoints_not_published"]])
print("runner sha (manifest):", manifest["runner"]["sha256"])
print("evidence dir file count:", len(list(DOC.glob('*'))))
