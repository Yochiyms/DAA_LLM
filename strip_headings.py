import os
import re
import shutil

src = "extra_data/wikipedia_algorithms.txt"
backup = "wikipedia_raw_backup.txt"

# keep the original once, outside extra_data so it is never read as training text
if not os.path.exists(backup):
    shutil.copy(src, backup)

text = open(backup, encoding="utf-8").read()
kept, removed = [], 0
for ln in text.split("\n"):
    s = ln.strip()
    if s == "" or len(s.split()) >= 6:
        kept.append(ln)
    else:
        removed += 1

cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept))
with open(src, "w", encoding="utf-8") as f:
    f.write(cleaned)

print(f"Removed {removed:,} short lines. {len(text):,} -> {len(cleaned):,} characters")