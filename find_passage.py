import re
import sys

text = open("book_clean.txt", encoding="utf-8").read()
text = re.sub(r"\s+", " ", text)
sentences = re.split(r"(?<=[.!?]) ", text)

keywords = [k.lower() for k in sys.argv[1:]]
if not keywords:
    raise SystemExit('usage: python find_passage.py "master theorem" [more words]')

matches = [s for s in sentences if all(k in s.lower() for k in keywords)]
print(f"{len(matches)} sentences contain {keywords}\n")
for s in matches[:8]:
    print("-", s[:400], "\n")