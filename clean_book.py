import re
import collections

text = open("book.txt", encoding="utf-8").read()


text = text.replace("û", "fi").replace("ü", "fl")

text = re.sub(r"[ \t]+", " ", text)
text = re.sub(r"\n{3,}", "\n\n", text)

counts = collections.Counter(text)
rare = {c for c, n in counts.items() if n < 50}
print("Dropping rare characters:", sorted(rare))
text = "".join(c for c in text if c not in rare)

with open("book_clean.txt", "w", encoding="utf-8") as f:
    f.write(text)

print(f"Characters: {len(text)} | Vocabulary size: {len(set(text))}")