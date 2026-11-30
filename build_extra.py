import glob
import os
import re
from pypdf import PdfReader

book = open("book_clean.txt", encoding="utf-8").read()
allowed = set(book)

LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}
DASHES = ["\u2013", "\u2014", "\u2212"]
QUOTES = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}


def normalize(text):
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    for d in DASHES:
        if d not in allowed:
            text = text.replace(d, "-")
    for k, v in QUOTES.items():
        if k not in allowed:
            text = text.replace(k, v)
    text = "".join(c for c in text if c in allowed)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def read_pdf(path):
    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        try:
            t = page.extract_text()
        except Exception:
            t = None
        if t:
            parts.append(t)
    return "\n".join(parts)


files = sorted(glob.glob("extra_data/*.pdf") + glob.glob("extra_data/*.txt"))
blocked = [f for f in files
           if "daa_book" in os.path.basename(f).lower()
           or os.path.basename(f).lower() in ("book.txt", "book_clean.txt")]
for f in blocked:
    print(f"SKIPPED (looks like your textbook, it must not be in the extras): {f}")
files = [f for f in files if f not in blocked]

if not files:
    print("No files found in extra_data/. Add PDFs or run fetch_wikipedia.py first.")
    raise SystemExit

total = 0
out_parts = []
for path in files:
    if path.lower().endswith(".pdf"):
        raw = read_pdf(path)
    else:
        raw = open(path, encoding="utf-8", errors="ignore").read()
    text = normalize(raw)
    print(f"{os.path.basename(path)}: {len(text):,} characters")
    total += len(text)
    out_parts.append(text)

extra_text = "\n\n".join(out_parts)
with open("extra_clean.txt", "w", encoding="utf-8") as f:
    f.write(extra_text)

print(f"\nTotal extra: {total:,} characters (original book: {len(book):,})")

# ---- leak check: do snippets of the validation blocks appear in the extra text? ----
chunk, every = 2000, 10
n_chunks = len(book) // chunk
tested = hits = 0
for b in range(n_chunks):
    if b % every != every - 1:
        continue  # only the held-out validation blocks
    blk = book[b * chunk:(b + 1) * chunk]
    for start in range(100, 1700, 400):
        s = blk[start:start + 60]
        if "\n" in s or "fi" in s or "fl" in s or "ff" in s:
            continue  # these spots are cleaned differently, so they can't be compared
        tested += 1
        if s in extra_text:
            hits += 1

rate = 100 * hits / max(tested, 1)
print(f"\nLeak check: {hits}/{tested} snippets of your validation text also appear in the extra text ({rate:.0f}%)")
if rate > 5:
    print("WARNING: your validation text is leaking into the extras. Find the file that contains")
    print("your textbook in extra_data/ and remove it, then run this script again.")
else:
    print("OK: no sign of leakage.")