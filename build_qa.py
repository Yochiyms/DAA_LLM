import json
import os
import re
import time
import requests

# Wikipedia asks API users to identify themselves: put your real email here
CONTACT = "prakhar.codes27@gmail.com"

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": f"Prakhar_DAA-student-project/1.0 (college project; {CONTACT})"}
MAX_ANSWER = 600
MIN_ANSWER = 80

book = open("book_clean.txt", encoding="utf-8").read()
allowed = set(book)
REPLACE = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
}


def normalize(text):
    for k, v in REPLACE.items():
        if k not in allowed:
            text = text.replace(k, v)
    text = "".join(c for c in text if c in allowed)
    return re.sub(r"[ \t]+", " ", text).strip()


def shorten(text):
    text = text.split("\n")[0].strip()  # first paragraph only
    if len(text) > MAX_ANSWER:
        cut = text[:MAX_ANSWER]
        end = cut.rfind(". ")
        text = cut[:end + 1] if end > MIN_ANSWER else cut
    return text.strip()


def get_json(params, retries=5):
    delay = 2
    last_err = None
    for _ in range(retries):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"failed after {retries} tries: {last_err}")


titles = [t for t in open("wiki_done.log", encoding="utf-8").read().split("\n") if t]
print(f"{len(titles)} article titles found")

seen = set()
pairs = []
for i in range(0, len(titles), 20):
    batch = titles[i:i + 20]
    data = get_json({
        "action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
        "exlimit": "max", "titles": "|".join(batch), "format": "json", "redirects": 1,
    })
    for page in data["query"]["pages"].values():
        title = page.get("title", "")
        extract = page.get("extract", "")
        if not title or not extract or title in seen:
            continue
        answer = shorten(normalize(extract))
        if len(answer) < MIN_ANSWER:
            continue
        seen.add(title)
        name = re.sub(r"\s*\(.*?\)", "", title).strip()
        for q in (f"What is {name}?", f"Explain {name}.", f"Describe {name}."):
            pairs.append({"title": title, "q": q, "a": answer})
    print(f"  {min(i + 20, len(titles))}/{len(titles)} titles processed, {len(pairs)} pairs so far")
    time.sleep(0.5)

wiki_count = len(pairs)

# optional: pairs you write yourself from your textbook (see below)
manual_count = 0
if os.path.exists("qa_manual.txt"):
    blocks = open("qa_manual.txt", encoding="utf-8").read().split("\n\n")
    for n, blk in enumerate(blocks):
        m = re.match(r"\s*Q:\s*(.+?)\s*\n\s*A:\s*(.+)", blk, re.S)
        if m:
            q = normalize(m.group(1)).replace("\n", " ")
            a = normalize(m.group(2)).replace("\n", " ")
            pairs.append({"title": f"manual:{n}", "q": q, "a": a})
            manual_count += 1

with open("qa_data.json", "w", encoding="utf-8") as f:
    json.dump(pairs, f)
print(f"\nSaved {len(pairs)} pairs ({wiki_count} from Wikipedia, {manual_count} written by you) to qa_data.json")