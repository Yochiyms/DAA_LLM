book = open("book_clean.txt", encoding="utf-8").read()
extra = open("extra_clean.txt", encoding="utf-8").read()

# rebuild the textbook's TRAIN portion (validation blocks stay excluded)
chunk, every = 2000, 10
train_parts = []
n_chunks = len(book) // chunk
for b in range(n_chunks):
    if b % every != every - 1:
        train_parts.append(book[b * chunk:(b + 1) * chunk])
train_parts.append(book[n_chunks * chunk:])
book_train = "".join(train_parts)

# train_gpt.py already adds the textbook once, so 2 more copies = 3 in total
REPEAT = 2
boosted = extra + ("\n\n" + book_train) * REPEAT

with open("extra_boosted.txt", "w", encoding="utf-8") as f:
    f.write(boosted)

total = len(boosted) + len(book_train)
share = 100 * len(book_train) * (REPEAT + 1) / total
print(f"extra_boosted.txt: {len(boosted):,} chars")
print(f"Textbook share of training text: {share:.0f}%")