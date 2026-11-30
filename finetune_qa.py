import argparse
import json
import math
import random

import torch
from loader import load_checkpoint, device

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default="prakhar_daa_b_mid.pt")
parser.add_argument("--out", default="qa")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--batch_size", type=int, default=16)
args = parser.parse_args()

random.seed(1337)
torch.manual_seed(1337)

raw = torch.load(args.ckpt, map_location="cpu")
if "tokenizer" not in raw:
    raise SystemExit("This script needs a BPE checkpoint (b_mid, b_mid_d30, ...).")
model, encode, decode = load_checkpoint(args.ckpt)
model.train()
block = model.cfg.block_size

data = json.load(open("qa_data.json", encoding="utf-8"))
titles = sorted({d["title"] for d in data if not d["title"].startswith("manual:")})
val_titles = set(titles[9::10])  # every 10th article is held out for validation


def make(d):
    prefix = f"Question: {d['q']}\nAnswer:"
    ids = encode(prefix + " " + d["a"] + "\n\n")[:block]
    plen = min(len(encode(prefix)), len(ids) - 1)
    return ids, plen


train_ex = [make(d) for d in data if d["title"] not in val_titles]
val_ex = [make(d) for d in data if d["title"] in val_titles]
print(f"Training examples: {len(train_ex)} | validation examples: {len(val_ex)}")


def batchify(exs):
    L = max(len(ids) for ids, _ in exs) - 1
    x = torch.zeros(len(exs), L, dtype=torch.long)
    y = torch.full((len(exs), L), -100, dtype=torch.long)
    for r, (ids, plen) in enumerate(exs):
        n = len(ids) - 1
        x[r, :n] = torch.tensor(ids[:-1])
        tgt = torch.tensor(ids[1:])
        tgt[:plen - 1] = -100  # no loss on the question, only on the answer
        y[r, :n] = tgt
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_loss():
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(val_ex), args.batch_size):
        x, y = batchify(val_ex[i:i + args.batch_size])
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, loss = model(x, y)
        n = (y != -100).sum().item()
        total += loss.item() * n
        count += n
    model.train()
    return total / count


optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
total_steps = math.ceil(len(train_ex) / args.batch_size) * args.epochs
out_path = f"prakhar_daa_{args.out}.pt"

print(f"Validation answer loss before fine-tuning: {eval_loss():.4f}")
best = float("inf")
step = 0
for epoch in range(1, args.epochs + 1):
    random.shuffle(train_ex)
    for i in range(0, len(train_ex), args.batch_size):
        for g in optimizer.param_groups:
            g["lr"] = args.lr * (1 - step / total_steps)
        x, y = batchify(train_ex[i:i + args.batch_size])
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
    v = eval_loss()
    print(f"epoch {epoch}: last train loss {loss.item():.4f}, validation answer loss {v:.4f}")
    if v < best:
        best = v
        torch.save({
            "model": model.state_dict(), "config": raw["config"], "tokenizer": raw["tokenizer"],
            "finetuned_from": args.ckpt, "val_answer_loss": v,
        }, out_path)

print(f"Done. Best validation answer loss {best:.4f}. Saved to {out_path}")