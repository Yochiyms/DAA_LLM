import argparse
import csv
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.nn import functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Config:
    vocab_size: int = 121
    block_size: int = 256
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
    tie_weights: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffwd = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # scale the output projections of each residual branch (GPT-2 style)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("ffwd.net.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, repetition_penalty=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if repetition_penalty != 1.0:
                recent = idx_cond[0, -64:]
                picked = logits[0, recent]
                logits[0, recent] = torch.where(
                    picked > 0, picked / repetition_penalty, picked * repetition_penalty
                )
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


def split_text(text, chunk=2000, every=10):
    """Hold out every 10th 2000-char chunk of the book for validation."""
    train_parts, val_parts = [], []
    n_chunks = len(text) // chunk
    for b in range(n_chunks):
        part = text[b * chunk:(b + 1) * chunk]
        (val_parts if b % every == every - 1 else train_parts).append(part)
    train_parts.append(text[n_chunks * chunk:])
    return "".join(train_parts), "".join(val_parts)


def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, eval_iters=100):
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(data, batch_size, block_size)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def get_lr(it, max_iters, lr, warmup=300):
    min_lr = lr / 10
    if it < warmup:
        return lr * (it + 1) / warmup
    ratio = (it - warmup) / max(1, max_iters - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (lr - min_lr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="run")
    parser.add_argument("--tok", default="char", choices=["char", "bpe"])
    parser.add_argument("--vocab_size", type=int, default=2000, help="BPE vocabulary size")
    parser.add_argument("--extra", default="", help="extra training text (training only)")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--tie_weights", action="store_true")
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--n_embd", type=int, default=384)
    parser.add_argument("--n_head", type=int, default=6)
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    parser.add_argument("--max_iters", type=int, default=15000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval_interval", type=int, default=300)
    parser.add_argument("--eval_iters", type=int, default=100)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(1337)
    book = open("book_clean.txt", encoding="utf-8").read()
    train_text, val_text = split_text(book)
    if args.extra:
        extra = open(args.extra, encoding="utf-8").read()
        train_text = train_text + "\n\n" + extra
        print(f"Extra text added to training only: {len(extra):,} chars")
    print(f"Train text: {len(train_text):,} chars | Val text (book blocks): {len(val_text):,} chars")

    ckpt_extra = {}
    if args.tok == "char":
        chars = sorted(set(book))
        stoi = {c: i for i, c in enumerate(chars)}
        train_data = torch.tensor([stoi[c] for c in train_text if c in stoi], dtype=torch.long)
        val_data = torch.tensor([stoi[c] for c in val_text if c in stoi], dtype=torch.long)
        vocab_size = len(chars)
        ckpt_extra["chars"] = chars
    else:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=args.vocab_size,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        # the tokenizer only ever sees training text, never validation text
        tok.train_from_iterator(train_text.split("\n"), trainer)
        train_data = torch.tensor(tok.encode(train_text).ids, dtype=torch.long)
        val_data = torch.tensor(tok.encode(val_text).ids, dtype=torch.long)
        vocab_size = tok.get_vocab_size()
        ckpt_extra["tokenizer"] = tok.to_str()

    chars_per_token = len(val_text) / len(val_data)
    print(f"Tokenizer: {args.tok} | vocab {vocab_size} | train tokens {len(train_data):,} | "
          f"val tokens {len(val_data):,} | chars/token {chars_per_token:.2f}")

    cfg = Config(
        vocab_size=vocab_size, block_size=args.block_size, n_embd=args.n_embd,
        n_head=args.n_head, n_layer=args.n_layer, dropout=args.dropout,
        tie_weights=args.tie_weights,
    )
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Parameters: {n_params/1e6:.1f}M | Run: {args.name}")
    print(f"Effective batch: {args.batch_size * args.accum} sequences x {args.block_size} tokens")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    ckpt_path = f"prakhar_daa_{args.name}.pt"
    log_path = f"loss_{args.name}.csv"
    best_val = float("inf")
    best_bpc = float("inf")
    bad_evals = 0

    with open(log_path, "w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow(["step", "train_loss", "val_loss", "val_bits_per_char"])

        for it in range(args.max_iters + 1):
            for g in optimizer.param_groups:
                g["lr"] = get_lr(it, args.max_iters, args.lr)

            if it % args.eval_interval == 0:
                losses = estimate_loss(model, train_data, val_data, args.batch_size,
                                       args.block_size, args.eval_iters)
                bpc = losses["val"] / math.log(2) / chars_per_token
                print(f"step {it}: train {losses['train']:.4f}, val {losses['val']:.4f}, "
                      f"val bits/char {bpc:.4f}")
                writer.writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{bpc:.4f}"])
                logf.flush()
                if losses["val"] < best_val:
                    best_val, best_bpc, bad_evals = losses["val"], bpc, 0
                    torch.save(
                        {"model": model.state_dict(), "config": asdict(cfg),
                         "val_bpc": bpc, "args": vars(args), **ckpt_extra},
                        ckpt_path,
                    )
                else:
                    bad_evals += 1
                    if bad_evals >= args.patience:
                        print(f"Early stopping: no val improvement for {args.patience} evals.")
                        break

            for _ in range(args.accum):
                xb, yb = get_batch(train_data, args.batch_size, args.block_size)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                    _, loss = model(xb, yb)
                (loss / args.accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    print(f"Done. Best val bits/char: {best_bpc:.4f} (val loss {best_val:.4f}). Saved to {ckpt_path}")