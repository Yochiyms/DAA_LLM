import torch
from tokenizers import Tokenizer
from train_gpt import GPT, Config, device


def load_checkpoint(path):
    ckpt = torch.load(path, map_location=device)
    # older checkpoints (run1) have no saved config, so fall back to its original settings
    old_defaults = dict(block_size=256, n_embd=384, n_head=6, n_layer=6, dropout=0.2)
    cfg_dict = dict(ckpt.get("config", old_defaults))

    if "tokenizer" in ckpt:
        tok = Tokenizer.from_str(ckpt["tokenizer"])
        cfg_dict["vocab_size"] = tok.get_vocab_size()

        def encode(s):
            return tok.encode(s).ids

        def decode(ids):
            return tok.decode(ids)
    else:
        chars = ckpt["chars"]
        cfg_dict["vocab_size"] = len(chars)
        stoi = {c: i for i, c in enumerate(chars)}
        itos = {i: c for c, i in stoi.items()}

        def encode(s):
            return [stoi[c] for c in s if c in stoi]

        def decode(ids):
            return "".join(itos[i] for i in ids)

    model = GPT(Config(**cfg_dict)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, encode, decode