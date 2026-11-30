import sys
import torch
from loader import load_checkpoint, device

# usage: python generate.py <checkpoint> [repetition_penalty] [temperature] [new_tokens]
ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "prakhar_daa_b_mid.pt"
rep_penalty = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
new_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 300
model, encode, decode = load_checkpoint(ckpt_path)

print(f"Prakhar_DAA (from-scratch GPT) - loaded {ckpt_path}")
print(f"repetition penalty {rep_penalty}, temperature {temperature}, new tokens {new_tokens} - type 'exit' to quit\n")
while True:
    prompt = input("Prompt: ")
    if prompt.lower() == "exit":
        break
    ids = encode(prompt) or encode("\n")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=new_tokens, temperature=temperature,
                         top_k=40, repetition_penalty=rep_penalty)
    print("\n" + decode(out[0].tolist()) + "\n")