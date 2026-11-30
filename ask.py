import sys
import torch
from loader import load_checkpoint, device

# usage: python ask.py <checkpoint> [repetition_penalty] [temperature] [max_new_tokens]
ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "prakhar_daa_qa.pt"
rep = float(sys.argv[2]) if len(sys.argv) > 2 else 1.15
temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 200
model, encode, decode = load_checkpoint(ckpt_path)

STOPS = ["\n\n", "Question:"]


def answer_question(q):
    prompt = f"Question: {q}\nAnswer:"
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    n_prompt = idx.shape[1]
    text = ""
    for _ in range(max_new):
        idx = model.generate(idx, 1, temperature=temp, top_k=40, repetition_penalty=rep)
        text = decode(idx[0, n_prompt:].tolist())
        hits = [text.find(s) for s in STOPS if s in text]
        if hits:
            text = text[:min(hits)]
            break
    return text.strip()


print(f"Prakhar_DAA Q&A - loaded {ckpt_path} - type 'exit' to quit\n")
while True:
    q = input("Question: ")
    if q.lower() == "exit":
        break
    print("\nAnswer:", answer_question(q), "\n")