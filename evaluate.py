
import csv
import torch
from loader import load_checkpoint, device

QUESTIONS_FILE = "test_questions.txt"
OUTPUT_FILE = "evaluation_results.csv"

MODELS = {
    "Base GPT": "prakhar_daa_b_mid.pt",
    "Fine-tuned GPT": "prakhar_daa_qa.pt"
}

MAX_TOKENS = 120
TEMPERATURE = 0.5
REPETITION_PENALTY = 1.15

torch.manual_seed(1337)


def generate_answer(model, encode, decode, question):
    prompt = f"Question: {question}\nAnswer:"
    ids = encode(prompt)

    if not ids:
        return ""

    idx = torch.tensor([ids], dtype=torch.long, device=device)
    prompt_length = idx.shape[1]

    with torch.no_grad():
        for _ in range(MAX_TOKENS):
            idx = model.generate(
                idx,
                max_new_tokens=1,
                temperature=TEMPERATURE,
                top_k=40,
                repetition_penalty=REPETITION_PENALTY
            )

            answer = decode(idx[0, prompt_length:].tolist())

            stops = [
                pos for stop in ["\n\n", "Question:"]
                if (pos := answer.find(stop)) != -1
            ]

            if stops:
                return answer[:min(stops)].strip()

    return answer.strip()


def main():
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        questions = [line.strip() for line in f if line.strip()]

    results = {q: {} for q in questions}

    for model_name, checkpoint in MODELS.items():
        print(f"\nLoading {model_name}: {checkpoint}")

        model, encode, decode = load_checkpoint(checkpoint)
        model.eval()

        for i, question in enumerate(questions, 1):
            answer = generate_answer(model, encode, decode, question)
            results[question][model_name] = answer

            print(f"\n[{i}/{len(questions)}] {question}")
            print(f"Answer: {answer}")

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Question",
            "Base GPT Answer",
            "Fine-tuned GPT Answer",
            "Base Score (0-2)",
            "Fine-tuned Score (0-2)"
        ])

        for question in questions:
            writer.writerow([
                question,
                results[question].get("Base GPT", ""),
                results[question].get("Fine-tuned GPT", ""),
                "",
                ""
            ])

    print(f"\nEvaluation complete! Results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
