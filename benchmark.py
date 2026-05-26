"""3-model qualitative benchmark: Instruct vs H1R vs Merged.

Runs 5 prompts across general knowledge, math, reasoning, code, and chat
to compare output style and quality between all three models.
"""
import torch, json, time, gc
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

MODELS = {
    "instruct": "tiiuae/Falcon-H1-7B-Instruct",
    "h1r":      "tiiuae/Falcon-H1R-7B",
    "merged":   "/workspace/falcon-h1-merged",
}

PROMPTS = {
    "general": "What causes the seasons on Earth? Explain briefly.",
    "math": "Solve step by step: A train travels 120 km in 1.5 hours. It then travels 80 km in 1 hour. What is its average speed for the entire journey?",
    "reasoning": "There are 5 houses in a row. The red house is to the left of the green house. The blue house is in the middle. The yellow house is not next to the blue house. The white house is at one end. What is the order of the houses from left to right?",
    "code": "Write a Python function that finds all prime numbers up to n using the Sieve of Eratosthenes.",
    "chat": "I just got rejected from my dream job. What should I do?",
}

results = {}

for model_name, model_path in MODELS.items():
    print(f"\n{'='*60}")
    print(f"Loading: {model_name} ({model_path})")
    print(f"{'='*60}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    results[model_name] = {}

    for task, prompt in PROMPTS.items():
        print(f"\n--- {model_name} | {task} ---")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        start = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                repetition_penalty=1.1,
            )
        elapsed = time.time() - start
        response = tokenizer.decode(out[0], skip_special_tokens=True)
        tokens_gen = out.shape[1] - inputs["input_ids"].shape[1]
        tok_per_sec = tokens_gen / elapsed

        results[model_name][task] = {
            "response": response,
            "tokens": int(tokens_gen),
            "tok_per_sec": round(tok_per_sec, 1),
        }
        print(f"[{tokens_gen} tokens, {tok_per_sec:.1f} tok/s]")
        print(response[:500])

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

with open("/workspace/benchmark_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n\nFull results saved to /workspace/benchmark_results.json")
