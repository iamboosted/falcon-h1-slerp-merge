"""Inspect Falcon-H1 7B parameter names and layer structure.

Downloads only the safetensors index file (few KB) and prints
all unique parameter patterns, layer count, and non-layer keys.
"""
from huggingface_hub import hf_hub_download
import json

MODELS = {
    "Falcon-H1-7B-Instruct": "tiiuae/Falcon-H1-7B-Instruct",
    "Falcon-H1R-7B": "tiiuae/Falcon-H1R-7B",
}

for name, model_id in MODELS.items():
    print(f"\n{'='*60}")
    print(f"  {name} ({model_id})")
    print(f"{'='*60}")

    idx = hf_hub_download(model_id, "model.safetensors.index.json")
    with open(idx) as f:
        keys = list(json.load(f)["weight_map"].keys())

    layer_nums = sorted(set(
        int(k.split(".")[2]) for k in keys if k.startswith("model.layers.")
    ))

    print(f"Total keys: {len(keys)}")
    print(f"Layer range: {min(layer_nums)} to {max(layer_nums)} ({len(layer_nums)} layers)")

    patterns = sorted(set(
        ".".join(k.split(".")[:2] + k.split(".")[3:])
        for k in keys if k.startswith("model.layers.")
    ))
    print("\nParameter patterns per layer:")
    for p in patterns:
        print(f"  {p}")

    print("\nNon-layer keys:")
    for k in sorted(keys):
        if not k.startswith("model.layers."):
            print(f"  {k}")

# Compare structures
print(f"\n{'='*60}")
print("  Structure comparison")
print(f"{'='*60}")

keys_a, keys_b = [], []
for model_id in MODELS.values():
    idx = hf_hub_download(model_id, "model.safetensors.index.json")
    with open(idx) as f:
        keys = sorted(json.load(f)["weight_map"].keys())
    if not keys_a:
        keys_a = keys
    else:
        keys_b = keys

if keys_a == keys_b:
    print(f"MATCH: Both models have identical structure ({len(keys_a)} keys)")
else:
    only_a = set(keys_a) - set(keys_b)
    only_b = set(keys_b) - set(keys_a)
    print("MISMATCH!")
    if only_a: print(f"  Only in first:  {only_a}")
    if only_b: print(f"  Only in second: {only_b}")
