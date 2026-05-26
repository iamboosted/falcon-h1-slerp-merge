[github-README.md](https://github.com/user-attachments/files/28246516/github-README.md)
# Falcon-H1 Mamba-2 Hybrid SLERP Merge

**To my knowledge, the first published SLERP merge of two Mamba-2 hybrid transformer models.**

This repo contains the complete code, configuration, and benchmarks for merging [Falcon-H1-7B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct) and [Falcon-H1R-7B](https://huggingface.co/tiiuae/Falcon-H1R-7B) using Spherical Linear Interpolation (SLERP).

**Merged model on HuggingFace:** [iAmBoosted/falcon-h1-7b-instruct-x-h1r-slerp](https://huggingface.co/iAmBoosted/falcon-h1-7b-instruct-x-h1r-slerp)

## Why?

The community assumption was that weight-space merging wouldn't work on Mamba-2 hybrid architectures — the state-space model parameters might not interpolate meaningfully the way attention weights do. Nobody had tried it. So I tried it.

**TL;DR:** It works. The merged model is coherent and functional. But it scores lower than both parents (65% vs 80%/70% on math benchmarks), with specific failure modes like repetition loops. Full analysis in the [model card](https://huggingface.co/iAmBoosted/falcon-h1-7b-instruct-x-h1r-slerp).

## Key Findings

### Falcon-H1 7B Architecture (Previously Undocumented)

- **44 layers**, not 32 (the default config value is misleading)
- **751 parameters**, identical structure between Instruct and H1R
- **Vocab size mismatch**: Instruct = 130,049 tokens, H1R = 130,048

### Parameter Names for Falcon-H1 7B

If you're doing merges, LoRA targeting, or architecture analysis on Falcon-H1:

| Component | Name Pattern | Parameters |
|---|---|---|
| Attention | `self_attn` | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Mamba SSM | `mamba` | `in_proj`, `out_proj`, `conv1d`, `A_log`, `D`, `dt_bias`, `norm` |
| MLP | `feed_forward` | `gate_proj`, `up_proj`, `down_proj` |
| Norms | `input_layernorm`, `pre_ff_layernorm` | `weight` |

**`filter: ssm` and `filter: mlp` match nothing.** Use `mamba` and `feed_forward`.

### Mergekit Compatibility

Mergekit does not have a predefined architecture JSON for `falcon_h1`. The auto-detection PR ([#450](https://github.com/arcee-ai/mergekit/pull/450)) should handle it in theory, but we hit Pydantic/torch version conflicts in the NVIDIA PyTorch container. The custom merge script in this repo bypasses mergekit entirely.

## Repo Contents

```
├── merge.py                 # Custom SLERP merge script (no mergekit dependency)
├── merge_config.yaml        # Merge configuration (mergekit-compatible format)
├── benchmark.py             # 3-model comparison benchmark (qualitative)
├── eval.py                  # 20-question deterministic math/reasoning eval
├── eval_results.json        # Raw benchmark results for all 3 models
├── inspect_params.py        # Parameter name inspection script
└── README.md
```

## Reproduce the Merge

### 1. Environment

```bash
docker run --rm -it --gpus all --memory 8g --cpus 4 \
  -v /your/workspace:/workspace \
  nvcr.io/nvidia/pytorch:24.12-py3 bash

pip install huggingface_hub safetensors
```

### 2. Inspect the architecture (optional)

```bash
python inspect_params.py
```

### 3. Run the merge

```bash
python merge.py
```

This downloads both models (~28GB), performs SLERP layer-by-layer, and writes the merged model to `/workspace/falcon-h1-merged`. Takes ~5-10 minutes depending on download speed. The merge computation itself is fast — CPU only, no GPU needed.

### 4. Test the output

```bash
python eval.py
```

Runs 20 math/reasoning problems at temperature 0 across all three models (Instruct, H1R, merged) and scores automatically.

## Merge Configuration

```yaml
parameters:
  t:
    - filter: self_attn      # Attention layers
      value: [0.3, 0.5, 0.7, 0.7, 0.5, 0.3]  # V-shaped: Instruct at edges, H1R in middle
    - filter: feed_forward    # MLP layers
      value: [0.4, 0.6, 0.8, 0.8, 0.6, 0.4]
    - filter: mamba           # SSM layers
      value: 0.75             # Heavy H1R bias
    - filter: layernorm       # Normalization
      value: 0.5
    - value: 0.5              # Default
```

The V-shaped curves bias toward Instruct at input/output layers (chat formatting, token generation) and toward H1R in the middle layers (deeper reasoning). Mamba parameters are set at 0.75 toward H1R since that's where the reasoning capability lives.

## Results

| Model | Math/Reasoning Score |
|---|---|
| Falcon-H1-7B-Instruct | 16/20 (80%) |
| Falcon-H1R-7B | 14/20 (70%) |
| **Merged** | **13/20 (65%)** |

The merge degrades performance. Specific failure modes include repetition loops (`"Alright! Alright! Alright!"`), blank-fill patterns (`"Answer: ___________"`), and competing output distributions between the two models' chat styles.

## Future Work

- **TIES/DARE merge**: May handle parameter interference better by pruning conflicting changes
- **Conservative ratios**: 0.3–0.5 for Mamba instead of 0.75 might reduce SSM interference
- **QLoRA on H1R directly**: The model's weaknesses are behavioral, not capability gaps — adapters might be more effective than merging

## Hardware

- **Merge**: CPU-only (AMD Ryzen 7 7800X3D), 8GB RAM Docker container
- **Inference**: RTX 3060 12GB, 4-bit NF4 quantization, ~12-13 tok/s
- **Container**: `nvcr.io/nvidia/pytorch:24.12-py3`

## License

Code in this repo: MIT

The merged model inherits the [TII Falcon LLM License](https://falconllm.tii.ae/falcon-terms-and-conditions.html) from Falcon-H1R-7B.

## Citation

```bibtex
@misc{falcon-h1-slerp-merge-2026,
  title={First SLERP Merge of Mamba-2 Hybrid LLMs: Falcon-H1-7B-Instruct × H1R-7B},
  author={iAmBoosted},
  year={2026},
  url={https://huggingface.co/iAmBoosted/falcon-h1-7b-instruct-x-h1r-slerp}
}
```
