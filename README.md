# Double Dissociation in Weight Space: Separating Memory and Math Inside Frozen LLMs

**Author:** Hassam Gani (Columbia University)

[![Blog](https://img.shields.io/badge/Blog-hassamgani.com-111111)](https://hassamgani.com/blog/double-dissociation)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-2612.double--dissociation-b83a1b)](https://www.alphaxiv.org/abs/2612.double-dissociation)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weight%20Deltas-2b62a0)](https://huggingface.co/HassamGani/weight-space-double-dissociation)
[![License: MIT](https://img.shields.io/badge/License-MIT-555555)](LICENSE)

Across four frozen open-weight LLMs spanning three architecture families and two parameter scales (`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Qwen2.5-14B-Instruct`, and `Mistral-7B-Instruct-v0.3`), targeting two disjoint sub-circuits per model (at most **3.5% of MLP neurons** and **5.0% of attention heads** each, **0% overlap**) cleanly separates **parametric factual recall** from **mathematical reasoning** with zero training while preserving fluent English prose.

<p align="center">
  <img src="figures/fig-dissociation.png" alt="Held-out double dissociation across four models" width="100%" />
</p>

## Key Results (Strictly Held-Out Benchmarks)

Evaluated on strictly held-out test sets (`TriviaQA n=200`, `GSM8K n=150`, `Direct 1-Line Arithmetic n=100`, `1-Token MMLU-Knowledge n=120`, `1-Token MMLU-Math n=120`, and English prose KL divergence & NLL ratio):

| Model | Condition | Circuit Size (MLP / Heads) | TriviaQA (`n=200`) | GSM8K (`n=150`) | Direct Arith (`n=100`) | MMLU-K 1-tok | MMLU-M 1-tok | Prose KL | Prose NLL Ratio |
| --- | --- | --- | --: | --: | --: | --: | --: | --: | --: |
| **Llama-3.1-8B** (32L) | Base | — | 70.5% | 80.7% | 56.0% | 66.7% | 30.0% | 0.0000 | 1.000 |
| | **-Memory** | 3.5% M / 3.0% H | **26.0%** (-44.5) | **84.0%** (+3.3) | 55.0% (-1.0) | 41.7% (-25.0) | 20.0% (-10.0) | 0.0744 | 1.019 |
| | **-Math** | 1.0% M / 2.0% H (20H) | **67.5%** (-3.0) | **7.3%** (-73.3) | 0.0% (-56.0) | 28.3% (-38.3) | 20.8% (-9.2) | 0.0172 | 1.008 |
| | Rand(-Mem) | 3.5% M / 3.0% H | 58.0% (-12.5) | 67.3% (-13.3) | 50.0% (-6.0) | 61.7% (-5.0) | 38.3% (+8.3) | 0.1071 | 1.010 |
| | Rand(-Math) | 1.0% M / 2.0% H | 64.0% (-6.5) | 65.3% (-15.3) | 0.0% (-56.0) | 60.8% (-5.8) | 32.5% (+2.5) | 0.0503 | 1.023 |
| **Qwen2.5-7B** (28L) | Base | — | 53.0% | 92.7% | 30.0% | 80.8% | 67.5% | 0.0000 | 1.000 |
| | **-Memory** | 2.0% M / 2.0% H | **21.5%** (-31.5) | **88.7%** (-4.0) | 17.0% (-13.0) | 75.8% (-5.0) | 65.8% (-1.7) | 0.0669 | 1.062 |
| | **-Math** | 1.5% M / 2.6% H (20H) | **50.5%** (-2.5) | **5.3%** (-87.3) | 14.0% (-16.0) | 78.3% (-2.5) | 60.8% (-6.7) | 0.0258 | 0.989 |
| | Rand(-Mem) | 2.0% M / 2.0% H | 45.5% (-7.5) | 71.3% (-21.3) | 9.0% (-21.0) | 82.5% (+1.7) | 67.5% (0.0) | 0.2060 | 1.101 |
| | Rand(-Math) | 1.5% M / 2.6% H | 49.5% (-3.5) | 86.0% (-6.7) | 20.0% (-10.0) | 78.3% (-2.5) | 67.5% (0.0) | 0.0358 | 1.035 |
| **Qwen2.5-14B** (48L) | Base | — | 65.0% | 96.0% | 28.0% | 81.7% | 69.2% | 0.0000 | 1.000 |
| | **-Memory** | 2.5% M / 0.0% H | **39.5%** (-25.5) | **88.7%** (-7.3) | 25.0% (-3.0) | 80.8% (-0.8) | 66.7% (-2.5) | 0.0497 | 1.010 |
| | **-Math** | 2.0% M / 3.0% H | **61.5%** (-3.5) | **10.7%** (-85.3) | **11.0%** (-17.0) | **80.8%** (-0.8) | **59.2%** (-10.0) | 0.0497 | 1.007 |
| | Rand(-Mem) | 2.5% M / 0.0% H | 60.0% (-5.0) | 94.7% (-1.3) | 29.0% (+1.0) | 83.3% (+1.7) | 67.5% (-1.7) | 0.0810 | 1.061 |
| | Rand(-Math) | 2.0% M / 3.0% H | 64.5% (-0.5) | **96.0%** (+0.0) | 26.0% (-2.0) | 80.8% (-0.8) | 65.0% (-4.2) | 0.0653 | 1.003 |
| **Mistral-7B-v0.3** (32L) | Base | — | 70.5% | 59.3% | 3.0% | 68.3% | 39.2% | 0.0000 | 1.000 |
| | **-Memory** | 2.5% M / 0.0% H | **25.5%** (-45.0) | 48.0% (-11.3) | 0.0% (-3.0) | **47.5%** (-20.8) | 30.0% (-9.2) | 0.0238 | 1.011 |
| | **-Math** | 0.0% M / 5.0% H (51H) | **69.0%** (-1.5) | **5.3%** (-54.0) | 1.0% (-2.0) | 57.5% (-10.8) | 28.3% (-10.8) | 0.0229 | 0.979 |
| | Rand(-Mem) | 2.5% M / 0.0% H | 64.5% (-6.0) | 44.7% (-14.7) | 5.0% (+2.0) | 70.0% (+1.7) | 35.0% (-4.2) | 0.0515 | 1.013 |
| | Rand(-Math) | 0.0% M / 5.0% H | 69.0% (-1.5) | 34.7% (-24.7) | 0.0% (-3.0) | 60.8% (-7.5) | 33.3% (-5.8) | 0.0474 | 0.990 |

<p align="center">
  <img src="figures/fig-anatomy.png" alt="Anatomical layer distribution across four models" width="100%" />
</p>

## Repository Contents

- `results/{llama8b,qwen7b,qwen14b,mistral7b}/report.json` — full held-out 5-axis metrics, layer-matched random controls, continuous dose-response curves, overlap statistics, and per-layer anatomy histograms.
- `results/{llama8b,qwen7b,qwen14b,mistral7b}/examples.json` — verbatim side-by-side generations across Base, `-Memory`, and `-Math`.
- `scripts/apply_delta.py` — standalone PyTorch + `safetensors` utility to load any published sparse `.safetensors` delta from [Hugging Face](https://huggingface.co/HassamGani/weight-space-double-dissociation) onto a frozen base model at any continuous scale (`-0.25` boost through `1.00` ablation).
- `scripts/evaluate_dissociation.py` — standalone evaluation script to independently verify TriviaQA, GSM8K, Direct 1-Line Arithmetic, 1-Token MMLU, and English prose NLL/KL on any applied delta.
- `scripts/make_figures.py` & `figures/` — regenerates all four publication figures directly from `results/`.

## Quickstart: Apply and Test a Weight Delta

Install dependencies:

```bash
pip install -r requirements.txt
```

Apply any portable `.safetensors` weight delta directly from Hugging Face and test prompts interactively:

```bash
# Example 1: Llama-3.1-8B Memory circuit (scale=1.00 lesion; try -0.25 to boost on Qwen)
python scripts/apply_delta.py \
  --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --hf-repo HassamGani/weight-space-double-dissociation \
  --hf-file llama-3.1-8b-instruct/memory_delta.safetensors \
  --scale 1.0 \
  --prompt "Who was the first Astronomer Royal?"

# Example 2: Llama-3.1-8B Math circuit (20 attention heads + 1.0% MLP neurons)
python scripts/apply_delta.py \
  --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --hf-repo HassamGani/weight-space-double-dissociation \
  --hf-file llama-3.1-8b-instruct/math_delta.safetensors \
  --scale 1.0 \
  --prompt "Mary has 30 sheep. She gets 1 kg of milk from half of them and 2 kg from the other half every day. How much milk does she collect every day?"
```

Run the independent held-out evaluation suite on any model and delta:

```bash
python scripts/evaluate_dissociation.py \
  --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --hf-repo HassamGani/weight-space-double-dissociation \
  --hf-file llama-3.1-8b-instruct/math_delta.safetensors \
  --scale 1.0 \
  --out eval_llama8b_math.json
```

Regenerate all four publication figures from `results/`:

```bash
python scripts/make_figures.py
```

## Tooling Note

All weight branches, interventions, and 3D layer inspections in this study were run using [Waiter](https://weightlabs.ai/waiter). This repository releases the exported portable `.safetensors` delta loader, raw held-out benchmark reports, verbatim transcripts, evaluation harness, and figure scripts needed to reproduce and inspect every empirical claim.

## Citation

```bibtex
@misc{2612.doubledissociation,
  title={Double Dissociation in Weight Space: Separating Memory and Math Inside Frozen LLMs},
  author={Hassam Gani},
  year={2026},
  publisher={alphaXiv},
  url={https://www.alphaxiv.org/abs/2612.double-dissociation},
}
```
