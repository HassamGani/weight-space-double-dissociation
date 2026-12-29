#!/usr/bin/env python3
"""Load and apply compact lossless sparse .safetensors weight deltas onto frozen HF causal LMs.

Supports continuous scaling (e.g., scale=-0.25 to boost a circuit by 25%, scale=0.0 for Base,
scale=0.5 for half-lesion, and scale=1.0 for full ablation) without modifying base checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_delta_path(delta_path: str | None, hf_repo: str | None, hf_file: str | None) -> Path:
    if delta_path:
        return Path(delta_path)
    if hf_repo and hf_file:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=hf_repo, filename=hf_file))
    raise ValueError("Provide either --delta-path or both --hf-repo and --hf-file.")


@torch.no_grad()
def apply_compact_delta(model: torch.nn.Module, delta_path: Path, scale: float = 1.0) -> Dict[str, int]:
    """Apply sparse column deltas (down_proj MLP neurons and o_proj attention heads) in-place."""
    tensors = load_file(str(delta_path), device="cpu")
    layers = model.model.layers
    n_heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", None) or (model.config.hidden_size // n_heads)

    mlp_neurons_modified = 0
    attn_heads_modified = 0
    layers_touched = set()

    for key, val in tensors.items():
        if key.endswith(".down_proj.indices"):
            layer_idx = int(key.split(".")[0][1:])
            delta_cols = tensors[f"L{layer_idx}.down_proj.delta_cols"]
            w_down = layers[layer_idx].mlp.down_proj.weight
            idx = val.to(device=w_down.device, dtype=torch.long)
            w_down[:, idx] += (scale * delta_cols.to(device=w_down.device, dtype=w_down.dtype))
            mlp_neurons_modified += int(idx.numel())
            layers_touched.add(layer_idx)
        elif key.endswith(".o_proj.head_indices"):
            layer_idx = int(key.split(".")[0][1:])
            delta_cols = tensors[f"L{layer_idx}.o_proj.delta_cols"]
            w_o = layers[layer_idx].self_attn.o_proj.weight
            head_ids = val.tolist()
            cols = [h * head_dim + k for h in head_ids for k in range(head_dim)]
            col_idx = torch.tensor(cols, device=w_o.device, dtype=torch.long)
            w_o[:, col_idx] += (scale * delta_cols.to(device=w_o.device, dtype=w_o.dtype))
            attn_heads_modified += len(head_ids)
            layers_touched.add(layer_idx)

    return {
        "layers_touched": len(layers_touched),
        "mlp_neurons_modified": mlp_neurons_modified,
        "attn_heads_modified": attn_heads_modified,
    }


def generate_reply(model, tokenizer, prompt: str, max_new_tokens: int = 160) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply a sparse weight-space double dissociation delta.")
    ap.add_argument("--model", required=True, help="Base Hugging Face model ID.")
    ap.add_argument("--delta-path", default=None, help="Local path to *_delta.safetensors.")
    ap.add_argument("--hf-repo", default=None, help="Hugging Face repo containing the delta.")
    ap.add_argument("--hf-file", default=None, help="Filename inside --hf-repo.")
    ap.add_argument("--scale", type=float, default=1.0, help="Continuous delta scale (-0.25 to 1.00).")
    ap.add_argument("--prompt", default="Who was the first Astronomer Royal?", help="Prompt to compare Base vs. Edited.")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    args = ap.parse_args()

    delta_file = resolve_delta_path(args.delta_path, args.hf_repo, args.hf_file)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    base_reply = generate_reply(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens)
    stats = apply_compact_delta(model, delta_file, scale=args.scale)
    edited_reply = generate_reply(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens)

    print(f"Applied {delta_file.name} at scale={args.scale:+.2f}: {stats}")
    print("\n--- BASE ---")
    print(base_reply)
    print(f"\n--- EDITED (scale={args.scale:+.2f}) ---")
    print(edited_reply)


if __name__ == "__main__":
    main()
