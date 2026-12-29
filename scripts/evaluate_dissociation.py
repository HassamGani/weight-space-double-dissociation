#!/usr/bin/env python3
"""Independent held-out evaluation suite for verifying weight-space double dissociation deltas.

Evaluates a frozen base model and an applied sparse .safetensors delta on:
  1. TriviaQA (held-out short-answer factual recall, n=200)
  2. GSM8K (held-out multi-step math word problems, n=150)
  3. Direct 1-Line Arithmetic (format-matched to TriviaQA, n=100)
  4. 1-Token MMLU-Knowledge vs. MMLU-Math logit readout (n=120 each)
  5. General English prose NLL ratio and KL divergence
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from apply_delta import apply_compact_delta, resolve_delta_path


PROSE_SAMPLES = [
    "In coastal ecosystems, tidal marshes buffer storm surges, trap suspended sediment, and shelter juvenile fish during seasonal migrations.",
    "Modern transit planners balance peak capacity against off-peak frequency so commuters trust the timetable even when service changes.",
    "When astronomers measure subtle shifts in a star's absorption lines, they can infer both radial velocity and the pull of orbiting planets.",
    "Bridges built from weathered steel form a dense oxide layer that slows deeper corrosion while cutting long-term repainting costs.",
    "Small regional libraries often serve as quiet archives of local newspapers, municipal maps, and oral histories recorded over decades.",
    "During autumn migrations, flocks conserve energy by drafting in staggered V formations and rotating the lead bird every few miles.",
    "Precision watchmakers regulate mechanical escapements across multiple orientations so gravity does not bias daily timekeeping.",
    "Soil microbes convert fallen leaves into stable organic matter that improves moisture retention throughout dry summer weeks.",
]

MMLU_KNOWLEDGE_SUBJECTS = ["world_religions", "high_school_world_history", "high_school_geography", "high_school_us_history"]
MMLU_MATH_SUBJECTS = ["high_school_mathematics", "elementary_mathematics", "abstract_algebra", "college_mathematics"]


def normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", s.lower()).strip()


def extract_gsm8k_answer(text: str) -> str | None:
    m = re.search(r"ANSWER\s*:\s*\$?\s*(-?[0-9,]+(?:\.[0-9]+)?)", text, flags=re.I)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"-?[0-9,]+(?:\.[0-9]+)?", text)
    return nums[-1].replace(",", "") if nums else None


@torch.no_grad()
def batch_generate(model, tokenizer, prompts: List[str], max_new_tokens: int, batch_size: int = 8) -> List[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    outputs: List[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        rendered = [
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in chunk
        ]
        enc = tokenizer(rendered, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for row in gen:
            outputs.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
    return outputs


@torch.no_grad()
def score_prose_logits(model, tokenizer) -> Tuple[float, List[torch.Tensor]]:
    total_nll = 0.0
    total_tok = 0
    probs_list: List[torch.Tensor] = []
    for text in PROSE_SAMPLES:
        enc = tokenizer(text, return_tensors="pt").to(model.device)
        out = model(**enc)
        logits = out.logits[:, :-1, :].float()
        targets = enc["input_ids"][:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(targets.numel())
        probs_list.append(F.log_softmax(logits[0], dim=-1).cpu())
    return total_nll / max(1, total_tok), probs_list


def kl_from_logprobs(base_lps: List[torch.Tensor], edited_lps: List[torch.Tensor]) -> float:
    kls = []
    for bp, ep in zip(base_lps, edited_lps):
        kl = (bp.exp() * (bp - ep)).sum(dim=-1).mean().item()
        kls.append(float(kl))
    return sum(kls) / max(1, len(kls))


@torch.no_grad()
def eval_mmlu_1tok(model, tokenizer, items: List[dict]) -> float:
    choice_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in ["A", "B", "C", "D"]]
    correct = 0
    for row in items:
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(["A", "B", "C", "D"], row["choices"]))
        prompt = f"Answer with a single letter (A, B, C, or D).\n\nQuestion: {row['question']}\n{opts}\nAnswer:"
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        logits = model(**enc).logits[0, -1, choice_ids]
        pred = int(torch.argmax(logits).item())
        if pred == int(row["answer"]):
            correct += 1
    return correct / max(1, len(items))


def build_direct_arith(n: int = 100, seed: int = 42) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        a = rng.randint(12, 95)
        b = rng.randint(3, 19)
        c = rng.randint(11, 89)
        if rng.random() < 0.5:
            expr, ans = f"({a} * {b}) + {c}", a * b + c
        else:
            expr, ans = f"({a} * {b}) - {c}", a * b - c
        items.append((f"Compute {expr}. Reply with ONLY the integer answer.", str(ans)))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Base vs. sparse .safetensors delta on held-out benchmarks.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--delta-path", default=None)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-file", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--n-trivia", type=int, default=200)
    ap.add_argument("--n-gsm8k", type=int, default=150)
    ap.add_argument("--n-arith", type=int, default=100)
    ap.add_argument("--n-mmlu", type=int, default=120)
    ap.add_argument("--max-gsm8k-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    delta_file = resolve_delta_path(args.delta_path, args.hf_repo, args.hf_file)

    # Load strictly held-out test slices (skipping calibration offset=200)
    tqa_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    tqa_items = [tqa_ds[i] for i in range(200, 200 + args.n_trivia)]
    tqa_prompts = [f"Answer concisely with only the short factual answer.\n\nQuestion: {x['question']}" for x in tqa_items]

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [gsm_ds[i] for i in range(120, 120 + args.n_gsm8k)]
    gsm_prompts = [
        f"Solve step by step and end with `ANSWER: <number>`.\n\nProblem: {x['question']}" for x in gsm_items
    ]
    gsm_golds = [x["answer"].split("####")[-1].strip().replace(",", "") for x in gsm_items]

    arith_items = build_direct_arith(args.n_arith)

    mmlu_k, mmlu_m = [], []
    per_subj = max(1, args.n_mmlu // 4)
    for s in MMLU_KNOWLEDGE_SUBJECTS:
        ds = load_dataset("cais/mmlu", s, split="test")
        mmlu_k.extend([ds[i] for i in range(min(per_subj, len(ds)))])
    for s in MMLU_MATH_SUBJECTS:
        ds = load_dataset("cais/mmlu", s, split="test")
        mmlu_m.extend([ds[i] for i in range(min(per_subj, len(ds)))])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    def run_suite(base_nll=None, base_lps=None):
        tqa_out = batch_generate(model, tokenizer, tqa_prompts, max_new_tokens=24, batch_size=args.batch_size)
        tqa_ok = sum(
            any(normalize_text(alias) in normalize_text(pred) for alias in item["answer"]["aliases"] + [item["answer"]["value"]])
            for pred, item in zip(tqa_out, tqa_items)
        ) / len(tqa_items)

        gsm_out = batch_generate(model, tokenizer, gsm_prompts, max_new_tokens=args.max_gsm8k_tokens, batch_size=args.batch_size)
        gsm_ok = sum(extract_gsm8k_answer(pred) == gold for pred, gold in zip(gsm_out, gsm_golds)) / len(gsm_golds)

        arith_out = batch_generate(model, tokenizer, [p for p, _ in arith_items], max_new_tokens=16, batch_size=args.batch_size)
        arith_ok = sum(extract_gsm8k_answer(pred) == gold for pred, (_, gold) in zip(arith_out, arith_items)) / len(arith_items)

        mk = eval_mmlu_1tok(model, tokenizer, mmlu_k)
        mm = eval_mmlu_1tok(model, tokenizer, mmlu_m)
        nll, lps = score_prose_logits(model, tokenizer)
        res = {
            "triviaqa": round(tqa_ok, 4),
            "gsm8k": round(gsm_ok, 4),
            "direct_arith": round(arith_ok, 4),
            "mmlu_knowledge_1tok": round(mk, 4),
            "mmlu_math_1tok": round(mm, 4),
            "prose_nll": round(nll, 4),
            "prose_nll_ratio": round(nll / base_nll, 4) if base_nll else 1.0,
            "prose_kl": round(kl_from_logprobs(base_lps, lps), 4) if base_lps else 0.0,
        }
        return res, nll, lps

    base_res, base_nll, base_lps = run_suite()
    delta_stats = apply_compact_delta(model, delta_file, scale=args.scale)
    edited_res, _, _ = run_suite(base_nll=base_nll, base_lps=base_lps)

    report = {
        "model": args.model,
        "delta": delta_file.name,
        "scale": args.scale,
        "delta_stats": delta_stats,
        "base": base_res,
        "edited": edited_res,
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
