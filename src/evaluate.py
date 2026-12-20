"""Greedy GSM8K test-set evaluation for the base model or base+LoRA adapter."""
from __future__ import annotations

import argparse, json, os, time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import build_prompt, extract_gold, extract_pred

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=None)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()

    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))  # fixed first-N
    rows, t0 = [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(ds), a.batch):
        chunk = ds[i:i + a.batch]
        texts = [tok.apply_chat_template(build_prompt(q), tokenize=False, add_generation_prompt=True)
                 for q in chunk["question"]]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        gen = gen[:, enc["input_ids"].shape[1]:]
        for q, ans, g in zip(chunk["question"], chunk["answer"], gen):
            out = tok.decode(g, skip_special_tokens=True)
            pred, fmt = extract_pred(out)
            gold = extract_gold(ans)
            n_tok = int((g != tok.pad_token_id).sum())
            rows.append({"question": q, "gold": gold, "pred": pred, "format_ok": fmt,
                         "correct": pred == gold, "completion_tokens": n_tok,
                         "truncated": n_tok >= a.max_new_tokens, "output": out})
        print(f"{len(rows)}/{len(ds)} acc={sum(r['correct'] for r in rows)/len(rows):.3f}", flush=True)

    n = len(rows)
    summary = {
        "adapter": a.adapter, "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "format_rate": sum(r["format_ok"] for r in rows) / n,
        "truncation_rate": sum(r["truncated"] for r in rows) / n,
        "mean_completion_tokens": sum(r["completion_tokens"] for r in rows) / n,
        "wall_s": round(time.time() - t0, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "decoding": "greedy", "max_new_tokens": a.max_new_tokens,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
