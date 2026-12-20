"""Independent reload check for a saved LoRA adapter.

Runs in a fresh process with only transformers + peft (no training code), so it
proves the adapter directory alone plus the public base model is enough.

Checks:
  1. adapter_config.json matches the training config (r, alpha, target modules, base model)
  2. every LoRA tensor loads into the base model (no missing / unexpected keys)
  3. lora_B weights are non-zero (adapter was actually trained; PEFT inits B=0)
  4. the adapter changes the model's logits vs. the base model
  5. greedy generation on the first K test problems reproduces the answers
     recorded in the P5 eval JSON (optional, --reference)

Usage:
  python scripts/verify_adapter.py --adapter results/grpo_20step/final_adapter \
      --reference results/eval_grpo_20step.json --k 3 [--device cpu]
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gsm8k_utils import build_prompt, extract_pred  # noqa: E402  (prompt format only)

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
EXPECTED = {"r": 16, "lora_alpha": 32,
            "target_modules": {"q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"}}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--reference", default=None)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    report, ok = {"adapter": a.adapter, "device": a.device}, True
    st_path = os.path.join(a.adapter, "adapter_model.safetensors")
    report["sha256"] = sha256(st_path)

    cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
    cfg_ok = (cfg["r"] == EXPECTED["r"] and cfg["lora_alpha"] == EXPECTED["lora_alpha"]
              and set(cfg["target_modules"]) == EXPECTED["target_modules"]
              and cfg["base_model_name_or_path"] == BASE)
    report["config_ok"] = cfg_ok
    ok &= cfg_ok

    sd = load_file(st_path)
    b_keys = [k for k in sd if "lora_B" in k]
    nonzero_b = sum(int(sd[k].abs().sum() > 0) for k in b_keys)
    report.update(n_tensors=len(sd), n_lora_B=len(b_keys), n_lora_B_nonzero=nonzero_b,
                  n_params=sum(t.numel() for t in sd.values()))
    ok &= nonzero_b == len(b_keys) and len(b_keys) > 0

    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype).to(a.device).eval()
    probe = tok.apply_chat_template(build_prompt("What is 12 * 7?"), tokenize=False,
                                    add_generation_prompt=True)
    enc = tok(probe, return_tensors="pt").to(a.device)
    with torch.no_grad():
        base_logits = base(**enc).logits[0, -1].float()

    model = PeftModel.from_pretrained(base, a.adapter)
    # PEFT warns (not raises) on missing keys; check explicitly that every saved tensor landed.
    loaded = {n for n, _ in model.named_parameters() if "lora_" in n}
    report["n_lora_modules_in_model"] = len(loaded)
    ok &= len(loaded) == len(sd)
    model = model.merge_and_unload().eval()
    with torch.no_grad():
        ad_logits = model(**enc).logits[0, -1].float()
    report["logit_max_abs_diff_vs_base"] = round(float((ad_logits - base_logits).abs().max()), 4)
    ok &= report["logit_max_abs_diff_vs_base"] > 0

    if a.reference:
        ref = json.load(open(a.reference))["rows"][: a.k]
        texts = [tok.apply_chat_template(build_prompt(r["question"]), tokenize=False,
                                         add_generation_prompt=True) for r in ref]
        enc = tok(texts, return_tensors="pt", padding=True).to(a.device)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        gen = gen[:, enc["input_ids"].shape[1]:]
        cmp = []
        for r, g in zip(ref, gen):
            out = tok.decode(g, skip_special_tokens=True)
            pred, fmt = extract_pred(out)
            cmp.append({"gold": r["gold"], "ref_pred": r["pred"], "reload_pred": pred,
                        "answer_match": pred == r["pred"], "format_ok": fmt,
                        "identical_text": out == r["output"]})
        report["generation_s"] = round(time.time() - t0, 1)
        report["reference_check"] = cmp
        ok &= all(c["answer_match"] for c in cmp)

    report["PASS"] = bool(ok)
    print(json.dumps(report, indent=2))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
