"""GRPO + LoRA on GSM8K with Qwen2.5-1.5B-Instruct (TRL)."""
from __future__ import annotations

import argparse, json, os, time

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from gsm8k_utils import to_grpo_example, correctness_reward, format_reward

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class ResourceCallback(TrainerCallback):
    """Adds GPU memory + step wall time to every logged record and a jsonl file."""

    def __init__(self, path):
        self.path, self.t = path, time.time()

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        self.step_time, self.t = now - self.t, now

    def on_log(self, args, state, control, logs=None, **kw):
        if logs is None:
            return
        logs["gpu_mem_alloc_gb"] = round(torch.cuda.memory_allocated() / 2**30, 3)
        logs["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        logs["gpu_mem_reserved_gb"] = round(torch.cuda.memory_reserved() / 2**30, 3)
        logs["step_wall_s"] = round(getattr(self, "step_time", 0.0), 2)
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--max-completion-length", type=int, default=512)
    p.add_argument("--prompts-per-step", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=8, help="completions per forward")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--save-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=a.seed)
    ds = ds.map(to_grpo_example, remove_columns=ds.column_names)

    completions_per_step = a.prompts_per_step * a.num_generations
    assert completions_per_step % a.micro_batch == 0
    grad_accum = completions_per_step // a.micro_batch

    cfg = GRPOConfig(
        output_dir=a.out,
        max_steps=a.max_steps,
        num_generations=a.num_generations,
        max_completion_length=a.max_completion_length,
        per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=2,
        beta=a.beta,
        loss_type="dapo",
        temperature=1.0,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_steps=a.save_steps,
        save_strategy="steps",
        log_completions=True,
        num_completions_to_print=2,
        report_to="none",
        seed=a.seed,
    )
    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    trainer = GRPOTrainer(
        model=MODEL,
        reward_funcs=[correctness_reward, format_reward],
        args=cfg,
        train_dataset=ds,
        peft_config=peft_cfg,
        callbacks=[ResourceCallback(os.path.join(a.out, "metrics.jsonl"))],
    )
    trainer.model.print_trainable_parameters()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    trainer.save_model(os.path.join(a.out, "final_adapter"))
    summary = {
        "model": MODEL, "max_steps": a.max_steps, "num_generations": a.num_generations,
        "max_completion_length": a.max_completion_length,
        "prompts_per_step": a.prompts_per_step, "micro_batch": a.micro_batch,
        "grad_accum": grad_accum, "lr": a.lr, "beta": a.beta, "seed": a.seed,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
        "train_wall_s": round(wall, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "torch": torch.__version__,
    }
    json.dump(summary, open(os.path.join(a.out, "train_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
