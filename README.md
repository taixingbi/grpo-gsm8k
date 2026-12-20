# grpo-gsm8k

**Status: COMPLETE** (2026-12-19). Standalone reinforcement-learning practice project. Not a research paper.

A hands-on exercise with **GRPO + LoRA** using Hugging Face TRL. The model is **Qwen2.5-1.5B-Instruct** and the task is **GSM8K** math word problems. It covers:
- reward-function design
- rollout generation
- group-relative policy updates
- checkpoint management
- GPU resource profiling

The setup is a single RTX 3090 (24 GB).

| | Base model | + GRPO LoRA (20 steps) |
|---|---|---|
| GSM8K accuracy (first 300 test problems, greedy) | 68.7 % | 73.7 % |
| `#### N` answer-format compliance | 7.3 % | 85.3 % |

Most of the gain comes from output format and answer extraction, not better math reasoning. See [REPORT.md](REPORT.md) §3.

## Layout
```
src/gsm8k_utils.py       prompt template, gold/pred answer extraction, reward functions
src/train_grpo.py        GRPO + LoRA training (TRL GRPOTrainer) with GPU-memory logging callback
src/evaluate.py          greedy GSM8K test evaluation (base model or base + adapter)
scripts/gpu_monitor.sh   nvidia-smi sampler -> CSV
scripts/verify_adapter.py  independent reload check for a saved LoRA adapter
tests/                   unit tests for extraction and rewards
results/                 metrics, eval outputs, rollout samples, summaries (weights: see results/ARTIFACTS.md)
logs/                    run logs and GPU samples for every phase
docs/                    gpu-node-2 vLLM snapshot and stop/restore procedure
REPORT.md                technical experiment report
```

## 1. Setup
Requires a CUDA GPU with at least 12 GB free (training peaked at 8.2 GB allocated, 10.4 GB in nvidia-smi), Python 3.11 and conda.
```bash
conda create -y -n grpo python=3.11 && conda activate grpo
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q tests          # 5 passed
```
Hugging Face Hub access is needed on first run: the model (`Qwen/Qwen2.5-1.5B-Instruct`), the dataset (`openai/gsm8k`, `main`) and a `kernels-community/rotary` kernel are downloaded. Running with `HF_HUB_OFFLINE=1` before that kernel is cached fails with `Version 2 of 'kernels-community/rotary' is not available`.

> **On gpu-node-2:** the GPU is normally held by a shared vLLM server, Qwen2.5-7B at about 20 GB. Stop it first and restore it afterwards, following [docs/vllm_restore_procedure.md](docs/vllm_restore_procedure.md). Check first that it is idle.

## 2. Reproduce
All commands run from `src/` (so that `gsm8k_utils` imports resolve). Seed 42 throughout.

```bash
cd src

# optional: GPU sampling in the background (5 s interval)
../scripts/gpu_monitor.sh ../logs/gpu_train.csv 5 & MON=$!

# P2 baseline evaluation (about 75 s)
python evaluate.py --n 300 --batch 32 --out ../results/eval_baseline.json

# P3 smoke test: 2 steps, a checkpoint every step, then reload the adapter (about 1 min)
python train_grpo.py --out ../results/smoke --max-steps 2 --save-steps 1
python evaluate.py --adapter ../results/smoke/final_adapter --n 16 --batch 16 --out ../results/eval_smoke.json

# P4 full run: 20 steps, 4 generations per prompt, 512 max completion tokens (about 6.5 min)
python train_grpo.py --out ../results/grpo_20step --max-steps 20 --save-steps 5

# P5 post-training evaluation (about 70 s)
python evaluate.py --adapter ../results/grpo_20step/final_adapter --n 300 --batch 32 --out ../results/eval_grpo_20step.json

kill $MON
```
`train_grpo.py` defaults reproduce the reported run:
- `--num-generations 4 --max-completion-length 512 --prompts-per-step 8 --micro-batch 8` (so 32 completions per step, grad-accum 4)
- `--lr 5e-5 --beta 0.04 --seed 42`

Sampling at temperature 1.0 on GPU is not bit-deterministic, so expect small run-to-run variation.

## 3. Verify a saved adapter independently
The check needs only transformers and peft, and runs on CPU. It is safe to use while vLLM occupies the GPU.
```bash
CUDA_VISIBLE_DEVICES="" python scripts/verify_adapter.py \
  --adapter results/grpo_20step/final_adapter \
  --reference results/eval_grpo_20step.json --k 3 --device cpu \
  --out results/adapter_reload_check.json
```
It checks the config, that all LoRA tensors load, that the `lora_B` weights are non-zero, the logit difference from the base model, and that it reproduces the recorded eval answers. It exits non-zero on failure.

Use the adapter directly:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "results/grpo_20step/final_adapter").merge_and_unload()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
```
The weights are not in Git. Fetch them from gpu-node-2 using [results/ARTIFACTS.md](results/ARTIFACTS.md), which also lists their checksums.

## 4. Outputs
| File | Content |
|---|---|
| `results/grpo_20step/metrics.jsonl` | per-step TRL metrics plus GPU memory and step wall time |
| `results/train_metrics_table.csv` | the same, flattened |
| `results/grpo_20step/completions/*.parquet` | sampled rollouts with rewards, per step |
| `results/eval_*.json` | per-problem outputs, predictions and correctness, plus a summary |
| `results/gain_attribution.txt` | breakdown of which problems GRPO fixed or broke, and why |
| `results/gpu_resource_summary.txt` | per-phase GPU memory, utilization, power and temperature |
| `results/adapter_reload_check.json` | independent reload verification (PASS) |
# grpo-gsm8k
