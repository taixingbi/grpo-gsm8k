# GRPO + LoRA on GSM8K: technical experiment report

| | |
|---|---|
| **Status** | **COMPLETE** |
| Type | Standalone RL practice project. Not a research paper; not part of any paper repository. |
| Date run | 2026-12-19 |
| Hardware | gpu-node-2: 1× RTX 3090 24 GB, driver 595.112.07 / CUDA 13.2, 16 CPU cores, 30 GB RAM |
| Model / method / data | Qwen2.5-1.5B-Instruct · LoRA · GRPO (TRL 1.20.0) · GSM8K |

**Goal:** hands-on experience with every part of a GRPO loop: reward functions, rollout generation, group-relative policy updates, checkpoint management and GPU resource profiling. Getting a strong GSM8K number was not the goal.

---

## 1. Results

Evaluation: first 300 problems of the GSM8K `test` split, greedy decoding, 512 max new tokens, same prompt for both models.

| Metric | Base | + GRPO LoRA (20 steps) | Δ |
|---|---|---|---|
| Accuracy, lenient extraction (see §3) | **68.7 %** (206/300) | **73.7 %** (221/300) | +5.0 pp |
| Accuracy, strict (`#### N` and correct) | 4.7 % | 63.3 % | +58.6 pp |
| `#### N` format compliance | 7.3 % | 85.3 % | +78.0 pp |
| Truncated at 512 tokens | 3.0 % | 0.7 % | −2.3 pp |
| Mean completion tokens | 281 | 258 | −23 |

**Paired outcomes over the 300 problems:**

| Outcome | Problems |
|---|---|
| Correct in both runs | 188 |
| Fixed by GRPO | 33 |
| Broken by GRPO | 18 |
| Wrong in both runs | 61 |

The exact McNemar test gives p = 0.049.

## 2. Configuration

| Component | Setting |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct`, bf16, gradient checkpointing |
| LoRA | r = 16, α = 32, dropout 0.05. Targets `q,k,v,o,gate,up,down_proj`. 18,464,768 trainable params (1.18 %) |
| Rollouts | 8 prompts per step × **4 generations** = 32 completions. Temperature 1.0, **max 512 completion tokens** |
| Optimisation | AdamW, LR 5e-5, constant after a 2-step linear warmup. Micro-batch 8 completions × grad-accum 4. 20 steps |
| GRPO loss | `loss_type="dapo"` (token-level normalisation). ε = 0.2, `num_iterations` = 1, β (KL) = 0.04 |
| Advantage | `scale_rewards="group"`: A = (r − mean_group) / (std_group + 1e-4) |
| Reference model | Base model with the LoRA adapter disabled (TRL's PEFT path; no second model copy) |
| Rewards (summed, weight 1 each) | `correctness_reward`: 1.0 if the extracted answer equals gold. `format_reward`: +0.2 if the last line matches `#### <number>` |
| Prompt | System prompt asking for step-by-step work and a final `#### <number>` line, then the question as the user turn (Qwen chat template) |
| Training data | GSM8K `train` (7,473), shuffled with seed 42. 160 distinct prompts used (about 2 % of an epoch) |
| Software | Python 3.11, torch 2.11.0+cu128, transformers 5.27.1, trl 1.20.0, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0 (`requirements.txt`) |

## 3. Why the accuracy gain does not necessarily mean better mathematical reasoning

The +5.0 pp headline overstates any reasoning improvement, for six reasons.

1. **The format reward targets the very thing that changed most.** Format compliance went from 7 % to 85 %, and the training-batch format reward rose almost monotonically from 0.01 to 0.19 (maximum 0.2). Producing a `#### N` line is far cheaper to learn than better arithmetic. In 20 steps, the policy mostly learned what the reward made easy.

2. **Some gains are answer-extraction effects, not new correct solutions.** The scorer is lenient: it takes the last `#### N`, otherwise the last `\boxed{N}`, otherwise the last number in the text. The base model ended 139 answers with `\boxed{}` and 139 with neither marker. In the "neither" case the scorer falls back to the last number, which is sometimes not the model's intended answer. The 33 fixed problems break down as follows (`results/gain_attribution.txt`):

   | Baseline failure mode | Fixed problems |
   |---|---|
   | Gold number already in the baseline output, but a different number was extracted | 8 |
   | Baseline truncated at 512 tokens (GRPO answers are shorter) | 1 |
   | Baseline answer wrong and gold absent (candidate reasoning change) | 24 |

   The "gold present" test is a heuristic: a matching intermediate value counts too.

3. **Without those effects, the net gain is not significant.** 24 candidate reasoning fixes against 18 regressions is a net of +6 problems, or +2.0 pp (70.7 % vs 68.7 %). A sign test on 24 vs 18 gives p = 0.44, indistinguishable from noise. The headline McNemar p = 0.049 is borderline even before this adjustment.

4. **Outcome reward only.** The reward checks the final number, never the steps. A correct answer reached by a flawed or lucky chain gets full reward, and nothing in training or evaluation checks the quality of the reasoning.

5. **Evaluation power is low.** One training seed and 300 non-randomised test problems give a standard error of about ±2.6 pp per accuracy figure. Greedy decoding evaluates a different distribution than the temperature-1.0 training rollouts.

6. **Training signal was small and noisy.** Only 160 prompts were seen. Training-batch correctness swings between 0.44 and 0.97 because a step has only 8 prompts. The model probably saw GSM8K-style data in pre-training, so short-run RL is more likely to surface existing ability than teach new skills.

**Defensible conclusion:** 20 GRPO steps reliably changed output behaviour: format, length and fewer truncations. The evidence for improved reasoning is weak and not statistically supported.

## 4. Training metrics

Full per-step data: `results/grpo_20step/metrics.jsonl` and `results/train_metrics_table.csv`. Sampled rollouts with their rewards: `results/grpo_20step/completions/`.

| Step | LR | Reward | Correct | Format | KL | Entropy | Mean len | Zero-std groups | Step s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.731 | 0.719 | 0.013 | 0.0002 | 0.460 | 234 | 0.50 | 22.1 |
| 2 | 2.5e-5 | 0.581 | 0.562 | 0.019 | 0.0002 | 0.576 | 256 | 0.12 | 19.6 |
| 3 | 5e-5 | 0.456 | 0.438 | 0.019 | 0.0003 | 0.449 | 273 | 0.38 | 20.1 |
| 4 | 5e-5 | 0.538 | 0.531 | 0.006 | 0.0003 | 0.491 | 261 | 0.25 | 19.8 |
| 5 | 5e-5 | 0.694 | 0.688 | 0.006 | 0.0004 | 0.376 | 264 | 0.62 | 19.7 |
| 6 | 5e-5 | 0.619 | 0.594 | 0.025 | 0.0006 | 0.354 | 304 | 0.00 | 19.1 |
| 7 | 5e-5 | 0.712 | 0.688 | 0.025 | 0.0007 | 0.302 | 285 | 0.38 | 19.7 |
| 8 | 5e-5 | 0.756 | 0.719 | 0.038 | 0.0025 | 0.343 | 278 | 0.25 | 19.8 |
| 9 | 5e-5 | 0.750 | 0.688 | 0.062 | 0.0044 | 0.311 | 290 | 0.12 | 20.3 |
| 10 | 5e-5 | 0.931 | 0.812 | 0.119 | 0.0090 | 0.334 | 262 | 0.00 | 19.5 |
| 11 | 5e-5 | 0.888 | 0.781 | 0.106 | 0.0152 | 0.374 | 247 | 0.25 | 19.7 |
| 12 | 5e-5 | 0.913 | 0.781 | 0.131 | 0.0170 | 0.352 | 268 | 0.00 | 19.8 |
| 13 | 5e-5 | 0.694 | 0.562 | 0.131 | 0.0242 | 0.400 | 228 | 0.25 | 19.6 |
| 14 | 5e-5 | 0.769 | 0.625 | 0.144 | 0.0188 | 0.328 | 274 | 0.12 | 17.0 |
| 15 | 5e-5 | 0.869 | 0.688 | 0.181 | 0.0250 | 0.368 | 212 | 0.38 | 19.7 |
| 16 | 5e-5 | 1.050 | 0.906 | 0.144 | 0.0200 | 0.266 | 239 | 0.25 | 16.2 |
| 17 | 5e-5 | 0.856 | 0.688 | 0.169 | 0.0251 | 0.270 | 277 | 0.38 | 19.9 |
| 18 | 5e-5 | 0.900 | 0.719 | 0.181 | 0.0251 | 0.299 | 256 | 0.38 | 19.7 |
| 19 | 5e-5 | 1.006 | 0.844 | 0.162 | 0.0237 | 0.273 | 249 | 0.38 | 17.3 |
| 20 | 5e-5 | 1.163 | 0.969 | 0.194 | 0.0311 | 0.235 | 226 | 0.75 | 14.7 |

Clip ratios (low, high and region) were **0.0 at every step**; §9 explains why. Grad norm stayed between 0.05 and 0.13. There were no NaNs, loss spikes or OOMs.

## 5. GPU resource consumption

nvidia-smi was sampled every 5 s and cut to each phase's time window (`results/gpu_resource_summary.txt`, `logs/gpu_p*.csv`). Torch peak is `torch.cuda.max_memory_allocated`.

| Phase | Wall | nvidia-smi mem max | Torch peak | GPU util mean | Power mean / max | Temp max |
|---|---|---|---|---|---|---|
| P2 baseline eval (300) | 74 s | 4.9 GB | 3.6 GB | 51 % | 239 / 282 W | 58 °C |
| P3 smoke (2 steps, plus a 16-problem eval) | 41 s train + 8 s eval | 9.3 GB | 8.1 GB | 63 % | 254 / 328 W | 65 °C |
| P4 GRPO, 20 steps | 382 s (19.1 s/step avg) | 10.4 GB | 8.2 GB | 80 % | 324 / 344 W | 77 °C |
| P5 post-train eval (300) | 68 s | 4.7 GB | 3.6 GB | 55 % | 263 / 305 W | 74 °C |

Total GPU time for the experiment was about 11 minutes, inside an 11-minute vLLM downtime window. Training used less than half the card.

## 6. Checkpoints and reload verification

**Layout** (on gpu-node-2 `~/grpo-gsm8k/results/`; weights are not in Git, see `results/ARTIFACTS.md` for SHA-256 checksums):
- `grpo_20step/checkpoint-{5,10,15,20}/`, 223 MB each. Contains LoRA weights (70 MB fp32), AdamW moment buffers (about 2 × 70 MB), and scheduler and RNG state. Enough to resume training.
- `grpo_20step/final_adapter/`, 82 MB. LoRA weights, adapter config and tokenizer. Enough for inference.
- `checkpoint-20` and `final_adapter` are bit-identical (same SHA-256 `08424df4…`). The local and remote copies of the final adapter have the same hash.

**Independent reload check** (`scripts/verify_adapter.py` → `results/adapter_reload_check.json`). It ran in a fresh process on CPU (`CUDA_VISIBLE_DEVICES=""`) using only transformers and peft, none of the training code.

| Check | Result |
|---|---|
| `adapter_config.json` matches training config (r, α, targets, base model) | ✅ |
| All 392 saved LoRA tensors present in the loaded model | ✅ 392/392 |
| `lora_B` matrices non-zero (PEFT initialises them to 0, so non-zero means trained) | ✅ 196/196 |
| Adapter changes the model (max abs next-token logit Δ vs base) | ✅ 7.625 |
| Greedy answers on test problems 1–3 match the P5 GPU eval | ✅ 3/3 (18, 3, 70000) |
| **Overall** | **PASS** |

Generated text was not byte-identical to the GPU run. bf16 numerics differ between CPU and GPU, so this is expected; the extracted answers matched.

## 7. Deviations from the original specification

| # | Deviation | Rationale | Effect on results |
|---|---|---|---|
| D1 | **Added a format reward.** Besides the correctness reward, completions got +0.2 when the last line is `#### <number>`. The two rewards were summed with equal weights. | The base model almost never follows the `#### N` format (7 %), so a shaping term was added to make answer extraction reliable. | Largest single effect. The 78-point format gain and part of the accuracy gain come from it (§3). The rewards cannot be separated, because there is no correctness-only run. |
| D2 | **Evaluation dataset selection: the first 300 problems of the GSM8K `test` split**, not the full 1,319-problem set. The subset was deterministic (`select(range(300))`), not random. Base and GRPO used the same subset, decoding settings and prompt. | Kept the shared vLLM endpoint's downtime short (about 70 s per eval). | Standard error about ±2.6 pp per figure. The first-N selection is not a random sample, so the numbers may not transfer to the full test set. There is no overlap with training data (train vs test split). |
| D3 | **Lenient answer scoring** (last `####`, then `\boxed{}`, then the last number). | Gives the base model credit for answers in its preferred `\boxed{}` style. | Inflates the base number relative to strict scoring (68.7 % vs 4.7 %), and leaves room for extraction artifacts (§3.2). Both metrics are reported. |
| D4 | **Phase plan reconstructed.** The original P0–P5 text was not available during execution. Phases ran as: P0 preflight and environment → P1 data, rewards and unit tests → P2 baseline eval → P3 smoke → P4 20-step train → P5 eval, report and vLLM restore. | — | Procedural only. |
| D5 | **Hyperparameters chosen during execution**: LR 5e-5, β 0.04, LoRA r 16 / α 32, `dapo` loss, 2-step warmup, 8 prompts per step. | Standard small-scale LoRA-GRPO defaults. No tuning runs were done. | — |
| D6 | **Hub access enabled.** The first baseline attempt under `HF_HUB_OFFLINE=1` failed on a missing `kernels-community/rotary` kernel. All reported runs used Hub access; model weights came from the existing local cache. | — | None on results. |

## 8. Limitations
- One seed, 20 steps and 160 training prompts. No variance estimate across runs.
- Evaluated on 300 of 1,319 test problems (D2), with greedy decoding only. No pass@k and no sampling-based eval.
- No correctness-only ablation, so the effects of the format and correctness rewards cannot be separated (D1).
- Outcome-only reward; the reasoning steps are never verified (§3.4).
- The "gold present in output" attribution is a string-match heuristic.
- Possible GSM8K exposure in Qwen2.5 pre-training is not controlled.
- The P3 smoke run's 2 steps fell within LR warmup (the logged LR was 0 at step 1), so it validated the pipeline, not learning.
- The rollout-generation share of step time was not profiled separately from the backward pass.
- The GPU monitor CSVs overlap across phases (see §10, lesson 9). The per-phase statistics were recomputed by time window, so samples from before the fix are only approximately attributed.

## 9. How the GRPO training loop works in this project

One optimizer step of `GRPOTrainer` with this configuration:

1. **Sample prompts.** 8 GSM8K training questions are rendered with the system prompt through Qwen's chat template.
2. **Rollout generation.** The current policy (base model with LoRA enabled) generates **G = 4** completions per prompt with `model.generate`, at temperature 1.0 and up to 512 new tokens. That is 32 completions per step. Generation is plain Hugging Face, not vLLM-backed.
3. **Reward computation.** Each completion is decoded and scored by both reward functions (`src/gsm8k_utils.py`). The gold answer travels with the prompt as a dataset column (`gold`), which TRL passes to the reward functions as a keyword argument. Total reward = correctness + format, in the range 0 to 1.2.
4. **Group-relative advantage.** Within each group of 4 completions for the same prompt, A_i = (r_i − mean(r)) / (std(r) + 1e-4). There is no value network: the group mean is the baseline. If all 4 completions score the same, the advantages are 0 and that prompt contributes no policy gradient. The logged `frac_reward_zero_std` tracks this.
5. **Reference log-probs.** With β > 0, TRL computes per-token log-probs under the reference policy by temporarily disabling the LoRA adapter, so there is no second 1.5B copy in memory.
6. **Loss.** A clipped policy-gradient surrogate with the PPO ratio, ε = 0.2, plus β·KL(π‖π_ref) per token. Loss type `dapo` averages over all completion tokens in the batch rather than per sequence, so long answers are not down-weighted.
7. **Update.** The 32 completions are processed as 4 micro-batches of 8 with gradient checkpointing. Gradients reach only the LoRA parameters. AdamW steps once per GRPO step.
8. **Bookkeeping.** Metrics are logged every step; the custom callback adds GPU memory and wall time. Rollout samples go to `completions/*.parquet`. A checkpoint is saved every 5 steps, and the final adapter at the end.

Because `num_iterations` = 1, each batch of rollouts is used for exactly one gradient step. The policy that generated the samples is therefore the policy being updated, so the importance ratio is exactly 1 and **PPO clipping never triggers** (clip ratio = 0 at all 20 steps). In this configuration GRPO reduces to REINFORCE with a per-prompt group-mean baseline, plus a KL penalty.

## 10. Practical lessons learned

1. **Zero-variance groups waste most of the compute when the base model is already good.** At about 69 % base accuracy with G = 4, many groups were all-correct; at step 20, 75 % of groups gave no gradient signal. Remedies: larger G (8 fits easily in memory), filtering out prompts the model always or never solves (dynamic sampling), or harder data.
2. **The model learns whatever reward is cheapest to earn.** The +0.2 format bonus was learned steadily within 20 steps, while correctness on training batches stayed noisy. Every shaping term changes what "improvement" means, so run a correctness-only ablation before crediting gains to reasoning.
3. **The evaluation parser is part of the result.** Lenient and strict scoring give 68.7 % vs 4.7 % for the same base model. Report both, and inspect the problems whose result changes before interpreting a delta (`results/gain_attribution.txt`).
4. **Clipping is inactive with `num_iterations=1`.** A clip ratio stuck at 0 is expected, not a bug. To exercise the PPO-style trust region, reuse each rollout batch for more than one update.
5. **KL and entropy show policy drift early.** KL went from 0.0002 to 0.031 and entropy from 0.46 to 0.24 in 20 steps at LR 5e-5. In longer runs, watch for falling entropy and rising KL as early signs of mode collapse.
6. **LoRA plus a PEFT reference keeps memory small.** Peak 8.2 GB allocated for a 1.5B policy, reference, 32×512-token rollouts and the backward pass. Memory was not the bottleneck; rollout generation dominated a step of about 19 s.
7. **Checkpoints are about 3× the adapter size.** A 70 MB LoRA becomes a 223 MB checkpoint because of the AdamW moments. Keep `checkpoint-*` only to resume training; ship `final_adapter/`. Verify reloads in a fresh process before deleting anything.
8. **Smoke tests must account for warmup.** With 2 warmup steps, a 2-step smoke run never trains at the full LR. That is fine for testing the plumbing, but it says nothing about learning dynamics.
9. **Operational gotchas:**
   - `HF_HUB_OFFLINE=1` breaks first-run kernel downloads in recent transformers.
   - Killing a bash wrapper does not kill its `nvidia-smi -l` child. The monitor now uses `exec`.
   - Before taking over a shared GPU, verify that the endpoint is idle (request metrics and active connections) and record the exact launch command and environment for restore.

## 11. Infrastructure operations log (gpu-node-2)

| Time | Event |
|---|---|
| 19:10 | Dependency gate. vLLM (Qwen2.5-7B-Instruct, :8000, up since Dec 8) had served 0 completions; 0 running and 0 waiting requests; no client connections; no tmux, cron, systemd or docker. gpu-node-1 had no connections to it. server-node-1 was unreachable over SSH, but zero traffic ruled out active dependence. |
| 19:12 | State recorded: `docs/vllm_gpu-node-2_snapshot.txt` and `docs/vllm_restore_procedure.md`. |
| 19:17 | SIGTERM to the API server. Clean shutdown in 2 s. Log archived to `~/vllm.log.pre-grpo-20261219`. GPU at 15 MiB. |
| 19:17–19:27 | P2–P5 ran in the isolated `grpo` conda env. Drivers, system packages and existing envs were not modified. |
| 19:28 | GPU at 15 MiB with no compute processes. vLLM relaunched with the identical command and env. `/health` returned 200 after 35 s. |
| 19:30 | Restore verified: `/health` 200 locally and over the LAN. `/v1/models` shows Qwen2.5-7B-Instruct with max_model_len 4096. A test completion of 17×23 returned "391". GPU memory 20,195 MiB (originally 20,193). |
| — | gpu-node-1 had only read-only inspection; its vLLM uptime continued uninterrupted. No AWS resources were used. |
| Later | Adapter reload check ran on gpu-node-2's **CPU** while vLLM was serving; vLLM health remained 200. |

## 12. File index
| Path | Content |
|---|---|
| `results/eval_baseline.json`, `results/eval_grpo_20step.json` | Per-problem outputs and summary for the 300-problem eval |
| `results/eval_smoke.json` | 16-problem reload eval of the smoke adapter |
| `results/grpo_20step/{metrics.jsonl,train_summary.json,completions/}` | Training metrics, run summary, sampled rollouts |
| `results/smoke/…` | Same for the 2-step smoke run |
| `results/train_metrics_table.csv` | Flattened per-step metrics |
| `results/gain_attribution.txt` | Breakdown of fixed and broken problems (§3) |
| `results/gpu_resource_summary.txt` | Per-phase GPU statistics (§5) |
| `results/adapter_reload_check.json` | Reload verification (§6) |
| `results/ARTIFACTS.md` | Weight and checkpoint locations, sizes, SHA-256 |
| `logs/` | Env setup, unit tests, vLLM stop, all run logs, GPU CSVs, reload-check stderr |
| `docs/` | vLLM snapshot and restore procedure |
