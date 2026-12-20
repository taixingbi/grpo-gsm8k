# Large artifacts (not in Git)

Weights are excluded from Git by `.gitignore`. They are kept on **gpu-node-2** under `~/grpo-gsm8k/results/`.
A local, untracked copy of the two `final_adapter/` dirs also exists in this working tree.
Only `final_adapter/adapter_config.json` is tracked.

| Artifact | Size | adapter_model.safetensors SHA-256 |
|---|---|---|
| `grpo_20step/final_adapter/` (**the deliverable**) | 82 MB | `08424df4756ece2659425ecade048b8fcee0933378002aa26a82ac35aa383abd` |
| `grpo_20step/checkpoint-20/` (= final, bit-identical) | 223 MB | `08424df4756ece2659425ecade048b8fcee0933378002aa26a82ac35aa383abd` |
| `grpo_20step/checkpoint-15/` | 223 MB | `fcc347444608b9cede42107f696a59e892365d041b719c03d892573b06df0876` |
| `grpo_20step/checkpoint-10/` | 223 MB | `a7b0b7d66031476af4f126f0270eac5714433af7916135af8d22a7e61e3c3192` |
| `grpo_20step/checkpoint-5/` | 223 MB | `c243f7d6e9d8351eaaa3031e9c682aeed2219dafb6a97e294ba778c4fe7cd081` |
| `smoke/` (2-step pipeline test, incl. checkpoint-1/2) | 527 MB | final: `bfd582e08a746220b590e8dd766ce833c2f776d4989c528fe7d32f09e3d22fa0` |

`checkpoint-*` dirs also contain optimizer, scheduler and RNG state, so training could be resumed from them.
`final_adapter/` contains only the LoRA weights, config and tokenizer, which is all inference needs.

Fetch the deliverable:
```bash
rsync -az gpu-node-2:~/grpo-gsm8k/results/grpo_20step/final_adapter/ results/grpo_20step/final_adapter/
shasum -a 256 results/grpo_20step/final_adapter/adapter_model.safetensors   # must match the table
```
Reload check: `results/adapter_reload_check.json` (PASS, see REPORT.md §6).
