# gpu-node-2 vLLM — recorded state & restore procedure

Captured 2026-12-19 before the GRPO experiment. Raw capture: `vllm_gpu-node-2_snapshot.txt`.

## Original state
| Item | Value |
|---|---|
| Host | gpu-node-2 (192.168.86.176), user `tb`, 1× RTX 3090 24 GB, driver 595.112.07 / CUDA 13.2 |
| Conda env | `vllm` (vllm 0.34.0, torch 2.14.0+cu130, transformers 5.22.2) |
| Model | `Qwen/Qwen2.5-7B-Instruct`, snapshot `a09a35458c702b33eeacc393d103063234e8bc28` (local HF cache) |
| Args | `--host 0.0.0.0 --port 8000 --dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.85` |
| Env | `CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1`, cwd `~` |
| Log | `~/vllm.log` (overwritten on restart, so it is archived first) |
| PIDs (pre-stop) | launcher bash 14105 → API server 14112 → EngineCore 14192 (+ resource_tracker 14191) |
| GPU use | ~20.2 GB |
| Management | plain nohup background process; no systemd/docker/tmux/cron |

## Pre-stop dependency check (gate 1)
- `vllm:request_success_total` = 0 for every finish reason since Dec 8 startup; running = waiting = 0.
- Last log write Dec 13 (only `/v1/models` and `/tokenize` probes from 10.10.10.10).
- No established TCP connections to :8000. gpu-node-1 has no connections to it.
- server-node-1 was unreachable over SSH (timeout), so it could not be inspected directly. Zero traffic rules out active dependence.

## Restore (exact original launcher)
```bash
ssh gpu-node-2
cp ~/vllm.log ~/vllm.log.pre-grpo-$(date +%Y%m%d)   # done at stop time
bash -c 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate vllm && cd ~ && nohup env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8000 --dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.85 > ~/vllm.log 2>&1 < /dev/null &'
```
Health check: `curl -s localhost:8000/health` → 200; `curl -s localhost:8000/v1/models` lists `Qwen/Qwen2.5-7B-Instruct`; a short `/v1/chat/completions` request returns text.

## Stop (graceful)
`kill -TERM 14112` (API server; it shuts down EngineCore), wait ≤60 s, then confirm with `nvidia-smi --query-compute-apps`.
