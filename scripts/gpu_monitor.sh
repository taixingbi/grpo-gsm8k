#!/usr/bin/env bash
# Usage: gpu_monitor.sh <out.csv> [interval_s]  — samples GPU 0 until killed.
out=$1; iv=${2:-5}
exec nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu \
  --format=csv,noheader,nounits -i 0 -l "$iv" > "$out"
