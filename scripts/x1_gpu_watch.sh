#!/usr/bin/env bash
# GPU watcher of the X1 queue: one line every INTERVAL seconds (default 300) with utilisation, memory, temperature, power, whether a GPU stage is active, load and free RAM.
#   bash scripts/x1_gpu_watch.sh artifacts/x1 300 &      -> appends to artifacts/x1/gpu_util_queue.log
D=${1:-artifacts/x1}; INT=${2:-300}
mkdir -p "$D"
while true; do
  q=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  IFS=, read -r u m t p <<< "${q:-,,,}"
  echo "$(date +%F_%T) util=${u:-na} mem=${m:-na} temp=${t:-na} power=${p:-na} active=$([[ -f $D/gpu_stage_active ]] && echo 1 || echo 0) loadavg=$(cut -d' ' -f1 /proc/loadavg) mem_avail_gb=$(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo)" >> "$D/gpu_util_queue.log"
  sleep "$INT"
done
