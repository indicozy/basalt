#!/bin/bash
# usage: runone.sh NAME MODEL -- ENGINE_ARGS...
# Preconditions per run: ai-resources mode = away; no "hf download" running; >= 18 GB available RAM.
S=/mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec
NAME=$1; MODEL=$2; shift 2
[ "$1" = "--" ] && shift
cd /mnt/ai_models/llm-bench/src/basalt || { echo 99 > "$S/$NAME.done"; exit 99; }
mkdir -p "$S/logs/$NAME"

if [ "$(ai-resources mode)" != "away" ]; then
  echo "mode not away, not run" > "$S/$NAME.txt"; echo 77 > "$S/$NAME.done"; exit 77
fi

waited=0
while true; do
  avail=$(free -g | awk '/Mem:/{print $7}')
  if pgrep -x hf >/dev/null 2>&1; then reason="hf download running"
  elif [ "$avail" -lt 18 ]; then reason="RAM avail ${avail} GB < 18"
  else break; fi
  waited=$((waited+30))
  if [ "$waited" -ge 5400 ]; then
    echo "gave up waiting: $reason" > "$S/$NAME.txt"; echo 75 > "$S/$NAME.done"; exit 75
  fi
  sleep 30
done

curl -s -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null 2>&1
echo "GPU0 used before: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) MiB  RAM avail: $(free -g | awk '/Mem:/{print $7}') GB  waited: ${waited}s" > "$S/$NAME.pre"

flock /mnt/ai_models/llm-bench/evals/gpu.lock env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) $(ai-resources prefix) bin/basalt-bench --model "$MODEL" -t conv,struct,prose --seed 1 --logs "$S/logs/$NAME" -- "$@" > "$S/$NAME.txt" 2>&1
echo $? > "$S/$NAME.done"
