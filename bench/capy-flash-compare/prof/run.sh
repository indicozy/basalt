#!/bin/bash
# Nsight Systems profile of one decode round pair (chat conv + prose, 600 tokens) per engine.
# capy-flash tp2 (port 8090) and basalt split (port 8080). Whole run under the gpu lock.
PD=/mnt/ai_models/llm-bench/evals/capy-compare/prof
T=/mnt/ai_models/llm-bench/evals/capy-compare/t1
CAPY=/mnt/ai_models/llm-bench/engines/capy-flash
ART=/mnt/ai_models/llm-bench/models/capy-flash/Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
BROOT=/mnt/ai_models/llm-bench/src/basalt
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python
BP=/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt
LOCK=/mnt/ai_models/llm-bench/evals/gpu.lock
if [ -z "$PROF_LOCKED" ]; then exec env PROF_LOCKED=1 flock $LOCK bash "$0" "$@"; fi
rm -f $PD/run.done
log(){ echo "$(date +%T) $*" | tee -a $PD/run.log; }
waitmode(){ for i in $(seq 1 360); do [ "$(ai-resources mode)" = away ] && return 0; sleep 10; done; return 1; }
waitmem(){ for i in $(seq 1 360); do a=$(free -g | awk '/^Mem:/{print $7}'); [ "$a" -ge 18 ] && return 0; sleep 10; done; return 1; }
freegpu(){ for k in 1 2 3; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
  [ "$u" -lt 1500 ] && return 0
  log "VRAM in use ($u MiB): ComfyUI free"
  curl -s -m 5 -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null; sleep 5; done; return 1; }
# profile ENGINE DELAY_S SERVER_CMD... : nsys wraps the server; client drives the window; SIGINT ends capture
profile(){ local eng=$1 delay=$2; shift 2
  waitmode || { log "mode not away, abort $eng"; return 1; }
  waitmem || { log "mem wait timeout $eng"; return 1; }
  freegpu || { log "VRAM not free $eng"; return 1; }
  local port=8090; local GT=graph; [ $eng = basalt ] && { port=8080; GT=node; }
  rm -f $PD/$eng.round.log
  local t_launch=$(date +%s.%N)
  local start=$(python3 -I -c "print($t_launch + $delay + 3)")
  log "PROFILE $eng delay=$delay port=$port"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) NINFER_QWEN4_ROUND_LOG=$PD/$eng.round.log $(ai-resources prefix) \
    nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=$GT --sample=none --cpuctxsw=none \
      -o $PD/$eng --force-overwrite true --delay $delay --duration 150 "$@" > $PD/$eng.server.log 2>&1 &
  local npid=$!
  python3 -I $PD/client.py $eng $port $start $PD/$eng.round.log $PD/$eng.client.json > $PD/$eng.client.log 2>&1
  log "CLIENT $eng rc=$?"
  kill -INT $npid 2>/dev/null
  for i in $(seq 1 60); do kill -0 $npid 2>/dev/null || break; sleep 2; done
  kill -0 $npid 2>/dev/null && log "nsys still running $eng after SIGINT"
  if [ $eng = capy ]; then pkill -f 'Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b'; else pkill -f 'jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt'; fi 2>/dev/null; sleep 3
  log "DONE capture $eng"; }

log "=== PROFILE start"
cd $CAPY && profile capy 200 build/apps/ninfer-serve $ART --profile 35b-a3b --tp 2 --devices 0,1 --host 127.0.0.1 --port 8090 --model-id qwen4-35b-a3b
cd $BROOT && profile basalt 60 bin/basalt serve $BP --python $PY --gpu 0,1 --gpu-mode split --kv int8 --max-context 140000
cd $PD
for eng in capy basalt; do
  [ -f $PD/$eng.nsys-rep ] || { log "no report $eng"; continue; }
  for rep in cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_api_sum cuda_gpu_trace; do
    nsys stats --report $rep --format csv -o $PD/$eng --force-export=true $PD/$eng.nsys-rep > $PD/$eng.stats.$rep.log 2>&1
  done
  python3 -I $PD/summarize.py $eng > $PD/summary-$eng.txt 2>&1
  log "SUMMARY $eng rc=$?"
done
log "=== PROFILE end"
echo 0 > $PD/run.done
