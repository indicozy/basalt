#!/bin/bash
# Eager (--no-cuda-graph) Nsight capture of capy-flash tp2, same client window as run.sh. Output prefix capyeager.*
PD=/mnt/ai_models/llm-bench/evals/capy-compare/prof
CAPY=/mnt/ai_models/llm-bench/engines/capy-flash
ART=/mnt/ai_models/llm-bench/models/capy-flash/Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
LOCK=/mnt/ai_models/llm-bench/evals/gpu.lock
if [ -z "$PROF_LOCKED" ]; then exec env PROF_LOCKED=1 flock $LOCK bash "$0" "$@"; fi
rm -f $PD/run-eager.done
log(){ echo "$(date +%T) $*" | tee -a $PD/run-eager.log; }
waitmode(){ for i in $(seq 1 360); do [ "$(ai-resources mode)" = away ] && return 0; sleep 10; done; return 1; }
waitmem(){ for i in $(seq 1 360); do a=$(free -g | awk '/^Mem:/{print $7}'); [ "$a" -ge 18 ] && return 0; sleep 10; done; return 1; }
freegpu(){ for k in 1 2 3; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
  [ "$u" -lt 1500 ] && return 0
  log "VRAM in use ($u MiB): ComfyUI free"
  curl -s -m 5 -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null; sleep 5; done; return 1; }
log "=== EAGER PROFILE start"
waitmode || { log "mode not away, abort"; echo 1 > $PD/run-eager.done; exit 1; }
waitmem || { log "mem wait timeout"; echo 1 > $PD/run-eager.done; exit 1; }
freegpu || { log "VRAM not free"; echo 1 > $PD/run-eager.done; exit 1; }
delay=200; port=8090; eng=capyeager
rm -f $PD/$eng.round.log
t_launch=$(date +%s.%N)
start=$(python3 -I -c "print($t_launch + $delay + 3)")
log "PROFILE $eng delay=$delay port=$port"
cd $CAPY && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) NINFER_QWEN4_ROUND_LOG=$PD/$eng.round.log $(ai-resources prefix) \
  nsys profile -t cuda,nvtx,osrt --sample=none --cpuctxsw=none \
    -o $PD/$eng --force-overwrite true --delay $delay --duration 150 \
    build/apps/ninfer-serve $ART --profile 35b-a3b --tp 2 --devices 0,1 --host 127.0.0.1 --port 8090 --model-id qwen4-35b-a3b --no-cuda-graph > $PD/$eng.server.log 2>&1 &
npid=$!
python3 -I $PD/client.py $eng $port $start $PD/$eng.round.log $PD/$eng.client.json > $PD/$eng.client.log 2>&1
log "CLIENT $eng rc=$?"
kill -INT $npid 2>/dev/null
for i in $(seq 1 60); do kill -0 $npid 2>/dev/null || break; sleep 2; done
kill -0 $npid 2>/dev/null && log "nsys still running after SIGINT"
pkill -f 'Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b' 2>/dev/null; sleep 3
log "DONE capture $eng"
cd $PD
for rep in cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_api_sum cuda_gpu_trace; do
  nsys stats --report $rep --format csv -o $PD/$eng --force-export=true $PD/$eng.nsys-rep > $PD/$eng.stats.$rep.log 2>&1
done
python3 -I $PD/summarize.py $eng > $PD/summary-$eng.txt 2>&1
log "SUMMARY $eng rc=$?"
log "=== EAGER PROFILE end"
echo 0 > $PD/run-eager.done
