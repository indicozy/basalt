#!/bin/bash
# T1 head-to-head: capy-flash vs basalt on Qwen4-35B-A3B, 2x RTX 5060 Ti. Whole run under ONE gpu.lock.
T=/mnt/ai_models/llm-bench/evals/capy-compare/t1
L=$T/logs
CAPY=/mnt/ai_models/llm-bench/engines/capy-flash
ART=/mnt/ai_models/llm-bench/models/capy-flash/Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
BROOT=/mnt/ai_models/llm-bench/src/basalt
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python
P=/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt
H=$T/h2h.py
LOCK=/mnt/ai_models/llm-bench/evals/gpu.lock
if [ -z "$T1_LOCKED" ]; then exec env T1_LOCKED=1 flock $LOCK bash "$0" "$@"; fi
mkdir -p $L $L/B-dbg
log(){ echo "$(date +%T) $*" | tee -a $L/run.log; }
waitmode(){ for i in $(seq 1 360); do [ "$(ai-resources mode)" = away ] && return 0; sleep 10; done; return 1; }
waitmem(){ for i in $(seq 1 360); do a=$(free -g | awk '/^Mem:/{print $7}'); [ "$a" -ge 18 ] && return 0; sleep 10; done; return 1; }
freegpu(){ for k in 1 2 3; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
  [ "$u" -lt 1500 ] && return 0   # ~690 MiB is the idle desktop baseline
  log "VRAM in use ($u MiB): ComfyUI free"
  curl -s -m 5 -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null; sleep 5; done; return 1; }
stop_capy(){ pkill -f 'Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b' 2>/dev/null; for i in $(seq 1 60); do curl -s -m 2 localhost:8090/v1/models >/dev/null || pgrep -f 'Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b' >/dev/null || break; sleep 2; done; sleep 3; }
stop_basalt(){ pkill -f 'jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt' 2>/dev/null; for i in $(seq 1 60); do pgrep -f 'jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt' >/dev/null || break; sleep 2; done; sleep 3; }
# wait_ready NAME PORT PID : weights loaded and /v1/models answers; 0 ok, 1 died/timeout
wait_ready(){ local name=$1 port=$2 pid=$3
  for i in $(seq 1 420); do
    if curl -sf -m 3 localhost:$port/v1/models >/dev/null; then log "READY $name"; return 0; fi
    kill -0 $pid 2>/dev/null || { log "DIED $name"; return 1; }; sleep 5; done
  log "TIMEOUT $name"; return 1; }
# run_capy LABEL MODE : serve capy (env + extra flags from EXTRA_FLAGS), run h2h, stop
run_capy(){ local label=$1 mode=$2
  waitmode || { log "mode not away, abort"; return 1; }
  waitmem || { log "mem wait timeout"; return 1; }
  freegpu || { log "VRAM not free"; return 1; }
  cd $CAPY
  log "SERVE $label"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) $(ai-resources prefix) \
    build/apps/ninfer-serve $ART --profile 35b-a3b --tp 2 --devices 0,1 --host 127.0.0.1 --port 8090 --model-id qwen4-35b-a3b $EXTRA_FLAGS \
    > $L/$label.server.log 2>&1 &
  local pid=$!
  if wait_ready $label 8090 $pid; then
    python3 $H $label 8090 $mode $T > $L/$label.client.log 2>&1
    log "CLIENT $label rc=$?"
  fi
  stop_capy; log "STOPPED $label"; cd $T; }
# run_basalt LABEL MODE FLAGS : serve basalt, run h2h, stop
run_basalt(){ local label=$1 mode=$2 flags=$3
  waitmode || { log "mode not away, abort"; return 1; }
  waitmem || { log "mem wait timeout"; return 1; }
  freegpu || { log "VRAM not free"; return 1; }
  cd $BROOT
  log "SERVE $label ($flags)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) $(ai-resources prefix) \
    bin/basalt serve $P --python $PY $flags > $L/$label.server.log 2>&1 &
  local pid=$!
  local ok=1
  for i in $(seq 1 420); do
    if curl -sf -m 3 localhost:8080/v1/models >/dev/null; then ok=0; break; fi
    kill -0 $pid 2>/dev/null || break; sleep 5; done
  if [ $ok = 0 ]; then log "READY $label"; python3 $H $label 8080 $mode $T > $L/$label.client.log 2>&1; log "CLIENT $label rc=$?"
  else log "FAILED $label"; fi
  stop_basalt; log "STOPPED $label"; cd $T; return $ok; }

log "=== T1 start"
# A: capy-flash tp2, default MTP3
EXTRA_FLAGS="" run_capy A bench
# B: basalt split 2 GPUs
run_basalt B bench "--gpu 0,1 --gpu-mode split --kv int8 --max-context 140000"
# C: basalt one card (fallback to 98304 if 140000 does not load)
if ! run_basalt C bench "--gpu 0 --kv int8 --max-context 140000"; then
  log "C fallback to 98304"; rm -f $T/C.jsonl
  run_basalt C bench "--gpu 0 --kv int8 --max-context 98304"; echo "C max-context 98304 (140000 failed to load)" > $T/C_NOTE.txt
fi
# DEBUG pass (timings not used)
EXTRA_FLAGS="--log-level debug --request-log-jsonl $L/A-dbg.requests.jsonl --log-speculation-detail" \
  NINFER_QWEN4_ROUND_LOG=$L/A-dbg.round.log NINFER_QWEN4_MTP_CALIB=$L/A-dbg.mtp_calib.log run_capy A-dbg dbg
run_basalt B-dbg dbg "--gpu 0,1 --gpu-mode split --kv int8 --max-context 140000 --profile --stats --wait-stats --decode-timing --gap-warnings --draft-log $L/B-dbg/draft.log"
log "=== T1 end"
