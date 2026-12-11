#!/bin/bash
# t2 measurement pack M0 (see research/basalt-capy-inherit-plan-fable.md section 4).
# Callers hold gpu.lock (all.sh). usage: run.sh capy | basalt-split | basalt-peer | ladder | repeat | ladder2-smoke | ladder2
T=/mnt/ai_models/llm-bench/evals/capy-compare/t2
L=$T/logs
CAPY=/mnt/ai_models/llm-bench/engines/capy-flash
ART=/mnt/ai_models/llm-bench/models/capy-flash/Qwen4-35B-A3B-NVFP4-capy-flash/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
BROOT=/mnt/ai_models/llm-bench/src/basalt
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python
P=/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt
H=$T/h2h.py
C=$T/client.py
mkdir -p $L
log(){ echo "$(date +%T) $*" | tee -a $L/run.log; }
waitmode(){ for i in $(seq 1 360); do [ "$(ai-resources mode)" = away ] && return 0; sleep 10; done; return 1; }
waitmem(){ for i in $(seq 1 360); do a=$(free -g | awk '/^Mem:/{print $7}'); [ "$a" -ge 18 ] && return 0; sleep 10; done; return 1; }
freegpu(){ for k in 1 2 3; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
  [ "$u" -lt 1500 ] && return 0   # ~690 MiB is the idle desktop baseline
  log "VRAM in use ($u MiB): ComfyUI free"
  curl -s -m 5 -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null; sleep 5; done; return 1; }
# stop_pg PID PORT: stop the serve process group we started (setsid), then check the port is free
stop_pg(){ local pid=$1 port=$2
  kill -TERM -- -$pid 2>/dev/null
  for i in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 2; done
  kill -KILL -- -$pid 2>/dev/null; sleep 3
  curl -s -m 2 localhost:$port/v1/models >/dev/null && log "WARN port $port still answers after stop"; }
# wait_ready NAME PORT PID : weights loaded and /v1/models answers; 0 ok, 1 died/timeout
wait_ready(){ local name=$1 port=$2 pid=$3
  for i in $(seq 1 420); do
    if curl -sf -m 3 localhost:$port/v1/models >/dev/null; then log "READY $name"; return 0; fi
    kill -0 $pid 2>/dev/null || { log "DIED $name (see $L/$name.server.log tail)"; return 1; }; sleep 5; done
  log "TIMEOUT $name"; return 1; }
pre(){ waitmode || { log "mode not away, abort"; return 1; }; curl -s -m 5 -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null; waitmem || { log "mem wait timeout"; return 1; }; freegpu || { log "VRAM not free"; return 1; }; }
# run_capy LABEL SPEC|bench ENV... : capy-flash tp2 on 8090, client, stop
run_capy(){ local label=$1 spec=$2; shift 2; local envs=("$@")
  pre || return 1
  cd $CAPY; log "SERVE $label envs=[${envs[*]}]"
  setsid env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) "${envs[@]}" $(ai-resources prefix) \
    build/apps/ninfer-serve $ART --profile 35b-a3b --tp 2 --devices 0,1 --host 127.0.0.1 --port 8090 --model-id qwen4-35b-a3b \
    > $L/$label.server.log 2>&1 &
  local pid=$!; local rc=1
  if wait_ready $label 8090 $pid; then
    if [ "$spec" = bench ]; then python3 $H $label 8090 bench $T > $L/$label.client.log 2>&1
    else python3 $C $label 8090 $T/$spec $T/$label.jsonl > $L/$label.client.log 2>&1; fi
    rc=$?; log "CLIENT $label rc=$rc"
  fi
  stop_pg $pid 8090; log "STOPPED $label"; cd $T; return $rc; }
# run_basalt LABEL SPEC|bench FLAGS : basalt serve on 8080, client, stop; rc 0 if served
run_basalt(){ local label=$1 spec=$2 flags=$3
  pre || return 1
  cd $BROOT; log "SERVE $label ($flags)"
  setsid env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) $(ai-resources prefix) \
    bin/basalt serve $P --python $PY $flags > $L/$label.server.log 2>&1 &
  local pid=$!; local rc=1
  if wait_ready $label 8080 $pid; then
    if [ "$spec" = bench ]; then python3 $H $label 8080 bench $T > $L/$label.client.log 2>&1
    else python3 $C $label 8080 $T/$spec $T/$label.jsonl > $L/$label.client.log 2>&1; fi
    rc=$?; log "CLIENT $label rc=$rc"
  fi
  stop_pg $pid 8080; log "STOPPED $label"; cd $T; return $rc; }
# bench_basalt LABEL ENGINE_ARGS : basalt-bench conv,struct,prose seed 1 (runs its own engine)
bench_basalt(){ local label=$1; shift
  pre || return 1
  cd $BROOT; log "BENCH $label ($*)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) $(ai-resources prefix) \
    bin/basalt-bench --model $P -t conv,struct,prose --seed 1 --logs $L/$label.bench -- "$@" > $T/$label.txt 2>&1
  local rc=$?; log "BENCH $label rc=$rc"; cd $T; return $rc; }
BSPLIT="--gpu 0,1 --gpu-mode split --kv int8 --max-context 140000"
BONE="--gpu 0 --kv int8 --max-context 140000"

case "$1" in
capy)
  # M0.1: (a) no drafts, (b)-(d) extent caps 1,2,3, (e) default + round log only, (f) default first pass + cached prefix
  run_capy M01-a spec_m01.json NINFER_QWEN4_MTP_NO_DRAFTS=1
  run_capy M01-b spec_m01.json NINFER_QWEN4_MTP_EXTENT_CAP=1
  run_capy M01-c spec_m01.json NINFER_QWEN4_MTP_EXTENT_CAP=2
  run_capy M01-d spec_m01.json NINFER_QWEN4_MTP_EXTENT_CAP=3
  run_capy M01-e spec_m01.json NINFER_QWEN4_ROUND_LOG=$L/M01-e.round.log
  run_capy M01-f spec_f.json ;;
basalt-split)
  # M0.2: split with decode timing (no --profile), spec 0 / 4, and the same with --reproducible; (f) set each
  run_basalt M02-dt spec_f.json "$BSPLIT --decode-timing"
  run_basalt M02-dt-s0 spec_f.json "$BSPLIT --decode-timing --spec 0"
  run_basalt M02-dt-s4 spec_f.json "$BSPLIT --decode-timing --spec 4"
  run_basalt M02-rp spec_f.json "$BSPLIT --decode-timing --reproducible"
  run_basalt M02-rp-s0 spec_f.json "$BSPLIT --decode-timing --reproducible --spec 0"
  run_basalt M02-rp-s4 spec_f.json "$BSPLIT --decode-timing --reproducible --spec 4"
  for n in 0 4 8; do bench_basalt M02-bench-s$n --gpu 0,1 --gpu-mode split --kv int8 --spec $n; done ;;
basalt-peer)
  # M0.3: peer mode, without and with --gpu-share 1,1; chat/JSON/prose/16K/128K as T1 (h2h bench mode)
  run_basalt M03-peer bench "--gpu 0,1 --gpu-mode peer --kv int8 --max-context 140000"
  run_basalt M03-peer-share bench "--gpu 0,1 --gpu-mode peer --kv int8 --max-context 140000 --gpu-share 1,1" ;;
ladder)
  # M0.4: short-read ladder on capy, basalt split, basalt one card (fallback 98304 as T1)
  run_capy L-capy spec_ladder.json
  run_basalt L-split spec_ladder.json "$BSPLIT"
  if ! run_basalt L-one spec_ladder.json "$BONE"; then
    log "L-one fallback to 98304"; rm -f $T/L-one.jsonl
    run_basalt L-one spec_ladder.json "--gpu 0 --kv int8 --max-context 98304"
  fi ;;
repeat)
  # M0.5: basalt split, identical prompts; (a) default, (b) --reproducible, (c) --spec 0, (d) 3+3 fresh serves
  EXP="--exp concur9_logit_hash=1"
  run_basalt R-a spec_rep_a.json "$BSPLIT $EXP"
  run_basalt R-b spec_rep_a.json "$BSPLIT $EXP --reproducible"
  run_basalt R-c spec_rep_a.json "$BSPLIT $EXP --spec 0"
  for k in 1 2 3; do
    run_basalt R-d-chat-$k spec_d_chat.json "$BSPLIT $EXP"
    run_basalt R-d-prose-$k spec_d_prose.json "$BSPLIT $EXP"
  done ;;
ladder2-smoke)
  # M0.4b smoke: prefix keep + n128/n512 (explicit cache hint) + n32 (default control), capy then basalt split
  run_capy S2-capy spec_ladder2_smoke.json
  run_basalt S2-split spec_ladder2_smoke.json "$BSPLIT" ;;
ladder2)
  # M0.4b: keep prefix + 24 rungs (8 sizes x 3 reps) as cached follow-up reads; L-* files kept
  run_capy L2-capy spec_ladder2.json
  run_basalt L2-split spec_ladder2.json "$BSPLIT"
  if ! run_basalt L2-one spec_ladder2.json "$BONE"; then
    log "L2-one fallback to 98304"; rm -f $T/L2-one.jsonl
    run_basalt L2-one spec_ladder2.json "--gpu 0 --kv int8 --max-context 98304"
  fi ;;
*) echo "usage: run.sh capy|basalt-split|basalt-peer|ladder|repeat"; exit 2 ;;
esac
