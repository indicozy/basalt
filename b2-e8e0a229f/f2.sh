#!/bin/bash
# F2 driver (brief 8): short. Reuses the harness client (multichat_stagger.py) and its stop-by-PID rules.
# Usage (under flock gpu.lock): f2.sh probe ID RESERVE|- MAXCTX
#                              f2.sh client ID N DEPTH ROUNDS MAXTOK [extra serve flags...]
# Each step writes ID.done (rc). Serve start hard timeouts: weights 4 min, ready 2 min.
F=/mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/b2-e8e0a229f
RB=/mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/final-e29ee1f1a
MC=$RB/multichat_stagger.py
GAP=$F/mc_gap.py
PT=/mnt/ai_models/llm-bench/src/basalt-pr1636; MT=/mnt/ai_models/llm-bench/src/basalt-main-new
PBIN=$PT/bin/basalt; MBIN=$MT/bin/basalt
PACK=~/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt
PROF=$PT/data/profiles/qwen4exp-40x256.prof
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python
C4=~/ai-models/qwen4/run-dual/depth/corpus_4m.txt
PORT=8080; URL=http://127.0.0.1:$PORT
FLAGS="--gpu 0,1 --gpu-mode split --kv int8 --max-running 4 --expert-cache 4608"
log(){ echo "$(date '+%F %T') $*" | tee -a $F/f2.log; }
stop_serve(){ local p i
  for p in $SPID $BP; do [ -n "$p" ] && kill -INT $p 2>/dev/null; done
  for i in $(seq 1 120); do { [ -z "$SPID" ] || ! kill -0 $SPID 2>/dev/null; } && { [ -z "$BP" ] || ! kill -0 $BP 2>/dev/null; } && break; sleep 1; done
  for p in $SPID $BP; do [ -n "$p" ] && kill -0 $p 2>/dev/null && { log "STOP TIMEOUT pid $p: SIGTERM"; kill -TERM $p; sleep 10; }; done
  for p in $SPID $BP; do [ -n "$p" ] && kill -0 $p 2>/dev/null && { log "STILL RUNNING pid $p"; return 6; }; done
  wait $BP 2>/dev/null; return 0; }
serve(){ # serve ID BIN CWD EXTRA -> BP, SPID, ELOG, OFF
  local id=$1 bin=$2 cwd=$3 extra=$4 before p i
  stat -c '%s %n' $HOME/.cache/basalt/*/engine.log > $F/$id.elog-sizes 2>/dev/null
  cd $cwd || return 1
  before=" $(pgrep -f 'serve[.]server --engine-bin' | tr '\n' ' ') "
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) $(ai-resources prefix) $bin serve $PACK --python $PY $FLAGS --expert-profile $PROF --host 127.0.0.1 --port $PORT $extra > $F/$id.server.log 2>&1 &
  BP=$!; SPID=""
  for i in $(seq 1 48); do grep -qE "weights +loaded" $F/$id.server.log 2>/dev/null && break; kill -0 $BP 2>/dev/null || { log "SERVE $id died"; return 1; }; sleep 5; done
  grep -qE "weights +loaded" $F/$id.server.log || { log "SERVE $id: no weights in 4 min (HANG/timeout)"; return 1; }
  for p in $(pgrep -f "serve[.]server --engine-bin $bin"); do case "$before" in *" $p "*) ;; *) SPID=$p;; esac; done
  for i in $(seq 1 24); do curl -s -m 3 $URL/v1/models >/dev/null && break; sleep 5; done
  ELOG=$(grep -o 'engine log: .*' $F/$id.server.log | head -1 | sed 's/engine log: //')
  [ -n "$ELOG" ] && [ -f "$ELOG" ] || { log "NO ENGINE LOG for $id"; return 1; }
  OFF=$(awk -v f="$ELOG" '{n=$1; sub(/^[0-9]+ /,""); if ($0==f) print n}' $F/$id.elog-sizes 2>/dev/null | head -1); OFF=${OFF:-0}
  log "READY $id launcher=$BP server=$SPID elog=$ELOG"; return 0; }
slice(){ tail -c +$(( $2 + 1 )) "$1" | head -c $(( $3 - $2 )); }
markers(){ slice "$ELOG" $OFF $(stat -c %s "$ELOG") > $F/$1.engine-slice.txt
  grep -E 'pipe batch|elastic KV|KV pool|have experts out of VRAM|zero-doorbell plan met an expert|a staged window|ERR|expert cache [0-9]+ slots' $F/$1.engine-slice.txt > $F/$1.markers.txt
  grep -E 'basalt batch:' $F/$1.engine-slice.txt > $F/$1.batch; }
probe(){ # probe ID RESERVE|- MAXCTX: load-only start, record markers, stop
  local id=$1 res=$2 mc=$3 rc=0 ex="--max-context $3"
  [ "$res" = - ] || ex="$ex --vram-reserve-mib $res"
  rm -f $F/$id.done; log "PROBE $id extra=[$ex]"
  serve $id $PBIN $PT "$ex" || { stop_serve; echo 1 > $F/$id.rc; echo 1 > $F/$id.done; return 1; }
  sleep 20; markers $id; stop_serve || rc=6
  echo $rc > $F/$id.rc; echo $rc > $F/$id.done; log "END $id rc=$rc"; return $rc; }
client(){ # client ID BIN CWD N DEPTH ROUNDS MAXTOK EXTRA...: serve, run the harness client, stop
  local id=$1 bin=$2 cwd=$3 n=$4 depth=$5 rounds=$6 mt=$7; shift 7; local ex="$*" rc=0
  rm -f $F/$id.done; log "CLIENT $id n=$n depth=$depth rounds=$rounds extra=[$ex]"
  serve $id $bin $cwd "$ex" || { stop_serve; echo 1 > $F/$id.rc; echo 1 > $F/$id.done; return 1; }
  timeout 1500 python3 $MC --n $n --depth-tokens $depth --rounds $rounds --max-tokens $mt --corpus $C4 \
    --out $F/$id.jsonl --out-hashes $F/$id.hashes --label $id --url $URL > $F/$id.txt 2>&1; rc=$?
  [ $rc -eq 124 ] && log "CLIENT $id TIMEOUT (25 min): hang"
  markers $id; stop_serve || rc=6
  echo $rc > $F/$id.rc; echo $rc > $F/$id.done; log "END $id rc=$rc"; return $rc; }
casea(){ # casea ID BIN CWD MODE(pipe|timed) [EXTRA serve flags]; timed waits ${DELAY:-90} s before the deep chats: shallow chats, then 2 deep chats, then a short round; stop by PID
  local id=$1 bin=$2 cwd=$3 mode=$4 extra=$5 rc=0 SH=0 DP=0 RR=0 i=0
  rm -f $F/$id.done; log "CASE-A $id mode=$mode"
  serve $id $bin $cwd "--max-context 262144 $extra" || { stop_serve; echo 1 > $F/$id.rc; echo 1 > $F/$id.done; return 1; }
  timeout 1500 python3 $GAP --n 2 --depth-tokens 8000 --rounds 3 --max-tokens 1024 --corpus $C4 --out $F/$id.shallow.jsonl --label $id-s --url $URL > $F/$id.shallow.txt 2>&1 &
  SH=$!
  if [ $mode = pipe ]; then
    for i in $(seq 1 60); do tail -c +$(( OFF + 1 )) "$ELOG" | grep -qE 'pipelined [1-9]' && break; sleep 3; done
    tail -c +$(( OFF + 1 )) "$ELOG" | grep -qE 'pipelined [1-9]' && log "PIPELINED seen (wait $i)" || log "NO pipelined>0 in 3 min"
  else sleep ${DELAY:-90}; fi
  log "DEEP $id start"
  timeout 1500 python3 $GAP --n 2 --depth-tokens 254000 --rounds 1 --max-tokens 1024 --corpus $C4 --out $F/$id.deep.jsonl --label $id-d --url $URL > $F/$id.deep.txt 2>&1; DP=$?
  log "DEEP $id end rc=$DP"
  for i in $(seq 1 40); do kill -0 $SH 2>/dev/null || break; sleep 30; done
  if kill -0 $SH 2>/dev/null; then log "SHALLOW KILLED: still running after 20 min"; kill $SH 2>/dev/null; fi
  wait $SH 2>/dev/null; log "SHALLOW end"
  timeout 600 python3 $GAP --n 2 --depth-tokens 8000 --rounds 2 --max-tokens 256 --corpus $C4 --out $F/$id.short.jsonl --label $id-r --url $URL > $F/$id.short.txt 2>&1; RR=$?
  log "SHORT $id rc=$RR"
  markers $id; stop_serve || rc=6
  [ $DP -ne 0 ] && rc=$DP; [ $RR -ne 0 ] && [ $rc -eq 0 ] && rc=$RR
  echo $rc > $F/$id.rc; echo $rc > $F/$id.done; log "END $id rc=$rc"; return $rc; }
[ "$(ai-resources gpus)" = "0,1" ] || { log "REFUSE gpus $(ai-resources gpus)"; exit 9; }
case "$1" in
  probe) shift; probe "$@" ;;
  client) shift; client "$@" ;;
  casea) shift; casea "$@" ;;
  *) echo "usage: f2.sh probe|client ..." ; exit 2 ;;
esac
