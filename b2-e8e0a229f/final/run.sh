#!/bin/bash
# Brief C for basalt #1636 (pipelined batch windows on a layer split), GPU A/B against main.
# M = main c64aa23d6 (/mnt/ai_models/llm-bench/src/basalt-main-c64)
# P = pr-1636-pipe-rb head 91662a98c (/mnt/ai_models/llm-bench/src/basalt-pr1636), --exp qwen4_pipe_batch=1
# Order: diag batch check on P (all three pipe flags), then arms M1 P1 P2 M2, each with its own serve start.
# Per arm: 1, 2 and 4 chats, 3 rounds each, then 3 staggered chats (3 s steps), 3 rounds.
# Usage:  setsid nohup bash /mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/run.sh \
#           > /mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/driver.out 2>&1 < /dev/null &
#         (or run it in the foreground; it writes its own ALL.done)
# Output: rb/ALL.done holds the rc. rc 0 green; 8 P gate failed (run stopped); 9 gpus not 0,1 (refused);
#   10 no expert slot count found in the diag log; 11 summary failed; 1 serve or client failed; 3/4/5/7 skipped
#   (mode, memory, VRAM, port busy); 6 server did not stop.
# Gates for P (rc 8): diag batch check not PASSED; a P start without "pipe batch: every row count up to";
#   "elastic KV ... taking the cache's tail", "have experts out of VRAM" or "the zero-doorbell plan met an expert"
#   after the first "pipe batch: on"; no pipelined window at 2 or 4 chats (N=2 or N=4 batch lines).
# Log "zero-doorbell graph" lines are info only (not gated).
# Never changes the power mode or the desk mode. Never starts ComfyUI (only asks it to free VRAM, as before).
# Time: about 25 min (diag ~2 min, each arm ~4-5 min).
# Quick mode (env overrides, defaults = the full run): ARMS="M1 P1 P2 M2", CASES="n1 n2 n4 s3", SKIP_DIAG=0.
#   SKIP_DIAG=1 skips the diag batch check and takes the expert slot count from
#   rb/run1-91662a98c/diag-P.slots. Example: ARMS="P1" CASES="n2 n4" SKIP_DIAG=1 bash rb/run.sh
RB=/mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/b2-e8e0a229f/final
SELF=$RB/run.sh
ARMS=${ARMS:-"M1 P1 P2 M2"}
CASES=${CASES:-"n1 n2 n4 s3"}
SKIP_DIAG=${SKIP_DIAG:-0}
SLOTS_DIR=$RB
LOCK=/mnt/ai_models/llm-bench/evals/gpu.lock
BINS=/mnt/ai_models/llm-bench/src
MTREE=$BINS/basalt-main-new
PTREE=$BINS/basalt-pr1636
MBIN=$MTREE/bin/basalt
PBIN=$PTREE/bin/basalt
PACK=~/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt
PROF=$PTREE/data/profiles/qwen4exp-40x256.prof
PY=$BINS/basalt-main-cf9/.venv/bin/python
MC=$RB/multichat_stagger.py
C4=~/ai-models/qwen4/run-dual/depth/corpus_4m.txt
TOK=/mnt/ai_models/llm-bench/evals/qwen4-pipe/tokens.txt
PORT=8080
URL=http://127.0.0.1:$PORT
SFLAGS="--gpu 0,1 --gpu-mode split --kv int8 --max-context 98304 --max-running 4"
PIPE=""
DEPTH=32768
STAGGER=3
VRAM0=1000   # MiB allowed on GPU 0 before a run (the display holds about 700 on 2026-12-09)
VRAM1=150    # MiB allowed on GPU 1
ulimit -c 0
mkdir -p $RB
log(){ echo "$(date '+%F %T') $*" | tee -a $RB/driver.log; }
genv(){ echo CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus); }
slice(){ tail -c +$(( $2 + 1 )) "$1" | head -c $(( $3 - $2 )); }
envrec(){ { echo "# $(date '+%F %T')"; nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm,temperature.gpu,memory.used --format=csv,noheader
  powermode status 2>&1; echo "ai-resources: mode $(ai-resources mode), cpus $(ai-resources cpus), gpus $(ai-resources gpus)"; } > "$1" 2>&1; }
waitmem(){ for i in $(seq 1 360); do a=$(free -g | awk '/^Mem:/{print $7}'); [ "$a" -ge 24 ] && return 0; sleep 10; done; log "MEM wait timeout"; return 1; }
gpu_clean(){ local k bad
  for k in 1 2 3; do
    bad=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' -v l0=$VRAM0 -v l1=$VRAM1 '($1==0 && $2+0>l0) || ($1!=0 && $2+0>l1) {printf "gpu%s=%sMiB ", $1, $2}')
    [ -z "$bad" ] && return 0
    log "VRAM in use ($bad): asking ComfyUI to free"
    curl -s -m 5 -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null; sleep 5
  done
  log "VRAM still in use"; return 1; }
ready(){ # ready ID: checks before any GPU run; writes the skip reason and the done file itself
  if [ "$(ai-resources gpus)" != "0,1" ]; then log "SKIP $1: mode $(ai-resources mode), gpus $(ai-resources gpus)"; echo skip-mode > $RB/$1.rc; echo 3 > $RB/$1.done; return 3; fi
  if ss -ltn | grep -q ":$PORT "; then log "SKIP $1: port $PORT busy"; echo skip-port > $RB/$1.rc; echo 7 > $RB/$1.done; return 7; fi
  waitmem || { echo skip-mem > $RB/$1.rc; echo 4 > $RB/$1.done; return 4; }
  gpu_clean || { echo skip-vram > $RB/$1.rc; echo 5 > $RB/$1.done; return 5; }
  return 0; }
stop_serve(){ # SIGINT our server only, by PID; then the launcher; never by name
  local p i
  for p in $SPID $BP; do [ -n "$p" ] && kill -INT $p 2>/dev/null; done
  for i in $(seq 1 120); do { [ -z "$SPID" ] || ! kill -0 $SPID 2>/dev/null; } && { [ -z "$BP" ] || ! kill -0 $BP 2>/dev/null; } && break; sleep 1; done
  for p in $SPID $BP; do [ -n "$p" ] && kill -0 $p 2>/dev/null && { log "STOP TIMEOUT pid $p: SIGTERM"; kill -TERM $p 2>/dev/null; sleep 10; }; done
  for p in $SPID $BP; do [ -n "$p" ] && kill -0 $p 2>/dev/null && { log "STILL RUNNING pid $p"; return 6; }; done
  wait $BP 2>/dev/null; return 0; }
serve(){ # serve ID BIN CWD EXTRA -> sets BP (launcher PID), SPID (python server PID), ELOG, OFF
  local id=$1 bin=$2 cwd=$3 extra=$4 before p i
  stat -c '%s %n' $HOME/.cache/basalt/*/engine.log > $RB/$id.elog-sizes 2>/dev/null   # every engine log's size before the start
  cd $cwd || return 1
  before=" $(pgrep -f 'serve[.]server --engine-bin' | tr '\n' ' ') "
  env $(genv) $(ai-resources prefix) $bin serve $PACK --python $PY $SFLAGS --expert-profile $PROF --host 127.0.0.1 --port $PORT $extra > $RB/$id.server.log 2>&1 &
  BP=$!; SPID=""
  for i in $(seq 1 180); do grep -qE "weights +loaded" $RB/$id.server.log 2>/dev/null && break; kill -0 $BP 2>/dev/null || { log "SERVE $id died"; return 1; }; sleep 5; done
  grep -qE "weights +loaded" $RB/$id.server.log || { log "SERVE $id no weights"; return 1; }
  for p in $(pgrep -f "serve[.]server --engine-bin $bin"); do case "$before" in *" $p "*) ;; *) SPID=$p;; esac; done
  if [ -z "$SPID" ]; then for p in $(pgrep -f 'serve[.]server --engine-bin'); do case "$before" in *" $p "*) ;; *) SPID=$p;; esac; done; fi
  [ -z "$SPID" ] && log "SPID not found for $id, the launcher $BP is the only PID"
  pgrep -af 'serve[.]server' > $RB/$id.procs.txt 2>/dev/null
  for i in $(seq 1 24); do curl -s -m 3 $URL/v1/models >/dev/null && break; sleep 5; done
  ELOG=$(grep -o 'engine log: .*' $RB/$id.server.log | head -1 | sed 's/engine log: //')
  [ -n "$ELOG" ] && [ -f "$ELOG" ] || { log "NO ENGINE LOG for $id"; return 1; }
  OFF=$(awk -v f="$ELOG" '{n=$1; sub(/^[0-9]+ /,""); if ($0==f) print n}' $RB/$id.elog-sizes 2>/dev/null | head -1); OFF=${OFF:-0}
  grep -E 'slots|kv |expert cache|layer split|running requests asked' $RB/$id.server.log > $RB/$id.start 2>/dev/null
  log "READY $id launcher=$BP server=$SPID elog=$ELOG off=$OFF"; cd $RB; return 0; }
# diag: --diag-batch-check on P with all three pipe flags. Sets SLOTS from its "expert cache N slots" lines (smallest).
diag(){
  local id=diag-P rc f slots
  rm -f $RB/$id.done $RB/$id.rc
  ready $id || return $?
  envrec $RB/$id.env-before.txt
  log "START $id"
  cd $PTREE || return 1
  env $(genv) $(ai-resources prefix) $PBIN --model $PACK $SFLAGS --expert-profile $PROF --tokens-file $TOK --diag-batch-check > $RB/$id.log 2>&1
  rc=$?
  grep -E 'batch check:' $RB/$id.log | tail -1 > $RB/$id.summary
  slots=$(grep -oE 'expert cache [0-9]+ slots' $RB/$id.log | awk '{print $3}' | sort -n | head -1)
  if [ -z "$slots" ]; then   # fallback: the newest engine log of this run
    f=$(ls -t $HOME/.cache/basalt/*/engine.log 2>/dev/null | head -1)
    [ -n "$f" ] && slots=$(tail -c 400000 "$f" | grep -oE 'expert cache [0-9]+ slots' | awk '{print $3}' | sort -n | head -1)
  fi
  echo "$slots" > $RB/$id.slots
  echo $rc > $RB/$id.rc; echo $rc > $RB/$id.done
  log "END $id rc=$rc slots=${slots:-none} check: $(cat $RB/$id.summary)"
  [ "$rc" = 0 ] && grep -q 'PASSED' $RB/$id.summary || { log "DIAG FAIL on P"; return 8; }
  [ -n "$slots" ] || { log "NO SLOT COUNT in the diag log"; return 10; }
  return 0; }
# arm ID BIN CWD EXTRA KIND(M|P): one serve; N = 1 2 4 and the staggered n=3, 3 rounds each. Under flock gpu.lock.
arm(){
  local id=$1 bin=$2 cwd=$3 extra=$4 kind=$5 rc=0 key N r s0 s1
  rm -f $RB/$id.done $RB/$id.rc
  ready $id || return $?
  trap 'stop_serve 2>/dev/null' EXIT
  envrec $RB/$id.env-before.txt
  log "START $id ($bin $extra)"
  serve $id $bin $cwd "$extra" || { stop_serve; trap - EXIT; echo serve-fail > $RB/$id.rc; echo 1 > $RB/$id.done; return 1; }
  for key in $CASES; do
    s0=$(stat -c %s "$ELOG")
    if [ "$key" = s3 ]; then
      python3 $MC --n 3 --stagger $STAGGER --depth-tokens $DEPTH --rounds 3 --max-tokens 1024 --corpus $C4 \
        --out $RB/$id-s3.jsonl --out-hashes $RB/$id-s3.hashes --label $id-s3 --url $URL > $RB/$id-s3.txt 2>&1
    else
      N=${key#n}
      python3 $MC --n $N --depth-tokens $DEPTH --rounds 3 --max-tokens 1024 --corpus $C4 \
        --out $RB/$id-$key.jsonl --out-hashes $RB/$id-$key.hashes --label $id-$key --url $URL > $RB/$id-$key.txt 2>&1
    fi
    r=$?; log "client $id $key rc=$r"; [ $r -ne 0 ] && rc=$r
    slice "$ELOG" $s0 $(stat -c %s "$ELOG") | grep 'basalt batch:' > $RB/$id-$key.batch
  done
  stop_serve || rc=6
  trap - EXIT
  slice "$ELOG" $OFF $(stat -c %s "$ELOG") > $RB/$id.engine-slice.txt
  grep -E 'basalt batch:' $RB/$id.engine-slice.txt > $RB/$id.batch
  grep -E 'pipe batch|elastic KV|KV pool|have experts out of VRAM|zero-doorbell plan met an expert|zero-doorbell graph' $RB/$id.engine-slice.txt > $RB/$id.markers.txt
  grep -E 'unknown|usage:|Traceback|\[server\] error|fatal' $RB/$id.server.log > $RB/$id.errors.txt 2>/dev/null
  envrec $RB/$id.env-after.txt
  if [ "$kind" = P ] && [ $rc -eq 0 ]; then gates_p $id || rc=8; fi
  echo $rc > $RB/$id.rc; echo $rc > $RB/$id.done
  log "END $id rc=$rc"; return $rc; }
# gates_p ID: the P start and pipelining checks (rc 8 on failure)
gates_p(){ local id=$1 k tot
  grep -q 'pipe batch: every row count up to' $RB/$id.markers.txt || { log "GATE $id: no 'every row count up to' line at start"; return 1; }
  if awk '/pipe batch: on/{on=1} on && (/taking the cache.tail/ || /have experts out of VRAM/ || /zero-doorbell plan met an expert/ || /a staged window did not finish/ || /KV pool:.*left VRAM/){f=1} END{exit f?0:1}' $RB/$id.markers.txt; then
    log "GATE $id: expert or KV move after pipe batch: on"; return 1; fi
  for k in n2 n4; do
    case " $CASES " in *" $k "*) ;; *) continue;; esac
    tot=$(grep -ohE 'pipelined [0-9]+' $RB/$id-$k.batch | awk '{s+=$2} END{print s+0}')
    [ -s $RB/$id-$k.batch ] || { log "GATE $id $k: no batch lines"; return 1; }
    [ "$tot" -gt 0 ] || { log "GATE $id $k: pipelined 0"; return 1; }
  done
  log "GATE $id ok"; return 0; }
# the whole run, inside the lock
inner(){
  local FIRST=0 r s id slots
  [ "$(ai-resources gpus)" = "0,1" ] || { log "REFUSE: gpus $(ai-resources gpus) (need 0,1)"; return 9; }
  if [ "$SKIP_DIAG" = 1 ]; then
    slots=$(tr -d '[:space:]' < $SLOTS_DIR/diag-P.slots 2>/dev/null)
    log "SKIP diag-P (SKIP_DIAG=1): slots ${slots:-none} from $SLOTS_DIR/diag-P.slots"
    [ -n "$slots" ] || { log "NO SLOT COUNT in $SLOTS_DIR/diag-P.slots"; return 10; }
  else
    diag; r=$?; [ $r -ne 0 ] && return $r
    slots=$(cat $RB/diag-P.slots)
  fi
  log "SLOTS $slots (expert cache for both arms)"
  EXP="--expert-cache $slots"
  for id in $ARMS; do
    case $id in
      M1|M2) arm $id $MBIN $MTREE "$EXP" M ;;
      P1|P2) arm $id $PBIN $PTREE "$PIPE $EXP" P ;;
      M3|M4) CASES="n1 n2 n4" arm $id $MBIN $MTREE "" M ;;
      P3|P4) CASES="n1 n2 n4" arm $id $PBIN $PTREE "" P ;;
      *) log "UNKNOWN ARM $id (ARMS takes M1 P1 P2 M2)"; return 2 ;;
    esac
    r=$?; [ $r -eq 8 ] && return 8; [ $FIRST -eq 0 ] && FIRST=$r
  done
  { echo "bin-main $(git -C $MTREE rev-parse HEAD) ($MTREE)"; echo "pipe $(git -C $PTREE rev-parse HEAD) ($PTREE)"
    sha256sum $MBIN $PBIN; } > $RB/shas.txt 2>&1
  python3 -I $RB/summary.py $RB > $RB/summary.txt 2>&1; s=$?
  cat $RB/summary.txt
  # chart: the offline uv env with matplotlib (no GPU); a failure does not fail the run
  (cd $RB && uv run --offline --no-project --with matplotlib python -I $RB/chart.py $RB > $RB/chart.log 2>&1); echo $? > $RB/chart.rc
  log "chart rc=$(cat $RB/chart.rc)"
  [ $FIRST -ne 0 ] && return $FIRST
  [ $s -ne 0 ] && return 11
  return 0; }
case "$1" in
  inner) inner; exit $? ;;
  summary) python3 -I $RB/summary.py $RB; exit $? ;;
  *)
    rm -f $RB/ALL.done
    if [ "$(ai-resources gpus)" != "0,1" ]; then log "REFUSE: gpus $(ai-resources gpus) (need 0,1)"; echo 9 > $RB/ALL.done; exit 9; fi
    flock -w 3600 $LOCK bash $SELF inner; rc=$?
    echo $rc > $RB/ALL.done; log "ALL DONE rc=$rc"; exit $rc ;;
esac
