#!/bin/bash
# PR #1595 v2 tail-on evidence (plan section 6): I-1, I-2, S-1, S-3. Bins: M=bin-main-4d6, N=bin-pr1595-v2,
# P=bin-pr1595-P (N minus swap commit ae2bcd282), O=bin-pr1595-O (cf9a5eafb..dbde0157a on 4d6b72839).
# Helpers (read-only, from pr1595-fold): run-b2.sh (serve, stop_serve, waitmem, gpu_clean, envrec, log) and
# run-b3.sh (genv, precheck via run-b2). Output: $T/g/<id>.*. Usage: run-tailon.sh job ROW | all
# ROW = I1 I2 S1 S3. Done-file per row: $T/g/ROW.done (rc). Halt: touch $T/g/STOP.
EV=/home/indicozy/llm-bench-evals/pr1595-fold
T=/home/indicozy/llm-bench-evals/pr1595-tailon
source <(sed '/^block2(){/,$d' $EV/run-b2.sh)
source <(sed '/^block4(){/,$d' $EV/run-b3.sh)
N=$T/g; mkdir -p $N/tmp
SELF=$T/run-tailon.sh
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python
TOOLS=/mnt/ai_models/llm-bench/src/basalt-pr-ekv/tools
BD=/mnt/ai_models/llm-bench/bins
M=$BD/bin-main-4d6/basalt; NB=$BD/bin-pr1595-v2/basalt; PB=$BD/bin-pr1595-P/basalt; OB=$BD/bin-pr1595-O/basalt
C4=/home/indicozy/ai-models/qwen4/run-dual/depth/corpus_4m.txt
C2=/home/indicozy/ai-models/qwen4/run-depth/corpus_2m.txt
CH987=2950000; CTX987=1048576; CH131=480000; CTX131=131072
ASK8=$EV/ask_follow.py; ASK3=$EV/ask_follow3.py
log(){ echo "$(date '+%F %T') $*" >> $N/driver.log; }
gate(){ [ "$(ai-resources mode)" = away ] && [ "$(ai-resources gpus)" = "0,1" ] && powermode status 2>/dev/null | grep -qE 'mode: +quiet'; }
freecomfy(){ systemctl --user is-active -q comfyui && curl -s -m 10 -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' >/dev/null; return 0; }

# bodyc ID CORP CHARS ASK : one cold read, then the follow-ups of ask_follow*.py (one conversation)
bodyc(){ local id=$1 corp=$2 ch=$3 ask=$4
  echo "rm -f $N/$id.jsonl $N/$id.asks.jsonl; $PY $CL --label $id --out $N/$id.jsonl --max-tokens 256 --runs 1 --cases code-cold --corpus $corp --corpus-chars $ch --model default --url $URL > $N/$id.client.txt 2>&1; $PY -I $ask $corp $ch $N/$id.asks.jsonl $URL $id > $N/$id.ask.txt 2>&1; rc=\$?; echo ask_rc=\$rc; exit \$rc"; }

# run4 ID BIN EXTRA CTX CORP CHARS ASK : one serve + body, gates, Xid check, keylines
run4(){ local id=$1 bin=$2 extra=$3 ctx=$4 corp=$5 ch=$6 ask=$7 rc=0 L0=0 ELOG="" ELOG2="" ts0 ts_load t0
  [ "$(cat $N/$id.rc 2>/dev/null)" = 0 ] && { log "skip $id (done ok)"; return 0; }
  [ -f $N/STOP ] && { echo 9 > $N/$id.rc; return 9; }
  gate || { echo 3 > $N/$id.rc; log "BLOCKED $id: gates (mode $(ai-resources mode), gpus $(ai-resources gpus))"; return 3; }
  if ss -ltn | grep -q ':8080 '; then echo 7 > $N/$id.rc; log "SKIP $id: port busy"; return 7; fi
  freecomfy; waitmem || { echo 4 > $N/$id.rc; return 4; }; gpu_clean || { echo 5 > $N/$id.rc; return 5; }
  envrec $N/$id.env-before.txt
  trap 'stop_serve "$SPID" "$BP" 2>/dev/null' EXIT
  t0=$(date '+%F %T'); ts0=$(date +%s); log "START $id (bin $(basename $(dirname $bin)), extra '$extra', ctx $ctx)"
  ELOG=$(ls -t /home/indicozy/.cache/basalt/*/engine.log 2>/dev/null | head -1); [ -n "$ELOG" ] && L0=$(wc -l < "$ELOG")
  serve $N $id $bin "$extra" $ctx || { echo 1 > $N/$id.rc; trap - EXIT; return 1; }
  ts_load=$(date +%s)
  ELOG2=$(ls -t /home/indicozy/.cache/basalt/*/engine.log 2>/dev/null | head -1); [ "$ELOG2" = "$ELOG" ] || L0=0; ELOG=$ELOG2
  timeout 5400 bash -c "$(bodyc $id $corp $ch $ask)" > $N/$id.log 2>&1; rc=$?
  curl -s -m 5 $URL/v1/status > $N/$id.status.json 2>/dev/null
  stop_serve "$SPID" "$BP" || rc=6
  [ $rc = 0 ] && grep -qE 'HTTPError|end=error' $N/$id.ask.txt $N/$id.client.txt $N/$id.server.log 2>/dev/null && { rc=8; log "ERRORS in $id (HTTPError or end=error)"; }
  trap - EXIT
  tail -n +$((L0+1)) $ELOG | grep -vE 'load: (share|weights)' > $N/$id.engine.log
  grep -iE 'error|unknown|fatal|Traceback' $N/$id.server.log > $N/$id.errors.txt 2>/dev/null
  grep -E 'decode timing|decode host|generated in|hit rate|elastic KV:|doorbell|MoE tail|read in|mtp: draft|misses run|PCIe|swap|expert|kv ' $N/$id.engine.log > $N/$id.keylines 2>/dev/null
  journalctl -k --since "$t0" 2>/dev/null | grep -E 'NVRM: Xid' > $N/$id.xid 2>/dev/null
  if [ -s $N/$id.xid ]; then touch $N/STOP; log "XID in $id: STOP written"; rc=9; fi
  echo "load_s=$((ts_load-ts0)) serve_wall_s=$(( $(date +%s)-ts0 ))" > $N/$id.wall.txt
  envrec $N/$id.env-after.txt; echo $rc > $N/$id.rc; log "END $id rc=$rc"; return $rc; }

# gi ID : greedy identity of M against N (two-bin mode, engine args after --)
gi(){ local id=i2 rc
  [ "$(cat $N/$id.rc 2>/dev/null)" = 0 ] && return 0
  [ -f $N/STOP ] && return 9
  gate || { echo 3 > $N/$id.rc; log "BLOCKED $id: gates"; return 3; }
  freecomfy; waitmem || return 4; gpu_clean || return 5; envrec $N/$id.env-before.txt
  log "START $id greedy M vs N"
  env TMPDIR=$N/tmp $(genv) $(ai-resources prefix) $PY $TOOLS/greedy_identity.py $M $NB --model $PACK -- \
    --gpu 0,1 --gpu-mode split --kv int8 --expert-cache 4864 --max-context 262144 --max-running 4 \
    > $N/$id.log 2> $N/$id.err; rc=$?
  journalctl -k --since "-1h" 2>/dev/null | grep -E 'NVRM: Xid' > $N/$id.xid
  [ -s $N/$id.xid ] && { touch $N/STOP; rc=9; }
  envrec $N/$id.env-after.txt; echo $rc > $N/$id.rc; log "END $id rc=$rc"; return $rc; }

job(){ local r=$1 rc=0
  case $r in
    I1) run4 i1-O $OB "--reproducible --decode-timing" $CTX987 $C4 $CH987 $ASK3 || rc=$?
        [ $rc = 0 ] && { run4 i1-N $NB "--reproducible --decode-timing" $CTX987 $C4 $CH987 $ASK3 || rc=$?; } ;;
    I2) gi || rc=$? ;;
    S1) local seq="s1-1-M:$M s1-2-P:$PB s1-3-N:$NB s1-4-N:$NB s1-5-P:$PB s1-6-M:$M"
        for x in $seq; do id=${x%%:*}; b=${x#*:}; run4 $id $b "--decode-timing" $CTX987 $C4 $CH987 $ASK8 || { rc=$?; break; }; done ;;
    S3) local seq="s3-1-M:$M s3-2-N:$NB s3-3-N:$NB s3-4-M:$M"
        for x in $seq; do id=${x%%:*}; b=${x#*:}; run4 $id $b "--decode-timing" $CTX131 $C2 $CH131 $ASK8 || { rc=$?; break; }; done ;;
    *) echo "bad row $r"; return 2 ;;
  esac
  echo $rc > $N/$r.done; log "JOB $r rc=$rc"; return $rc; }

all(){ local r rc fin=0
  for r in I1 I2 S1 S3; do
    [ -f $N/STOP ] && { log "STOP before $r"; return 9; }
    if ! gate; then echo "$(date '+%F %T') before $r: mode=$(ai-resources mode) gpus=$(ai-resources gpus) power=$(powermode status 2>/dev/null | grep mode)" > $N/BLOCKED; log "BLOCKED before $r"; return 3; fi
    [ "$(cat $N/$r.done 2>/dev/null)" = 0 ] && { log "skip $r (done ok)"; continue; }
    flock $LOCK bash $SELF job $r; rc=$?; log "row $r rc=$rc"
    [ $rc = 9 ] && return 9; [ $rc = 3 ] && return 3
    [ $rc = 0 ] || fin=1
  done
  log "ALL DONE fin=$fin"; return $fin; }

case "$1" in
  job) job "$2" ;;
  all) all ;;
  *) echo "usage: run-tailon.sh job ROW | all"; exit 2 ;;
esac
