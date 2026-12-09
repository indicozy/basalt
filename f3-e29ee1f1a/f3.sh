#!/bin/bash
# F3 (brief 9, 2026-12-09): 5 starts of M (main e4c59959f, basalt-main-new) and 5 of P (pr1636 head e29ee1f1a),
# alternating M1 P1 M2 P2 ... M5 P5. No --exp flag on either. --expert-cache 4608 on both.
# Cases n1 n2 n4 s3, 3 rounds each. Each start is one serve under gpu.lock (lib.sh arm, kind X: no P gates).
# Writes $RB/ALL.done (max rc) and $RB/driver.log. Then analyze.py writes table.txt.
RB=/mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/f3-e29ee1f1a
LIB=$RB/lib.sh
LOCK=/mnt/ai_models/llm-bench/evals/gpu.lock
MBIN=/mnt/ai_models/llm-bench/src/basalt-main-new/bin/basalt
MTREE=/mnt/ai_models/llm-bench/src/basalt-main-new
PBIN=/mnt/ai_models/llm-bench/src/basalt-pr1636/bin/basalt
PTREE=/mnt/ai_models/llm-bench/src/basalt-pr1636
SLOTS=4608
export CASES="n1 n2 n4 s3"
rm -f $RB/ALL.done
log(){ echo "$(date '+%F %T') $*" | tee -a $RB/driver.log; }
[ "$(ai-resources gpus)" = "0,1" ] || { log "REFUSE: gpus $(ai-resources gpus)"; echo 9 > $RB/ALL.done; exit 9; }
log "F3 start: M $(sha256sum $MBIN | cut -c1-12) P $(sha256sum $PBIN | cut -c1-12) slots $SLOTS"
ALLRC=0
run_arm(){ flock -w 3600 $LOCK bash -c 'source "$0"; arm "$1" "$2" "$3" "$4" X' "$LIB" "$1" "$2" "$3" "$4"; }
for k in 1 2 3 4 5; do
  run_arm M$k $MBIN $MTREE "--expert-cache $SLOTS"; r=$?; [ $r -ne 0 ] && { log "M$k rc=$r"; [ $ALLRC -eq 0 ] && ALLRC=$r; }
  run_arm P$k $PBIN $PTREE "--expert-cache $SLOTS"; r=$?; [ $r -ne 0 ] && { log "P$k rc=$r"; [ $ALLRC -eq 0 ] && ALLRC=$r; }
done
echo $ALLRC > $RB/ALL.done; log "F3 ALL DONE rc=$ALLRC"; exit $ALLRC
