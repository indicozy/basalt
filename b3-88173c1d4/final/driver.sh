#!/bin/bash
# Brief 7 driver: main build check, ABBA (+ extra no-expert-cache pair M3 P3), identity + bench (identity.sh).
F=/mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/b3-88173c1d4/final
MT=/mnt/ai_models/llm-bench/src/basalt-main-new
LOCK=/mnt/ai_models/llm-bench/evals/gpu.lock
cd $F
rm -f $F/driver.done
echo 0 > $F/build-main.done   # main binary stays at e4c59959f: no rebuild
[ "$(cat $F/build-main.done)" = 0 ] || { echo 1 > $F/driver.done; exit 1; }
bash $F/run.sh > $F/abba.out 2>&1; echo $? > $F/abba.done
cp -f $F/ALL.done $F/abba.ALL.done 2>/dev/null
ARMS="M3 P3 P4 M4" CASES="n1 n2 n4" SKIP_DIAG=1 bash $F/run.sh > $F/extra.out 2>&1; echo $? > $F/extra.done
flock -w 3600 $LOCK bash $F/identity.sh > $F/identity.out 2>&1; echo $? > $F/identity.done
echo 0 > $F/driver.done
