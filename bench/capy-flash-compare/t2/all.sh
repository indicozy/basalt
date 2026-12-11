#!/bin/bash
# t2 driver: whole M0 run under ONE gpu.lock. Writes all.done with the number of failed sub-steps.
T=/mnt/ai_models/llm-bench/evals/capy-compare/t2
LOCK=/mnt/ai_models/llm-bench/evals/gpu.lock
if [ -z "$T2_LOCKED" ]; then exec env T2_LOCKED=1 flock $LOCK bash "$0" "$@"; fi
cd $T; rm -f all.done
fails=0
for s in capy basalt-split basalt-peer ladder repeat; do
  echo "$(date +%T) === $s" >> logs/run.log
  bash $T/run.sh $s || fails=$((fails+1))
done
echo "$(date +%T) === all done fails=$fails" >> logs/run.log
echo $fails > all.done
