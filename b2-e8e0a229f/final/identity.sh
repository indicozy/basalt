#!/bin/bash
# Brief 7 identity and bench steps for the final run (under flock; each step writes its rc file).
F=/mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/b2-e8e0a229f/final
PT=/mnt/ai_models/llm-bench/src/basalt-pr1636
MT=/mnt/ai_models/llm-bench/src/basalt-main-new
PACK=~/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt
PROF=$PT/data/profiles/qwen4exp-40x256.prof
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python
SPLIT="--gpu 0,1 --gpu-mode split --kv int8 --max-context 98304 --expert-profile $PROF --expert-cache 4608"
ID=$F/id; mkdir -p $ID
genv(){ echo CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus); }
log(){ echo "$(date '+%F %T') $*" >> $ID/steps.log; }
[ "$(ai-resources gpus)" = "0,1" ] || { log "REFUSE gpus $(ai-resources gpus)"; echo 9 > $ID/identity.rc; exit 9; }
# VRAM clean (same limits as run.sh)
bad=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '($1==0 && $2+0>1000) || ($1!=0 && $2+0>150) {printf "gpu%s=%s ", $1, $2}')
[ -z "$bad" ] || { log "VRAM busy: $bad"; echo 5 > $ID/identity.rc; exit 5; }
step(){ # step NAME DIR cmd...
  local name=$1 dir=$2; shift 2
  log "START $name"; cd $dir || return 1
  env $(genv) $(ai-resources prefix) "$@" > $ID/$name.txt 2>&1; local rc=$?
  echo $rc > $ID/$name.rc; log "END $name rc=$rc"; return 0; }
# 1. greedy identity, main vs head, run from the head's tree (the binaries carry their own serve/)
step greedy-split $PT python3 $PT/tools/greedy_identity.py $MT/bin/basalt $PT/bin/basalt --model $PACK -- $SPLIT
step greedy-onecard $PT python3 $PT/tools/greedy_identity.py $MT/bin/basalt $PT/bin/basalt --model $PACK -- --kv int8
# 2. batch identity at 2 and 4 slots, each build from its own tree
for t in M:$MT:$MT/bin/basalt P:$PT:$PT/bin/basalt; do
  tag=${t%%:*}; rest=${t#*:}; tree=${rest%%:*}; bin=${rest#*:}
  mkdir -p $ID/logs-$tag
  step batch-$tag $tree python3 tools/batch_identity.py $bin --model $PACK --slots 2,4 --tokens 512 --out $ID/batch-$tag.json --log-dir $ID/logs-$tag -- $SPLIT --adapt-swaps 0 --peer-adapt-swaps 0
done
# 3. basalt-bench at 1 slot, each build from its own tree
for t in M:$MT P:$PT; do
  tag=${t%%:*}; tree=${t#*:}
  step bench-$tag $tree $tree/bin/basalt-bench --model $PACK --engine $tree/bin/basalt -t conv,struct,prose -p 16384 -- $SPLIT --max-running 1
done
echo 0 > $ID/identity.rc; log "IDENTITY DONE"
