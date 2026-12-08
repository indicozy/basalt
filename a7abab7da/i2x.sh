#!/bin/bash
# I-2 follow-up: why M vs N greedy differs with 4 slots at 262144
T=~/llm-bench-evals/pr1595-tailon; cd $T
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python; TOOLS=/mnt/ai_models/llm-bench/src/basalt-pr-ekv/tools
PACK=/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt; BD=/mnt/ai_models/llm-bench/bins
M=$BD/bin-main-4d6/basalt; NB=$BD/bin-pr1595-v2/basalt; OB=$BD/bin-pr1595-O/basalt
G="$PY $TOOLS/greedy_identity.py"
ENG="--gpu 0,1 --gpu-mode split --kv int8"
S4="--max-context 262144 --max-running 4"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(ai-resources gpus) TMPDIR=$T/g/i2x
P=$(ai-resources prefix)
r(){ id=$1; shift; echo "== $id"; $P $G "$@" > g/i2x/$id.log 2> g/i2x/$id.err; echo "rc=$?"; tail -1 g/i2x/$id.log; }
r a-MN-rb4form $M $NB --model $PACK -- $ENG --expert-cache 4864
r b-ON-4slot $OB $NB --model $PACK -- $ENG --expert-cache 4864 $S4
r c-MM-4slot $M $M --model $PACK -- $ENG --expert-cache 4864 $S4
