#!/bin/bash
cd /home/indicozy/llm-bench-evals/pr1595-tailon/g/onecard
export TMPDIR=/home/indicozy/llm-bench-evals/pr1595-tailon/g/onecard/tmp
M=/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt
PY=/mnt/ai_models/llm-bench/src/basalt-main-cf9/.venv/bin/python
G=/mnt/ai_models/llm-bench/src/basalt-pr-ekv/tools/greedy_identity.py
B1=/mnt/ai_models/llm-bench/bins/bin-main-4d6/basalt
B2=/mnt/ai_models/llm-bench/bins/bin-pr1595-v3/basalt
rm -f run1.done run2.done
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $(ai-resources prefix) $PY -I $G $B1 $B2 --model $M -- --kv int8 > run1.log 2>&1; echo $? > run1.done
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $(ai-resources prefix) $PY -I $G $B1 $B2 --model $M -- --kv int8 --max-context 262144 --max-running 2 > run2.log 2>&1; echo $? > run2.done
