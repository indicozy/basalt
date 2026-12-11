#!/bin/bash
R=/mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/runone.sh
for n in 0 4 6 8 12 16; do bash $R q-split-s$n /home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt -- --gpu 0,1 --gpu-mode split --kv int8 --spec $n; done
for n in 0 4 6 8 12 16; do bash $R q-one-s$n /home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt -- --gpu 0 --kv int8 --spec $n; done
bash $R q-one-mtp-s8 /home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt -- --gpu 0 --kv int8 --drafter mtp --spec 8
DBG="--profile --stats --wait-stats --decode-timing --gap-warnings --trace-ring 60 --trace-dir /mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/logs/q-split-debug/traces --draft-log /mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/logs/q-split-debug/draft.log --exp concur9_logit_hash=1"
bash $R q-split-debug /home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt -- --gpu 0,1 --gpu-mode split --kv int8 $DBG
DBG1="--profile --stats --wait-stats --decode-timing --gap-warnings --trace-ring 60 --trace-dir /mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/logs/q-one-debug/traces --draft-log /mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/logs/q-one-debug/draft.log --exp concur9_logit_hash=1"
bash $R q-one-debug /home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt -- --gpu 0 --kv int8 $DBG1
bash $R i-split-s0 /mnt/ai_models/llm-bench/models/basalt/Inkling-2-Mini-NVFP4-MX8.basalt -- --gpu 0,1 --gpu-mode split --spec 0
bash $R i-split-s8 /mnt/ai_models/llm-bench/models/basalt/Inkling-2-Mini-NVFP4-MX8.basalt -- --gpu 0,1 --gpu-mode split --spec 8
echo finished > /mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/queue.done
