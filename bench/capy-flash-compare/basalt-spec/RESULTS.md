# basalt draft-width benchmark (T3 / T4) on 2x RTX 5060 Ti

Engine build fc721dec25 (basalt-bench v0.7.3). All runs: `-t conv,struct,prose --seed 1`; int8 KV for Qwen4.
Qwen4 pack: /home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt (has `mtp/` and `dflash2` sections, so one card uses DFlash2 by default).
Inkling pack: /mnt/ai_models/llm-bench/models/basalt/Inkling-2-Mini-NVFP4-MX8.basalt (no --kv flag).
Per run in this dir: NAME.txt (bench output), NAME.done (exit code), NAME.pre (GPU0 memory and RAM before), logs/NAME/ (engine log).

Decode tok/s, acceptance %, mean draft length (bench table; `-` = not printed, spec 0 has no drafter). One repetition per run.

| run | exit | conv tok/s | conv acc% / draft | struct tok/s | struct acc% / draft | prose tok/s | prose acc% / draft |
|---|---|---|---|---|---|---|---|
| q-split-s0 | 0 | 105 | - | 108 | - | 108 | - |
| q-split-s4 | 0 | 195 | 68.1 / 2.08 | 298 | 99.6 / 3.00 | 164 | 59.5 / 1.51 |
| q-split-s6 | 0 | 199 | 64.2 / 2.46 | 367 | 97.1 / 5.05 | 164 | 56.9 / 1.64 |
| q-split-s8 | 0 | 201 | 63.9 / 2.62 | 407 | 95.1 / 6.88 | 164 | 56.8 / 1.67 |
| q-split-s12 | 0 | 201 | 63.9 / 2.62 | 406 | 95.1 / 6.88 | 164 | 56.8 / 1.67 |
| q-split-s16 | 0 | 194 | 63.9 / 2.62 | 390 | 95.1 / 6.88 | 164 | 56.8 / 1.67 |
| q-one-s0 | 0 | 99 | - | 98 | - | 61 | - |
| q-one-s4 | 0 | 70 | 68.9 / 2.26 | 230 | 97.9 / 4.97 | 73 | 61.7 / 1.56 |
| q-one-s6 | 0 | 77 | 63.9 / 2.21 | 259 | 94.4 / 6.83 | 74 | 62.0 / 1.62 |
| q-one-s8 | 0 | 64 | 63.9 / 2.21 | 235 | 94.4 / 6.80 | 78 | 61.1 / 1.50 |
| q-one-s12 | 0 | 68 | 63.9 / 2.21 | 277 | 94.4 / 6.83 | 76 | 62.0 / 1.62 |
| q-one-s16 | 0 | 68 | 64.9 / 2.28 | 245 | 94.0 / 6.83 | 75 | 61.9 / 1.52 |
| q-one-mtp-s8 | 0 | 183 | 66.4 / 2.60 | 393 | 94.8 / 6.88 | 166 | 59.4 / 2.01 |
| q-split-debug (split, default spec, debug flags) | 0 | 167 | 63.9 / 2.62 | 323 | 95.1 / 6.88 | 141 | 56.8 / 1.67 |
| q-one-debug (one card, default spec, debug flags) | 0 | 177 | 67.0 / 2.39 | 398 | 95.0 / 6.82 | 137 | 58.5 / 1.47 |
| i-split-s0 | 0 | 78 | - | 76 | - | 79 | - |
| i-split-s8 | 0 | 121 | 52.3 / 2.91 | 249 | 95.5 / 6.25 | 93 | 35.7 / 1.91 |

Notes:
- The debug runs are slower than their non-debug twin (q-split-debug vs q-split-s8: 141-167 vs 164-201 tok/s). Their numbers include profiling overhead, so do not compare them as clean speeds. Differences under about 10% are likely noise (single repetition).
- Inkling accepted every flag used; nothing was refused.

Debug flags (engine args after `--`): `--profile --stats --wait-stats --decode-timing --gap-warnings --trace-ring 60 --trace-dir <logs>/NAME/traces --draft-log <logs>/NAME/draft.log --exp concur9_logit_hash=1`
- Split adds `--gpu 0,1 --gpu-mode split --kv int8`; one card adds `--gpu 0 --kv int8`.
- `--stage-timing` was left out: its help says it measures kernel counts with an uncaptured interval, so it is not a clean timing flag. No env vars were set.

Debug logs:
- /mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/logs/q-split-debug/engine.log and draft.log
- /mnt/ai_models/llm-bench/evals/capy-compare/basalt-spec/logs/q-one-debug/engine.log and draft.log
- Bench output: q-split-debug.txt and q-one-debug.txt in the same dir.

Scripts: runone.sh (per-run gate: mode away, no `hf` process, RAM >= 18 GB) and queue.sh (the run order above).
Power mode: left on default, per the coordinator.
