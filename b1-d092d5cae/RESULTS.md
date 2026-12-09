# B1 results: P = d092d5cae (PR #1636 head), M = e4c59959f (main)

Driver: `f2.sh` in this folder (casea). Lock: `/mnt/ai_models/llm-bench/evals/gpu.lock`. GPUs 0,1. Serve flags: `--max-context 262144`, `--gpu 0,1 --gpu-mode split --kv int8 --max-running 4 --expert-cache 4608`. All servers stopped by PID; no basalt process left.

## a1 (flawed client, superseded)
Old casea: the deep chats were stopped and the shallow chats were killed at the deep end. Gates: on 00:32:46, cache 5632 -> 5374 at 00:33:11, off 00:33:31. Not used for the verdict.

## a2 (P, fixed client): PASS
rc 0, 0 ERR, 0 "did not finish", replies complete.
- on 00:35:52 (`a2.engine-slice.txt:452`, "pipe batch: on")
- expert cache 5632 -> 5375 at 00:36:16 (line 496, taking the cache's tail)
- off 00:36:36 ("experts are out of VRAM", line 502); then on/off flips (swap in flight / out of VRAM) until 00:37:22
- no regrow, no "pipe batch: on" after the off; the short round after the deep chats did not bring the cache back to 5632. This is the "does not come back" outcome the brief allows.
- Deep: warm TTFT 17.0 s / 19.8 s; 1667 tokens, 138 tok/s aggregate.
- Shallow (3 rounds): 347 / 37 / 243 tok/s. Round 2 maxgap 19.79 s and 19.80 s, on BOTH chats, same window (`a2.shallow.jsonl`, t 143243–143293). Under the 30 s limit.
- Short round: 2 rounds, 512 tokens each, about 243 tok/s, maxgap <= 0.09 s.

## M comparison (main, e4c59959f)
Run m2 (valid overlap): deep prompts started 10 s after the shallow chats (`DELAY=10`).
- Shallow: 39.9 / 160.0 / 265.1 tok/s (P: 347 / 37 / 243).
- Deep: 141.3 tok/s aggregate (P: 138).
- Short: 268 / 275 tok/s (P: 243).
- Round 2 maxgap: 0.142 s and 0.173 s. No stall in round 2.
- But round 1 shows a 19.74 s gap on shallow chat 1 during the deep read (chat 0: 0.067 s). Deep ttft 19.78 s.
- Reading: main also stalls ~20 s during the deep prompt read, so the stall comes from the prompt read, which both builds do. It hit one chat in round 1 on M, both chats in round 2 on P. The shapes differ, so the 19.8 s figure is not a clean P-vs-M match.
- Run m1 (first attempt, `delay 90 s`) did not overlap: the shallow chats had finished 90+ s before the deep prompts. Not used for the comparison (shallow 281 / 257 / 265, deep 207 tok/s).

## (b) --vram-reserve-mib 4096: NOT COVERED (two tries)
- b1 and b2 (P, identical flags): READY, then the expert cache shrank at load (4608 -> 4494, 5632 -> 5202, 00:44:24 / 00:49:02), and "pipe batch: off: experts are out of VRAM" from the first moment. "pipe batch: on" never appeared, no pipelined > 0 in 3 min, 0 ERR.
- Both tries are the same failure. The shallow chats and their windows never ran with the pipe on, so the "pipelined > 0 before the first X -> Y" condition cannot be met. The window at 4096 did not give the crossing during windows decoding.
- Result: (b) not covered. Keep (a) as the PASS.

## Why `on` does not return (a2)
- The pipe runs only when `pipe_experts_home()` is true (`src/models/qwen4exp/serve/batch.cpp:~168`, reason 7 = "experts are out of VRAM"). The gate is re-evaluated in round_begin.
- After the cache's tail is taken, the experts are not all home, so the gate stays off.
- The cache grows back only when `regrow_due_` is set (`slots.cpp:136,154`). That is set by `slot_kv_trim(0)` when an uncached slot is dropped (`batch_round.cpp:515-527`).
- In a2 the idle conversation stays in VRAM (`session_engine.cpp:400-430`), so no slot is dropped, `regrow_due_` never sets, and the cache stays at 5375. The source reading is from progress-handoff.txt; I did not re-read it.

## Files
- Logs: `a1.*`, `a2.*`, `m1.*`, `m2.*`, `b1.*`, `b2.*` in this folder (`*.shallow.jsonl`, `*.deep.jsonl`, `*.markers.txt`, `*.server.log`).
- Driver: `f2.sh` (gained an optional serve-flags argument for casea and a `DELAY` env var for the timed mode).
