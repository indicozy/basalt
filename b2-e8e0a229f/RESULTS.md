# B2 results: P = e8e0a229f (pr-1636-pipe-pr4), M = e4c59959f (main). Driver: f2.sh in this folder (F set here). Lock: gpu.lock. GPUs 0,1 (away mode). No code change, no rebuild.

## R1 (no flags): PASS
- a3 (P, pipe): rc 0, 0 ERR, no "did not finish". "pipe batch: on" 01:20:25; pipelined 418 in shallow round 1.
- Exactly one "chain B gave its VRAM" line (01:20:50): 234 MiB cuda0, 234 MiB cuda1 (bar 223). No expert cache X -> Y with Y < X in a3 or m3.
- Shallow tok/s 311.6 / 38.9 / 264.2 (round 2 maxgap 19.8 s, under 30 s). Not a bar, reported only.
- Deep 149.2 (m3 148.0, ratio 1.01). Short 262.0 (m3 259.4, ratio 1.01). Both >= 0.97 x m3.
- m3 (M, timed DELAY=10): rc 0, 0 ERR. Shallow 147.6 / 244.2 / 243.4, maxgap 0.345 s.

## R2 (--vram-reserve-mib 4096): give-back present, tok/s bars met
- b3 (P, pipe): rc 0, 0 ERR. "pipe batch: on" 01:24:52 (chain B warmed 160/198 MiB), "gave its VRAM" 01:24:54 (234 MiB cuda0, 234 MiB cuda1, 280 MiB reserve). Bar met at the first request.
- b3 shows 22 expert cache shrinks with Y < X (e.g. 3461 -> 3451); not a bar for R2, recorded here. Final cache line: the expert cache 3467 -> 3467.
- bm (M, timed DELAY=10, same flags): rc 0, 0 ERR. No pipe lines (M has no pipe). Final cache line: the expert cache 3539 -> 3539.
- Shallow tok/s b3 239.7 / 225.8 / 229.6 (mean 231.7) vs bm 22.6 / 120.3 / 162.8 (mean 101.9). Bar met (2.27x). bm round 1 maxgap 24.2 s.
- Short tok/s b3 170.5 / 134.3 (mean 152.4) vs bm 157.7 / 149.2 (mean 153.4): 0.993 x bm. Bar met.
- Deep (b3 130.4, bm 79.9): reported only.
- Engine-slice note: f2.sh's offset capture gave an empty b3 slice (the offset was stale). b3.engine-slice.txt was re-extracted from the shared engine.log by timestamp 01:24:30-01:29:00.

## R3: NOT RUN (skipped on the coordinator's change of plan; driver.sh not started).

## Logs
Folder: /mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb/b2-e8e0a229f (a3.*, m3.*, b3.*, bm.*, r1.done, r2.done, f2.log, progress.txt). mc_gap.py was copied from b1-d092d5cae (first R1 attempt failed on its missing copy; rerun, logs overwritten).
