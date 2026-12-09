# F2 results (brief 8) on PR head e29ee1f1a, main e4c59959f

Pack: Qwen4-35B-A3B-NVFP4.basalt. Base flags (f2.sh): `--gpu 0,1 --gpu-mode split --kv int8 --max-running 4 --expert-cache 4608`.
GPUs: PCI_BUS_ID order, gpu.lock held per job. Mode away, CPUs 0-19. No ComfyUI. Logs in this folder (ID.server.log, ID.markers.txt, ID.txt, ID.jsonl).

## 1. Eviction under the pipeline: PASS (with a caveat)
- Ceiling is 5 x --max-context in every probe with chain B on (p0 98304 -> 491520; p5 131072 -> 655360; p6 262144 -> 1310720). Four full sessions (4 x max-context) never exceed it, so max-context alone does not reach eviction.
- p7 `--max-context 262144 --vram-reserve-mib 6144`: `pipe batch: off: experts would leave VRAM (CUDA0)` at load, ceiling 1006080 < 1048576 full. Eviction reachable.
- e1: `--max-context 262144 --vram-reserve-mib 6144`, N=4, depth 254000, 2 rounds, 1024 max tokens. rc 0, server stopped by PID, 0 ERR lines, no "staged window did not finish".
  - Key lines: `elastic KV: 200192 cells backed (+986 MiB), the expert cache 4047 -> 3145 slots`; down to `expert cache 868 -> 848`; `KV pool: slot 0's idle conversation of 199847 tokens stays in VRAM`.
  - Replies complete (round 1 3043 tokens, round 2 3797 tokens; 10 jsonl rows).
- Caveat: the literal line "taking the cache's tail" is not in the log. The eviction shows as the "expert cache X -> Y slots" lines. The pipeline was already off at load, so there is no "pipe batch: on" return, and the cache did not regrow after the chats (not checked after stop).

## 2. Pipe-off pair, M vs P (n1, n2; 3 rounds; depth 32768; flags `--max-context 262144 --vram-reserve-mib 6144`): PASS
| run | rc | mean window ms (batch lines) | tok/s per round |
|---|---|---|---|
| M n1 | 0 | 15.31 | 153.1, 147.8, 134.6 |
| P n1 | 0 | 15.02 | 160.5, 152.6, 158.2 |
| M n2 | 0 | 18.20 | 190.3, 193.8, 193.5 |
| P n2 | 0 | 17.87 | 199.7, 208.4, 196.0 |
- P log: `pipe batch: off: experts would leave VRAM (CUDA0)`. No ERR.
- Swaps: the head logs only the mode line `adaptive swaps exchange them with the GPU cache (no file reads)`. No swap count is printed, so "swaps > 0" is not shown in either build.
- Small numbers, one run each: no real speed claim.

## 3. One card n2 (M vs P, `--kv int8 --max-running 4`): BLOCKED
- Attempt: f2.sh client with extra `--gpu 0`. Both servers died at startup: `gpu-mode split: gpu names one card (gpu "0"); a mode needs two or more`.
- f2.sh hardcodes `--gpu-mode split`, and the serve help says the mode is required with two or more cards (none is listed for one card).
- A direct test of other one-card gpu-mode values was denied by the auto-mode classifier and was not run. No further GPU jobs were started for this case.
- Next step needs a decision: either a one-card path in f2.sh (a change to the driver) or permission for a direct serve test under gpu.lock.

## Not reachable / not run
- None of the three probes reached eviction without the reserve. The reserve was needed, and it sets the pipeline off at load.
