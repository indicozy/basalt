# B3 results (P = basalt-pr1636 @ 88173c1d4, M = basalt-main-new @ e4c59959f)

## R1 (a5, P only, casea pipe): PASS
rc 0, 0 ERR, no "did not finish". One give-back line 01:42:24 "chain B gave its VRAM" 234 MiB cuda0 / 234 MiB cuda1
(280 MiB reserve; bar 223). 0 expert cache shrinks (m3 also 0). Deep 149.0 vs m3 148.0 tok/s (1.01x).
Short mean 277.9 vs m3 259.4 (1.07x). Shallow round 2 maxgap 19.8 s (bar < 30 s). Files: a5.*.

## R4 (deferred-path proof, recipe in research/basalt-prs/1636-losing-case-fable.md)
Attempts r4a/r4b (log-probe tries, reserve 6500-6800) failed: prompts rejected, or pipe batch off at start. Not counted as R4 runs.

| run | side | reserve | rounds | rc | ERR | pipelined>0 | crossing | path | tok/s r1 / r50 / r100 |
|---|---|---|---|---|---|---|---|---|---|
| r4c | P | 2930 | 100 | 0 | 0 | 68 lines | none in 100 rounds | none | 338.6 / 320.0 / 380.3 |
| r4m | M | 2930 | 100 | 0 | 0 | n/a (M has no pipe batch) | none | none | 256.6 / 232.6 / 425.0 |
| r4c2 | P | 3230 | stopped at round 32 (by PID) | 1 | 0 | 0 before crossing | 02:33:35, round 1 | immediate | not comparable |

- r4c2 crossing lines (engine.log, 02:33:35): `slot 2 grows +80 MiB past 58 MiB free beside 2 other slots' cells`, then
  `pipe batch: off: chain B gave its VRAM to the KV (234 MiB cuda0, 234 MiB cuda1, 280 MiB of reserve)`. No `expert cache 5632 -> Y`
  line, so the deferred path did not run. Chain B gave the VRAM during round 1, so the pass bars fail. Rule: round-1 crossing -> reserve -150.
- r4c2 was stopped by PID at round 32 (the verdict could not change). The client then failed on the stopped server (expected).
- Hashes: r4c vs r4m first differ at line 11 (round 6, chat 0), before any crossing. Per the recipe that says nothing about R4.
- r4c3 (P, reserve 3080, the last allowed P run) was queued and then cancelled before it started. Not run.

Status: R4 NOT PASSED. Deferred path not seen. Immediate path seen once (r4c2, round 1).
Other job: `run.sh` in rb/n32-88173c1d4 (not ours) held gpu.lock at 02:36-02:38.

## R4, last try: r4c3 (P 88173c1d4, --max-context 262144 --vram-reserve-mib 3080, 2 chats, depth 8000, 100 rounds, 1024 max tokens)

- rc 0, 0 ERR, no `kept rows do not match`, no `did not finish`, 300 replies.
- Crossing at 02:52:08, mid-decode, with the pipeline running (the batch line printed with it shows `pipelined 387`):
  `elastic KV: slot 2 grows +4 MiB past 0 MiB free beside 1 other slots' cells; taking the cache's tail toward its 340-slot floor`,
  then at once `pipe batch: off: chain B gave its VRAM to the KV (234 MiB cuda0, 234 MiB cuda1, 280 MiB of reserve), until a restart`,
  then `elastic KV: 22184 cells backed (+4 MiB), the expert cache 5632 -> 5632 slots`. No expert slot was lost.
- Path: immediate (no window of chain B was unkept at the crossing). The deferred path (B1 fix) was not seen in any run
  (r4c, r4c2, r4c3); it is guarded by code and reviewed, not exercised.
