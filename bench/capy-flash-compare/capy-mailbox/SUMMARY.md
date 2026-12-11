# capy-flash mailbox probe on 2x RTX 5060 Ti (2026-12-11)

Probe: capy-flash tools/tp2/mailbox_probe.cu at HEAD 80ec360 (v0.17.5). Sources copied here (tp2/, src/).
Build: `nvcc -O2 -std=c++20 -arch=sm_120a -ccbin /usr/bin/g++-15 -Isrc -o build/mailbox_probe tools/tp2/mailbox_probe.cu`
(nvcc 13.2.86; system g++ 16 is rejected). Driver 620.73.04. Run under flock gpu.lock, away mode, power mode quiet.
Links: GPU0 01:00.0 Gen4 x8; GPU1 05:00.0 Gen4 x4 (max x16). No P2P.

| run | args | mailbox us/exchange | copies us/exchange |
|---|---|---|---|
| default | 10 KiB, chain 128 | 6.7 | 23.0 |
| rev | devices 1 0 | 6.6 | 22.8 |
| work20 | 20 us of compute between exchanges | 9.0 | 23.3 |
| timed | 10 KiB per-phase | rank0 5.71 (poll 3.49), rank1 5.46 (poll 2.35) | - |
| sweep | best variant per payload | 4 KiB 4.84 · 10 KiB 6.68 · 40 KiB 16.44 | - |

All exit 0, all sweep variants bit-exact, startup exchange 0.031 ms -> mailbox usable.

Meaning: capy-flash does two exchanges per layer per forward (verify round), so Qwen4-35B-A3B (40 layers) needs about 80
per ROUND (one round yields ~3 tokens with MTP3). At 7-16 us that is ~0.7-1.3 ms per round on our pair; an 8-row DFlash2
verify (~64-80 KiB per exchange, beyond the sweep) is ~2 ms per round [estimate]. capy-flash's own 2x5070 Ti figures:
3.7 us at 10 KiB, 9.5 us at 80 KiB. The x4 link does not hurt much at these sizes:
the cost is latency, not bandwidth.
