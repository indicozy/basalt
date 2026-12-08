# #1595 v2 evidence (2026-12-09, powermode quiet, away, 2x RTX 5060 Ti 16 GB)

Bins: M = main 4d6b72839, N = PR v2 a7abab7da, P = N with aa797c659 (adaptive swaps) reverted, O = old series (cf9a5eafb..dbde0157a) on 4d6b72839.
serve/ differs between M and N only in serve/tests/test_engine_info.py (same python server).

| run | bin | ctx | rc | cold tok/s | follow-up tok/s (median, n) | ms/window (win-weighted) | avg T | PCIe share | reply hashes (first 8 hex) | errors | Xid | power | client/ask |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1-1-M | M | 987K | 0 | 65.26 | 64.58 (n=8) | 33.18 (866 win) | 3.61 | 0 (no routed counts) | ddf74389 2c41b0a1 caf9c211 f2649b9b 63badcd0 9c8ef530 d327a3b2 0d3dd4f3 c867c400 | 0 | 0 | quiet | ok/ok |
| s1-2-P | P | 987K | 0 | 45.52 | 56.58 (n=8) | 35.19 (953 win) | 3.04 | 4.8 % | aeedf6a3 3b898ced b0469078 d1cfbb59 f296b0d7 f9206ef1 576fc042 ce6e5762 d3b8f338 | 0 | 0 | quiet | ok/ok |
| s1-3-N | N | 987K | 0 | 57.56 | 77.81 (n=8) | 23.72 (980 win) | 3.00 | 0.3 % | cb0731d9 26143d1f b884eae9 a0ffaaf5 6eb02972 addd4f82 d9935031 54417fa4 b660d043 | 0 | 0 | quiet | ok/ok |
| s1-4-N | N | 987K | 0 | 51.24 | 75.91 (n=8) | 24.38 (980 win) | 3.00 | 0.3 % | cb0731d9 26143d1f b884eae9 a0ffaaf5 6eb02972 addd4f82 d9935031 54417fa4 b660d043 | 0 | 0 | quiet | ok/ok |
| s1-5-P | P | 987K | 0 | 53.13 | 57.09 (n=8) | 34.71 (953 win) | 3.04 | 4.8 % | aeedf6a3 3b898ced b0469078 d1cfbb59 f296b0d7 f9206ef1 576fc042 ce6e5762 d3b8f338 | 0 | 0 | quiet | ok/ok |
| s1-6-M | M | 987K | 0 | 64.61 | 64.44 (n=8) | 33.21 (866 win) | 3.61 | 0 (no routed counts) | ddf74389 2c41b0a1 caf9c211 f2649b9b 63badcd0 9c8ef530 d327a3b2 0d3dd4f3 c867c400 | 0 | 0 | quiet | ok/ok |
| s3-1-M | M | 131K | 0 | 153.69 | 166.95 (n=8) | 14.59 (846 win) | 3.38 | 0 (no routed counts) | 854b0200 ea34445f 9e3dd849 19e58440 7b850ba0 8a25b2c3 13d8b376 9091bb4a 5319b122 | 0 | 0 | quiet | ok/ok |
| s3-2-N | N | 131K | 0 | 164.02 | 171.41 (n=8) | 14.61 (857 win) | 3.36 | 0 (no routed counts) | 8ce3c26f 81d336b8 1ef827dd cb562ed8 3ad31de1 1a4ee1bc 73a3a6e9 50e5a582 ee72ac85 | 0 | 0 | quiet | ok/ok |
| s3-3-N | N | 131K | 0 | 162.86 | 174.02 (n=8) | 14.62 (857 win) | 3.36 | 0 (no routed counts) | 8ce3c26f 81d336b8 1ef827dd cb562ed8 3ad31de1 1a4ee1bc 73a3a6e9 50e5a582 ee72ac85 | 0 | 0 | quiet | ok/ok |
| s3-4-M | M | 131K | 0 | 161.47 | 176.28 (n=8) | 14.52 (857 win) | 3.36 | 0 (no routed counts) | 8ce3c26f 81d336b8 1ef827dd cb562ed8 3ad31de1 1a4ee1bc 73a3a6e9 50e5a582 ee72ac85 | 0 | 0 | quiet | ok/ok |

## Verdicts

- I-1 (O vs N, 987K, --reproducible, cold + 3 follow-ups): identical reply hashes, PCIe share 0.5 % both, 429 windows both. Dropping the five commits changes nothing on this model. PASS.
- Tail lines: M logs "the device-planned MoE tail is off: an expert format the kernels do not cover" on both stages; N and O log "not needed: every expert is resident" at start (elastic KV starts resident).
- S-1 987K, follow-up decode median tok/s: M 64.58 / 64.44, P 56.58 / 57.09, N 77.81 / 75.91. N vs M: +19.1 % (mean 76.86 vs 64.51). P vs M: -11.9 %. N vs P: +35 %. Spread: M 0.2 %, N 2.5 % (over the 2 % flag), P 0.9 %. ms/window: M 33.2, P 35.0, N 24.0. Replies identical within each bin. Client medians; pooled decode windows (the body's method, see 1595-pr-texts-round2.md): M 75.2 / 75.1, P 63.3 / 64.3, N 90.9 / 86.9, N vs M +18 %. Earlier runs were quiet mode too. PCIe column above is unreliable: hit-rate lines give M 11.2 %, P 10.8 %, N 0.2 %.
- S-3 131K: follow-up median M 166.95 / 176.28, N 171.41 / 174.02; ms/window 14.5-14.6 for all. No loss. Hashes: s3-2-N, s3-3-N, s3-4-M identical; s3-1-M (first serve of the session, no --reproducible) differs.
- I-2 greedy identity (tools/greedy_identity.py, 3 requests, 900 tokens):
  - M vs N, split, --expert-cache 4864 (the rb4 E3a form): IDENTICAL (g/i2x/a-MN-rb4form.log).
  - O vs N, same + --max-context 262144 --max-running 4: IDENTICAL (g/i2x/b-ON-4slot.log).
  - M vs M, 4-slot form: IDENTICAL (determinism control).
  - M vs N, 4-slot form: DIFFERS at token 0 of one request (g/i2.log). Cause: placement, not code path. With 4 x 262144 fixed slots M has 6358 of 10240 experts resident (rest on the CPU tier); N's elastic KV leaves all 10240 resident. CPU and GPU expert dots round differently. The PR before today's change (O) gives the same tokens as N, so this is the elastic KV's placement, not the change for the review.
