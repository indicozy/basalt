# Nsight profile, one decode window per engine (Qwen4-35B-A3B NVFP4, 2 GPUs, RTX 5060 Ti x2)

Window: conv chat (600 max tokens) + prose (600 max tokens) inside the nsys capture, after a 32-token warm-up. 1200 completion tokens per engine. Rounds: capy = NINFER_QWEN4_ROUND_LOG lines; basalt = server decode_windows.

## Disclosures
- **capy eager run** (`capyeager.*`, `run-capy-eager.sh`): `ninfer-serve --no-cuda-graph` (flag confirmed in its help). Kernel categories and busy/idle below come from this run. Eager launches inflate wall time, so the true per-round time comes from the graph-mode capture (`capy.*`, below).
- **capy graph run** (`capy.*`, `run.sh`): nsys `--cuda-graph-trace=graph`. Kernel rows are incomplete in this capture (1038 recurrent_fold kernels for 513 rounds), so its kernel categories are not used. Only the CUPTI graph-trace rows are used (519 rows, all on GPU 0; one per decode round). GPU 1 has no graph rows, so its graph-mode numbers are not available.
- Under nsys, decode is slower than unprofiled. Measured nsys-run tok/s: capy eager chat 151.3 / prose 136.1; capy graph-mode chat 176.2 / prose 161.0; basalt chat 211.9 / prose 153.9. Unprofiled baseline not re-measured in this run (see t1).
- Classifier is name-based (`prof/summarize.py`, regex per kernel name). Mapping choices: `native_q8p_chain`, `combine_stream_*`, `finish_small_down`, `group_resident`, `combine` (basalt) → MoE; `bf16_f32_mmvf*`, `native_small_q80`, `native_mmvq*`, `native_q80_mma` (basalt) → dense/shared MLP; `seg_conv`, `gates_kernel` → GDN; `window_ids` and capy `proposal_remap` → draft; `mask_unmapped` → lm head. capy `hc_up_mix` / `hc_down` / `hyper_connection_*` (hyper-connection residual mixing) → norms/elementwise. That category is large on capy: about 2.0 ms/round/GPU of it is hc_* kernels.
- Shares are % of kernel time per GPU (memcpy excluded). Busy = union of kernel and memcpy intervals; idle = window span - busy; span = first to last GPU activity across both GPUs.
- Basalt uses `--gpu-mode split` (not TP mailbox), so the cross-GPU row is different in nature from capy's.
- Memset is folded into a separate row (tiny).

## capy-flash tp2, eager (--no-cuda-graph), kernel ms per round (514 rounds, 2.335 tok/round)
| category | GPU0 ms/rd | GPU0 share% | GPU1 ms/rd | GPU1 share% |
|---|---|---|---|---|
| attention | 0.250 | 2.3 | 0.235 | 2.2 |
| GDN/linear-attn | 0.473 | 4.3 | 0.418 | 3.9 |
| MoE experts | 3.241 | 29.4 | 3.331 | 31.0 |
| router/gating | 0.708 | 6.4 | 0.663 | 6.2 |
| dense/shared MLP | 3.848 | 34.9 | 3.703 | 34.5 |
| norms/elementwise (incl. hc_*) | 2.395 | 21.7 | 2.313 | 21.5 |
| lm head/sampling | 0.043 | 0.4 | 0.014 | 0.1 |
| draft | 0.007 | 0.1 | 0.003 | 0.0 |
| cross-GPU hand-off/all-reduce | 0.056 | 0.5 | 0.053 | 0.5 |
| memcpy H2D | 0.367 | - | 0.538 | - |
| memcpy D2H | 0.245 | - | 0.620 | - |
| memcpy D2D | 0.003 | - | 0.003 | - |
| other | 0.000 | 0.0 | 0.000 | 0.0 |
| **busy ms/round** | **10.225** | | **10.486** | |
| **idle ms/round** | **6.191** | | **5.930** | |
Window 8437.6 ms; busy 62.3% (GPU0) / 63.9% (GPU1).

## capy-flash tp2, graph mode (true round time, from CUPTI graph-trace rows)
- Window 7199.3 ms, 513 rounds, 14.03 ms wall per round. 519 graph launches on GPU 0, one per round.
- GPU 0: graph busy 13.67 ms/round (mean graph 13.51 ms per launch); busy 99.0%; idle 0.14 ms/round.
- GPU 1: no graph rows in this capture; not measured.

## basalt split, kernel ms per round (513 rounds, 2.339 tok/round; no rerun)
| category | GPU0 ms/rd | GPU0 share% | GPU1 ms/rd | GPU1 share% |
|---|---|---|---|---|
| attention | 0.110 | 1.3 | 0.308 | 3.2 |
| GDN/linear-attn | 0.242 | 2.8 | 0.256 | 2.7 |
| MoE experts | 3.263 | 37.7 | 3.716 | 39.0 |
| router/gating | 0.086 | 1.0 | 0.107 | 1.1 |
| dense/shared MLP | 3.635 | 42.0 | 4.355 | 45.7 |
| norms/elementwise | 0.682 | 7.9 | 0.703 | 7.4 |
| lm head/sampling | 0.030 | 0.3 | 0.011 | 0.1 |
| draft | 0.091 | 1.0 | 0.072 | 0.8 |
| cross-GPU hand-off (wait_flag_ge) | 0.522 | 6.0 | - | 0.0 |
| memcpy H2D | 0.014 | - | 0.010 | - |
| memcpy D2H | 0.013 | - | 0.044 | - |
| memcpy D2D | 0.010 | - | 0.000 | - |
| other | 0.000 | 0.0 | 0.000 | 0.0 |
| **busy ms/round** | **6.340** | | **6.595** | |
| **idle ms/round** | **7.092** | | **6.836** | |
Window 6890.5 ms (13.43 ms wall per round); busy 47.2% (GPU0) / 49.1% (GPU1).

"other" is 0.0% on both GPUs for both engines (target < 10%).

## Files
- prof/RESULTS.md (this file); prof/summary-capyeager.v2.txt, prof/summary-basalt.v2.txt (per-GPU tables and top kernel names)
- prof/graph_rounds.py (graph-trace round numbers), prof/run-capy-eager.sh (eager capture driver)
- Reports: prof/capyeager.nsys-rep (104 MB, kept under 1 GB), prof/capy.nsys-rep, prof/basalt.nsys-rep
