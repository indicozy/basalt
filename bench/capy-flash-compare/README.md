# capy-flash vs Basalt on two RTX 5060 Ti

This folder has the scripts, raw results and report from a comparison of two engines on one machine. The engines are [capy-flash](https://github.com/ValerioDolci/capy-flash) with tensor parallel on 2 GPUs, and Basalt v0.7.3 with the layer split. The model is Qwen4-35B-A3B in NVFP4. All runs are from 2026-12-11.

Open `capy-flash-vs-basalt.html` in a browser for the full report. It has the code comparison, the measured tables and the list of tests.

## Main results

- Decode, chat / JSON / prose / 16K / 128K context, tok/s. capy-flash TP2 with MTP3: 222 / 350 / 192 / 232 / 203. Basalt split, spec 8: 203 / 405 / 164 / 196 / 164.
- Cold prompt read: Basalt reads 2.4 to 3 times faster. At 128K, its first token comes after 13.2 s, against 39.4 s for capy-flash.
- GPU time per decode round (Nsight Systems): Basalt does about 13 ms of GPU work per round over two cards that take turns, and each card is idle about half the round. capy-flash keeps both cards busy, but each card still does about 10 ms.
- Follow-up turn on a cached 4K chat, time to the first token for 32 new tokens: capy-flash 103 ms, Basalt 202 ms. From 512 new tokens, Basalt is faster.
- Basalt greedy output (temperature 0) changes between identical requests only when a prefix-cache hit and drafting happen together. Fresh serves and `--spec 0` repeat exactly.

## Hardware and software

- 2x RTX 5060 Ti 16 GB. GPU 0 is on PCIe Gen4 x8, GPU 1 on Gen4 x4. No P2P. 31 GB RAM.
- Basalt v0.7.3 (`fc721dec2`) with the jesdga Qwen4-35B-A3B-NVFP4 pack, int8 KV.
- capy-flash `80ec360391b4` with the `Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash` artifact. We built it with gcc 15 and nvcc 13.2 for `sm_120a`:
  `CC=gcc-15 CXX=g++-15 CUDAHOSTCXX=g++-15 cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=120a`
- Nsight Systems 2025.6.3. Power mode: stock.

## Folders

| Folder | What it holds |
|---|---|
| `t1/` | Head-to-head decode and prompt read (`run.sh`, `h2h.py`, `prompts.json`, results `A/B/C.jsonl`, `RESULTS.md`) |
| `basalt-spec/` | Basalt draft width sweep, spec 0 to 16, split and one card |
| `t2/` | Measurement pack M0: cost per round, peer mode, follow-up ladder, repeatability (`all.sh`, `run.sh`, `RESULTS.md`) |
| `prof/` | Nsight Systems profile and the per-category tables (`run.sh`, `summarize.py`, `RESULTS.md`) |
| `capy-mailbox/` | Microbenchmark of the capy-flash cross-GPU mailbox on this pair of cards |

Each folder has a `RESULTS.md` with the numbers and how we measured them.

## How to reproduce

1. Build capy-flash and download its artifact. Get Basalt v0.7.3 and the jesdga pack.
2. Edit the paths at the top of each `run.sh`. They point to our disks (`/mnt/ai_models/llm-bench/...`).
3. Remove or replace the local helpers in the scripts. `ai-resources` pins jobs to CPUs and GPUs, `flock .../gpu.lock` stops two GPU jobs from running together, and the ComfyUI `curl .../free` call frees VRAM. None of them changes the results.
4. Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1`.
5. Run `t1/run.sh`, `t2/all.sh` and `prof/run.sh`. Then run the aggregation scripts (`t1/agg.py`, `t2/agg_m0.py`, `prof/summarize.py`) to rebuild the tables.

We left out the raw Nsight captures (`*.nsys-rep`, `*.sqlite`) and the full kernel trace CSVs because of their size (24 MB to 340 MB each). `prof/run.sh` makes them again.
