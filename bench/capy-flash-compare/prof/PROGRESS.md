# Nsight profile of one decode round pair: progress (handoff)

Date: 2026-12-11. Owner brief: profile chat (conv) + prose (600 tok) per engine, per-GPU busy/idle and ms per round by category.

## Done
- prof/run.sh (driver, flock gpu.lock, freegpu, waitmode/waitmem). Runs capy then basalt, then nsys stats + summarize.py. Last run finished: capy and basalt captures exist, run.done not yet written at handoff time check.
- prof/client.py: warm-up (conv, 32 tok), then conv and prose at 600 tok inside the capture; counts rounds (capy: deltas of NINFER_QWEN4_ROUND_LOG lines; basalt: decode_windows from server timings).
- Reports: prof/capy.nsys-rep (1.5 MB), prof/basalt.nsys-rep (23.7 MB). Stats CSVs prof/<engine>_cuda_gpu_{kern_sum,mem_time_sum,api_sum,trace}.csv. Basalt summary: prof/summary-basalt.txt.
- Measured under nsys: capy chat 176 tok/s (205 rounds), prose 161 tok/s (308 rounds). Basalt chat 212 tok/s (196 rounds), prose 154 tok/s (317 rounds). Basalt warm-up 17.95 s wall (first req).

## Rejected / failed
- capy with `--cuda-graph-trace=node`: server crashed during warm-up, cudaGraphLaunch illegal address at decode_graph.cpp:161 (log in prof/failed-attempt1/capy.server.log). Not relaunched (two-attempt rule).
- capy with `--cuda-graph-trace=graph` (used for the capture): capture is incomplete. 1.6% busy in a 7.2 s window, 1038 recurrent_fold kernels for 513 rounds (expected about 15k). Capy busy/idle and per-round numbers from cuda_gpu_trace are NOT valid.
- A first driver attempt failed on env ordering (env var after $(ai-resources prefix)); fixed.

## In flight
- Nothing running. No servers left by me. Driver waited on t2 job holding gpu.lock (other agent, not mine).

## Next steps
1. capy: read CUPTI_ACTIVITY_KIND_GRAPH_TRACE (519 rows) in prof/capy.sqlite (python sqlite3; sqlite3 CLI absent) to get graph-level busy/idle; union with kernel rows per device.
2. summarize.py classifier fixes: drop bare `gate` from router regex; GDN before router; MoE for gate_up/down_tma/grouped_up/down_small/moe_bank; dense for dense_sk; memcpy match "[CUDA memcpy Host-to-Device]" / "Device-to-Host" (current HtoD/DtoH test sends all to D2D); prefill namespace (basalt::prefill::*) as its own category; basalt "other" is 56% on GPU 0, print its top names and iterate.
3. Verify capy round-log line = round: `cut -c1 prof/capy.round.log | sort | uniq -c`.
4. Decide capy eager vs graph measurement (lead's call); check ninfer-serve help for a no-graph switch.
5. Write prof/RESULTS.md with disclosures: capy graph-trace=graph, --duration 150 + SIGINT, nsys overhead tok/s vs t1 baseline.
6. Cleanup: no processes of mine remain; VRAM back to ~670 MiB (check).

## State to carry
- Lock: prof/run.sh uses /mnt/ai_models/llm-bench/evals/gpu.lock; t2 job (t2/all.sh) holds it at times.
- Client timings: prof/capy.client.json, prof/basalt.client.json.
- Not committed (prof/ is outside the git repo).

## Update 2026-12-11 (second agent)
- Eager capy capture done: prof/capyeager.* (run-capy-eager.sh, --no-cuda-graph). Stats exported; summary-capyeager.v2.txt.
- summarize.py classifier fixed: other = 0.0% on both GPUs for both engines (summary-*.v2.txt). Old v1 kept only in summary-*.txt.
- graph_rounds.py: capy graph-mode round time from CUPTI graph rows (GPU0 13.67 ms/round, GPU1 not in graph rows).
- prof/RESULTS.md written. Remaining caveats are in RESULTS.md "Disclosures".
- No processes of mine running. Lock released.
