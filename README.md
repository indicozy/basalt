# Evidence for basalt PR #1636

These are the raw runs behind the PR #1636 verdicts. The branch holds logs, client output, scripts and summaries. It holds no code.

- PR head: `88173c1d4` (branch `pr-1636-pipe-pr4`). Some runs used earlier heads. Each folder below says which.
- Base: `main` at `e4c59959f`.
- Earlier heads: `d092d5cae`, `e8e0a229f`, `e29ee1f1a`, `f51028a12`.
- Hardware: 2x NVIDIA RTX 5060 Ti 16 GB, each capped at 180 W. GPU 0 runs on a PCIe Gen4 x8 link. GPU 1 runs on Gen4 x4.
- Most runs used these serve flags: `--gpu 0,1 --gpu-mode split --kv int8 --max-running 4 --expert-cache 4608`. Runs that needed more context also set `--max-context 262144`.

## Folders

- `final-d092d5cae/`: Main against the PR at head `d092d5cae`. Arms M1-M4 run main, and arms P1-P4 run the PR. Cases are n1, n2, n4 and s3. Includes gate checks, batch logs, engine slices, `summary.txt`, `summary.json` and a chart.
- `b3-88173c1d4/`: Runs at head `88173c1d4`. R1 is `a5`, PR side only. R4 holds `r4c`, `r4m`, `r4c2` and `r4c3`, which test the deferred path. `final/` holds the full ABBA set at the PR head. The attempts `r4a` and `r4b` did not count, and `r4p1` to `r4p3` are kept as well. See `RESULTS.md`.
- `b2-e8e0a229f/`: Head `e8e0a229f` against main. R1 (no flags) passed. R2 (`--vram-reserve-mib 4096`) passed. R3 was not run. See `RESULTS.md`.
- `b1-d092d5cae/`: Head `d092d5cae` against main, with shallow, deep and short chats. Includes `a1`, the first client run, which had a flaw and was superseded. Also includes two `--vram-reserve-mib 4096` attempts that never reached the pipeline. See `RESULTS.md`.
- `f3-e29ee1f1a/`: Run-to-run noise study at head `e29ee1f1a`. Five starts per build, at 2 and 4 chats. Holds the reply-hash table (`table.txt`) and its script (`analyze.py`). See `RESULTS.md`.
- `f2-e29ee1f1a/`: Brief 8 at head `e29ee1f1a`. Covers eviction under the pipeline, a pipe-off pair (M against P), and a one-card attempt that was blocked. See `RESULTS.md`.
- `run2-f51028a12/`: The earlier GO run. Arms M1-M2 and P1-P2 cover n1, n2, n4 and s3. Includes `summary.txt`, `summary.json` and the batch check.

## Other files

- `SKIPPED.txt`: lists the files left out of this branch, by type. No file was over 5 MB.
- The home directory path was replaced with `~` in every text file.
