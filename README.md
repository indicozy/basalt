# Raw results for the Dory 2.0 pull requests

- `parity-*.txt`: kernel tests. `bench-*.txt`: microbenches. The number in a name is the run order.
- `qwen27-*.txt`: `basalt-bench` on Qwen3.8-27B. `basalt-dory2-pr0` is main at `d4ea89540`, and the other name is the pull request's build.
- `dory-*.txt`: Dory 2.0 through `basalt serve`. Columns of the chat tables: loops, chats, prompt tokens, total tok/s, tok/s while every chat writes, tok/s of one chat, first token in seconds (median, worst), tokens, memory.
- In round 1 of `dory-parallel-chats.txt`, other tests ran on the same machine during the first group.
- `graphs/make.py` draws the graphs. Its vLLM numbers at 1 to 8 chats and for long prompts are in `m2-vllm-earlier.txt`.
- `vllm-chats.txt`: vLLM at 16 to 64 chats, same columns as the chat tables.
- `m1-*.txt`: the build with the MXFP8 tensor-copy kernels. `old` is `59d432b03`, `new` has the new kernels. `m1-dory-abba*.txt` lists its runs in the order old, new, new, old for each setting. In `m1-dory-checks.txt` the join check did not start because its port was taken; `m1-join.txt` is its rerun.
- `graphs/` uses the `m1-*` files. The files without `m1-` are from the build before these kernels.
- `m2-*.txt`: the last round, after the review fixes.
  - `m2-qwen27-fx-window-*` and `m2-qwen27-fx-fold-*`: `basalt-bench` in ABBA order. `new-main` is main at `2fefceb0d`, `fx-window` is `08183acd1`, `fx-fold` is `cd981619c` (branches `measured-window` and `measured-fold`). The last lines are the engine's own, and windows = tokens generated - drafts accepted, so ms per window = time / windows.
  - `m2-hashes-*`: output hashes of the window products on main, on #4610 (`fx-window`, with the test file of #4647) and on #4647 (`fx-mxfp8`).
  - `m2-quality-*`: the quality suite's reports. The SHA-256 sums are in `m2-quality-sha256.txt`. `bf16-weights` is the pack of the BF16 release.
  - `m2-forward-references.txt`: Dory against the logits of `make_reference.py`. `m2-dory-checks.txt`: parity, references, many chats and joining chats.
  - `m2-stack-sizes.txt`: `tools/check_spills.py` on main and on each branch. `m2-compile-times.txt`: each kernel file alone.
  - `m2-vllm-drafts.txt`, `m2-vllm-earlier.txt`: vLLM with drafts, and vLLM at 1 to 8 chats and with long prompts, with the server's flags.
