# Raw results for the Dory 2.0 pull requests

- `parity-*.txt`: kernel tests. `bench-*.txt`: microbenches. The number in a name is the run order.
- `qwen27-*.txt`: `basalt-bench` on Qwen3.8-27B. `basalt-dory2-pr0` is main at `d4ea89540`, and the other name is the pull request's build.
- `dory-*.txt`: Dory 2.0 through `basalt serve`. Columns of the chat tables: loops, chats, prompt tokens, total tok/s, tok/s while every chat writes, tok/s of one chat, first token in seconds (median, worst), tokens, memory.
- In round 1 of `dory-parallel-chats.txt`, other tests ran on the same machine during the first group.
- `graphs/make.py` draws the graphs. Its vLLM numbers at 1 to 8 chats, for drafts and for long prompts come from an earlier session on the same card.
- `vllm-chats.txt`: vLLM at 16 to 64 chats, same columns as the chat tables.
- `m1-*.txt`: the build with the MXFP8 tensor-copy kernels. `old` is `59d432b03`, `new` has the new kernels. `m1-dory-abba*.txt` lists its runs in the order old, new, new, old for each setting. In `m1-dory-checks.txt` the join check did not start because its port was taken; `m1-join.txt` is its rerun.
- `graphs/` uses the `m1-*` files. The files without `m1-` are from the build before these kernels.
