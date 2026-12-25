# Raw results for the Dory 2.0 pull requests

- `parity-*.txt`: kernel tests. `bench-*.txt`: microbenches. The number in a name is the run order.
- `qwen27-*.txt`: `basalt-bench` on Qwen3.8-27B. `basalt-dory2-pr0` is main at `d4ea89540`, and the other name is the pull request's build.
- `dory-*.txt`: Dory 2.0 through `basalt serve`. Columns of the chat tables: loops, chats, prompt tokens, total tok/s, tok/s while every chat writes, tok/s of one chat, first token in seconds (median, worst), tokens, memory.
- In round 1 of `dory-parallel-chats.txt`, other tests ran on the same machine during the first group.
- `graphs/make.py` draws the graphs. The vLLM numbers in it come from an earlier session on the same card.
