#!/usr/bin/env python3
"""Concurrent multi-chat benchmark for a running OpenAI-compatible server (stdlib only).

Chat i gets its own slice of the corpus (offset i*chars, chars = depth_tokens*2.55) as the
system message, with the header x-session-id: mc-<label>-<i>. Warm: each chat in turn with
max_tokens 16. Then each round all N follow-ups start together behind a barrier
(temperature 0, max_tokens 1024); each reply stays in its chat's history, so chats grow.
Tokens: usage.completion_tokens from the stream if present, else the count of text chunks.
Output: one JSON line per chat per round, plus one aggregate line per round, appended to --out.
With --stagger S (seconds), chat k waits k*S seconds after chat 0 starts, instead of the barrier.
"""

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.request

QUESTIONS = [
    "Summarize the opening part of this text in one paragraph.",
    "List the three main names or terms that appear in the text and say what each one means.",
    "Pick one passage from the text and explain its argument in your own words.",
    "What is the most surprising claim in the text? Quote a short phrase to support it.",
    "Write a short outline of the text with four headings.",
    "Which part of the text would you cut first, and why?",
    "Give two questions a reader of this text should ask next.",
    "Describe the tone of the text and point to one sentence that shows it.",
]


def stream(url, messages, max_tokens, sid, timeout_s=3600):
    """One streaming chat request. Returns times (perf_counter) and the reply text."""
    body = {"model": "default", "messages": messages, "stream": True, "temperature": 0,
            "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream", "x-session-id": sid})
    content, reasoning, chunks, usage = [], [], 0, None
    t_first = None
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or "")
    t_end = time.perf_counter()
    tokens = usage["completion_tokens"] if usage and usage.get("completion_tokens") is not None else chunks
    text = "".join(content) or "".join(reasoning)
    return {"t0": t0, "t_first": t_first if t_first is not None else t_end, "t_end": t_end,
            "tokens": tokens, "usage": bool(usage), "text": text}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, help="number of concurrent chats")
    ap.add_argument("--depth-tokens", type=int, required=True, help="corpus slice per chat, in tokens (x2.55 chars)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True, help="JSONL file (overwritten)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--stagger", type=float, default=0.0,
                    help="request k starts k*S seconds after request 0 (0 = all start together behind a barrier)")
    ap.add_argument("--out-hashes", help="one line per chat and round: round chat sha256 (full hex), overwritten")
    a = ap.parse_args()

    chars = int(a.depth_tokens * 2.55)
    with open(a.corpus, encoding="utf-8", errors="replace") as f:
        corpus = f.read(a.n * chars)
    if len(corpus) < a.n * chars:
        sys.exit(f"corpus too short: need {a.n * chars} chars, have {len(corpus)}")
    sids = [f"mc-{a.label}-{i}" for i in range(a.n)]
    hist = [[{"role": "system", "content": corpus[i * chars:(i + 1) * chars]},
             {"role": "user", "content": QUESTIONS[0]}] for i in range(a.n)]

    for i in range(a.n):  # warm, one chat after another
        r = stream(a.url, hist[i], 16, sids[i])
        hist[i].append({"role": "assistant", "content": r["text"]})
        print(f"warm chat {i}: ttft {r['t_first'] - r['t0']:.2f}s")

    hf = open(a.out_hashes, "w") if a.out_hashes else None
    # probe copy: every reply's text goes to <out without .jsonl>-text.jsonl (overwritten)
    tf = open(a.out[:-6] + "-text.jsonl" if a.out.endswith(".jsonl") else a.out + "-text.jsonl", "w")
    with open(a.out, "w") as out:
        for rnd in range(1, a.rounds + 1):
            q = QUESTIONS[rnd % len(QUESTIONS)]
            for i in range(a.n):
                hist[i].append({"role": "user", "content": q})
            barrier = threading.Barrier(a.n)
            res = [None] * a.n

            def worker(i):
                try:
                    if a.stagger > 0:
                        time.sleep(i * a.stagger)
                    else:
                        barrier.wait(timeout=600)
                    res[i] = stream(a.url, hist[i], a.max_tokens, sids[i])
                except Exception as e:  # recorded below, run is then stopped
                    res[i] = {"error": repr(e)}

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(a.n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            errors = [i for i, r in enumerate(res) if r is None or "error" in r]
            for i, r in enumerate(res):
                if i in errors:
                    out.write(json.dumps({"label": a.label, "n": a.n, "i": i, "round": rnd,
                                          "error": (r or {}).get("error", "no result")}) + "\n")
                    continue
                dt = r["t_end"] - r["t_first"]
                sha = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
                print(f"HASH {a.label} round {rnd} chat {i} {sha[:16]}")
                if hf:
                    hf.write(f"{rnd} {i} {sha}\n")
                    hf.flush()
                out.write(json.dumps({
                    "label": a.label, "n": a.n, "i": i, "round": rnd, "tokens": r["tokens"],
                    "usage_tokens": r["usage"], "ttft": round(r["t_first"] - r["t0"], 4),
                    "t_first": r["t_first"], "t_end": r["t_end"], "sha256": sha,
                    "tps": round((r["tokens"] - 1) / dt, 3) if dt > 0 and r["tokens"] > 1 else None}) + "\n")
                tf.write(json.dumps({"label": a.label, "round": rnd, "i": i, "text": r["text"]}) + "\n")
                tf.flush()
                hist[i].append({"role": "assistant", "content": r["text"]})
            if errors:
                out.flush()
                if hf:
                    hf.close()
                sys.exit(f"round {rnd}: chats {errors} failed")
            total = sum(r["tokens"] for r in res)
            span = max(r["t_end"] for r in res) - min(r["t_first"] for r in res)
            agg = total / span if span > 0 else None
            out.write(json.dumps({"label": a.label, "n": a.n, "round": rnd, "agg": True, "tokens": total,
                                  "span": round(span, 4), "agg_tps": round(agg, 3) if agg else None}) + "\n")
            out.flush()
            per = ", ".join(f"{r['tokens'] / max(r['t_end'] - r['t_first'], 1e-9):.1f}" for r in res)
            print(f"round {rnd}: {total} tokens in {span:.1f}s = {agg or 0:.1f} tok/s; per chat: {per}")
    if hf:
        hf.close()
    tf.close()


if __name__ == "__main__":
    main()
