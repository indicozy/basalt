# Decode basalt bench fixtures (chat-templated Qwen ids) to messages; build depth prompts from corpus.
import sys, json, re, os
sys.path.insert(0, "/mnt/ai_models/llm-bench/src/basalt/tools")
sys.path.insert(0, "/mnt/ai_models/llm-bench/src/basalt")
from model_file import ModelFile
import tokenizer as T
PACK = "/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt"
BENCH = "/mnt/ai_models/llm-bench/src/basalt/data/bench"
OUT = "/mnt/ai_models/llm-bench/evals/capy-compare/t1"
mf = ModelFile(PACK)
files = {}
for n in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json"):
    if "tokenizer/" + n in mf.sections:
        files[n] = mf.read("tokenizer/" + n)
vocab = json.loads(files["vocab.json"].decode())
tokens = [None] * len(vocab)
for t, i in vocab.items():
    tokens[i] = t
pre = json.loads(files["tokenizer.json"].decode()).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
tok = T.Tokenizer(tokens, files["merges.txt"].decode().replace("\r\n", "\n").split("\n"), json.loads(files["token_type.json"]), pre=pre)
print("tokenizer ok, vocab", len(vocab), file=sys.stderr)
ROLE = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", re.S)
out = {}
for name in ("conv", "struct", "prose"):
    ids = [int(x) for x in open(f"{BENCH}/{name}.ids").read().replace("\n", "").split(",") if x.strip()]
    text = tok.decode(ids)
    msgs = [{"role": r, "content": c} for r, c in ROLE.findall(text)]
    msgs = [m for m in msgs if m["role"] != "assistant"]
    out[name] = msgs
    print(name, len(ids), "ids ->", [(m["role"], len(m["content"])) for m in msgs], file=sys.stderr)
    if name == "conv": print(repr(text[:300]), file=sys.stderr)
corpus = open("/home/indicozy/ai-models/qwen4/run-dual/depth/corpus_4m.txt", encoding="utf-8", errors="ignore").read()
q = "\n\nQuestion: In one paragraph, summarize the main topic of the text above and name one concrete detail from its beginning."
for name, n in (("d16k", 16384), ("d128k", 131072)):
    # binary search on char length so the tokenized prompt is ~n tokens (corpus prefix + question)
    lo, hi = 1000, len(corpus)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.encode(corpus[:mid] + q)) < n: lo = mid + 1
        else: hi = mid
    body = corpus[:lo] + q
    out[name] = [{"role": "user", "content": body}]
    print(name, "chars", len(body), "tokens", len(tok.encode(body)), file=sys.stderr)
json.dump(out, open(f"{OUT}/prompts.json", "w"), ensure_ascii=False)
print("wrote", f"{OUT}/prompts.json", file=sys.stderr)
