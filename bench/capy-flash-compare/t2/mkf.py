# Builds t2 prompt sets from the T1 tokenizer and the depth corpus (same source as t1/mkprompts.py).
# Writes fset.json (M0.1 f set: chat, prose, 4K prefix, 64-token turns) and ladder.json (M0.4).
import sys, json
sys.path.insert(0, "/mnt/ai_models/llm-bench/src/basalt/tools")
sys.path.insert(0, "/mnt/ai_models/llm-bench/src/basalt")
from model_file import ModelFile
import tokenizer as T
PACK = "/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt"
OUT = "/mnt/ai_models/llm-bench/evals/capy-compare/t2"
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
corpus = open("/home/indicozy/ai-models/qwen4/run-dual/depth/corpus_4m.txt", encoding="utf-8", errors="ignore").read(200000)
ids = tok.encode(corpus)
print("corpus tokens", len(ids), file=sys.stderr)
def seg(start, n):
    return tok.decode(ids[start:start + n])
BASE = 4096
prefix = seg(0, 4096)
fs = {"chat": [], "prose": [], "prefix": prefix, "turns": []}
for k in range(6):
    fs["chat"].append("Here is a note from my notes file: " + seg(BASE + k * 700, 200) + "\n\nWhat would you advise me to do next? Keep it conversational.")
    fs["prose"].append("Write a short prose paragraph about the following text, in your own words: " + seg(BASE + 9000 + k * 700, 200))
    fs["turns"].append(seg(BASE + 20000 + k * 400, 64))
json.dump(fs, open(f"{OUT}/fset.json", "w"), ensure_ascii=False)
lad = {"prefix": prefix, "rungs": []}
RUNGS = [32, 64, 128, 256, 512, 1024, 2048, 4096]
for ri, n in enumerate(RUNGS):
    reps = []
    for r in range(3):
        start = 40000 + ((ri * 3 + r) * 3011) % (len(ids) - 40000 - 5000)
        reps.append(seg(start, n))
    lad["rungs"].append({"new_tokens": n, "suffixes": reps})
json.dump(lad, open(f"{OUT}/ladder.json", "w"), ensure_ascii=False)
print("prefix tokens", len(tok.encode(prefix)), "turn tokens", [len(tok.encode(t)) for t in fs["turns"]][:3], file=sys.stderr)
print("wrote fset.json ladder.json", file=sys.stderr)
