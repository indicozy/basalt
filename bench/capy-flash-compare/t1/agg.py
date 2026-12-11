# Aggregate t1 JSONL into RESULTS.md (medians over non-warm reps; greedy text comparison).
import json, statistics as S, os, sys
sys.path.insert(0, "/mnt/ai_models/llm-bench/src/basalt/tools")
sys.path.insert(0, "/mnt/ai_models/llm-bench/src/basalt")
T = "/mnt/ai_models/llm-bench/evals/capy-compare/t1"
LABELS = [("A", "capy-flash tp2 MTP3"), ("B", "basalt split 2 GPU"), ("C", "basalt 1 GPU")]
CASES = ["conv", "struct", "prose", "d16k", "d128k"]
recs = {}
for lab, _ in LABELS:
    p = f"{T}/{lab}.jsonl"
    recs[lab] = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
# tokenizer (for first-differing token index)
from model_file import ModelFile
import tokenizer as TK
mf = ModelFile("/home/indicozy/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt")
f = {n: mf.read("tokenizer/" + n) for n in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")}
vocab = json.loads(f["vocab.json"].decode()); tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
tok = TK.Tokenizer(tokens, f["merges.txt"].decode().replace("\r\n", "\n").split("\n"), json.loads(f["token_type.json"]), pre=json.loads(f["tokenizer.json"].decode()).get("pre", "qwen35"))

def meas(lab, case):
    return [r for r in recs[lab] if r.get("case") == case and not r.get("warm") and "error" not in r]
def med(xs):
    xs = [x for x in xs if x is not None]
    return S.median(xs) if xs else None
def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"
def rep1(lab, case):
    m = meas(lab, case)
    return m[0]["text"] if m else None
def first_diff(a, b):
    if a is None or b is None: return "n/a"
    if a == b: return "identical"
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return f"differs at token {len(tok.encode(a[:i]))} (char {i})"

rows = ["| config | case | decode tok/s (median) | TTFT cold s | TTFT cached s (median) | prompt tok/s cold | prompt tok/s cached (median) | prompt / completion tokens | reps | reasoning chunks |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for lab, name in LABELS:
    for c in CASES:
        m = meas(lab, c)
        if not m:
            rows.append(f"| {lab} {name} | {c} | not run | | | | | | 0 | |"); continue
        cold = next((r for r in m if r.get("warm")), m[0])
        cached = [r for r in m if r is not cold]
        rows.append(f"| {lab} {name} | {c} | {fmt(med([r['decode_tps'] for r in m]))} | {fmt(cold['ttft_s'],3)} | {fmt(med([r['ttft_s'] for r in cached]),3)} | {fmt(cold['prompt_tps'],1)} | {fmt(med([r['prompt_tps'] for r in cached]),1)} | {cold['prompt_tokens']} / {cold['completion_tokens']} | {len(m)} | {sum(r.get('reasoning_chunks',0) for r in m)} |")
match = ["| case | A vs B | A vs C | B vs C | same-config repeat (first diff) |", "|---|---|---|---|---|"]
for c in CASES:
    a, b, cc = rep1("A", c), rep1("B", c), rep1("C", c)
    same = []
    for lab, _ in LABELS:
        m = meas(lab, c)
        if len(m) > 1: same.append(f"{lab}:{'same' if all(r['text']==m[0]['text'] for r in m) else 'diff'}")
    rr = []
    for lab, _ in LABELS:
        m = meas(lab, c)
        if len(m) > 1: rr.append(f"{lab}: rep1 vs rep2 {first_diff(m[0]['text'], m[1]['text'])}")
    match.append(f"| {c} | {first_diff(a,b)} | {first_diff(a,cc)} | {first_diff(b,cc)} | {'; '.join(rr) or '-'} |")
dbg = sorted(os.listdir(f"{T}/logs")) if os.path.isdir(f"{T}/logs") else []
out = ["# T1 capy-flash vs basalt, Qwen4-35B-A3B NVFP4, 2x RTX 5060 Ti", "",
       "Greedy (temperature 0), thinking off, same prompts through each OpenAI chat API. Decode median over 3 reps (bench cases) / 2 reps (depth); fixture warm-up is the cold TTFT row (depth: rep 1 is cold, partly prefix-shared with the 16K prompt for 128K). Later reps hit the server prefix cache (TTFT ~12 ms), so cached TTFT/prompt tok/s are not prefill speed.",
       "decode tok/s = (completion_tokens-1)/(t_last-t_first); TTFT = request to first content token; prompt tok/s = prompt_tokens/TTFT.", "",
       *rows, "", "## Greedy text match (rep 1, first differing token index)", "", *match, "",
       "Basalt engine log (all basalt serves append to it): t1/logs/basalt.engine.log. Note: basalt conv/prose outputs differ between its own repeats at temperature 0 (first diff shown), capy-flash repeats are identical, so cross-engine token indices are not stable for basalt.",
       "Per-request records: t1/A.jsonl, t1/B.jsonl, t1/C.jsonl (text, usage, server timings). Serve and client logs: t1/logs/.",
       "Debug pass: t1/logs/A-dbg.round.log (NINFER_QWEN4_ROUND_LOG), t1/logs/A-dbg.mtp_calib.log (NINFER_QWEN4_MTP_CALIB), t1/logs/A-dbg.requests.jsonl (--request-log-jsonl with --log-speculation-detail), t1/logs/A-dbg.server.log; t1/logs/B-dbg.server.log, t1/logs/B-dbg/draft.log (--draft-log), plus the basalt engine log referenced in B-dbg.server.log.",
       "t1/B-dbg.jsonl and t1/A-dbg.jsonl hold the debug-pass request records (conv, struct, prose, d16k; not for timing)."]
if os.path.exists(f"{T}/C_NOTE.txt"): out.append("C: " + open(f"{T}/C_NOTE.txt").read().strip())
open(f"{T}/RESULTS.md", "w").write("\n".join(out) + "\n")
print("\n".join(rows)); print("\n".join(match))
