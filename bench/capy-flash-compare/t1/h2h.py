# OpenAI chat streaming client for the capy-vs-basalt head-to-head.
# usage: h2h.py LABEL PORT MODE(bench|dbg) OUTDIR
import sys, json, time, urllib.request
label, port, mode, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
P = json.load(open("/mnt/ai_models/llm-bench/evals/capy-compare/t1/prompts.json"))
BASE = f"http://127.0.0.1:{port}/v1"
MAXTOK = {"conv": 1200, "struct": 8192, "prose": 1200, "d16k": 256, "d128k": 256}
CASES = ["conv", "struct", "prose", "d16k", "d128k"] if mode == "bench" else ["conv", "struct", "prose", "d16k"]
model = json.load(urllib.request.urlopen(BASE + "/models", timeout=30))["data"][0]["id"]

def run(case, rep, warm):
    body = {"model": model, "messages": P[case], "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0,
            "max_tokens": MAXTOK[case], "chat_template_kwargs": {"enable_thinking": False},
            "reasoning": {"enabled": False}}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; text = []; reason = 0; usage = None; extra = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            ev = json.loads(d)
            if "timings" in ev: extra.append(ev["timings"])
            if ev.get("usage"): usage = ev["usage"]
            for ch in ev.get("choices") or []:
                dl = ch.get("delta") or {}
                if dl.get("reasoning_content") or dl.get("reasoning"): reason += 1
                c = dl.get("content")
                if c:
                    now = time.time()
                    if t_first is None: t_first = now
                    t_last = now
                    text.append(c)
    t_end = time.time()
    ttft = (t_first - t0) if t_first else None
    ct = (usage or {}).get("completion_tokens")
    pt = (usage or {}).get("prompt_tokens")
    dec = ((ct - 1) / (t_last - t_first)) if (ct and t_first and t_last and t_last > t_first and ct > 1) else None
    if usage and "timings" in usage: extra.append(usage["timings"])
    return {"label": label, "case": case, "rep": rep, "warm": warm, "ttft_s": ttft,
            "decode_tps": dec, "prompt_tokens": pt, "completion_tokens": ct,
            "prompt_tps": (pt / ttft) if (pt and ttft) else None, "wall_s": t_end - t0,
            "reasoning_chunks": reason, "server_timings": extra, "usage": usage,
            "finish": None, "text": "".join(text), "model": model}

out = open(f"{outdir}/{label}.jsonl", "a")
for case in CASES:
    if mode != "bench": plan = [(1, False)]                      # debug pass: one request per case
    elif case in ("d16k", "d128k"): plan = [(1, False), (2, False)]   # depth: 2 reps, no warm-up
    else: plan = [(0, True), (1, False), (2, False), (3, False)]     # 1 warm-up (discarded) + 3 reps
    for rep, warm in plan:
        try:
            rec = run(case, rep, warm)
        except Exception as e:
            rec = {"label": label, "case": case, "rep": rep, "warm": warm, "error": repr(e)}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        print(label, case, rep, "warm" if warm else "", {k: rec.get(k) for k in ("ttft_s", "decode_tps", "prompt_tps", "completion_tokens", "reasoning_chunks", "error")}, flush=True)
