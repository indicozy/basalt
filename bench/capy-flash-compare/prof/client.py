# Profiling client: warm-up, then conv (chat) + prose at max_tokens 600 inside the capture window.
# usage: client.py ENGINE PORT START_EPOCH ROUNDLOG(or -) OUTJSON
import sys, json, time, urllib.request
eng, port, start_epoch, rlog, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
PROMPTS = "/mnt/ai_models/llm-bench/evals/capy-compare/t1/prompts.json"
P = json.load(open(PROMPTS))
BASE = f"http://127.0.0.1:{port}/v1"

def nlines():
    if rlog == "-": return 0
    try:
        with open(rlog, "rb") as f: return sum(1 for _ in f)
    except FileNotFoundError: return 0

def run(case, max_tokens):
    model = json.load(urllib.request.urlopen(BASE + "/models", timeout=30))["data"][0]["id"]
    body = {"model": model, "messages": P[case], "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
            "reasoning": {"enabled": False}}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; usage = None; extra = []; n_text = 0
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
                c = (ch.get("delta") or {}).get("content")
                if c:
                    now = time.time(); n_text += 1
                    if t_first is None: t_first = now
                    t_last = now
    t_end = time.time()
    if usage and "timings" in usage: extra.append(usage["timings"])
    ct = (usage or {}).get("completion_tokens")
    dec = ((ct - 1) / (t_last - t_first)) if (ct and t_first and t_last and t_last > t_first and ct > 1) else None
    last = extra[-1] if extra else {}
    return {"case": case, "max_tokens": max_tokens, "t_start": t0, "t_end": t_end,
            "completion_tokens": ct, "decode_tps": dec, "ttft_s": (t_first - t0) if t_first else None,
            "wall_s": t_end - t0, "server_timings_last": last}

# wait for readiness
for _ in range(600):
    try:
        urllib.request.urlopen(BASE + "/models", timeout=3).read(); break
    except Exception: time.sleep(1)
w = run("conv", 32)
print("warm-up done", round(w["wall_s"], 2), flush=True)
while time.time() < start_epoch: time.sleep(0.05)
b = nlines(); chat = run("conv", 600); m = nlines(); prose = run("prose", 600); a = nlines()
def rounds(rec, before, after, is_basalt):
    if is_basalt:
        return rec["server_timings_last"].get("decode_windows")
    return after - before
res = {"engine": eng, "capture_start_epoch": start_epoch, "warmup": w,
       "chat": chat, "prose": prose,
       "chat_rounds": rounds(chat, b, m, eng == "basalt"),
       "prose_rounds": rounds(prose, m, a, eng == "basalt")}
json.dump(res, open(out, "w"), indent=1, default=str)
print(eng, "chat", chat["completion_tokens"], "tok", round(chat["wall_s"], 2), "s rounds", res["chat_rounds"],
      "| prose", prose["completion_tokens"], "tok", round(prose["wall_s"], 2), "s rounds", res["prose_rounds"], flush=True)
