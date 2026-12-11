# Sequential OpenAI chat streaming client for t2 (same metrics as t1/h2h.py).
# usage: client.py LABEL PORT SPEC.json OUT.jsonl
# SPEC: list of {tag, messages, max_tokens, rep, keep?, ref?}. With "ref" = tag of an earlier request marked
# keep: messages = ref messages + [assistant reply of ref] + this request's messages (cached-prefix turns).
import sys, json, time, urllib.request
label, port, spec_path, outpath = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
BASE = f"http://127.0.0.1:{port}/v1"
SPEC = json.load(open(spec_path))
model = json.load(urllib.request.urlopen(BASE + "/models", timeout=60))["data"][0]["id"]

def run(rs, messages):
    body = {"model": model, "messages": messages, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0,
            "max_tokens": rs["max_tokens"], "chat_template_kwargs": {"enable_thinking": False},
            "reasoning": {"enabled": False}}
    body.update(rs.get("extra") or {})  # M0.4b: per-request hints, e.g. prompt_cache_options
    req =urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; text = []; usage = None; extra = []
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
                    now = time.time()
                    if t_first is None: t_first = now
                    t_last = now
                    text.append(c)
    t_end = time.time()
    ttft = (t_first - t0) if t_first else None
    ct = (usage or {}).get("completion_tokens"); pt = (usage or {}).get("prompt_tokens")
    dec = ((ct - 1) / (t_last - t_first)) if (ct and t_first and t_last and t_last > t_first and ct > 1) else None
    if usage and "timings" in usage: extra.append(usage["timings"])
    return {"label": label, "tag": rs["tag"], "rep": rs.get("rep"), "ttft_s": ttft,
            "decode_tps": dec, "prompt_tokens": pt, "completion_tokens": ct,
            "prompt_tps": (pt / ttft) if (pt and ttft) else None, "wall_s": t_end - t0,
            "server_timings": extra, "text": "".join(text)}

out = open(outpath, "a"); kept = {}
for rs in SPEC:
    msgs = rs["messages"]
    if rs.get("ref"):
        base_msgs, ref_text = kept[rs["ref"]]
        msgs = base_msgs + [{"role": "assistant", "content": ref_text}] + msgs
    try:
        rec = run(rs, msgs)
        rec["ref"] = rs.get("ref")
        if rs.get("keep"): kept[rs["tag"]] = (msgs, rec["text"])
    except Exception as e:
        rec = {"label": label, "tag": rs["tag"], "rep": rs.get("rep"), "error": repr(e)}
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
    print(label, rs["tag"], rs.get("rep"), {k: rec.get(k) for k in ("ttft_s", "decode_tps", "completion_tokens", "error")}, flush=True)
