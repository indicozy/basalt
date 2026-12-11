# Writes the request specs for t2 (client.py input) from t1/prompts.json, fset.json and ladder.json.
import json
T = "/mnt/ai_models/llm-bench/evals/capy-compare/t2"
P = json.load(open("/mnt/ai_models/llm-bench/evals/capy-compare/t1/prompts.json"))
F = json.load(open(f"{T}/fset.json"))
LAD = json.load(open(f"{T}/ladder.json"))
MAXTOK = {"conv": 1200, "struct": 8192, "prose": 1200}
def w(name, spec): json.dump(spec, open(f"{T}/{name}", "w"), ensure_ascii=False)
# M0.1 (a)-(e) and M0.2 bench-style: chat, JSON (struct), prose; 3 repetitions, rep-major
w("spec_m01.json", [{"tag": c, "rep": r, "messages": P[c], "max_tokens": MAXTOK[c]}
                    for r in (1, 2, 3) for c in ("conv", "struct", "prose")])
# M0.1 (f) and M0.2 (f) set: 6 chat + 6 prose once; 4K prefix; 6 new 64-token turns on the cached prefix
f = [{"tag": f"chat{k}", "messages": [{"role": "user", "content": F["chat"][k]}], "max_tokens": 400} for k in range(6)]
f += [{"tag": f"prose{k}", "messages": [{"role": "user", "content": F["prose"][k]}], "max_tokens": 400} for k in range(6)]
f += [{"tag": "prefix", "messages": [{"role": "user", "content": F["prefix"]}], "max_tokens": 64, "keep": True}]
f += [{"tag": f"turn{k}", "messages": [{"role": "user", "content": F["turns"][k]}], "max_tokens": 400, "ref": "prefix"} for k in range(6)]
w("spec_f.json", f)
# M0.4 ladder: warm 4K prefix, then 8 rungs x 3 reps, prefix + fresh suffix, max_tokens 8
lad = [{"tag": "warm", "messages": [{"role": "user", "content": LAD["prefix"]}], "max_tokens": 8, "keep": False}]
for rung in LAD["rungs"]:
    for r, suf in enumerate(rung["suffixes"], 1):
        lad.append({"tag": f"n{rung['new_tokens']}", "rep": r,
                    "messages": [{"role": "user", "content": LAD["prefix"] + "\n\n" + suf}], "max_tokens": 8})
w("spec_ladder.json", lad)
# M0.5: identical prompt every time (chat = conv, prose = prose), 1200 max tokens
rep_a = [{"tag": c, "rep": r, "messages": P[c], "max_tokens": 1200} for c in ("conv", "prose") for r in (1, 2, 3, 4)]
w("spec_rep_a.json", rep_a)
w("spec_d_chat.json", [{"tag": "conv", "rep": 1, "messages": P["conv"], "max_tokens": 1200}])
w("spec_d_prose.json", [{"tag": "prose", "rep": 1, "messages": P["prose"], "max_tokens": 1200}])
print("specs ok")
