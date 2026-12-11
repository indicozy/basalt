# M0.4b specs: each rung is a real cached follow-up read. A keep prefix (4K prompt + its reply) is the
# cache anchor; each rung sends [prefix user, prefix reply, N-token new user turn] via client.py "ref".
# Rung requests carry prompt_cache_options explicit (no new implicit write per turn), see RESULTS.md M0.4b.
# Writes spec_ladder2.json (full run) and spec_ladder2_smoke.json (smoke: explicit n128, n512; default n32 control).
import json
T = "/mnt/ai_models/llm-bench/evals/capy-compare/t2"
LAD = json.load(open(f"{T}/ladder.json"))
EXPL = {"prompt_cache_options": {"mode": "explicit"}}
def w(name, spec): json.dump(spec, open(f"{T}/{name}", "w"), ensure_ascii=False)
def prefix_item(): return {"tag": "prefix", "messages": [{"role": "user", "content": LAD["prefix"]}], "max_tokens": 64, "keep": True}
def rung(n, r, suf, extra):
    it = {"tag": f"n{n}", "rep": r, "ref": "prefix", "max_tokens": 8, "messages": [{"role": "user", "content": suf}]}
    if extra: it["extra"] = extra
    return it
full = [prefix_item()]
for rg in LAD["rungs"]:
    for r, suf in enumerate(rg["suffixes"], 1):
        full.append(rung(rg["new_tokens"], r, suf, EXPL))
w("spec_ladder2.json", full)
R = {rg["new_tokens"]: rg["suffixes"] for rg in LAD["rungs"]}
smoke = [prefix_item(), rung(128, 1, R[128][0], EXPL), rung(512, 1, R[512][0], EXPL), rung(32, 1, R[32][0], None)]
w("spec_ladder2_smoke.json", smoke)
print("specs ok", len(full), len(smoke))
