#!/usr/bin/env python3
# Aggregate the finished M0 measurement pack (t2/) into markdown tables.
# Run as: python3 -I t2/agg_m0.py > some.md   (prints tables only; no GPU, no reruns)
# Every number comes from a file in t2/ or t2/logs/; missing or empty inputs are reported, never filled in.
import glob
import hashlib
import json
import os
import re
import statistics as st_

D = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(D, "logs")
CAPY_PREFILL_MS_PER_TOKEN = 10.9  # re-sent baseline named in plan M0.1 (f)


def load(name):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return None, "missing"
    recs = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    if not recs:
        return [], "empty"
    return recs, "ok"


def tm(r):
    t = r.get("server_timings") or [{}]
    return t[0] or {}


def med(xs):
    xs = [x for x in xs if x is not None]
    return st_.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st_.mean(xs) if xs else None


def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def ms_tok(r):
    t = tm(r)
    if t.get("predicted_per_token_ms") is not None:
        return t["predicted_per_token_ms"]
    if t.get("predicted_n"):
        return t["predicted_ms"] / t["predicted_n"]
    return None


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def measured(recs):
    return [r for r in recs if not r.get("warm") and r.get("label") != "warm" and r.get("tag") != "warm"]


JSONL = [
    "M01-a", "M01-b", "M01-c", "M01-d", "M01-e", "M01-f",
    "M02-dt", "M02-dt-s0", "M02-dt-s4", "M02-rp", "M02-rp-s0", "M02-rp-s4",
    "M03-peer", "M03-peer-share",
    "L-capy", "L-split", "L-one",
    "L2-capy", "L2-split", "L2-one",
    "R-a", "R-b", "R-c", "R-d-chat-1", "R-d-chat-2", "R-d-chat-3", "R-d-prose-1",
]
DATA = {}
out = []


def section_inventory():
    rows = []
    for name in JSONL:
        recs, status = load(name + ".jsonl")
        DATA[name] = recs or []
        n = len(recs) if recs else 0
        rows.append([name + ".jsonl", n, status])
    for name in ["M02-bench-s0", "M02-bench-s4", "M02-bench-s8"]:
        p = os.path.join(D, name + ".txt")
        status = "missing" if not os.path.exists(p) else ("empty" if os.path.getsize(p) == 0 else "ok")
        rows.append([name + ".txt", "-", status])
    rl = os.path.join(LOG, "M01-e.round.log")
    rows.append(["logs/M01-e.round.log", sum(1 for _ in open(rl)) if os.path.exists(rl) else "-",
                 "ok" if os.path.exists(rl) else "missing"])
    rl = os.path.join(LOG, "run.log")
    tail = open(rl, encoding="utf-8").read().splitlines()[-1] if os.path.exists(rl) else "missing"
    out.append("### Inventory\n")
    out.append(table(["file", "records", "status"], rows))
    out.append(f"\nFinal line of logs/run.log: `{tail}`\n")
    cdone = os.path.join(D, "all.done")
    out.append("all.done: `%s`\n" % (open(cdone).read().strip() if os.path.exists(cdone) else "missing"))


def section_m01():
    out.append("### M0.1 capy cost curve and first pass\n")
    # (a) no drafts: one token per round. (b)-(d): extent cap 1,2,3, rounds = draft_n / cap.
    rows = []
    fit_pts = []
    variants = [("M01-a", "no drafts (NINFER_QWEN4_MTP_NO_DRAFTS=1)", 0),
                ("M01-b", "extent cap 1", 1), ("M01-c", "extent cap 2", 2), ("M01-d", "extent cap 3", 3)]
    for name, desc, cap in variants:
        recs = measured(DATA[name])
        if not recs:
            rows.append([name, desc, 0, "-", "-", "-", "-", "NO DATA"])
            continue
        ms_round, ms_tok_, tps, acc = [], [], [], []
        for r in recs:
            t = tm(r)
            if cap == 0:
                rounds = t.get("predicted_n")
            else:
                rounds = t["draft_n"] / cap if t.get("draft_n") else None
            if rounds:
                ms_round.append(t["predicted_ms"] / rounds)
            ms_tok_.append(ms_tok(r))
            tps.append(r.get("decode_tps"))
            if t.get("draft_n"):
                acc.append(t["draft_n_accepted"] / t["draft_n"])
        m_round = mean(ms_round)
        if cap:
            fit_pts.append((cap, m_round))
        rows.append([name, desc, len(recs), f(m_round, 2), f(mean(ms_tok_), 2), f(mean(tps), 1),
                     pct(mean(acc)) if acc else "-", "ok"])
    out.append(table(["file", "variant", "records", "ms per round (mean)", "ms per token",
                      "decode tok/s", "draft accept", "status"], rows))
    if len(fit_pts) == 3:
        xs = [p[0] for p in fit_pts]
        ys = [p[1] for p in fit_pts]
        mx, my = mean(xs), mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        base = my - slope * mx
        out.append(f"\nLinear fit ms/round = base + slope x extent (caps 1,2,3): base {base:.2f} ms, "
                   f"slope {slope:.2f} ms per extent step (3 points, no error bars).\n")
    out.append("")

    # (e) default with round log only: no matched no-log default run on spec_m01 exists.
    recs = measured(DATA["M01-e"])
    rows = []
    for tag in sorted({r.get("tag") for r in recs}, key=str):
        g = [r for r in recs if r.get("tag") == tag]
        rows.append([tag, len(g), f(mean([ms_tok(r) for r in g]), 2), f(mean([r.get("decode_tps") for r in g]), 1)])
    out.append("(e) default + round log only (`logs/M01-e.round.log` is written but not parsed here: its header is undocumented)\n")
    out.append(table(["tag", "records", "ms per token", "decode tok/s"], rows or [["-", 0, "-", "-"]]))
    out.append("")

    # (f) first pass (6 chat, 6 prose) and cached 4K prefix + 6 turns.
    recs = DATA["M01-f"]
    groups = [
        ("first pass chat", lambda r: str(r.get("tag", "")).startswith("chat")),
        ("first pass prose", lambda r: str(r.get("tag", "")).startswith("prose")),
        ("prefix request (max 64)", lambda r: r.get("tag") == "prefix"),
        ("cached turns (max 400)", lambda r: str(r.get("tag", "")).startswith("turn")),
    ]
    rows = []
    for gname, pred in groups:
        g = [r for r in recs if pred(r)]
        if not g:
            rows.append([gname, 0, "-", "-", "-", "-", "-", "NO DATA"])
            continue
        mt = med([ms_tok(r) for r in g])
        rows.append([gname, len(g), f(med([r.get("ttft_s") for r in g]), 3), f(med([r.get("decode_tps") for r in g]), 1),
                     f(mt, 2), f(mt / CAPY_PREFILL_MS_PER_TOKEN, 2) if mt else "-",
                     ", ".join(str(tm(r).get("cache_n")) for r in g), "ok"])
    out.append("(f) default, no env: first pass and cached-prefix sequence (median per group)\n")
    out.append(table(["group", "records", "median TTFT s", "median decode tok/s", "median ms per token",
                      "ratio to 10.9 ms", "cache_n per record (in order)", "status"], rows))
    out.append("")


def section_m02():
    out.append("### M0.2 basalt clean curve (split, decode timing)\n")
    rows = []
    names = [("M02-dt", "spec default (8), no --reproducible"), ("M02-dt-s0", "--spec 0"), ("M02-dt-s4", "--spec 4"),
             ("M02-rp", "spec default (8), --reproducible"), ("M02-rp-s0", "--reproducible --spec 0"),
             ("M02-rp-s4", "--reproducible --spec 4")]
    for name, desc in names:
        recs = measured(DATA[name])
        if not recs:
            rows.append([name, desc, 0, "NO DATA", "-", "-", "-", "-", "-", "-"])
            continue
        for gname, pred in [("first pass", lambda r: str(r.get("tag", "")).startswith(("chat", "prose"))),
                            ("cached turns", lambda r: str(r.get("tag", "")).startswith("turn"))]:
            g = [r for r in recs if pred(r)]
            if not g:
                continue
            mw = [tm(r)["predicted_ms"] / tm(r)["decode_windows"] for r in g if tm(r).get("decode_windows")]
            tw = [tm(r)["decode_window_tokens"] / tm(r)["decode_windows"] for r in g if tm(r).get("decode_windows")]
            acc = [tm(r)["draft_n_accepted"] / tm(r)["draft_n"] for r in g if tm(r).get("draft_n")]
            rows.append([name, desc, f"{gname} ({len(g)})", f(med([r.get("decode_tps") for r in g]), 1),
                         f(med(mw), 2), f(med(tw), 2), pct(mean(acc)) if acc else "-",
                         f(med([r.get("ttft_s") for r in g]), 3),
                         ", ".join(str(tm(r).get("cache_n")) for r in g), "ok"])
    out.append(table(["file", "flags", "group (records)", "median decode tok/s", "median ms per window",
                      "mean tokens per window", "draft accept", "median TTFT s", "cache_n per record", "status"], rows))
    out.append("")
    rows = []
    for n in ["M02-bench-s0", "M02-bench-s4", "M02-bench-s8"]:
        p = os.path.join(D, n + ".txt")
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            rows.append([n, "-", "-", "-", "missing or empty"])
            continue
        txt = open(p, encoding="utf-8").read()
        vals = dict(re.findall(r"^\| tg (\w+)\s*\|\s*([\d.]+)", txt, re.M))
        acc = re.findall(r"^\| tg \w+ .*", txt, re.M)
        rows.append([n, vals.get("conv", "-"), vals.get("struct", "-"), vals.get("prose", "-"),
                     "ok" if vals else "no table rows"])
    out.append("basalt-bench (`--seed 1`, conv/struct/prose, t/s as printed in the table):\n")
    out.append(table(["file", "tg conv t/s", "tg struct t/s", "tg prose t/s", "status"], rows))
    out.append("")


def section_m03():
    out.append("### M0.3 basalt peer, without and with --gpu-share 1,1\n")
    cases = ["conv", "struct", "prose", "d16k", "d128k"]
    stats = {}
    for name in ["M03-peer", "M03-peer-share"]:
        recs = measured(DATA[name])
        for c in cases:
            g = [r for r in recs if r.get("case") == c]
            if not g:
                stats[(name, c)] = None
                continue
            mw = [tm(r)["predicted_ms"] / tm(r)["decode_windows"] for r in g if tm(r).get("decode_windows")]
            stats[(name, c)] = dict(n=len(g), tps=med([r.get("decode_tps") for r in g]), mw=med(mw),
                                    ttft=med([r.get("ttft_s") for r in g]))
    rows = []
    for c in cases:
        a, b = stats[("M03-peer", c)], stats[("M03-peer-share", c)]
        def cell(s, k, nd):
            return f(s[k], nd) if s else "NO DATA"
        delta = ("-" if not (a and b and a["tps"]) else f"{100 * (b['tps'] / a['tps'] - 1):+.1f}%")
        rows.append([c, cell(a, "n", 0), cell(a, "tps", 1), cell(b, "n", 0), cell(b, "tps", 1), delta,
                     cell(a, "mw", 2), cell(b, "mw", 2), cell(a, "ttft", 2), cell(b, "ttft", 2)])
    out.append(table(["case", "peer n", "peer tok/s", "share n", "share tok/s", "share vs peer",
                      "peer ms/window", "share ms/window", "peer TTFT s", "share TTFT s"], rows))
    out.append("\nStart-line evidence (`grep` of server logs; warm-up and load lines):\n")
    out.append("```")
    for name in ["M03-peer", "M03-peer-share"]:
        p = os.path.join(LOG, name + ".server.log")
        if not os.path.exists(p):
            out.append(f"{name}: server log missing")
            continue
        for line in open(p, encoding="utf-8"):
            if re.search(r"placed|loaded|peer-excl|refus|error|gpu|share|head|GDN", line, re.I):
                out.append(f"{name}: {line.rstrip()[:160]}")
    out.append("```")
    out.append("")


def section_m04():
    out.append("### M0.4 short-read ladder (TTFT per follow-up read)\n")
    rows = []
    rates = {}
    for name in ["L-capy", "L-split", "L-one"]:
        recs = measured(DATA[name])
        if not recs:
            rows.append([name, "-", 0, "NO DATA", "-", "-", "-", "-"])
            continue
        by = {}
        for r in recs:
            by.setdefault(r.get("tag"), []).append(r)
        for tag in ["n32", "n64", "n128", "n256", "n512", "n1024", "n2048", "n4096"]:
            g = by.get(tag, [])
            if not g:
                rows.append([name, tag, 0, "NO DATA", "-", "-", "-", "-"])
                continue
            ttft = med([r.get("ttft_s") for r in g])
            pn = med([tm(r).get("prompt_n") for r in g])
            cn = med([tm(r).get("cache_n") for r in g])
            rate = pn / ttft if ttft else None
            rates[(name, tag)] = rate
            rows.append([name, tag, len(g), f(ttft * 1000, 0), f(pn, 0), f(cn, 0), f(rate, 0),
                         f(med([r.get("decode_tps") for r in g]), 1)])
    out.append(table(["file", "rung (new tokens)", "reps", "median ms to first token", "median prompt tokens processed",
                      "median cache_n", "prompt tok/s (processed / TTFT)", "median decode tok/s (8 max)"], rows))
    out.append("")
    rows = []
    for name in ["L-capy", "L-split", "L-one"]:
        r4096 = rates.get((name, "n4096"))
        short = [rates.get((name, t)) for t in ["n128", "n256", "n512"]]
        short = [x for x in short if x]
        if r4096 and short:
            rows.append([name, f(st_.mean(short), 0), f(r4096, 0), pct(st_.mean(short) / r4096)])
        else:
            rows.append([name, "-", "-", "NO DATA"])
    out.append("Prompt-processing rate of the 128-512 rungs (mean of rung rates) against the 4,096 rung:\n")
    out.append(table(["file", "mean prompt tok/s, 128-512", "prompt tok/s, 4096", "ratio"], rows))
    out.append("")


def section_m05():
    out.append("### M0.5 repeatability (identical prompt, basalt split)\n")
    rows = []
    for name in ["R-a", "R-b", "R-c"]:
        recs = measured(DATA[name])
        for tag in sorted({r.get("tag") for r in recs}, key=str):
            g = sorted([r for r in recs if r.get("tag") == tag], key=lambda r: str(r.get("rep")))
            if not g:
                continue
            base = g[0]["text"]
            for r in g:
                t = r["text"]
                fd = None
                if t != base:
                    fd = next((i for i, (x, y) in enumerate(zip(t, base)) if x != y), min(len(t), len(base)))
                rows.append([name, tag, r.get("rep"), r.get("completion_tokens"), len(t),
                             hashlib.sha256(t.encode("utf-8")).hexdigest()[:12],
                             "yes" if t == base else "no", "-" if fd is None else fd, tm(r).get("cache_n")])
    out.append("(a) default, (b) `--reproducible`, (c) `--spec 0`: 4 reps each, one serve; diff is against rep 1 of the same tag. "
               "Requests are sent with temperature 0 (`t2/client.py`), so these are greedy decodes.\n")
    out.append(table(["run", "tag", "rep", "completion tokens", "chars", "sha256[:12]", "identical to rep 1",
                      "first differing char", "cache_n"], rows or [["-"] * 8 + ["NO DATA"]]))
    out.append("")
    rows = []
    for tag, files in [("conv", ["R-d-chat-1", "R-d-chat-2", "R-d-chat-3"]), ("prose", None)]:
        if files is None:
            g = [r for r in measured(DATA["R-d-prose-1"]) if r.get("tag") == "prose"]
        else:
            g = [measured(DATA[n])[0] for n in files if measured(DATA[n])]
        if not g:
            rows.append([tag, "-", "NO DATA"])
            continue
        base = g[0]["text"]
        for i, r in enumerate(g):
            t = r["text"]
            fd = None
            if t != base:
                fd = next((k for k, (x, y) in enumerate(zip(t, base)) if x != y), min(len(t), len(base)))
            rows.append([tag, f"fresh serve {i + 1}", len(t), hashlib.sha256(t.encode("utf-8")).hexdigest()[:12],
                         "yes" if t == base else "no", "-" if fd is None else fd])
    out.append("(d) three fresh serves per prompt, one request each; diff is against fresh serve 1\n")
    out.append(table(["tag", "serve", "chars", "sha256[:12]", "identical to serve 1", "first differing char"], rows))
    out.append("")
    eng = None
    srv = os.path.join(LOG, "R-a.server.log")
    if os.path.exists(srv):
        m = re.search(r"engine log: (\S+)", open(srv, encoding="utf-8", errors="replace").read())
        eng = m.group(1) if m else None
    eng_hits = 0
    if eng and os.path.exists(eng):
        eng_hits = sum(1 for line in open(eng, encoding="utf-8", errors="replace") if re.search(r"concur9|logit_hash", line))
    hits = {}
    for p in sorted(glob.glob(os.path.join(LOG, "R-*.log"))):
        with open(p, encoding="utf-8", errors="replace") as fh:
            n = sum(1 for line in fh if re.search(r"logit", line, re.I) and "exp=concur9_logit_hash" not in line)
        hits[os.path.basename(p)] = n
    total = sum(hits.values())
    out.append(f"concur9 logit-hash lines: {total} lines matching `logit` other than the header `exp=` flag "
               f"across {len(hits)} R-* logs; engine log {eng or 'not found'} has {eng_hits} concur9/logit_hash lines. "
               "No per-token logit hash exists to compare, so the first-difference column is a character offset in the text.\n")


def section_m04b():
    out.append("### M0.4b cached follow-up read ladder (keep prefix + N new tokens)\n")
    rows = []
    rates = {}
    for name in ["L2-capy", "L2-split", "L2-one"]:
        recs = measured(DATA[name]) if DATA.get(name) else []
        if not recs:
            rows.append([name, "-", 0, "NO DATA", "-", "-", "-", "-"])
            continue
        by = {}
        for r in recs:
            by.setdefault(r.get("tag"), []).append(r)
        for tag in ["n32", "n64", "n128", "n256", "n512", "n1024", "n2048", "n4096"]:
            g = by.get(tag, [])
            if not g:
                rows.append([name, tag, 0, "NO DATA", "-", "-", "-", "-"])
                continue
            ttft = med([r.get("ttft_s") for r in g])
            pn = med([tm(r).get("prompt_n") for r in g])
            cn = med([tm(r).get("cache_n") for r in g])
            per = (ttft * 1000 / pn) if (ttft and pn) else None
            if cn == 0 or cn is None:
                per = None  # cache miss: not a follow-up read, excluded from the ratio
            rates[(name, tag)] = per
            rows.append([name, tag, len(g), f(cn, 0), f(pn, 0), f(ttft * 1000, 0), f(per, 3),
                         "MISS" if not cn else "ok"])
    out.append(table(["file", "rung (new tokens)", "reps", "median cache_n", "median new tokens (prompt_n)",
                      "median TTFT ms", "ms per new token", "cache check"], rows))
    out.append("")
    rows = []
    for name in ["L2-capy", "L2-split", "L2-one"]:
        r4096 = rates.get((name, "n4096"))
        short = [rates.get((name, t)) for t in ["n128", "n256", "n512"]]
        short = [x for x in short if x]
        if r4096 and short:
            rows.append([name, f(st_.mean(short), 3), f(r4096, 3), f(st_.mean(short) / r4096, 2)])
        else:
            rows.append([name, "-", "-", "NO DATA"])
    out.append("Ms per new token, mean of the 128/256/512 rungs against the 4096 rung (ratio above 1 = short reads cost more per token):\n")
    out.append(table(["file", "mean ms per new token, 128-512", "ms per new token, 4096", "ratio"], rows))
    out.append("")


def main():
    section_inventory()
    section_m01()
    section_m02()
    section_m03()
    section_m04()
    section_m04b()
    section_m05()
    print("\n".join(out))


if __name__ == "__main__":
    main()
