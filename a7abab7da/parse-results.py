#!/usr/bin/env python3
# Parse g/<id>.* outputs of run-tailon.sh into one markdown table (stdout). Usage: parse-results.py [id ...]
import glob, json, os, re, statistics, sys
G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "g")
ids = sys.argv[1:] or sorted({os.path.basename(p).split(".")[0] for p in glob.glob(G + "/*-*-*.rc")})
DT = re.compile(r"decode timing: (\d+) windows, .*?avg T ([\d.]+).*?([\d.]+) ms/window")
BA = re.compile(r"per layer: ([\d.]+) CPU experts .*?([\d.]+) VRAM hits, ([\d.]+) over PCIe, ([\d.]+) on the peer GPU")
def recs(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            try: out.append(json.loads(line))
            except ValueError: pass
    return out
print("| run | bin | ctx | rc | cold tok/s | follow-up tok/s (median, n) | ms/window (win-weighted) | avg T | PCIe share | reply hashes (first 8 hex) | errors | Xid | power | client/ask |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i in ids:
    p = lambda s: os.path.join(G, f"{i}.{s}")
    rc = open(p("rc")).read().strip() if os.path.exists(p("rc")) else "-"
    rows = recs(p("jsonl")) + recs(p("asks.jsonl"))
    cold = [r for r in rows if r.get("case") == "code-cold"]
    fu = [r for r in rows if r.get("case", "").startswith("f")]
    ctps = f"{cold[0]['decode_tps']:.2f}" if cold else "-"
    ftps = f"{statistics.median([r['decode_tps'] for r in fu]):.2f} (n={len(fu)})" if fu else "-"
    hashes = " ".join(r["text_sha256"][:8] for r in cold + fu if r.get("text_sha256"))
    eng = p("engine.log")
    ms = T = wsum = tsum = 0.0; nwin = 0
    cpu = vram = pcie = peer = 0.0
    if os.path.exists(eng):
        for line in open(eng, errors="replace"):
            m = DT.search(line)
            if m and int(m.group(1)) >= 10:
                w = int(m.group(1)); wsum += w; tsum += w * float(m.group(2)); ms += w * float(m.group(3)); nwin += w
            b = BA.search(line)
            if b:
                cpu += float(b.group(1)); vram += float(b.group(2)); pcie += float(b.group(3)); peer += float(b.group(4))
    msw = f"{ms / nwin:.2f} ({int(nwin)} win)" if nwin else "-"
    avgT = f"{tsum / wsum:.2f}" if wsum else "-"
    tot = cpu + vram + pcie + peer
    share = f"{100 * pcie / tot:.1f} %" if tot else "0 (no routed counts)"
    def cnt(s):
        f = p(s)
        return sum(1 for _ in open(f)) if os.path.exists(f) and os.path.getsize(f) else 0
    errs = cnt("errors.txt"); xid = cnt("xid")
    pw = "-"
    if os.path.exists(p("env-before.txt")):
        t = open(p("env-before.txt")).read()
        m = re.search(r"mode:\s+(\w+)", t); pw = m.group(1) if m else "?"
    binname = "-"
    if os.path.exists(p("server.log")):
        binname = "?"
    ctx = "131K" if i.startswith("s3") else "987K"
    b = {"M": "M", "N": "N", "P": "P", "O": "O"}.get(i.split("-")[-1], "?")
    ca = "-"
    cl = p("client.txt"); ak = p("ask.txt")
    cerr = "ok" if os.path.exists(cl) and re.search(r"code-cold\s+1\s+0\s", open(cl).read()) else "CHECK"
    aerr = "HTTP400/err" if os.path.exists(ak) and re.search(r"HTTPError|end=error", open(ak).read()) else "ok"
    ca = f"{cerr}/{aerr}"
    print(f"| {i} | {b} | {ctx} | {rc} | {ctps} | {ftps} | {msw} | {avgT} | {share} | {hashes or '-'} | {errs} | {xid} | {pw} | {ca} |")
