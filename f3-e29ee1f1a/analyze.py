#!/usr/bin/env python3
# f3-e29ee1f1a analysis (stdlib only; run with python3 -I). Copy of rb/probe/analyze.py with
# PROBE = this run dir, starts M1-M5 and P1-P5 only (no R2), cases n1 n2 n4 s3.
# Writes table.txt in this dir. Section D: per case and binary, keys (round,chat) whose
# hash varies across the 5 starts of that binary.
import glob, hashlib, json, os, re, sys

BASE = "/mnt/ai_models/llm-bench/evals/prs-2026-12-07/pipe1636/rb"
PROBE = os.path.join(BASE, "f3-e29ee1f1a")
CASES = ["n1", "n2", "n4", "s3"]
OUT = os.path.join(PROBE, "table.txt")

# start -> (group, dir, label-in-files)
STARTS = []
for k in range(1, 6):
    STARTS.append(("M%d" % k, "M", PROBE, "M%d" % k))
for k in range(1, 6):
    STARTS.append(("P%d" % k, "P", PROBE, "P%d" % k))

def read_hashes(d, label, case):
    p = os.path.join(d, "%s-%s.hashes" % (label, case))
    out = {}
    if not os.path.exists(p):
        return None
    for line in open(p):
        f = line.split()
        if len(f) >= 3:
            out[(int(f[0]), int(f[1]))] = f[2]
    return out

def read_texts(d, label, case):
    p = os.path.join(d, "%s-%s-text.jsonl" % (label, case))
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[(int(r["round"]), int(r["i"]))] = r["text"]
    return out

def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i

def read_small(p):
    try:
        return open(p).read().strip()
    except OSError:
        return "n/a"

def pipelined(label, case):
    p = os.path.join(PROBE, "%s-%s.batch" % (label, case))
    if not os.path.exists(p):
        return None
    total = 0
    windows = 0
    seen = False
    for line in open(p):
        m = re.search(r"pipelined (\d+) \(", line)
        if m:
            seen = True
            v = int(m.group(1))
            total += v
            windows += 1 if v > 0 else 0
    return (total, windows) if seen else (None, None)

hashes = {}   # (label, case) -> {(round, chat): sha}
texts = {}    # (label, case) -> {(round, chat): text}
group = {}
for label, g, d, flabel in STARTS:
    group[label] = g
    for case in CASES:
        hashes[(label, case)] = read_hashes(d, flabel, case)
        texts[(label, case)] = read_texts(d, flabel, case)

lines = []
w = lines.append
w("f3-e29ee1f1a identity run: 10 starts (M1-M5, P1-P5). P = pipe f51028a12-style build (pr1636 bin, no --exp), M = main c64.")
w("Cases n1 n2 n4 s3, 3 rounds each.")
w("")
w("A. Per start: rc, 'pipe batch: on' markers, and pipelined windows (sum over cases / windows with pipelined>0)")
for label, g, d, flabel in STARTS:
    rc = read_small(os.path.join(PROBE, label + ".rc"))
    mk = os.path.join(PROBE, label + ".markers.txt")
    on = 0
    if os.path.exists(mk):
        on = sum(1 for l in open(mk) if "pipe batch: on" in l)
    parts = []
    for case in CASES:
        t, wn = pipelined(label, case)
        if t is None:
            parts.append("%s:-" % case)
        else:
            parts.append("%s:%d/%d" % (case, t, wn))
    w("  %-8s %s rc=%s pipe_on=%d  pipelined %s" % (label, g, rc, on, " ".join(parts)))
w("")

# hash checks: sha of text must equal the hashes file
bad = 0
for label, g, d, flabel in STARTS:
    for case in CASES:
        h, t = hashes[(label, case)], texts[(label, case)]
        if h is None or t is None:
            bad += 1
            continue
        for key, sha in h.items():
            if key not in t or hashlib.sha256(t[key].encode()).hexdigest() != sha:
                bad += 1
w("Sanity: hashes not matching their text (or missing files): %d" % bad)
w("")

pstarts = [s[0] for s in STARTS if s[1] == "P"]
mstarts = [s[0] for s in STARTS if s[1] == "M"]
w("B. Per (case, round, chat). M: distinct hashes with counts over %d M starts; P: over %d P starts." % (len(mstarts), len(pstarts)))
w("   P-only = a P hash never seen in M; M-only = an M hash never seen in P; 'P starts' = how many P starts gave it.")
w("")
diff_keys = 0
round1_diff = 0
total_keys = 0
for case in CASES:
    keys = set()
    for label in mstarts + pstarts:
        if hashes[(label, case)]:
            keys |= set(hashes[(label, case)].keys())
    for key in sorted(keys, key=lambda k: (k[0], k[1])):
        rnd, chat = key
        total_keys += 1
        mcount, pcount = {}, {}
        for label in mstarts:
            h = hashes[(label, case)]
            if h and key in h:
                mcount[h[key]] = mcount.get(h[key], 0) + 1
        for label in pstarts:
            h = hashes[(label, case)]
            if h and key in h:
                pcount[h[key]] = pcount.get(h[key], 0) + 1
        ponly = [x for x in pcount if x not in mcount]
        if ponly:
            diff_keys += 1
            if rnd == 1:
                round1_diff += 1
        mtxt = []
        for label in mstarts:
            t = texts[(label, case)]
            if t and key in t:
                mtxt.append(t[key])
        def short(d):
            return " ".join("%s x%d" % (x[:12], n) for x, n in sorted(d.items(), key=lambda kv: -kv[1]))
        line = "%s r%d c%d | M %s | P %s" % (case, rnd, chat, short(mcount) or "-", short(pcount) or "-")
        w(line)
        for x in ponly:
            owners = [l for l in pstarts if hashes[(l, case)] and hashes[(l, case)].get(key) == x]
            ptxt = None
            for l in owners:
                t = texts[(l, case)]
                if t and key in t:
                    ptxt = t[key]
                    break
            if ptxt is None or not mtxt:
                info = "no text to compare"
            else:
                best = max(mtxt, key=lambda m: lcp(m, ptxt))
                idx = lcp(best, ptxt)
                pref = " (one is a prefix of the other)" if idx == min(len(best), len(ptxt)) else ""
                info = "first diff char %d vs closest M text, len P=%d M=%d%s" % (idx, len(ptxt), len(best), pref)
            w("      P-only %s: %d of %d P starts (%s); %s" % (x[:12], pcount[x], len(pstarts), ",".join(owners), info))
        monly = [x for x in mcount if x not in pcount]
        for x in monly:
            owners = [l for l in mstarts if hashes[(l, case)] and hashes[(l, case)].get(key) == x]
            w("      M-only %s: %d of %d M starts (%s)" % (x[:12], mcount[x], len(mstarts), ",".join(owners)))
w("")
w("C. Summary: keys (case,round,chat) %d; keys with a P-only hash %d; of these in round 1: %d" % (total_keys, diff_keys, round1_diff))
w("")

# D. Per case and binary: keys (round,chat) whose hash varies across that binary's 5 starts.
w("D. Run-to-run variation: keys (round,chat) with more than one distinct hash across the 5 starts of a binary.")
for case in CASES:
    for g, starts in (("M", mstarts), ("P", pstarts)):
        keys = set()
        for label in starts:
            if hashes[(label, case)]:
                keys |= set(hashes[(label, case)].keys())
        varying = 0
        for key in keys:
            vals = set()
            for label in starts:
                h = hashes[(label, case)]
                if h and key in h:
                    vals.add(h[key])
            if len(vals) > 1:
                varying += 1
        w("  %-3s %s: %d of %d keys vary" % (case, g, varying, len(keys)))
w("")
w("E. ERR counts in *.errors.txt: %s" % " ".join(
    "%s=%d" % (os.path.basename(p).split(".")[0],
               sum(1 for l in open(p, errors="replace") if "ERR" in l))
    for p in sorted(glob.glob(os.path.join(PROBE, "*.errors.txt")))))

open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines[-4:]))
