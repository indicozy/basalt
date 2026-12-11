# usage: graph_rounds.py ENGINE_SQLITE ROUNDS   (graph-mode capture: CUPTI graph-trace rows = one decode round each)
# Per device: graph launches, mean graph duration (ms), graph busy ms/round, busy = union(graph rows, kernels, memcpys).
import sys, sqlite3, collections
path, rounds = sys.argv[1], int(sys.argv[2])
c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
def rows(q): return c.execute(q).fetchall()
g = collections.defaultdict(list); k = collections.defaultdict(list)
for d, s, e in rows("select deviceId,start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"): g[d].append((s, e))
for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    for d, s, e in rows(f"select deviceId,start,end from {t}"): k[d].append((s, e))
allv = [x for dd in (g, k) for v in dd.values() for x in v]
t0 = min(s for s, _ in allv); t1 = max(e for _, e in allv); span = t1 - t0
def union(iv):
    iv = sorted(iv); tot = 0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: tot += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    if cs is not None: tot += ce - cs
    return tot
print(f"window_ms={span/1e6:.2f} rounds={rounds}")
for d in sorted(set(g) | set(k)):
    gi = g.get(d, []); busy = union(gi + k.get(d, []))
    gb = sum(e - s for s, e in gi)
    n = len(gi)
    line = f"[GPU {d}] graph_launches={n} graph_busy_ms={gb/1e6:.2f} graph_ms_per_launch={(gb/n/1e6 if n else float('nan')):.3f} " \
           f"graph_ms_per_round={gb/1e6/rounds:.3f} busy_union_ms={busy/1e6:.2f} busy_ms/round={busy/1e6/rounds:.3f} " \
           f"idle_ms/round={(span-busy)/1e6/rounds:.3f} busy%={100*busy/span:.1f}"
    print(line)
