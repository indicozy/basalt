#!/usr/bin/env python3
"""Summary of the #1636 GPU A/B (rb/run.sh): arms M1 P1 P2 M2 at 1, 2 and 4 chats (n1 n2 n4) and the staggered
3-chat case (s3), 3 rounds each. Any subset of arms and cases may be present (quick mode, ARMS/CASES in run.sh).

Usage: summary.py [DIR]   (DIR defaults to this script's folder). Writes DIR/summary.txt and DIR/summary.json.
Reads DIR/<arm>-<key>.jsonl (aggregate rows, agg_tps) and DIR/<arm>-<key>.batch (the 'basalt batch:' lines).
A case counts as present when its .jsonl exists; missing arms or cases are skipped (no row, no gate, no ratio).

Per arm and case: total decode tok/s (mean of the round aggregates), and from the batch lines (weighted by
windows): ms per window, stage0 / stage1 ms (P only), rows per window, drafts per slot, pipelined count and drains.
Ratios per case, only where both M and P exist: P/M pooled (mean of the P arms over mean of the M arms), and the
two ABBA pairs (M1 vs P1 = order 1-2, P2 vs M2 = order 3-4) where both members exist.
Gates: every present arm has 3 rounds with no error line; every present P arm is pipelined at n2 and n4 and has
drains <= 0.1 x pipelined there (GATE FAIL otherwise); every present M arm is not pipelined; diag-P.summary (if
present) says PASSED. Exit 0 when all gates pass, otherwise exit 1.
"""
import json
import os
import re
import statistics
import sys

D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ARMS = ["M1", "P1", "P2", "M2"]
KEYS = ["n1", "n2", "n4", "s3"]
ROUNDS = 3
DRAIN_SHARE = 0.1
ok = True
lines = []


def out(s=""):
    lines.append(s)


def gate(cond, text):
    global ok
    out(("GATE ok   " if cond else "GATE FAIL ") + text)
    ok = ok and bool(cond)


# The window line of a P run has the pipeline fields; an M (main) run stops after "round upkeep" (the stage and
# pipeline fields are optional, so M's window stats parse too).
WIN = re.compile(r"(\d+) windows, ([\d.]+) rows each: window ([\d.]+) ms .*?between windows ([\d.]+) ms, "
                 r"round upkeep ([\d.]+) ms"
                 r"(?:, stage0 ([\d.]+) ms, stage1 ([\d.]+) ms, pipelined (\d+) "
                 r"\(chain A (\d+), chain B (\d+)\), s0 ([\d.]+) ms, s1 ([\d.]+) ms, drains (\d+) \((\d+) for upkeep\))?")
SLOT = re.compile(r"per window: ([\d.]+) slots, ([\d.]+) tokens kept, ([\d.]+) drafts offered, ([\d.]+) accepted")


def agg_rounds(arm, key):
    """Round aggregates (agg_tps) and error lines for one arm and case; tps is None when the case is absent."""
    p = os.path.join(D, f"{arm}-{key}.jsonl")
    if not os.path.exists(p):
        return None, 0
    tps, errs = [], 0
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            x = json.loads(line)
            if "error" in x:
                errs += 1
            elif x.get("agg"):
                tps.append(x.get("agg_tps"))
    return tps, errs


def batch_stats(arm, key):
    """Window-weighted batch metrics from DIR/<arm>-<key>.batch; None when there are no batch lines."""
    p = os.path.join(D, f"{arm}-{key}.batch")
    if not os.path.exists(p):
        return None
    W = 0.0
    W_stage = 0.0
    acc = dict(ms=0.0, s0=0.0, s1=0.0, rows=0.0, pipe=0, drains=0, slots=0.0, offered=0.0, accepted=0.0)
    pending = None
    n_pairs = 0
    with open(p) as f:
        for raw in f:
            m = re.search(r"basalt batch: (.*)", raw)
            if not m:
                continue
            body = m.group(1)
            w = WIN.search(body)
            if w:
                g = w.groups()
                pending = dict(n=float(g[0]), rows=float(g[1]), ms=float(g[2]),
                               s0=float(g[5]) if g[5] is not None else None,
                               s1=float(g[6]) if g[6] is not None else None,
                               pipe=int(g[7]) if g[7] is not None else 0,
                               drains=int(g[12]) if g[12] is not None else 0)
                continue
            s = SLOT.search(body)
            if s and pending:
                n = pending["n"]
                W += n
                acc["ms"] += pending["ms"] * n
                acc["rows"] += pending["rows"] * n
                if pending["s0"] is not None:
                    W_stage += n
                    acc["s0"] += pending["s0"] * n
                    acc["s1"] += pending["s1"] * n
                acc["pipe"] += pending["pipe"]
                acc["drains"] += pending["drains"]
                acc["slots"] += float(s.group(1)) * n
                acc["offered"] += float(s.group(3)) * n
                acc["accepted"] += float(s.group(4)) * n
                n_pairs += 1
                pending = None
    if n_pairs == 0:
        return None
    return dict(windows=int(W), ms_per_window=acc["ms"] / W,
                stage0_ms=(acc["s0"] / W_stage) if W_stage else None,
                stage1_ms=(acc["s1"] / W_stage) if W_stage else None,
                rows_per_window=acc["rows"] / W,
                drafts_per_slot=(acc["offered"] / acc["slots"]) if acc["slots"] else None,
                pipelined=acc["pipe"], drains=acc["drains"], slots_per_window=acc["slots"] / W,
                accepted_per_window=acc["accepted"] / W)


def diag_ok():
    p = os.path.join(D, "diag-P.summary")
    if not os.path.exists(p):
        return None
    return "PASSED" in open(p).read()


res = {"arms": {}, "cases": {}}
for arm in ARMS:
    res["arms"][arm] = {}
    for key in KEYS:
        tps, errs = agg_rounds(arm, key)
        if tps is None:
            res["arms"][arm][key] = None
            continue
        b = batch_stats(arm, key)
        entry = dict(rounds=len(tps), errors=errs, agg_tps=tps,
                     tps_mean=(statistics.mean(tps) if tps and all(tps) else None), batch=b)
        res["arms"][arm][key] = entry
        gate(entry["rounds"] == ROUNDS and errs == 0, f"{arm} {key}: rounds {entry['rounds']}, errors {errs}")


def get(arm, key):
    """The entry for one arm and case, or None when that case is absent."""
    return res["arms"].get(arm, {}).get(key)


out(f"ARMS (mean of the rounds, total decode tok/s)")
out(f"{'arm':4} {'case':4} {'tok/s':>8} {'ms/win':>8} {'stg0':>7} {'stg1':>7} {'rows/w':>7} {'drf/slot':>9} {'pipe':>6} {'drains':>7} {'windows':>8}")
for arm in ARMS:
    for key in KEYS:
        e = get(arm, key)
        if e is None:
            continue
        b = e["batch"] or {}
        f = lambda v, fmt: (fmt % v) if v is not None else "-"
        out(f"{arm:4} {key:4} {f(e['tps_mean'], '%8.1f')} {f(b.get('ms_per_window'), '%8.2f')} "
            f"{f(b.get('stage0_ms'), '%7.2f')} {f(b.get('stage1_ms'), '%7.2f')} {f(b.get('rows_per_window'), '%7.2f')} "
            f"{f(b.get('drafts_per_slot'), '%9.2f')} {f(b.get('pipelined'), '%6d')} {f(b.get('drains'), '%7d')} "
            f"{f(b.get('windows'), '%8d')}")

out()
out("RATIOS P/M (tok/s), only where both M and P exist")
fr = lambda v: ("%.3f" % v) if v is not None else "-"
for key in KEYS:
    m_arms = [a for a in ("M1", "M2") if get(a, key) and get(a, key)["tps_mean"]]
    p_arms = [a for a in ("P1", "P2") if get(a, key) and get(a, key)["tps_mean"]]
    c = dict(pooled=None, abba1=None, abba2=None)
    if m_arms and p_arms:
        c["pooled"] = statistics.mean(get(a, key)["tps_mean"] for a in p_arms) / \
            statistics.mean(get(a, key)["tps_mean"] for a in m_arms)
        if "M1" in m_arms and "P1" in p_arms:
            c["abba1"] = get("P1", key)["tps_mean"] / get("M1", key)["tps_mean"]
        if "M2" in m_arms and "P2" in p_arms:
            c["abba2"] = get("P2", key)["tps_mean"] / get("M2", key)["tps_mean"]
        res["cases"][key] = c
        out(f"{key:4} pooled {fr(c['pooled'])}   ABBA pair 1 (M1 vs P1) {fr(c['abba1'])}   "
            f"ABBA pair 2 (P2 vs M2) {fr(c['abba2'])}")
if not res["cases"]:
    out("(no case has both M and P)")

out()
for arm in ("P1", "P2"):
    for key in ("n2", "n4"):
        e = get(arm, key)
        if e is None:
            continue
        pb = e["batch"]
        if pb is None:
            gate(False, f"{arm} {key}: no batch lines")
            continue
        gate(pb["pipelined"] > 0, f"{arm} {key}: pipelined windows {pb['pipelined']}")
        lim = DRAIN_SHARE * pb["pipelined"]
        gate(pb["drains"] <= lim, f"{arm} {key}: drains {pb['drains']} <= {DRAIN_SHARE:g} x pipelined "
             f"{pb['pipelined']} (limit {lim:.0f})")
for arm in ("M1", "M2"):
    for key in ("n2", "n4"):
        e = get(arm, key)
        if e is None:
            continue
        mb = e["batch"]
        gate(mb is None or mb["pipelined"] == 0, f"{arm} {key}: pipelined {mb['pipelined'] if mb else 'no batch lines'} (expect 0)")
dg = diag_ok()
if dg is not None:
    gate(dg, "diag-P batch check PASSED")
res["ok"] = ok
out("RESULT " + ("ok" if ok else "FAIL"))

text = "\n".join(lines) + "\n"
open(os.path.join(D, "summary.txt"), "w").write(text)
with open(os.path.join(D, "summary.json"), "w") as f:
    json.dump(res, f, indent=2)
sys.stdout.write(text)
sys.exit(0 if ok else 1)
