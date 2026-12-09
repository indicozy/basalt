#!/usr/bin/env python3
"""Chart of the #1636 GPU A/B (rb/run.sh): total decode tok/s at 1, 2 and 4 chats and the staggered 3-chat case,
main (M) against the PR branch with --exp qwen4_pipe_batch=1 (P). Reads DIR/summary.json and DIR/shas.txt.
Bars are the mean of each pair of arms; dots are the four arm runs (M1, M2, P1, P2); the P/M ratio is labelled
above each pair.

Usage: chart.py [DIR [OUT.png]]   (DIR defaults to this script's folder; OUT to DIR/pipe1636-rb.png)
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(D, "pipe1636-rb.png")
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
M_COL, P_COL = "#666666", "#257de0"   # M: neutral ink (baseline); P: series slot 1 (reference palette)
KEYS = ["n1", "n2", "n4", "s3"]
LABELS = {"n1": "1 chat", "n2": "2 chats", "n4": "4 chats", "s3": "3 chats, 3 s stagger"}

S = json.load(open(os.path.join(D, "summary.json")))
shas = {}
for line in open(os.path.join(D, "shas.txt")):
    m = re.match(r"(bin-main|pipe) ([0-9a-f]{7,40})", line)
    if m:
        shas[m.group(1)] = m.group(2)[:9]
shas.setdefault("bin-main", "?")
shas.setdefault("pipe", "?")


def tps(arm, key):
    v = S["arms"][arm][key]["tps_mean"]
    if v is None:
        sys.exit(f"{arm} {key}: no tok/s in summary.json")
    return v


GROUPS = {"M": ["M1", "M2"], "P": ["P1", "P2"]}
bars = {g: [sum(tps(a, k) for a in GROUPS[g]) / 2 for k in KEYS] for g in GROUPS}
ratio = [bars["P"][i] / bars["M"][i] for i in range(len(KEYS))]
top = max(max(max(v) for v in bars.values()), max(tps(a, k) for a in ["M1", "M2", "P1", "P2"] for k in KEYS))

fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
w = 0.34
xs = list(range(len(KEYS)))
for g, col, off in (("M", M_COL, -w / 2 - 0.02), ("P", P_COL, w / 2 + 0.02)):
    pos = [x + off for x in xs]
    ax.bar(pos, bars[g], w, color=col, label={"M": f"main {shas['bin-main']}", "P": f"PR {shas['pipe']} (pipeline on by rule)"}[g],
           zorder=3)
    for i, x in enumerate(pos):
        ax.text(x, bars[g][i] + top * 0.012, f"{bars[g][i]:.0f}", ha="center", fontsize=9, color=TXT)
        for a in GROUPS[g]:
            jit = -0.05 if a.endswith("1") else 0.05
            ax.scatter([x + jit], [tps(a, KEYS[i])], s=16, color=TXT, zorder=4)
for i, x in enumerate(xs):
    ax.text(x, max(bars["M"][i], bars["P"][i]) + top * 0.08, f"P/M {ratio[i]:.2f}x", ha="center", fontsize=9.5,
            color=TXT, fontweight="bold")
ax.scatter([], [], s=16, color=TXT, label="single runs (M1, M2, P1, P2)")
ax.set_xticks(xs); ax.set_xticklabels([LABELS[k] for k in KEYS], fontsize=9)
ax.set_ylabel("total decode tok/s (mean of 3 rounds)", color=TXT2, fontsize=9)
ax.set_ylim(0, top * 1.4)
ax.yaxis.grid(True, color=GRID, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(colors=TXT2, length=0)
ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3)
fig.suptitle(f"Qwen4 35B, two-card split: pipelined batch windows, P/M {ratio[0]:.2f}x at 1 chat, {ratio[1]:.2f}x at 2, "
             f"{ratio[2]:.2f}x at 4, {ratio[3]:.2f}x staggered", x=0.02, ha="left", fontsize=11, color=TXT)
ax.set_title(f"main {shas['bin-main']} vs PR {shas['pipe']}, pipeline on by rule (no --exp)\n"
             f"2x RTX 5060 Ti 16 GB at 180 W, layer split; 1024-token replies; 3 rounds per arm, order M P P M",
             loc="left", fontsize=8.2, color=TXT2)
fig.tight_layout()
fig.savefig(OUT)
print(OUT)
