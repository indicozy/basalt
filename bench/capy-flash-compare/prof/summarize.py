# usage: summarize.py ENGINE   (reads prof/ENGINE_cuda_gpu_trace.csv, prof/ENGINE.client.json)
# Per device: busy (union of kernel+memcpy intervals), idle (= window span - busy), kernel time per category.
# window span = first GPU activity start .. last GPU activity end across all devices in the capture.
# Rounds: client json (capy: NINFER_QWEN4_ROUND_LOG lines; basalt: decode_windows). Tokens: completion_tokens.
import sys, re, csv, json, collections
PD = "/mnt/ai_models/llm-bench/evals/capy-compare/prof"
eng = sys.argv[1]
SHOW_OTHER = int(sys.argv[2]) if len(sys.argv) > 2 else 0
# category name -> regex; first match wins (order matters)
CATS = [
 ("cross-GPU hand-off/all-reduce", r"mailbox|hand_?off|exchange|peer|p2p|nccl|all_?reduce|all_?gather|broadcast|reduce_scatter|ncclDevKernel|xfer|transfer|signal|barrier|spin_?wait|flag_?wait|wait_?flag|flag_ge"),
 ("draft (MTP/DFlash)", r"mtp|draft|eagle|dflash|window_ids|verify|proposal"),
 ("GDN/linear-attn", r"gdn|gated_?delta|delta_?net|linear_?attn|causal_?conv|conv1d|\bssm\b|recurrent|conv_?update|seg_?conv|gates_kernel"),
 ("router/gating", r"router|top_?k|moe_?align|expert_?select|route|gating|sigmoid_?gate|topk"),
 ("MoE experts", r"moe|expert|grouped|gate_?up|down_?tma|up_?tma|down_?small|moe_?bank|marlin|fused_?experts|q8p_chain|combine_stream|finish_small_down|group_resident|native_moe|\bcombine\b"),
 ("attention", r"attn|attention|flash|fmha|\bmha\b|paged|sdpa|kv_?cache|qsa|indexer|index_?select|sparse"),
 ("lm head/sampling", r"lm_?head|logit|sampl|argmax|accept|multinomial|greedy|vocab|constraint|grammar|mask_unmapped|q5k"),
 ("dense/shared MLP", r"dense|gemm|gemv|matmul|nvjet|cutlass|wmma|\bmma\b|linear|fp4|nvfp4|scaled_?mm|\bmm_|mmq|dequant|\bmlp\b|shared|mmvf|mmvq|q80|q8_0|native_small|mma"),
 ("norms/elementwise", r"norm|rope|rotary|elementwise|silu|swiglu|gelu|vectorized|unrolled|\badd|\bmul|cast|quant|reduce|softmax|copy|fill|scale|sigmoid|residual|\bact|embed|gather|split|concat|transpose|pack|unpack|\bset|\bpost\b|ple_|\bhc_|hyper_?connection|xin_read|scatter|i32_"),
]
CATS_RE = [(n, re.compile(r, re.I)) for n, r in CATS]
ORDER = [c for c, _ in CATS] + ["memcpy H2D", "memcpy D2H", "memcpy D2D", "memset", "other"]

def classify(name):
    if name.startswith("[CUDA"):
        if "memset" in name: return "memset"
        if "HtoD" in name or "Host-to-Device" in name: return "memcpy H2D"
        if "DtoH" in name or "Device-to-Host" in name: return "memcpy D2H"
        return "memcpy D2D"
    for n, rx in CATS_RE:
        if rx.search(name): return n
    return "other"

rows = []
with open(f"{PD}/{eng}_cuda_gpu_trace.csv", newline="") as f:
    rd = csv.reader(f); hdr = None
    for r in rd:
        if hdr is None:
            if "Start (ns)" in r and "Duration (ns)" in r: hdr = {h: i for i, h in enumerate(r)}
            continue
        if not r or len(r) < len(hdr) - 2 or not r[0].strip(): continue
        try:
            st = int(float(r[hdr["Start (ns)"]])); du = int(float(r[hdr["Duration (ns)"]]))
        except ValueError: continue
        dev = r[hdr["Device"]] if "Device" in hdr else "dev?"
        name = r[hdr["Name"]] if "Name" in hdr else r[-1]
        m = re.search(r"\((\d+)\)\s*$", dev)
        rows.append((m.group(1) if m else dev, st, du, name))
if not rows: sys.exit("no GPU rows parsed")
devs = sorted({d for d, *_ in rows})
t0 = min(st for _, st, _, _ in rows); t1 = max(st + du for _, st, du, _ in rows)
span = t1 - t0
by_dev = collections.defaultdict(list)
for d, st, du, n in rows: by_dev[d].append((st, st + du, n))

def union_ns(iv):
    iv = sorted(iv); tot = 0; cs = ce = None
    for s, e, *_ in iv:
        if cs is None or s > ce:
            if cs is not None: tot += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    if cs is not None: tot += ce - cs
    return tot

client = json.load(open(f"{PD}/{eng}.client.json"))
rounds = (client.get("chat_rounds") or 0) + (client.get("prose_rounds") or 0)
ctok = (client["chat"]["completion_tokens"] or 0) + (client["prose"]["completion_tokens"] or 0)
R = max(rounds, 1)
print(f"engine={eng} window_ms={span/1e6:.2f} rounds={rounds} (chat {client.get('chat_rounds')}, prose {client.get('prose_rounds')}) "
      f"completion_tokens={ctok} tok/round={ctok/R:.3f}")
print(f"  nsys-run decode_tps chat={client['chat']['decode_tps']:.1f} prose={client['prose']['decode_tps']:.1f}")
kern_total = collections.Counter(); kern_by_name = collections.Counter(); kern_cnt = collections.Counter(); other_by_name = collections.Counter()
for d in devs:
    iv = by_dev[d]
    busy = union_ns(iv)
    cat = collections.Counter(); ksum = 0
    for s, e, n in iv:
        c = classify(n); cat[c] += e - s
        if not c.startswith("memcpy") and c != "memset":
            ksum += e - s; kern_total[c] += e - s
            if c == "other": other_by_name[n] += e - s
    for s, e, n in iv:
        if not classify(n).startswith("memcpy") and classify(n) != "memset":
            kern_by_name[n] += e - s; kern_cnt[n] += 1
    idle = span - busy
    oth = cat.get("other", 0) / ksum * 100 if ksum else 0
    print(f"\n[GPU {d}] busy_ms={busy/1e6:.2f} idle_ms={idle/1e6:.2f} busy%={100*busy/span:.1f} "
          f"busy_ms/round={busy/1e6/R:.3f} idle_ms/round={idle/1e6/R:.3f} other%={oth:.1f} kernels={len(iv)}")
    print(f"  {'category':32s} {'total ms':>10s} {'share%':>8s} {'ms/round':>10s}")
    for c in ORDER:
        if c not in cat: continue
        v = cat[c]
        pct = 100 * v / ksum if not c.startswith("memcpy") and c != "memset" and ksum else float('nan')
        print(f"  {c:32s} {v/1e6:10.2f} {pct:8.1f} {v/1e6/R:10.3f}")
    print(f"  {'IDLE':32s} {idle/1e6:10.2f} {'':8s} {idle/1e6/R:10.3f}")
if SHOW_OTHER:
    print("\nTOP 'other' kernel names (all devices):")
    for n, v in other_by_name.most_common(SHOW_OTHER):
        print(f"  {v/1e6:9.2f} ms  {n[:160]}")
else:
    print("\nTOP 25 kernel names (all devices):")
    tot = sum(kern_total.values())
    for n, v in kern_by_name.most_common(25):
        print(f"  {100*v/tot:5.1f}%  {v/1e6:9.2f} ms  n={kern_cnt[n]:<7d} [{classify(n)}] {n[:120]}")
