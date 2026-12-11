# T1 capy-flash vs basalt, Qwen4-35B-A3B NVFP4, 2x RTX 5060 Ti

Greedy (temperature 0), thinking off, same prompts through each OpenAI chat API. Decode median over 3 reps (bench cases) / 2 reps (depth); fixture warm-up is the cold TTFT row (depth: rep 1 is cold, partly prefix-shared with the 16K prompt for 128K). Later reps hit the server prefix cache (TTFT ~12 ms), so cached TTFT/prompt tok/s are not prefill speed.
decode tok/s = (completion_tokens-1)/(t_last-t_first); TTFT = request to first content token; prompt tok/s = prompt_tokens/TTFT.

| config | case | decode tok/s (median) | TTFT cold s | TTFT cached s (median) | prompt tok/s cold | prompt tok/s cached (median) | prompt / completion tokens | reps | reasoning chunks |
|---|---|---|---|---|---|---|---|---|---|
| A capy-flash tp2 MTP3 | conv | 221.7 | 0.012 | 0.012 | 3926.9 | 4149.8 | 49 / 785 | 3 | 0 |
| A capy-flash tp2 MTP3 | struct | 350.1 | 0.012 | 0.012 | 9368.2 | 9414.6 | 109 / 7230 | 3 | 0 |
| A capy-flash tp2 MTP3 | prose | 191.9 | 0.012 | 0.012 | 2507.9 | 2520.2 | 30 / 1200 | 3 | 0 |
| A capy-flash tp2 MTP3 | d16k | 231.9 | 7.191 | 0.018 | 2281.5 | 902078.3 | 16407 / 169 | 2 | 0 |
| A capy-flash tp2 MTP3 | d128k | 203.3 | 39.396 | 0.074 | 3327.6 | 1763881.3 | 131096 / 144 | 2 | 0 |
| B basalt split 2 GPU | conv | 202.8 | 0.032 | 0.020 | 1537.8 | 2493.7 | 49 / 965 | 3 | 0 |
| B basalt split 2 GPU | struct | 405.3 | 0.032 | 0.020 | 3426.0 | 5535.3 | 109 / 7230 | 3 | 0 |
| B basalt split 2 GPU | prose | 164.3 | 0.032 | 0.020 | 937.2 | 1502.2 | 30 / 1136 | 3 | 0 |
| B basalt split 2 GPU | d16k | 196.4 | 3.050 | 0.038 | 5379.3 | 435070.3 | 16407 / 181 | 2 | 0 |
| B basalt split 2 GPU | d128k | 163.5 | 13.164 | 0.053 | 9958.5 | 2478181.7 | 131096 / 193 | 2 | 0 |
| C basalt 1 GPU | conv | 193.1 | 0.037 | 0.019 | 1339.8 | 2571.4 | 49 / 1066 | 3 | 0 |
| C basalt 1 GPU | struct | 434.4 | 0.039 | 0.024 | 2816.9 | 4633.2 | 109 / 7230 | 3 | 0 |
| C basalt 1 GPU | prose | 152.3 | 0.032 | 0.019 | 937.1 | 1607.4 | 30 / 1200 | 3 | 0 |
| C basalt 1 GPU | d16k | 146.0 | 1.984 | 0.039 | 8269.8 | 421968.8 | 16407 / 179 | 2 | 0 |
| C basalt 1 GPU | d128k | 132.0 | 14.497 | 0.053 | 9043.0 | 2475169.7 | 131096 / 210 | 2 | 0 |

## Greedy text match (rep 1, first differing token index)

| case | A vs B | A vs C | B vs C | same-config repeat (first diff) |
|---|---|---|---|---|
| conv | differs at token 1 (char 1) | differs at token 1 (char 1) | differs at token 66 (char 287) | A: rep1 vs rep2 identical; B: rep1 vs rep2 differs at token 71 (char 309); C: rep1 vs rep2 differs at token 66 (char 287) |
| struct | identical | identical | identical | A: rep1 vs rep2 identical; B: rep1 vs rep2 identical; C: rep1 vs rep2 identical |
| prose | differs at token 5 (char 16) | differs at token 5 (char 16) | differs at token 8 (char 27) | A: rep1 vs rep2 identical; B: rep1 vs rep2 differs at token 8 (char 27); C: rep1 vs rep2 differs at token 17 (char 54) |
| d16k | differs at token 20 (char 83) | differs at token 20 (char 83) | differs at token 97 (char 506) | A: rep1 vs rep2 identical; B: rep1 vs rep2 differs at token 60 (char 290); C: rep1 vs rep2 differs at token 88 (char 448) |
| d128k | differs at token 3 (char 9) | differs at token 12 (char 50) | differs at token 3 (char 9) | A: rep1 vs rep2 identical; B: rep1 vs rep2 differs at token 3 (char 9); C: rep1 vs rep2 differs at token 22 (char 96) |

Basalt engine log (all basalt serves append to it): t1/logs/basalt.engine.log. Note: basalt conv/prose outputs differ between its own repeats at temperature 0 (first diff shown), capy-flash repeats are identical, so cross-engine token indices are not stable for basalt.
Per-request records: t1/A.jsonl, t1/B.jsonl, t1/C.jsonl (text, usage, server timings). Serve and client logs: t1/logs/.
Debug pass: t1/logs/A-dbg.round.log (NINFER_QWEN4_ROUND_LOG), t1/logs/A-dbg.mtp_calib.log (NINFER_QWEN4_MTP_CALIB), t1/logs/A-dbg.requests.jsonl (--request-log-jsonl with --log-speculation-detail), t1/logs/A-dbg.server.log; t1/logs/B-dbg.server.log, t1/logs/B-dbg/draft.log (--draft-log), plus the basalt engine log referenced in B-dbg.server.log.
t1/B-dbg.jsonl and t1/A-dbg.jsonl hold the debug-pass request records (conv, struct, prose, d16k; not for timing).
