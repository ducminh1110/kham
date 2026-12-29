# KHẢM: P0 + P1 prototype, E0 and X1 results (25/12/2026)

Prototype in Python + Numba on one CPU core (ARM Neoverse-N1, no AVX-512). Data: the Vietnamese chat set
(data/train.bin, 8k BPE). Scored on the first 100k tokens of data/val.bin, positions ≥ 48, assistant tokens only:
the same positions for every model. Loss in nats per token (lower is better).

## E0 (/mnt/data/kham/logs/kham_e0.txt)
- Capacity: one 8192-bit vector holds about 129 bundled items with 99% read-back, 257 items with 93%.
- Hamming distance: 77 ns per 8192-bit comparison.
- Lookup among 1M tiles (16 tables × 24 bits): about 25 µs. The design's rule is: under 10 µs go, over 100 µs change the index.
- **XOR keys (design T0/T1) do not keep similarity:** contexts that differ by 1 token are about 4100 bits apart,
  as far apart as random vectors. Majority (bundle) keys do keep it: 1 of 4 tokens different gives 1542 bits.
- **The LSH and θ_near settings contradict each other:** 24-bit LSH finds 71% of tiles at 10% distance, 9% at 20%,
  and 0% at 3500 bits (θ_near). So "near but not equal" tiles are never retrieved.

## X1 (/mnt/data/kham/logs/kham_x1_*.json, kham_baselines.json)
| model | data | train time | nats |
|---|---|---|---|
| transformer (own arch, CPU) | 2.44M tok | 60 min, 8 cores | **2.71** |
| transformer | 0.39M tok | 15 min | 4.14 |
| 4-gram, absolute discounting | 25M tok | 15 s | 2.90 |
| 4-gram | 2.44M tok | 1 s | 3.44 |
| 3-gram | 1M tok | <1 s | 3.71 |
| KHẢM A: design as written (XOR, LSH 24 bit, plain Hedge) | 1.95M tok (store full) | 2.4 min, 1 core | 4.73 |
| KHẢM A+: XOR, fixed-share Hedge + hit-aware context | 1.9M tok (store full) | 2.3 min | 4.26 |
| KHẢM B: majority keys, LSH 12 bit, A+ mixing | 1M tok | 3.8 min | 4.65 |

Findings
1. Plain Hedge puts all weight on the 1-token level, because Hedge tracks the best single expert, not the best
   mixture. Fixed-share plus hit-aware context fixed most of this (4.73 → 4.26).
2. Writing only on surprise (s > 6 bits) throws away the statistics of contexts that were predicted fairly well
   but not stored. A count model keeps all of them, which is a large part of why 4-gram counting wins.
3. With XOR keys every new 6-token context is a new tile: about 0.5–0.7 tiles per token, so the 600k-per-level
   RAM cap filled at about 2M tokens.
4. Majority keys merge different contexts into one tile, so predictions blur: fewer tiles, worse loss.

## Gate
The design says KHẢM must beat its nearest competitor, n-gram counting: "if KHẢM does not beat them, the HDC part
and the sleep phase are not worth it." It does not. It is about 0.8 nats behind 4-gram on the same data, and the
4-gram trains in seconds. X1 = **fix the level encoding before going on** (design: "Kém xa: sửa mã hóa tầng").
At short time budgets KHẢM does beat the transformer (4.26 after 2.3 min vs 4.14 after 15 min), but
counting beats both by a wide margin.

---
# Protocol log (from 2026-12-25, format of the research protocol section 10)

Machine for all rows below: 1 VM, 8× ARM Neoverse-N1, 15 GB RAM, no GPU. Code: git repo ~/minichat/kham.
Rows R-0001…R-0003 are E0 and X1 above.

## R-0004 · 2026-12-25 · M0 · R0 · counting core check
Hypothesis: interpolated modified KN (kn.py) is a correct, stronger counting baseline than X1's 4-gram.
Prediction: sums to 1; KN4 below 3.44 nats at 2.44M Vietnamese tokens.
Result: sums 1.00000 at 3 positions. Vietnamese dev-B: KN4 3.234, KN5 3.212 (2.44M tok, 4 s); KN5 2.714 (25M tok, 104 s).
Python dev (scored half): KN3 3.583, KN4 3.472, KN5 3.423, KN6 3.419; KN backs off to order ≤ 2 on 10.0%.
Conclusion: baseline confirmed. KN5 at 25M tokens ≈ the 60-minute CPU transformer (2.711).

## R-0005 · 2026-12-25 · M0 · R0 · X1b smoke (Vietnamese, 200k tokens, seed 1)
Result: KN5 3.9953 → KN5+HDC 3.9944 (gain 0.0009); on back-off positions (21.5%) 5.026 → 5.022.
Hit rate within θ: T2 72%, T3 12.6%, T4 0.8%. Wake 1.7 min (≈0.5 ms/token, 3 levels on 3 cores).
Conclusion: smoke only, not a gate run.

## R-0006 · 2026-12-25 · M0 side probe · R0 · KN5 + file cache on Python (dev only)
Hypothesis (backlog "session cache"): code repeats local names; a per-file unigram + bigram cache mixed with KN5
lowers loss on unseen files.
Prediction: not pre-registered (exploratory probe while X1b ran). Flagged as unusually good, so checked below.
Config: cache_probe.py; window 2000 tokens; λ grid fitted on dev second half, scored on dev first half.
Result: KN5 3.4231 → KN5+cache **2.7230** nats/token (gain 0.700). λ_uni 0.05, λ_bi 0.45.
Self-check: the cache uses only tokens before t in the same file (counts updated after the prediction); the
mixture is a proper distribution; λ was not chosen on the scored half. Consistent with the code-naturalness
literature (cache n-grams strongly beat plain n-grams on code; recalled, sources not yet opened).
Conclusion: the strongest R0 lead so far. To confirm on Vietnamese text and with seeds/other splits.
Addendum (same day): the same probe on the Vietnamese chat set (cache = previous 2000 tokens of the val stream,
bigram cache over the whole earlier stream; λ fitted on dev-A, scored on dev-B): KN5 3.2121 → **3.1141**
(gain 0.098; λ_uni 0, λ_bi 0.10). Much smaller than on code, as expected: chat text repeats less locally.

## R-0007 · 2026-12-25 · M0 attempt 1 · R0 · X1b on Python code, 3 seeds
Hypothesis: the HDC fallback (v0.2) lowers KN5 loss on held-out Python files by ≥ 0.05 nats/token.
Prediction (JOURNAL, before results): gain 0.00–0.03 → fail.
Config: x1b.py, commit after 642d7e4; seeds 1/2/3; 2.08M train tokens (CPython stdlib, 447 files); 64×12-bit LSH,
1024-bit sketch, shortlist 32, θ 2000, reach 2500; λ fitted on dev 2nd half, scored on dev 1st half (160k tokens).
Result: KN5 3.4231; KN5+HDC (gated ≤ 2) 3.4197 ± 0.0006; **gain 0.0034 ± 0.0006**. HDC everywhere: gain 0.0032 ± 0.0008.
On back-off positions (10.0%): 4.979 → 4.945 ± 0.006. Hit rate within θ: T2 0.79, T3 0.105, T4 0.55.
Cost: wake 19.5 ± 1.6 min (8-core ARM VM, 3 cores used), eval 1.7 min, 1.27M tiles (≈1.3 GB keys), RAM ≈ 2.5 GB.
vs baseline: 0.047 short of the gate.
Conclusion: **M0 not passed** (attempt 1 of 8). Prediction confirmed.

## R-0008 · 2026-12-25 · M0 Step A · toy task with a known answer (x1b.py --data toy)
Result: KN5 3.4223 → KN5+HDC everywhere 1.7195 (gain 1.70); gated ≤ 2: gain 0.0 (KN never backs off below order 3).
Conclusion: no implementation bug; the "back-off ≤ 2" trigger can miss exactly the cases where HDC helps.

## R-0009 · 2026-12-25 · M0 Step B · exact neighbours (oracle.py, seed 1 store, 2000+2000 positions)
Result: hit rate T2/T3/T4 0.915/0.489/0.662 (LSH 0.79/0.105/0.55); gain gated 0.008, everywhere 0.027.
Conclusion: LSH loses ≈ 4/5 of T3 neighbours, but a perfect index still stays below 0.05. Limit = representation.

## R-0010 · 2026-12-25 · M0 attempt 2 · R0 · online HDC memory (x1c.py), 3 seeds
Hypothesis: writing while reading (the design's mode), the HDC memory adds information beyond exact caches.
Prediction (JOURNAL, before results): +HDC over KN5+cache 0.00–0.04 → fail. **Refuted for the weak cache.**
Config: stores from R-0007 (seeds 1/2/3), wake on during dev reading (evidence logged before each write), scored half
read first; λ/weights fitted on the other half. Online pass 4.3–7.6 min for 320k tokens.
Results (scored half, nats/token, mean of 3 seeds, sd ≤ 0.003):
| model | loss | HDC gain |
|---|---|---|
| KN5 | 3.4231 | |
| KN5 + HDC online | 2.8008 | 0.622 vs KN5 |
| KN5 + uni/bigram file cache | 2.7230 | |
| KN5 + that cache + HDC | 2.6131 | 0.110 vs that cache |
| KN5 + per-file dynamic 4-gram cache (pre-registered pick on the fit half) | 2.5788 | |
| … + HDC | 2.5139 | 0.065 |
| strongest exact baseline: KN5 + per-file + whole-stream dynamic caches + bigram cache, 2-fold | 2.494 / 3.031 | |
| … + HDC, 2-fold | 2.479 / 3.005 | **0.020 ± 0.001** |
Self-critique: the formal pre-registered rule says pass (0.065), but the halves disagree on which exact cache is best,
and against the strongest exact baseline (fitted both ways) HDC adds 0.020. The design itself says KHẢM must beat
its nearest competitor, not a weak baseline. Deviation decided after seeing results; disclosed here and in JOURNAL.
Conclusion: **M0 not passed** under the fair comparison. The HDC memory works as a fuzzy cache that is slightly
worse than an exact dynamic n-gram cache (2.80 vs ≈ 2.52 alone) and adds ≈ 0.02 nats on top of it.
Side result worth keeping: pure counting with dynamic caches takes code dev loss from 3.42 to 2.49 nats (−0.93).

## R-0011 · 2026-12-26 · exploratory (not a milestone gate) · R0 · X1b on Vietnamese chat (x1b.py --data vi, seed 1)
Config: 2.44M train tokens, caps 300k/1.5M/150k tiles, 64×12-bit LSH, θ 2000; dev-B scored positions 75,265.
Result: KN5 3.2121 → KN5 + HDC at back-off ≤ 2: 3.2114 (gain 0.0007); everywhere 3.2112 (gain 0.0009).
On back-off positions (6.5% of tokens): 4.4895 → 4.4798. LSH hit rate T2/T3/T4 0.82/0.13/0.015. Wake 20.7 min.
Conclusion: same picture as code (R-0007): a frozen HDC fallback adds nothing measurable over KN5 on Vietnamese.

## R-0012 · 2026-12-26 · M0 attempt 3 · R0 · HDC keys from causal syntactic state (astfeat.py + x1d.py --key v1)
Hypothesis: an HDC key bundling causal syntactic state (13 columns: statement kind, bracket stack with opener,
enclosing blocks, last token classes, binding class of the last name, line position, indentation) with the last
three tokens predicts better than any exact count model given the same information.
Prediction (JOURNAL, before results): S adds 0.03–0.12 over base; H adds 0.00–0.03 over base+S.
Config: train 2.08M + dev 0.32M tokens, D = 8192, 19 votes; neighbours = 1024-bit sketch scan over all memory
(train + dev already read), top 64 re-ranked on full keys, k = 32, τ = 128 (chosen on the fit half).
Causality: 3,000 random positions re-tokenized from the prefix, 0 mismatches (after fixing 2 leaks the test found).
Shortlist vs full brute force: same nearest distance in 98–99% of 300 queries (mean 398.6 vs 398.4 bits).
Results (nats/token, 2-fold; F→S = fitted on F, scored on S):
| | base | base+S | base+H | base+S+H | H over base+S |
|---|---|---|---|---|---|
| seed 1, F→S / S→F | 2.4903 / 3.0261 | 2.3772 / 2.9327 | 2.3828 / 2.9309 | 2.3391 / 2.8911 | 0.0381 / 0.0416 |
| seed 2, F→S / S→F | same | same | 2.3825 / 2.9310 | 2.3388 / 2.8910 | 0.0384 / 0.0417 |
Mean H over base+S: **0.0400 (seed 1), 0.0401 (seed 2)**. S over base 0.103, H over base 0.101, KN5 + H alone 0.66–0.76.
Cost per seed: keys 6 s, neighbour search 30.5 min (8 cores), total 31.5 min; RAM 3.2 GB.
Seed 3 was stopped: seeds differ by < 0.001, so a third seed would need +0.07 to lift the mean to 0.05 (protocol
asks 3 seeds near a gate; the outcome here is not near enough to change). Disclosed deviation.
Conclusion: **M0 not passed (0.040 < 0.05)**, but the first HDC result with a real effect. Prediction for S held;
prediction for H refuted on the high side. Best dev loss: 2.494 → 2.339 (scored half), 3.031 → 2.891 (other half).

## R-0013 · 2026-12-26 · M0 attempt 4 · R0
Hypothesis: HDC key v2 (key v1 + tokens t-4..t-6 + up to 8 in-scope names, role-bound) adds ≥ 0.05 nats over
base+S on held-out Python (dev), mean of 3 seeds.
Prediction (pre-registered): 0.035–0.065.
Config: x1d.py --key v2, seeds 1/2/3, train 2.08M tokens, dev 320,701 tokens (2-fold EM), CPU 8 cores, RAM 3.2 GB,
≈33 min per seed (HDC search dominates).
Result (H over base+S, F→S / S→F, mean):
- seed 1: 0.1555 / 0.0920 → 0.1237
- seed 2: 0.1556 / 0.0918 → 0.1237
- seed 3: 0.1550 / 0.0919 → 0.1235
Mean over 3 seeds: 0.1236 ± 0.0001.
Fairness check (x1e_check.py, pre-registered): exact side given ≥ the same context (dynamic caches order 7 per file
and whole stream, static ∞-gram): H still adds 0.0978 / 0.0818 (seed 1, mean 0.0898) and 0.0981 / 0.0816
(seed 2, mean 0.0899). Without the top-5 files: 0.095 / 0.073. Gain is broad, not a near-duplicate artefact.
Prediction refuted high (0.09 vs 0.035–0.065).
Conclusion so far: passes the M0 gate on dev by a wide margin; awaiting seed 3 and the single test confirmation.

## R-0014 · 2026-12-26 · M0 test confirmation (test run 1 of 2) · R0
Config: x1t.py (pre-registered), key v2, new codebook seed 4, k = 32, τ = 128, EM weights fitted on dev and applied
unchanged to test. Test split: 285,825 tokens of held-out Python stdlib files, never used before.
Result: KN5 3.8696 · strong exact side 2.5787 · strong exact + H 2.5022 → **H adds 0.0765 nats** (prediction
0.05–0.11; pass ≥ 0.05). HDC search 26.2 min on 8 CPU cores; whole run 26.8 min.
Self-critique: the comparison is against the strong exact side (same or longer context than the HDC key), which is
stricter than the base+S gate used on dev; weights were not tuned on test; one codebook seed (seeds differed by
≤ 0.0002 on dev). Weakness: one domain (Python stdlib), 2.1M train tokens; whether HDC helps on natural language is
open (R-0011 Vietnamese exploratory: +0.0007, i.e. no).
Conclusion: **M0 passed.** HDC stays, for code, as the fallback/neighbour component over syntactic + scope keys.

## R-0015 · 2026-12-26 · M1 dev, counting core (KHAM v0.3) · R0
Data: /mnt/data/kham/data/m1 (DATA.md): 31.8M train tokens (BPE 16k), after MinHash dedup (vi_wiki: 71,394 near-dup
template stubs removed) and 13-gram decontamination against all eval sets (overlap after ≤ 1.2e-5).
Config: KN4/KN5 (numba hash tables), ∞-gram (suffix array), per-document and whole-stream dynamic caches, EM mixture
by bins (∞ match length × KN back-off), 2-fold by document. KN6 skipped: this machine's free RAM (≈5.5 GB).
Train (build) time 284 s on 8 CPU cores; whole eval 6.5 min.
Result, bits/byte on dev:
| domain | best n-gram/∞-gram | KHAM v0.3 doc-only | KHAM v0.3 (+ stream cache) |
|---|---|---|---|
| vi_wiki | 1.103 | 1.022 | 0.804 |
| en_wiki | 1.839 | 1.637 | 1.634 |
| vi_news | 1.342 | 1.249 | 1.231 |
| code    | 1.779 | 1.225 | 1.184 |
Size (C0): KN5 tables 1.39 GB in RAM (102.9M entries), KN4 0.73 GB, ∞-gram text + suffix array 0.51 GB;
training tokens 63.6 MB raw, 27.4 MB xz.
Self-critique: the whole-stream cache adapts across dev documents (dynamic evaluation); most of the vi_wiki gain
comes from it (Wikipedia template pages that survive dedup below Jaccard 0.8), so doc-only is the headline number
for the transformer comparison. Mixture weights are fitted on the other fold of the same domain.
Conclusion: below the best n-gram/∞-gram in all four domains (first M1 condition met on dev). Transformer gap: pending.

## R-0016 · 2026-12-26 · M1 dev: transformer baselines at equal time · (baseline, gradient)
Config: train.py --arch base (GPT, d 256, 6 layers, 4 heads, ctx 256), same data/tokenizer (BPE 16k), 8 CPU cores.
5-min run: 0.49M tokens seen. 60-min run: 6.22M tokens seen (≈ 0.2 epoch; ~10 min of it shared the CPU with a side
evaluation, ≈ 3% fewer steps). Scored with m1_tfeval.py (sliding window, stride 128).
bits/byte on dev:
| domain | transformer 5 min | transformer 60 min | KHAM v0.3 doc-only (4.7 min) | KHAM v0.3 |
|---|---|---|---|---|
| vi_wiki | 2.437 | 1.605 | 1.022 | 0.804 |
| en_wiki | 3.051 | 2.400 | 1.637 | 1.634 |
| vi_news | 2.237 | 1.771 | 1.249 | 1.231 |
| code    | 3.372 | 2.323 | 1.225 | 1.184 |
Self-critique: on this CPU the transformer is compute-starved (6M tokens in an hour); on a GPU it would see 100×
more tokens in the same hour and the gap would shrink or reverse. The comparison is fair for "same hardware, same
time" (protocol), not a claim that counting beats transformers in general. The gap is reported, not used as a
quality claim.
Conclusion: M1 conditions met on dev (below best n-gram/∞-gram in all domains; gap to the transformer measured).
Next: one test confirmation run (pre-registered below in JOURNAL).

## R-0017 · 2026-12-26 · M1 test confirmation (test run 1 of 2) · R0
bits/byte on test: best n-gram/∞-gram → KHAM v0.3 doc-only (→ + stream cache); transformer 5 / 60 min:
- vi_wiki 1.071 → 0.995 (0.738); 2.512 / 1.616
- en_wiki 1.837 → 1.587 (1.584); 3.067 / 2.407
- vi_news 1.314 → 1.215 (1.199); 2.249 / 1.769
- code    1.856 → 1.246 (1.204); 3.424 / 2.372
Prediction (gains 0.05–0.6 bpb, code largest): held (0.076–0.610, code largest). Build 253 s.
Conclusion: **M1 passed.** Caveat as in R-0016: same CPU, same time; the transformer is compute-starved here.

## R-0018 · 2026-12-26 · M2 baseline: counting sampler on HumanEval+ · R0
Config: m2gen.py, KN5 over 2.37M stdlib code tokens (M1 BPE 16k) + document cache, token healing, temperature 0.8,
top-p 0.95, 5 samples per task, sandboxed check against the prompt's doctest examples (found in 70/164 prompts).
Scored with the official EvalPlus 0.3.1 harness inside bubblewrap (no network).
Result: **HumanEval pass@1 0.0%, HumanEval+ 0.0%** (164 tasks). No sample passed the prompt's own examples.
Generation 51 min (≈ 3.7 s per sample).
Prediction 0–2%: held. Samples echo the docstring; the counting core reproduces text, it does not compose code.
Conclusion: starting point for M2 is zero. Next: D-006 options A+B.

## R-0019 · 2026-12-26 · M2 option B: example-guided program search, HumanEval+ · R0
Hypothesis: bottom-up enumeration over a small expression library, verified on the prompt's own examples, solves
some HumanEval tasks without any training. Prediction (JOURNAL, D-006): 1–5% HE+.
Config: m2search.py, examples parsed from the prompt (128/164 tasks), 5 s budget per task, ≤ 300k expressions,
observational equivalence, shortest match first; whole search in bubblewrap (no network, read-only, 2 GB RLIMIT_AS
after a first run hit the OOM killer: an expression built a multi-GB string). No training data used.
Result (official EvalPlus, sandboxed): **HumanEval 6.7%, HumanEval+ 6.1%** (11 / 10 of 164). Search 7.2 min total.
Found expressions matched the examples in 47 tasks; 37 of those were wrong on hidden tests (overfitting to 1–3
examples: e.g. HumanEval/0 → 'len([...]) % 2 == 0').
Prediction refuted high (6.1 vs 1–5).
Self-critique: no contamination path (no data); the library was written by hand from general Python knowledge,
not from benchmark solutions. Weakness: few examples per task → most matches are wrong.
Next: rank matching candidates by plausibility (KHAM LM likelihood of the code given the docstring, MDL) instead of
shortest-first, and widen the library; MBPP+ run in progress.

## R-0020 · 2026-12-26 · M2: rank matches by a learned intent prior · R0
Hypothesis: among expressions that match the examples, the one whose code tokens co-occur with the docstring
words in training code (PMI from 4,256 documented stdlib functions, m2prior.py) is right more often than the
shortest. Prediction: HE+ 6.1 → 7–10%.
Config: m2search.py --rank prior, up to 30 matches per task, score = mean max-PMI − 0.02·length.
Result: **HumanEval 6.7%, HumanEval+ 6.7%** (11/164 both); +1 task on HE+ vs R-0019. Search 9.3 min.
Prediction: below range (6.7 vs 7–10). Self-critique: one task is within noise; the prior is weak (4k functions,
noisy associations such as sorted ↔ "unset"). More documented code would sharpen it.

## R-0021 · 2026-12-26 · M2: wider intent prior, HumanEval+ dev half, GitHub ARM64 runner · R0
Hypothesis: a prior from 44k documented functions (prior_wide, DATA.md) ranks matches better than the 4k-function
prior. Prediction: dev HE+ 6/85 → 7–9/85.
Config: m2search --rank prior --prior prior_wide.json --split dev, budget 5 s; GitHub ubuntu-24.04-arm (Neoverse-N2,
4 vCPU, 15 GB), bubblewrap sandbox verified to have no network; run 51926475532.
Result: **dev HE 6/85 (7.1%), HE+ 6/85 (7.1%)**, same as the 4k prior on dev (R-0020 recomputed on the dev half: 6/85).
22 of 69 tasks with examples got a matching expression. Search 5 min 06 s, single-threaded, mostly bound by the
per-task time budget. Unit tests pass on aarch64.
Prediction refuted (no gain). The prior is not the bottleneck: most matches are wrong because 1–3 examples
under-determine the function, and most tasks have no match at all in the current expression space.

## R-0022 · 2026-12-26 · Infrastructure: parallel search on 4 ARM64 runners × 4 workers
Same config as R-0021 (HE dev, prior_wide, budget 5 s), split over 4 GitHub ubuntu-24.04-arm jobs, 4 processes each
(run 51928074532). Search wall time: max 25.5 s per shard vs 305 s single-threaded (≈ 12× faster); whole run incl.
setup and scoring 3 min 26 s. Score identical: dev HE+ 6/85 (7.1%), as expected (each task keeps its full budget).

## R-0023 · 2026-12-26 · M2: program search on MBPP+ dev half (GitHub ARM64) · R0
Config: as R-0021 (prior_wide, budget 5 s), MBPP+ dev half (183 tasks; the single test line in each prompt is the
only example), run 51927267915. Prediction (D-006): 3–10%.
Result: **dev MBPP 19/183 (10.4%), MBPP+ 15/183 (8.2%)**. 109 of 170 tasks with an example got a matching
expression; most fail the hidden tests (one example under-determines the function). Search 9 min, one process.
Target 47.9% MBPP+ (DeepSeek-Coder-1.3B-base): far.

## R-0024 · 2026-12-26 · M2: sketch search (D-007 option E), HE+ and MBPP+ dev halves · R0
Hypothesis: a richer program space raises the share of tasks with a correct candidate. Prediction: dev HE+ 7.1 → 9–13%,
MBPP+ 8.2 → 10–14%.
Config: m2search --sketch 1 --rank prior --prior prior_wide.json, budget 5 s; 8 ARM64 runners × 4 workers per
dataset (runs 51928918549 HE, 51928920178 MBPP); search wall ≤ 25 s per shard.
Result: **dev HE+ 11/85 (12.9%)** (base 12.9%), **dev MBPP+ 22/183 (12.0%)** (base 14.8%). Best so far on dev.
Prediction held on both.
Self-critique (rule 7.3): the sketches were written by hand from general Python idioms. Some of them (pairwise
"close elements", vowel removal, primes below n, Lucas-type recurrence) are classic exercises that also appear in these
benchmarks, so part of the gain may come from my familiarity with the benchmarks rather than from the method.
Solved by sketches on dev: HE/96 primes, HE/51 vowels, HE/62 derivative, HE/60 sum 1..n, HE/16, HE/58; MBPP/389
(recurrence 2,1), MBPP/572, MBPP/226, MBPP/604, MBPP/743, MBPP/777. To remove this bias the sketch library must be
learned from the licensed corpus, not written by hand (D-008).

## R-0025 · 2026-12-26 · M2: sketches mined from licensed code (D-008) · R0
Config: m2search --sketch 2 (860 mined templates, all parameter permutations, added to L0 before the depth search),
rank prior, budget 5 s; runs 51929917539 (HE dev), 51929919444 (MBPP dev).
Result: **dev HE+ 3/85 (3.5%)**, **dev MBPP+ 10/183 (5.5%)** (base 7.1%). Worse than the plain search (7.1 / 8.2)
and the hand-written sketches (12.9 / 12.0). Prediction ("≥ plain search") refuted.
Diagnosis (to be checked): the mined pool is evaluated first and uses much of the 5 s budget, so the depth-1/2
expressions that solved tasks before are no longer reached; and more spurious matches enter the ranking (HE: same
number of matches, 22, but 3 right instead of 6).

## R-0026 · 2026-12-26 · M2: mined sketches after the search (--sketch 3) — INVALID, bug
Runs 51930470401 / 51930472376 gave exactly R-0025's numbers (HE+ 3/85, MBPP+ 10/183). Cause: a branch error made
mode 3 still put the mined pool before the search (mode 2 behaviour) and then again after it. Fixed; rerun as R-0027.

## R-0027 · 2026-12-26 · M2: mined sketches after the plain search, own budget (--sketch 3, fixed) · R0
Runs 51930974541 (HE dev), 51930976150 (MBPP dev); budget 5 s + 2.5 s for mined templates, rank prior.
Result: **dev HE+ 7/85 (8.2%)**, **dev MBPP+ 17/183 (9.3%)** (base 12.0%). vs plain search 6 / 15: +1 / +2 tasks.
vs hand-written sketches (R-0024) 11 / 22: lower. Prediction ("≥ plain") held, but the gain is small.
Reading: the mined library (return expressions only, 860 templates) covers few of the idioms these tasks need;
mining comprehension bodies and loop statements, not only returns, is the next step for the honest track.

## R-0028 · 2026-12-26 · M2: behavioural clustering to pick among matches (D-007 F) · R0
Config: as R-0027 (--sketch 3) plus --select cluster (24 mutated inputs, largest behaviour group, prior tie-break);
runs 51931385642 (HE dev), 51931387210 (MBPP dev).
Result: **dev HE+ 5/85 (5.9%)**, **dev MBPP+ 12/183 (6.6%)**: worse than rank-by-prior (7 / 17). Refuted.
Reading: with few, mostly wrong candidates per task, the biggest group is usually a family of equivalent wrong
expressions (enumeration produces many rewrites of the same simple wrong idea), so majority favours them.
Clustering helps when candidates are independent samples (AlphaCode); bottom-up enumeration is not.

## R-0029 · 2026-12-26 · M2: comprehension library mined from licensed code (--sketch 4) · R0
Config: 3,000 most frequent templates of 11,858 (m2mine --sub), after the plain search with own budget, rank prior;
runs 51931972130 (HE dev), 51931973768 (MBPP dev).
Result: **dev HE+ 7/85 (8.2%)** (= R-0027), **dev MBPP+ 18/183 (9.8%)** (base 13.1%), +1 vs R-0027.
Best honest numbers so far (mined, no hand-written sketches): HE+ 8.2%, MBPP+ 9.8% (dev). Target 25.6 / 47.9.

## R-0030 · 2026-12-26 · M2: function-tile fallback (D-010) · R0
Config: as R-0029 (--sketch 4) plus --retr 300 (1,977 tiles). Run 51955804466 (MBPP dev); HE dev locally.
Result: **MBPP+ dev 19/183 (10.4%)** (base 13.7%), +1 over R-0029. HE dev: no tile matched any task (local run).
Prediction (+2–5) only partly met. The tile store is small because library code is rarely self-contained.

## R-0031 · 2026-12-26 · M2: specification checks before ranking (D-011 step 1, --select spec) · R0
Run 51955934748 (HE dev, with tiles): **7/85 (8.2%)**, unchanged.
Diagnostic oracle@30 (m2oracle.py, dev only, base inputs): HE dev 8 of 69 tasks with matches contain a correct
program; we pick 7. **Ranking has ~1 task of headroom on HE**: the bottleneck is that correct programs are almost
never among the matches. By the refutation rule in research/verification-ranking.md, ranking work stops for HE;
effort moves to reaching more correct programs (dream tasks, statement-level search). MBPP oracle pending.
MBPP dev oracle@30 (base inputs): **41 of 170** tasks with matches contain a correct program; we pick ~25 (base).
So MBPP has large ranking headroom (one example per prompt), HE has almost none. Ranking work continues for MBPP.

## R-0032 · 2026-12-26 · M2: + 518 standard-library call tiles (2,495 tiles) · R0
Runs 51956912145 (HE dev), 51956913916 (MBPP dev); --sketch 4 --retr 300, rank prior.
Result: HE+ dev 7/85 (8.2%, unchanged); **MBPP+ dev 21/183 (11.5%)** (base 14.8%), +2 over R-0030.
**Best honest M2 so far: HE+ 8.2%, MBPP+ 11.5% (dev).**

## R-0033 · 2026-12-26 · M2: specification checks on MBPP (D-011 step 1) · R0
Run 51957030790: as R-0032 (stdlib tiles) plus --select spec.
Result: **MBPP+ dev 26/183 (14.2%)** (base 34/183, 18.6%): +5 over R-0032. Prediction (+2–6) met.
With one example per MBPP prompt, generic checks (all parameters used, no copied output literals, no crash /
type change / constant output on mutated inputs) remove many wrong matches. oracle@30 = 41 leaves more room.
**Best honest M2: HE+ 8.2%, MBPP+ 14.2% (dev).**

## R-0034 · 2026-12-26 · D-009 probe: minGRU generator, one federated round · R2 (over the compute cap, probe only)
Run 51951326767: 16 ARM runners × 50 min, 10.9M-param minGRU (d 384, 6 blocks), 85M tokens in total.
Each worker alone: val loss 3.45–3.49 nats/token (vocab 8,192). **Averaged model: 6.37**: averaging independently
trained copies after 1,365 steps destroyed the model (local SGD with too long a period). Next round cancelled.
Conclusion: as configured the neural helper is refuted, and it was already over the R2 compute cap. Dropped;
the method stays KHẢM-native (tiles, dream tasks, verification). Kept in BACKLOG only as a small single-runner
helper if a later milestone needs it.

## R-0035 · 2026-12-26 · Dream tasks and a ranker learned on them (D-011 steps 2 + 4)
m2dream.py: 745 tasks from 2,495 tiles (run on generated inputs, deterministic, non-constant; 1 shown example,
≥ 13 hidden checks). Search on them (budget 2 s, 4 workers, 343 s): 522 tasks with matches, 8,950 matches,
2,563 correct by hidden checks; 370 tasks have a correct match.
m2verifier.py: logistic regression on 17 generic features (tiny R2, < 10 s CPU), fitted on 417 dream tasks.
Held-out 105 dream tasks, top-1 correct: prior 62, first match 64, spec rule 65, **learned 69** (oracle 79).
Strongest weights: behaviour-family share +1.64, constant output −1.20, many matches −1.11, distinct outputs +0.74.
Benchmark scoring with --select learned: pending.
Benchmark check (runs 51958962761 MBPP dev, 51958964633 HE dev, --select learned): MBPP+ 21/183 (11.5%, base
31), HE+ 7/85. **Worse than the spec rule on MBPP (26)**: the ranker helps on held-out dream tasks but does not
transfer. Likely cause: dream tasks are library internals (numeric/polynomial helpers), unlike MBPP; the strongest
learned weight (behaviour-family share) is exactly the signal that failed on enumeration in R-0028. Refuted for
now; kept as infrastructure. Fix to try later: dream tasks closer to small, task-like functions.

## R-0036 · 2026-12-26 · M2: 4× search budget on HE (20 s/task) · R0
Run 51959090337: HE+ dev 7/85, unchanged. Reach is not limited by search time but by what the search can express.

## R-0037 · 2026-12-26 · M2: tiles from TheAlgorithms/Python (MIT), 4,888 tiles · R0
Runs (spec selection, sketch 4): HE fallback 51960507249, HE tile-first 51960515301, MBPP fallback 51960523125,
MBPP tile-first 51960530869.
| | HE+ dev | MBPP+ dev |
|---|---|---|
| tiles after search (--retr 300) | **10/85 (11.8%)**, base 12.9% | 27/183 (14.8%), base 19.1% |
| tiles first (--retr -300) | 9/85 (10.6%), base 14.1% | **33/183 (18.0%)**, base 25.1% |
One mode for both datasets (no per-benchmark switch): tile-first, total 42 vs 37. **Best honest M2 so far:
HE+ 10.6–11.8%, MBPP+ 18.0% (dev)**, up from 8.2% / 9.8% this morning. Gain came from adding licensed,
task-like code as tiles: the KHẢM thesis (capacity by adding pieces) in action.

## R-0038 · 2026-12-26 · M2: five more licensed corpora, 6,697 tiles (tile-first, spec) · R0
Runs 51962268578 (HE dev), 51962276341 (MBPP dev).
Result: HE+ dev 8/85 (9.4%; base 13/85 = 15.3%, up from 12); **MBPP+ dev 38/183 (20.8%)** (base 28.4%), +5.
HE: more tiles fit the prompt examples (base up) but some fail EvalPlus' extra inputs (plus down by 1): the
first fitting tile is not always the right one. Next: choose among all fitting tiles with the spec checks.

## R-0039 · 2026-12-26 · M2: 7,369 tiles (+exercism, +interactive-coding-challenges), robust choice among ≤5 fits · R0
Runs 51963435001 (HE dev), 51963442192 (MBPP dev): HE+ 9/85 (10.6%; base 14 = 16.5%), **MBPP+ 39/183 (21.3%)**
(base 29.5%). Small gains. The base-vs-plus gap (HE 14 vs 9, MBPP 54 vs 39) is now the main loss: chosen
programs fit ordinary inputs but break on EvalPlus' edge inputs.

## R-0040 · 2026-12-26 · M2: tile choice by agreement across independent corpora (≤ 8 fitting tiles) · R0
Runs 51964114638 (HE dev), 51964121603 (MBPP dev): **HE+ 10/85 (11.8%)**, **MBPP+ 40/183 (21.9%)** (base 15.3% /
30.1%). +1 on each vs R-0039. One configuration for both datasets (tile-first, spec, sketch 4).
**Best honest M2: HE+ 11.8%, MBPP+ 21.9% (dev).**

## R-0041 · 2026-12-26 · Language understanding L0: word-meaning tiles (lang.py) · R0
Method (no gradient): exact co-occurrence counts (window ±4, 1/distance), PPMI with context smoothing 0.75,
truncated SVD 256 of the PPMI matrix, SimHash to 1,024 sign bits per word (128 bytes/word); Hamming similarity.
English: 30k words from 15.5M tokens (programming English = docstrings/comments of the licensed code corpora,
36 MB, then English Wikipedia); build 155 s, 2.5 GB RAM, file 4.1 MB.
Vietnamese: 40k words from 9.2M tokens of vi Wikipedia with 40k syllable pairs joined into compound words by PMI
(toán_học, máy_tính, học_sinh); build 175 s, file 5.3 MB.
Checks: SimLex-999 (English, genuine similarity) Spearman **0.214** on 937 covered pairs (62 OOV). Reference
points from the literature (not run here): count/SVD models on ~1B tokens ≈ 0.3–0.4. Vietnamese: no licensed
similarity set found yet; neighbours inspected by hand (mẹ → cha/vợ/chồng, máy_tính → thiết_bị/phần_mềm, buồn →
vui/lo_lắng; antonyms mix with synonyms, as expected for distributional counts). Junk phrases with function
syllables (của_vua) remain: filter next.
Use: query expansion for M2 tile retrieval (R-0042, pending).

## R-0042 · 2026-12-26 · M2 + L0: query expansion with word-meaning tiles · R0
Hypothesis: adding near words (lang_en.npz, R-0041) to the task words finds tiles that use other words for the same
operation. Prediction: +0–3 tasks per dataset; too many neighbours adds noise.
Runs: HE dev e3 51966886400, e6 51966895298; MBPP dev e3 51966903852, e6 51966912016 (tile-first, spec, sketch 4).
| near words per task word | HE+ dev | MBPP+ dev |
|---|---|---|
| 0 (R-0040) | 10 (11.8%) | 40 (21.9%) |
| 3 | 10 (11.8%) | **42 (23.0%)** |
| 6 | 9 (10.6%) | 40 (21.9%) |
Conclusion: 3 near words help MBPP by 2, no change on HE; 6 adds noise (prediction held). Default --expand 3.
Side check: SVD eigenvalue power 0 / 0.25 / 0.5 gives SimLex 0.208 / 0.220 / 0.214 (within noise; asset kept).
**Best honest M2: HE+ 11.8%, MBPP+ 23.0% (dev).** First measured use of the language branch inside M2.

## R-0043 · 2026-12-26 · L0 Vietnamese: no compounds built from function syllables · R0
Change: syllable pairs containing a function syllable (của, và, là, các, một, trong, …) are not joined. Build
152 s, 11.1M tokens after joining, file 5.3 MB. Hand check, same 10 probe words as R-0041: junk neighbours gone
(vua → quốc_vương, vị_vua, hoàng_đế, nhà_vua; toán_học → vật_lý, lý_thuyết, hình_học; học_sinh → trung_học,
sinh_viên, giáo_viên). No licensed Vietnamese similarity set yet, so no number; this is a qualitative check only.

## R-0044 · 2026-12-26 · M2: intent prior also from task-like corpora (prior_task.json) · R0
Runs 51968912920 (HE dev), 51968921064 (MBPP dev), tile-first + spec + expand 3: HE+ 10 (11.8%), MBPP+ 42 (23.0%).
No change vs R-0042 (null result). The prior is dominated by the large packages (49k functions); the task corpora add
too few docstring functions to move it. Kept prior_wide.json as default.

## R-0045 · 2026-12-26 · M2: tile checks (constant-predicate drop + boundary-crash preference) · R0
Diagnosis first (R-0044 MBPP artifact): 14 dev tasks pass the base tests and fail EvalPlus' extra tests. Causes seen:
tiles that fit 1–3 examples by chance (bool outputs: anagram tile for "any common element"), crashes on boundary
inputs ('' , [], negatives), order/semantics differences (list(set(...)), bool vs 0).
Change (--tile_checks 1): drop tiles whose bool output is ≥95% constant on 24 mutated inputs; among agreeing groups
prefer fewer crashes on generic boundary values (empty, 0, negative, single item).
Runs 51969846370 (HE), 51969854093 (MBPP): HE+ 11/85 (12.9%, +1), MBPP+ 39/183 (21.3%, −3). Net −2: not adopted.
Likely cause: real predicates (divisible by 11, is prime) are also nearly constant on random inputs, so the drop
removes right tiles. Next: keep only the boundary preference (separate flag) — logged in BACKLOG.

## R-0046 · 2026-12-26 · M2 / task-text understanding: examples written in words (--assert_forms 1) · R0
Diagnosis: 16/85 HE dev and 13/183 MBPP dev tasks gave no parsed example (forms: "For num = "AB" the output should
be 1", "f(x) ==> y", "# => 'Yes'", "-> 19 - 5 - 6 = 8", Input:/Output: blocks, "assert f(x)", "assert not f(x)",
"(f(x)) == y"). Generic parsers for these forms (no task ids, no benchmark-specific rules).
Coverage: HE dev tasks with examples 69 → 81; MBPP 170 → 176.
Runs 51970101043 (HE), 51970108546 (MBPP): HE+ 10 (11.8%), MBPP+ 42 (23.0%): unchanged. Found programs rose
(HE 31 found) but the new tasks are harder (hex_key, sum_squares with rounding, file_name_check) and the matches are
wrong on hidden inputs. Kept on (coverage is a precondition for later gains); not yet a score gain.

## R-0047 · 2026-12-26 · M2: assert forms + boundary preference only (--tile_checks 2) · R0
Runs 51970773167 (HE), 51970781932 (MBPP): HE+ 10 (11.8%), MBPP+ 42 (23.0%): unchanged.
Rule 8: R-0044, R-0045, R-0046, R-0047 did not beat the best (R-0042) → change design layer (D-012).

## R-0048 · 2026-12-26 · M2 (D-012): tile store 12,085 (+4 MIT solution corpora, lifted methods) · R0
Runs 51971910884 (HE), 51971921454 (MBPP), tile-first + spec + expand 3 + assert forms:
HE+ 10 (11.8%; base 14 = 16.5%, +1), MBPP+ 42 (23.0%; base 60 = 32.8%, +4).
More tiles fit the examples and pass the base tests (+5 base) but none passes the extra tests: the base→plus gap
grows (MBPP 60 vs 42). Size alone now adds chance fits, not right answers. Next: sleep phase (merge tiles by
behaviour, R-0049) so agreement between independent sources becomes a stronger signal than one chance fit.
Utility libraries (more_itertools, toolz, boltons, funcy, pydash, inflection, humanize, dateutil; MIT/BSD) add
only 242 tiles (most are methods, decorated or variadic): 12,327 tiles.

## R-0049 (void) · 2026-12-26 · runs 51974765747 / 51974773937
Meant to score the slept store, but the push step did not run (the commit had already been made by another command,
so `git commit && push` stopped), and the runs used commit 5d01543 (R-0048 store). They repeat R-0048: HE+ 10,
MBPP+ 42 (MBPP base 59 vs 60: one task flips between runs, timing). Rerun on f42442a: R-0050. Fix: check the
remote head sha of every run before reading its score.

## R-0050 · 2026-12-26 · M2 (D-013): sleep phase, tiles merged by behaviour · R0
Store: 12,327 → 10,999 tiles (1,328 merged; 3,564 tiles had a behaviour signature on fixed probes; 110 s, sandbox).
Merged tiles get the union of the group's words; in tile choice a merged tile counts as n_merged agreeing sources.
Runs 51975433923 (HE), 51975441922 (MBPP), commit f42442a (checked): **HE+ 12/85 (14.1%)**, MBPP+ 40/183 (21.9%).
vs R-0048 (same settings, unmerged store): HE +2, MBPP −2: equal total (52), with 10.8% fewer tiles and a smaller
file (1.09 MB vs 1.16 MB). The two parts (merged store, agreement bonus) were changed together, so their effects are
not separated. Kept (same score, smaller model = MDL preference).
**Best honest dev so far: HE+ 14.1% (R-0050), MBPP+ 23.0% (R-0042/R-0048).** No single config holds both yet.

## R-0051 · 2026-12-26 · M2: 46,870-tile store (400 GitHub repos + skills repos) · R0 · **VOID: benchmark leakage**
Runs 51981810436/51981820497 (store, no sem), 51981830979/51981841478 (store + sem 0.5), 51981851695/51981861540
(old store + sem 0.5), commit 33b3c27. Raw scores, all void for the big store: HE+ 52/85 (61.2%) and 53/85; MBPP+
38/183 and 42/183. Audit of the 52 HE passes: 49 used tiles from
sickn33_agentic-awesome-skills/.../loki-mode/benchmarks/results/{humaneval…, 2026-…}: stored HumanEval solutions written
by another AI system. The 13-gram filter only compared against the canonical solutions, so differently written
answers passed. This breaks hard rules (benchmark leakage; indirect commercial-model material). Prediction (12–15)
was refuted by contamination, not by method.
Valid part: old clean store + sem 0.5: HE+ 10/85 (11.8%), MBPP+ 40/183 (21.9%) vs R-0050 12/40 → sentence-meaning
retrieval at weight 0.5 does not help on the old store (−2 HE, 0 MBPP); not adopted at this weight.
Fix: m2decon.py drops source files whose path names a code benchmark or stores benchmark results, whose text carries
benchmark task ids, or that define 3+ functions named like HumanEval+/MBPP+ entry points. Applied in m2retr.py at build
time and to existing stores: big store 51,430 → 49,983 raw (1,447 dropped: lm-evaluation-harness 686, the skills
collection 225, …); old store 12,327 → 12,308 (19 ordinary algorithm files dropped by the name rule; none were answer
files, so R-0039…R-0050 stand). Every future M2 score gets a source audit of its passing tiles before it is reported.

## R-0052 · 2026-12-26 · M2: clean big store (45,612 tiles, decontaminated, slept) · R0
Runs 51986256242/51986265872 (no sem), 51986274877/51986284285 (sem 0.25), commit 7492ece (checked).
No sem: HE+ 10/85 (11.8%), MBPP+ 37/183 (20.2%). sem 0.25: HE+ 11/85 (12.9%), MBPP+ 39/183 (21.3%).
vs R-0050 (12,327-tile store): HE −2/−1, MBPP −3/−1. Audit (m2audit.py): no answer files; flagged files are
general code (pygorithm bubble_sort used by 3 sorting tasks, norvig AdventUtils by 2).
Prediction (HE 12–15, MBPP 40–44) refuted on the low side: 4× more tiles from general software lowers the score:
near-miss tiles crowd the right ones out of the top 300 and add chance fits. sem 0.25 helps a little on the big store
(+1/+2) but stays below the small store.
Conclusion: tile count is not the bottleneck (with R-0048 this is the second "more tiles" try without gain).
Default store goes back to the R-0050 store; the big clean store is kept on disk (funcs_big_clean.json.gz).
Next layer: task understanding (D-014).

## R-0053 · 2026-12-26 · M2 (D-014): sequence examples from text, text-first tile choice · R0
Runs 51987620197/51987629905 (seq_ex), 51987640546/51987652158 (tile_pick text), 51987663785/51987675461 (both),
commit 2d78633 (checked). Audits: no answer files (flags: stdlib, a bubble sort, a utility notebook).
| config | HE+ dev | MBPP+ dev |
|---|---|---|
| R-0050 reference | 12/85 | 40/183 |
| seq_ex | 11 | 40 |
| tile_pick text | 9 | 42 |
| both | 9 | 42 |
seq_ex: HE cannot be affected by it (no HE task lists a sequence with int examples), yet HE moved by −1: run-to-run
noise of the wall-clock budget on shared runners is at least ±1–2 tasks. tile_pick text: −3 HE, +2 MBPP, inside or
near that noise. Prediction (a) 0..+2 MBPP held trivially; (b) not refuted (no move ≥ 4). Neither adopted.
Finding: differences of ≤ 2 tasks between single runs are not evidence. Next: make the search deterministic
(count-based budget instead of wall-clock) so that small effects can be measured.

## R-0054 · 2026-12-26 · M2: deterministic budget (--evals 120000, wall-clock cap 30 s) · R0
Runs 51989364850/51989375255 and 51989385585/51989396449 (same config twice), 51989406824/51989417227 (tile_pick
text), commit 6cf7ef4 (checked). Calibration: a 5 s search here does median 115k, p90 163k evaluations.
Repeat check: both copies give exactly HE+ 11/85, MBPP+ 40/183 (and identical per-source audits): **scores are now
reproducible**, so 1-task differences are real for this config. New deterministic reference: HE+ 11, MBPP+ 40.
tile_pick text (deterministic): HE+ 9 (−2), MBPP+ 42 (+2). Per-task diff: text wins where meaning matters
(sorted-check vs distinct-check, distinct vs empty); agreement wins where several sources agree on a robust version
(a+b vs (a+b) mod 2^32, factorisation). Next: hybrid (agreement ≥ 2 sources first, else best word match).

## R-0055 · 2026-12-26 · M2 (D-014): hybrid tile choice (deterministic) · R0
Runs 51990408656/51990419216 (hybrid), 51990429931/51990440069 (hybrid + seq_ex), commit 42047f8 (checked); audits
clean (flags: stdlib, one bubble sort). Hybrid: **HE+ 10/85 (11.8%), MBPP+ 43/183 (23.5%)** vs deterministic
reference 11/40: −1 HE, +3 MBPP, net +2 tasks (53 vs 51). seq_ex adds nothing (identical scores). Adopted: hybrid
becomes the M2 default; seq_ex stays off. Best MBPP+ dev so far (23.5%); HE+ best stays 14.1% (R-0050, wall-clock).

## R-0056 · 2026-12-26 · M2: sentence meaning and wider pool on top of hybrid (deterministic) · R0
Runs 51991190280/51991200010 (sem 0.25), 51991209894/51991220137 (sem 0.5), 51991230051/51991239413 (retr −600),
commit 19f4220; audits clean. vs R-0055 (10/43): sem 0.25 → 10/43 (0); sem 0.5 → 9/43 (−1); retr −600 → **11/43
(+1 HE)**. Sentence-meaning retrieval (L1 vectors from counts) does not help tile ranking: not adopted.
Wider pool adopted: default retr −600. Dev now HE+ 11/85 (12.9%), MBPP+ 43/183 (23.5%).

## R-0057 · 2026-12-26 · M2: pool 1000; big clean store with hybrid (deterministic) · R0
Runs 51992100272/51992110500 (retr −1000), 51992120157/51992130067 (big store, −600), commit ba00ce5; audits clean.
vs R-0056 (11/43): −1000 → 10/43 (−1); big store → 10/41 (−1/−2). Not adopted. Retrieval-pool and store-size
knobs are saturated around 11/43. Next: oracle analysis on dev (is the right tile in the pool at all?).

## R-0058 · 2026-12-26 · M2 analysis: oracle over fitting tiles (MBPP+ dev, local, deterministic config of R-0056)
--oracle 30 dumps up to 30 tiles that fit the task examples; m2oracle_eval.py runs each on the base+plus inputs
against the canonical outputs (sandbox, own process group, hard kill; evalplus' own pool hung on these samples).
183 dev tasks: 96 have ≥ 1 fitting tile; **42 have a fitting tile that is fully correct; the picker takes a correct
one in 35** (7 missed, mostly 1-of-24..30). 54 tasks: tiles fit the examples but none is correct; 87 tasks: no tile
fits at all. Conclusion: tile choice is near its ceiling (+7 at most); the bottleneck is coverage: the needed function
is not a stored tile. Since adding stores of general code did not help (R-0048, R-0052), the needed functions are
compositions (a tile plus glue: map, filter, sum, sort, a second tile). Next (D-015): tiles as primitives inside the
enumerative search ("ghép mảnh": composing pieces), the original KHẢM idea.

## R-0059 · 2026-12-26 · M2 (D-015): composing pieces in the search · R0
First dispatch (b5ef40f) hung on 3 of 4 runs and was cancelled: tile code inside the search called input(), printed
into inherited descriptors (garbage lines in the samples file) or swallowed the timer. Fix (73845a6): with --compose
each task runs in its own process group with /dev/null stdio and a hard kill (3 × budget + 30 s); the timer exception
is now a BaseException. Runs 52006800849/52006811197 (K 4), 52006821324/52006831200 (K 8), commit 73845a6; audits clean.
K 4: HE+ 11/85, MBPP+ 43/183 (= R-0056); composed solutions 1 HE (1 passes) and 8 MBPP (1 passes).
K 8: HE+ 11, MBPP+ 42 (−1); composed 3 HE (1 passes), 10 MBPP (1 passes).
Prediction (MBPP +0..+4) held at its low end. Composition of the top word-matched tiles mostly yields chance fits on
1–3 examples; the needed components are not among the retrieved tiles. Not adopted (no gain; slower).

## R-0060 · 2026-12-26 · M2 coverage: Rosetta Code Python solutions (GFDL) as tiles · build only
1,139 Python solutions (christopher/rosetta-code, GFDL 1.2) written as files with the task name as module docstring
(KHAM_MODULE_DOC=1 lets that describe functions without docstrings). Build: only 15 new tiles after code dedup with
the current store; nearly all Rosetta solutions are scripts that print (side effects, no parameters, or not
self-contained). Not scored (too small to matter). Task-like *licensed* function collections with parameters and
return values are scarce; the remaining coverage gap is not closed by harvesting.

## R-0061 · 2026-12-26 · M2: 3× search budget (--evals 360000, cap 60 s, 8 shards) · R0
Runs 52009074330 (HE), 52009084224 (MBPP), remote commit 727b4d5 (search code as in 73845a6); audits clean.
HE+ 11/85 (=), **MBPP+ 44/183 (24.0%, +1)**; base tests +2/+1. Prediction (+0..+3) held. The enumerative half is
not budget-bound: 3× compute buys one task. Kept as an option, not default (cost).
Status of the D-014/D-015 layer: since R-0056 four attempts (R-0057, R-0059, R-0060, R-0061) with at most +1.

## R-0062 · 2026-12-26 · M2 analysis: oracle over the whole tile store (no word filter)
Runs 52011433561 (HE), 52011444461 (MBPP), commit e0e82c1, retr −20000 (all ~12.3k tiles tried on the examples),
--oracle 30, checked locally with m2oracle_eval.py (base+plus inputs vs canonical outputs, sandbox).
HE+ dev: 26 tasks have a fitting tile, **10 have a correct one; the picker solves 10**. MBPP+ dev: 102 tasks have a
fitting tile, **42 have a correct one; 42 solved** (tiles + enumeration). With the word filter (R-0058, pool 600)
the ceiling was the same 42. Conclusion: neither retrieval nor choice limits M2; the store does not contain the
needed functions, and larger licensed stores (R-0052, R-0060) do not add them. Tile retrieval + enumeration at R0
caps near HE+ 12%, MBPP+ 24% on dev, far below M2 (25.6 / 47.9).

## R-0063 · 2026-12-26 · D-016 step 1: generator data and training start · R2
Data (m2gendata.py): 207,242 Python functions with a docstring from the licensed corpora + CPython stdlib
(77,095 files; 1,779 benchmark files dropped by m2decon; 277 functions dropped for a 13-token overlap with any
HumanEval+/MBPP+ prompt or canonical solution; 16,288 duplicates), 139 MB, BPE 8,192 → 41.2M tokens.
Model (m2gru.py): minGRU LM, no attention, d 512, 8 layers, 30.4M parameters (R2 cap 50M); parallel log-space scan
for training, exact step form for sampling (max difference 1.5e-5 on a check). Training on one free Colab T4,
150 min, batch 32 × 512, AdamW 1.5e-3 cosine: step 1000 (8 min) val 4.23 nats/token, ~34k tokens/s.
Use in M2 (--gen): only when tiles and enumeration find nothing; samples are run in the sandbox on the task
examples and voted by behaviour like tiles.

## R-0064 · 2026-12-27 · D-017 distillation trial · R2 teacher outside the runtime
Teacher deepseek-v4.1-flash-1214 (MIT) via an OpenAI-compatible router, thinking disabled (with reasoning on, all
900 tokens went to reasoning and 192/200 replies were empty). 200 decontaminated tasks: 136 kept (68%: own asserts
pass in the sandbox), 55 failed their asserts, 9 bad format; ~2.5 s per call. First trial lost to a sandbox bug
(temp dir under /tmp, hidden by the sandbox tmpfs → every run "failed"); fixed and checked (pass / fail / no network).
Full run started: remaining 32,356 tasks, 16 workers, ~1.2 tasks/s (≈ 7.5 h), output /mnt/data/kham/corpus_distill.

## R-0065 · 2026-12-27 · D-016 KHAM-R2 v1 samples as last fallback, dev · R2
Generator: minGRU 30.4M, Colab T4 run ended by Colab at step ~15,500 (123 min, val 2.25 nats/token); checkpoint at
step 15,000 used. Sampling on 16 GitHub ARM runners (Colab T4 refused, HTTP 503): 64 samples × 268 dev tasks,
66% parse as Python. Score: HE+ 11/85, MBPP+ 43/183 (unchanged vs R-0056). Prediction (11–13 / 43–46) met at its
low end only. Samples rarely form valid bodies (e.g. HumanEval/72 0/64 parse). Conclusion: a 30M model trained
for 2 GPU-hours does not add solutions; parked (not deleted) until more compute.

## R-0066 · 2026-12-27 · D-017 store + 919 distilled tiles, dev · R0 runtime, distilled pieces
Store: R-0050 tiles + 919 tiles distilled from deepseek-v4.1-flash (first ~2,300 docstring tasks; imports hoisted so
the builder accepts them; 923 of ~1,660 verified files became tiles). Score: HE+ 11/85 (base 17, was 16),
MBPP+ 43/183 (base 59, was 57). Audit: 4 MBPP+ passes now come from distilled tiles, but other tasks moved, net 0.
Prediction (HE 11–14, MBPP 44–50) not met for MBPP. Reading: tasks taken from library docstrings are too far from
exercise-style problems; next: distil invented exercise-style tasks (decontaminated), not library docstrings.

## R-0067 · 2026-12-27 · D-017 invented exercises (interim, 4,035 tiles), dev · R0 runtime, distilled pieces
Store funcs_di.json.gz: R-0050 + 1,168 docstring-distilled + 4,035 invented tiles = 16,202 (140 teacher functions
dropped by the 13-gram check against canonical solutions). Runs 52044843020 (MBPP), 52044841341 (HE).
Result: **MBPP+ 55/183 = 30.1%** (base 75 = 41.0%; was 43 / 23.5%), **HE+ 10/85 = 11.8%** (was 11; −1).
Prediction (HE 12–16, MBPP 46–55): MBPP at the top end, HE missed.
Audit (reports/R-0067_audit.txt): 32 dev passes come from distilled/invented tiles; every one was read by hand next to
its task. Descriptions are independent wordings of common operations (rotate a list, move zeros, swap first/last,
tetrahedron area, vowel reversal …), names and signatures differ from the benchmark, and no file supplies two passes.
Caveat, stated plainly: the teacher has surely seen MBPP-like exercises during its own training, so "invented"
exercises overlap the benchmark's *distribution* of operations; this is the expected effect of distillation and is
not verbatim leakage (13-gram and Jaccard checks passed), but MBPP gains should be read with that in mind.
Next: finish the invention run (~19k tiles), rebuild, rescore, and check whether HE (less textbook) moves at all.

## R-0068 · 2026-12-27 · D-017 invented exercises, 17k tiles, dev · R0 runtime, distilled pieces
Store funcs_di2 (29,178 tiles; 501 teacher functions dropped by the 13-gram check). Runs 52052117353 (HE),
52052118876 (MBPP). Result: **HE+ 17/85 = 20.0%** (base 22 = 25.9%; was 10–11), **MBPP+ 58/183 = 31.7%**
(base 77 = 42.1%; was 55). Prediction (MBPP 56–66, HE 10–14): MBPP met, HE above the range.
Audit (reports/R-0068_audit.txt): 13 of 17 HE+ passes and 34 MBPP+ passes come from invented/distilled tiles. Each HE
pass was read next to its task: tile descriptions are independent, generic wordings (balanced brackets, primes below
n, rescale to [0,1], zigzag sort, base conversion …); names/signatures differ; no file supplies two passes.
Same caveat as R-0067 (teacher has seen such exercises; distribution overlap, not verbatim leakage).
M2 gap now: HE+ needs 22/85 (5 more), MBPP+ needs 88/183 (30 more).

## R-0069 · 2026-12-27 · store di3 (all 19,325 distilled/invented tiles), dev
Runs 52055017483 (HE), 52055019244 (MBPP). HE+ 16/85 (18.8%, base 21), MBPP+ 59/183 (32.2%, base 78).
vs R-0068 (17,961 new tiles): HE −1, MBPP +1: within tile-crowding noise; no clear gain from the last 1.4k tiles.
Teacher API rate-limited (HTTP 429) since ~04:00 UTC; more invention waits for the quota.

## R-0070 · 2026-12-27 · store di3, tile window 1,200 (was 600), dev
Runs 52056066361 (HE), 52056067888 (MBPP). **HE+ 18/85 = 21.2%** (base 23), MBPP+ 58/183 = 31.7% (base 79).
vs R-0069 (window 600): HE +2, MBPP −1. Base→plus loss is large (HE 23→18, MBPP 79→58): many chosen tiles fit the
shown examples but fail hidden edge cases; tile choice among fitting candidates is now the main loss.

## R-0071 · 2026-12-27 · store di3, window 1200, tile_pick agree, dev
Runs 52058667054 (HE), 52058668531 (MBPP). **HE+ 19/85 = 22.4%** (base 23), MBPP+ 55/183 (30.1%, base 76).
vs hybrid (R-0070): HE +1, MBPP −3. Not adopted as default (mixed); see R-0072.

## R-0072 · 2026-12-27 · distilled files as separate sources (--agree_files 1), hybrid cap 2 / 3, store di3, dev
Runs: cap 2 52059190148 (HE) / 52059191814 (MBPP); cap 3 52059193552 (HE) / 52059194938 (MBPP).
cap 2: HE+ 18/85, MBPP+ 58/183 (base 81). **cap 3: HE+ 19/85 = 22.4%, MBPP+ 58/183 = 31.7%** (base 23 / 80).
One rule now gives the best of R-0070 and R-0071 on both datasets. Prediction (HE 18–21, MBPP 58–62): met.
New default: retr "-1200 --assert_forms 1 --evals 120000 --tile_pick hybrid --agree_files 1 --agree_cap 3
--funcs funcs_di3.json.gz". M2 gap: HE+ 3 tasks (22/85), MBPP+ 30 tasks (88/183).
Main loss now: base → plus (HE 23→19, MBPP 80→58): chosen tiles fit the shown example but fail hidden edge cases.

## R-0073 · 2026-12-27 · tile window 2,400 (default rule of R-0072), dev
Runs 52060976996 (HE), 52060979306 (MBPP). HE+ 19/85 (base 24), MBPP+ 58/183 (base 80): same as window 1,200.
The window is saturated; next: oracle over fitting tiles to split the remaining loss into coverage vs choice.

## R-0074 · 2026-12-27 · oracle over fitting tiles, current default (store di3), dev
Runs 52062047266 (HE), 52062049142 (MBPP), --oracle 40; samples checked locally in bubblewrap with m2oracle_eval.py.
HE: 37 tasks have fitting tiles, **21 have at least one tile that passes base+plus** (solved: 19).
MBPP: 127 tasks have fitting tiles, **72 have a passing one** (solved: 58).
So ~14 MBPP tasks are lost to the choice among fitting tiles, and many tasks hit the 40-fit cap with 0 passing.
Found: in normal runs the child stops after 8 fitting tiles (max_fit = 8), so agreement only sees the first 8 by
word rank; with ~30k tiles and many independent teacher samples this hides most of the agreement. Next: --max_fit.

## R-0075 · 2026-12-27 · --max_fit 24 / 48 (agreement over more fitting tiles), store di3, dev
Runs: mf24 52063284343 (HE) / 52063286075 (MBPP); mf48 52063287822 (HE) / 52063290115 (MBPP).
Both: HE+ 19/85 (22.4%), **MBPP+ 59/183 (32.2%)** (base 82 / 83). Prediction (MBPP 60–66) missed: +1 only.
Adopted max_fit 24 (same score as 48, cheaper). Next: V1 of research/kham-v1-proposal.md (concepts via the sleep
merge on the distilled store, keeping all member words and sources).

## R-0076 · 2026-12-27 · V1 (research/kham-v1-proposal.md): concept store di3s (sleep merge of di3) ± meaning profile, dev
Store: 30,324 tiles → 25,314 concepts (1,568 merged groups). Default flags of R-0075 + --funcs funcs_di3s.json.gz.
Runs 52064852987 / 52064854668 (--profile 0), 52064856048 / 52064857555 (--profile 1).
| | HE+ dev | MBPP+ dev |
|---|---|---|
| R-0075 (no merge) | 19 | 59 |
| merge, profile 0 | 15 | 48 |
| merge, profile 1 | 15 | 46 |
**V1 refuted as built**: merging the distilled store loses 4 HE and 11 MBPP tasks; the profile adds nothing.
Likely cause (not yet checked): the merge keeps the shortest member's code and its union word set; for distilled
files, the shortest member is often a less general version, and the union of words dilutes the IDF ranking that
puts the right concept in the window. R-0050 (merge on library tiles) was neutral, so the harm is specific to
teacher samples. Decision: keep the unmerged store as default; concepts kept only as an index over members (no code
replacement) if revisited. Next: choice experiments from the surveys (N2 property checks, I2 grounded lexicon).

## R-0077 · 2026-12-27 · N2 pre-check: teacher-written executable properties (m2props.py)
162 properties from the teacher over 16 programming domains (no benchmark text shown). Validated in bubblewrap on
358 self-made exercises (corpus_invent3, asserts now saved in _tests.jsonl) whose description triggers a property.
Only 5 pass precision ≥ 0.9 with ≥ 15 triggers, and they are weak ("empty → empty", "count → non-negative int").
Most word-triggered properties are wrong too often: "sorted" 0.79 (the word often describes the input), "first"
0.20, "sum" 0.05–0.65. Kept properties trigger on 19/85 HE and 16/183 MBPP dev tasks but cannot separate the
confusions seen in R-0072 (e.g. any vs adjacent duplicates). N2 parked until ≥ 3k exercises with asserts exist;
then re-validate. m2invent.py now stores asserts for every kept exercise.

## R-0078 · 2026-12-27 · agreement cap sweep at max_fit 24 (store di3), dev
cap 1: HE+ 17, MBPP+ 60 · cap 2: 18 / 59 · cap 3 (R-0075): 19 / 59 · cap 6: 19 / 57.
All within ±2 tasks: the choice rule is at a plateau on dev; further tuning on benchmark dev risks overfitting.
Keep cap 3. Next: a non-benchmark validation set for choice, built from self-made exercises with saved asserts.

## R-0079 · 2026-12-27 · self-made validation set for tile choice (m2selfval.py), default rule (R-0075)
400 teacher exercises from corpus_invent3 (not in store di3; tiles with the same function name hidden), 3 shown
examples (the asserts' calls), 5–20 hidden pairs each (generic mutations answered by the verified solution).
Default flags (cap 3, max_fit 24, budget 10, local, 4 workers, bubblewrap): fits found 208/400, **solved 93/400**
(23.3%). The fit→hidden gap (208 → 93) mirrors the benchmarks' base→plus loss, so this set measures the same
weakness with 400 tasks and no benchmark data. Choice rules are tuned here from now on; benchmark dev is used to
confirm.

## R-0080 · 2026-12-27 · self-made set: oracle over fitting tiles (--oracle 40)
Tasks with a fitting tile: 169/400; with a *correct* fitting tile: **107**; default rule solves 93 (90 from tiles +
3 from expression search). Choice loses 17 tasks (4%); coverage is the larger gap (231 tasks have no correct
fitting tile). A learned choice model can recover at most ~17/400 here (and ~13 MBPP / 2 HE on benchmark dev).

## R-0081 · 2026-12-27 · store di4 (di3 + 3,660 invent3 tiles), dev, default flags of R-0075
Runs 52073596482 (HE), 52073598316 (MBPP). **HE+ 20/85 (23.5%, base 25)**, MBPP+ 57/183 (31.1%, base 79).
Prediction: HE met (19–21), MBPP missed (59–63). Net −1 task: more invented tiles on new topics no longer move the
total; adding tiles helps one dataset and crowds the other. Saturation of uniform invention confirmed (R-0069).
Next: targeted coverage (failure-driven, V2/LLM2LLM, on self-made tasks) and the learned choice model.

## R-0082 · 2026-12-27 · composition retest on store di4 (D-018), dev
Runs 52076360870/52076362773 (--compose 8), 52076364575/52076366395 (--compose 16).
K 8: HE+ 20 (base 26), MBPP+ 57 (base 79) · K 16: HE+ 19 (base 25), MBPP+ 58 (base 80) · no compose (R-0081): 20 / 57.
No gain again: composition only runs when no tile fits, and composing word-retrieved pieces gives chance fits on
1–3 examples (base +1, plus ±1). Agrees with "Library Learning Doesn't" (survey). Not adopted.
Free Colab T4: HTTP 503 again, so the description-conditioned generator (D-018.4) waits for a GPU.

## R-0083 · 2026-12-27 · learned tile choice (m2choice.py), trained on self-made exercises only
Train: 742 self-made tasks (338 with fits, 123 where choice matters), listwise softmax over behaviour groups,
14 generic features; 2-fold CV inside train: hybrid 165 → learned 174.
Held-out self-made set (400 tasks, 169 with fits): oracle 107, hybrid 89, **learned 92** (+3; prediction 95–100 missed).
Benchmark dev (runs 52079536696 / 52079538680, store di4): **HE+ 18 (−2), MBPP+ 55 (−2)** vs hybrid (R-0081 20 / 57).
**Refuted** (pre-registered fail: MBPP+ < 57). Same pattern as R-0035: a ranker trained on teacher exercises gains on
teacher exercises and loses on benchmark tasks. Weights show why: a large positive weight on "constant-predicate fit"
(+2.3) suits the self-made set (many boolean exercises whose 3 asserts are all True/False) and is wrong on benchmarks.
Not adopted; hybrid stays. Lesson: self-made data shifts away from benchmark prompts in shape (example count, output
types), so it can validate generic mechanisms but not tune weights.

## R-0084 · 2026-12-27 · store di5 (di3 + 5,837 tiles: invent3 + 986 snippet-seeded invent4), dev
Runs 52082079965 (HE), 52082081615 (MBPP). HE+ 20/85 (base 25), MBPP+ 57/183 (base 79): identical to di4 (R-0081).
The first ~1k snippet-seeded tiles change nothing; the plateau holds at HE+ 20, MBPP+ 57–59.

## R-0085 · 2026-12-27 · analysis: why MBPP base passes fail plus (R-0084), and a yes/no relevance gate
22 MBPP dev tasks pass base but fail plus. Reading them: most picks are unrelated in meaning and fit by chance on
yes/no outputs (e.g. "word contains z" ← palindrome-of-words tile; "month has 31 days" ← power-of-5 tile; "month has
30 days" ← triangular-number tile; "any value exists" ← stack-permutation tile). Self-made data (1,142 tasks, both sets)
confirms: for yes/no tasks, fitting tiles at word rank < 50 are right 46%, 50–199 26%, 200–599 20%, ≥ 600 6%; for
other outputs 58% / 51% / 47% / 27%. Gate added: --bool_rank R drops yes/no fits ranked ≥ R, so the expression
search gets the task instead of a chance tile. Pre-registered: R 200 or 600 gives MBPP+ ≥ 58 with HE+ ≥ 19.

## R-0086 · 2026-12-27 · yes/no relevance gate (--bool_rank), store di5, dev
Runs 52084446283/52084448064 (R 200), 52084449630/52084451250 (R 600): HE+ 20, MBPP+ 57 for both = R-0084.
Pre-registered MBPP+ ≥ 58 missed: the chance picks in R-0085 already rank < 200 by words (they share generic words
such as "word", "number", "month"), so a rank gate does not remove them. Not adopted. A meaning-coverage gate needs the
tile descriptions, which the store keeps only as keyword sets (docstrings are stripped from tile code).

## R-0087 · 2026-12-27 · analysis + gate: task-word coverage of fitting tiles (self-made data, 4,335 labeled fits)
Coverage = IDF mass of the task's words found in the tile's own keyword set / IDF mass of the task's words.
Yes/no tasks: cov < .1 → 11% right, .1–.2 25%, .2–.3 27%, .3–.45 43%, ≥ .45 62%.
Other outputs: 37%, 44%, 51%, 57%, 63%. Within a task the hybrid rule already ranks by the same overlap, so the
possible gain is from *abstaining* on low-coverage chance fits (the expression search then gets the task).
Gate --min_cov (yes/no) / --min_cov_other. Pre-registered: some setting gives MBPP+ ≥ 58 and HE+ ≥ 20; else null.
Self-made validation with --bool_rank 200 (funcs_di3, exclude_own): 93/400 solved = baseline (R-0079). Null there too.

## R-0088 · 2026-12-27 · coverage gate (--min_cov / --min_cov_other), store di5, dev
Runs 52086094631..52086104510. HE+/MBPP+: 0.1/0 → 19/57; 0.2/0 → 18/57; 0.1/0.1 → 16/58. Baseline 20/57.
Refuted: abstaining on low-coverage fits loses HE tasks that were right by chance-looking words and gains at most one
MBPP task; the expression search does not pick up the abandoned yes/no tasks. Not adopted.
Teacher: AMD Token Lab (DeepSeek-V4.1-Flash, MIT weights, D-017) added as a second API; snippet-seeded run invent5
(snippets 2000+) started, ~40 verified exercises/min vs ~14/min on the free tokenrouter route.

## R-0089 · 2026-12-27 · R2 generator on AMD MI300X (owner's free notebooks, ~29 min sessions), dev
Card: AMD Instinct MI300X VF, 192 GB, ROCm PyTorch; m2gru.py unchanged except --resume/--half.
Session 1: minGRU d1024 L12 = 166M params, licensed code only, 11 min, 82M tokens (2 epochs): val 3.30.
Session 2: same size, licensed code + 10,549 teacher exercises (x3), 13 min, 98M tokens: val 3.11 (val tail includes
~1% teacher tokens, so slightly optimistic). For scale: the 30M T4 model reached val ~2.3 after 150 min.
Throughput: ~7.5M tokens/min for 166M params (the T4 did ~0.5M/min for 30M).
Scored as --gen fallback with store di5 (runs 52091714717/52091716941, 52095028055/52095029812):
both sessions HE+ 20/85, MBPP+ 57/183 = no change from di5 alone. No generated sample solved a task the tiles miss.
Conclusion: GPU speed is no longer the limit; an undertrained 166M model on ~45M tokens writes non-working code.
Next: (a) resume training across several sessions (checkpoint saved: /mnt/data/kham/m2/gen/amd/ck_s2.pt, fp16);
(b) grow the teacher-exercise share (AMD + tokenrouter runs) since the exercises are task-shaped; (c) sample first
in a session, train after, so samples never get cut off.

## R-0090 · 2026-12-27 · store di6 (di5 + 4,377 teacher tiles: invent3 109, invent4 1,985, invent5/AMD 2,283), dev
Runs 52096448631 (HE), 52096450305 (MBPP). HE+ 20/85 (base 25), **MBPP+ 61/183 (33.3%, new best; base 84)**.
MBPP changes vs di5: +5 (602 first repeated char, 587 list→tuple, 310 string→tuple, 256 count primes < n, 238 count
substrings via a parenthesis-balance tile that happens to equal n(n+1)/2 on paren-free strings), −1 (394, a module
__all__ tile now outranks). Provenance checked: the gaining tiles are generic teacher exercises with their own names
and parameters, none is an MBPP task restated. Teacher exercises do move MBPP once they reach a few thousand.
M2 gap: HE+ needs 22 (2 more), MBPP+ needs 88 (27 more). Default store → di6.

## R-0091 · 2026-12-27 · oracle over fitting tiles, store di6 (runs 52099575317 HE, 52099577007 MBPP; --oracle 40)
Checked locally in bubblewrap (m2oracle_eval.py, now also writes per-sample labels).
HE dev: 22 tasks have a fitting tile that passes base+plus; we solve 20. MBPP dev: 83 have one; we solve 61.
So with perfect choice HE+ would reach exactly the M2 bar (22) and MBPP+ would still miss it (83 < 88).
Simple rules on the same samples (all evaluated tasks, not only dev): first-ranked HE 20 / MBPP 60, shortest code
16 / 43, shortest of top 5 17 / 51 — the current hybrid pick is better than all of them (MDL-by-length alone is wrong
here: the shortest fitting tile is usually a narrow one). Coverage (teacher exercises) remains the lever for MBPP;
choice is worth ≤ 2 HE tasks and ≤ 22 MBPP tasks.

## R-0092 · 2026-12-27 · pre-registration: light stemming in word retrieval (--stem 1)
Two HE dev tasks have a correct fitting tile that is not picked (R-0091); one (HE/70) needs "sorting" in the task to
meet "sorted" in the tile, the other "maximum" to meet "max". Word retrieval and the hybrid pick compare exact words.
--stem 1 strips common suffixes and maps a few comparative words (maximum→max, largest→max, ...) on both sides.
General, not benchmark-specific. Prediction: HE+ 20–22, MBPP+ 59–63 (store di6); adopt if neither drops.
Result (runs 52101939492 HE, 52101941482 MBPP): HE+ 21/85 (+1), MBPP+ 57/183 (−4, base 72 vs 84). Mixed; by the
pre-registered rule not adopted. Stemming merges words that the IDF weighting kept apart (e.g. "str" absorbs
"string"/"strings", lowering IDF mass on specific words), which reshuffles MBPP picks. Self-made check pending.
Blended stemming (stem score × w added to the exact score; runs 52103067761..52103073098):
w 0.3 → HE+ 21, MBPP+ 60; **w 0.6 → HE+ 22/85 (25.9%, at the M2 bar 25.6%), MBPP+ 60/183**. Full stemming → 21 / 57.
Self-made validation (store di3, exclude_own): full stemming 86/400 vs baseline 93 (worse). w 0.6 check running.
Caution: w was chosen among three values on dev, so HE+ 22 is a dev-selected number; M2 needs MBPP+ too (88) and a
test-half confirmation, so nothing is claimed yet.
Self-made validation, w 0.6: 85/400 vs baseline 93 (and 86 for full stemming). On data never used for selection,
stemming hurts by 7–8 tasks, so the HE+ 22 at w 0.6 is treated as dev selection noise, not a method gain.
Decision: --stem not adopted; default stays as R-0090 (HE+ 20, MBPP+ 61). The HE/70-style miss needs meaning-level
matching, not suffix stripping.

## R-0093 · 2026-12-27 · store di7 (di6 + 2,889 teacher tiles: AMD 2,416, tokenrouter 430, invent6 43), dev
Runs 52106882659 (HE), 52106884285 (MBPP). HE+ 20/85 (base 25), MBPP+ 61/183 (base 85, +1 base). Same plus score as
di6. Curve so far (MBPP+): di4 57, di5 57, di6 61, di7 61 — gains come in steps, not per tile; ~25k more exercises
at this rate would be needed even if the step rate held, which the oracle (R-0091: 83 with perfect choice) says it
may not. Store di7 kept as default (no loss, more coverage).

## R-0094 · 2026-12-27 · R2 generator session 3 (MI300X, D-019 pretraining data)
Resume ck_s2 → ck_s3: 13 min, +98M tokens of permissively licensed GitHub Python + licensed functions + teacher x3
(part A). Val (last shard tail, new set) 3.55 → 2.94; total tokens seen 197M. 60 samples × 268 dev prompts done in
the session (~6 min). Junk rate is still high by eye. Prediction before scoring as --gen fallback on di7: HE+ 20–21,
MBPP+ 61–62 (generator too young to solve new tasks).
Result (runs 52117249100 HE, 52117250896 MBPP; --gen assets/gen_amd3.jsonl.gz, store di7): HE+ 20/85, MBPP+ 61/183,
identical to di7 alone — no generated sample both fits the examples and adds a task. As predicted. Session 4 (part B,
resume ck_s3) started right after; the generator keeps training between scoring runs.

## R-0095 · 2026-12-27 · store di8 (di7 + 3,981 teacher tiles: AMD 3,038, tokenrouter 943), dev
Runs 52119381229 (HE), 52119383731 (MBPP). **HE+ 20/85, MBPP+ 65/183 (35.5%, new best, +4 vs di7, 0 lost)**.
Gains Mbpp/87, 63, 562, 563, each from a new AMD teacher tile written for a different everyday task
(merge_precedence, max_channel_spread over RGB pixels, max_key_width, extract_quoted_values); checked by hand — none
restates an MBPP task. Teacher coverage is still the lever that moves MBPP; curve MBPP+ di6 61 → di7 61 → di8 65.
Self-made check (di8) running. Default store → di8.
Generator session 4 (MI300X, part B, resume ck_s3): +65M tokens, val 3.04 → 2.78 at 262M tokens total; ck_s4 and
60 samples × 268 dev prompts saved (assets/gen_amd4.jsonl.gz); scoring as --gen fallback on di8 running.
Generator s4 as --gen fallback on di8 (runs 52121136635, 52121138503): HE+ 20, MBPP+ 65 — same as di8 alone.
Self-made validation, di8 (exclude_own): **116/400** vs 93 (di3 baseline, R-0086). Caveat: these 400 exercises come
from the same teacher process as the new tiles, so near-duplicates under other names can inflate this check; it
supports the direction but is not independent evidence. Session 5 (resume ck_s4, part A again) started.

## R-0096 · 2026-12-27 · oracle on di8 + generator session 5, dev
Oracle (`--oracle 40`, runs 52124082507/52124084416, checked locally in bwrap on base+plus inputs):
HE tasks with a passing fitting tile **22** (di6: 22), MBPP **86** (di6: 83). Solved: HE 20, MBPP 65 → choice loses
2 HE and 21 MBPP tasks. Ceiling with perfect choice is still below the MBPP bar (86 < 88), HE reaches it (22).
Generator s5 (resume ck_s4 on part A, 12 min, val 2.78 → 2.60 at 360M tokens): as --gen fallback on di8 → HE+ 20,
MBPP+ 65 (runs 52124779930/52124781741), no change. Session 6 (part B, resume ck_s5) running.

## R-0097 · 2026-12-27 · agreement cap 4 / 6 / 12 (store di8), dev
Hypothesis (from R-0096 misses, e.g. Mbpp/224 where 12 bit_count tiles lose to a parity tile at the cap of 3): a
higher cap recovers choice losses. Prediction: MBPP +2..+5. Result: cap 4 → HE 19 / MBPP 64; cap 6 → 19 / 62;
cap 12 → 19 / 60 (cap 3: 20 / 65). Refuted: big teacher clusters are as often wrong as right; cap stays 3.

## R-0098 · 2026-12-27 · generator session 6 (part B, resume ck_s5), dev
12 min, val 2.60 → 2.57 at 442M tokens (train 2.36: second pass over part B starts to overfit). Parse rate of
prompt+sample: s3 0.264, s4 0.191, s5 0.304, s6 0.239. As --gen fallback on di8: MBPP+ 65 (run 52128947205),
HE run 52128945193 (see artifact), unchanged. The pretraining curve is flattening; next session (7) fine-tunes ck_s6 on 44,747
verified teacher exercises (5.1M tokens, 12% held out as the val tail) mixed with 42M general tokens, lr 2e-4.

## R-0099 · 2026-12-27 · generator session 7: fine-tune on 44,747 verified teacher exercises, dev
Resume ck_s6, ft7 mix (42M general + teacher ×4, 12% of teacher held out as val), lr 2e-4, 9 min: held-out teacher
val 2.13 → 1.96; parse rate 0.286 (s6 0.239). As --gen fallback on di8: HE+ 20, MBPP+ 65 (runs 52132058845,
52132060917): no change. Samples read by hand are still not working code.

## R-0100 · 2026-12-27 · provenance audit of solved dev tasks (di8; owner asked "is this just giving it the answers?")
Each solved task's winning tile traced to its source and compared (token SequenceMatcher) with the official solution.
HE+ 20 solved: teacher tiles 11, library tiles 8, expression search 1; none ≥ 0.6 similar to canonical.
MBPP: teacher 23, library 38, search 6, unknown 1 (per-task plus pass in eval_results); ≥ 0.6 similar: 10 tasks
(0.60–0.76), all 1–3 line functions (split, regex findall, simple loops), 5 of them library tiles. Hand check found no
paraphrased benchmark solution, but a teacher that memorised MBPP could emit a near-copy under 13 shared tokens;
this cannot be ruled out. From now on every score report splits teacher / library / search and lists ≥ 0.6 cases.
Honest reading: the M2 score mostly measures coverage of a verified-function store, much of it distilled (D-017).

## R-0101 · 2026-12-27 · store di9 (di8 + 3,947 tiles: invent7 2,624, invent8 437, gap1 886), dev
Runs 52133683781 (HE), 52133685969 (MBPP). **HE+ 21/85 (new best; bar 22), MBPP+ 65/183.** HE gain HumanEval/70 from
corpus_gap1/alternating_min_max (gap-targeted teacher tile; code differs from the canonical min/max-removal loop);
MBPP gain Mbpp/242, loss Mbpp/256. Provenance: HE 12 teacher / 8 library / 1 search (one more teacher than di8).
Self-made val on di9 running.

## R-0102 · 2026-12-27 · tile repair (--repair 30, single AST edits when nothing fits), di9, dev
Runs 52133785790 (HE), 52133787745 (MBPP): HE+ 21, MBPP+ 65, zero gains and zero losses. Prediction (+0..2 / +1..4)
missed at the low end: single generic edits of the top-30 word-ranked tiles never produced a fit on a task with no
fitting tile. Kept as an option (off).

## R-0103 · 2026-12-27 · self-made validation on store di9
400 selfval tasks, default flags: **solved 121/400** (di8: 116; di3: 93). The gap-targeted teacher tiles (gap1, from
selftrain failures only) and new general tiles add 5 on the held-out self-made set.

## R-0104 · 2026-12-27 · E1 (simple): search operators ordered and cut by the top-20 retrieved tiles, depth 3
`--guide 12 --depth 3`, store di9, selfval 400: **solved 120** (baseline 121), 0 gains, 1 loss (self/112). Fits 242.
Prediction (≥ +8 on uncovered tasks) failed: reordering a fixed operator list by tile tokens does not reach the
long programs that are missing (median 66 AST nodes, research/reasoning-2026-12-27.md §1). The full HYSYNTH/Probe
version is deferred; effort moves to plans (E5), which shorten programs instead of searching deeper.

## R-0105 · 2026-12-27 · E5 first look: plan assembly with 183 teacher plans (plans_1), store di9, selfval
`--plans plans_1.json.gz --plan_top 8 --step_top 6` (route used only when no tile fits): **solved 122** (base 121),
1 gain (self/258, query-string parsing), 0 losses. The gain came from a related exercise's plan with its own
helpers, i.e. recall of a rewrite, not new assembly. Plans are still being generated (target ~4.5k); next check at
≥ 2k plans with PLANFIT logging (replaced steps per fit) so that synthesis (replaced ≥ 1) is counted apart from recall.
Also fixed: an alarm firing inside tile_fits' cleanup could escape the forked child (plan programs are slower).

## R-0106 · 2026-12-27 · D-021 learned description↔code matcher (m2enc.py) for tile choice
Dual encoder, no transformer: hashed word/bigram bag (description) and code-token / identifier-part / AST-node bag
(code) → EmbeddingBag(2^18×256) + residual MLP, in-batch InfoNCE, 8 epochs on CPU (minutes). Trained on 25,914
verified teacher (description, code) pairs, selfval sources excluded, docstrings removed and function names replaced
by `_tile` as in the store. Held-out pairs: top-1 of 1,000 = 53.5%, top-10 = 85.1% (it does learn the relation).
Choice among fitting tiles (m2choice labeled dumps): selfval 169 tasks with fits — oracle 107, hybrid 89,
encoder only 82, agreement then encoder 84; selftrain 338 — oracle 198, hybrid 165, encoder 147, mixed 164.
Prediction (≥ +3 over hybrid) failed. Distinguishing fits that all match the examples needs finer meaning than a
bag-level matcher gives (e.g. "any duplicate" vs "adjacent duplicate" share almost all tokens). Kept for retrieval
experiments (finding candidates the IDF word match misses).

## R-0107 · 2026-12-27 · P1 property-checked choice (54 properties re-validated on 24,535 saved asserts)
m2props validate on all corpora: 54 of 162 teacher properties now pass (precision ≥ 0.9, ≥ 15 triggers; was 5 on 358
exercises, R-0077), e.g. "unique" → no duplicates 0.99, "sorted" → non-decreasing 0.93, "count" → non-negative int.
Offline choice test (m2propchoice.py, bubblewrap, 24 mutated example inputs per group, never hidden pairs):
precision ≥ 0.95: properties trigger on 21 selfval / 51 selftrain tasks with a real choice, **0 picks changed**;
≥ 0.90: 85 selftrain tasks, 2 picks changed, net −1. The competing fits already share these coarse properties
(both outputs are sorted, both are counts); P1 cannot separate them. Parked.

## R-0108 · 2026-12-27 · store di10 (di9 + 2,727 teacher tiles: invent7, invent8, gap1 continued), dev + selfval
Runs 52143372559 (HE), 52143374433 (MBPP): **HE+ 21/85, MBPP+ 66/183 (new best; bar 88)**. MBPP gain Mbpp/256
(solved on di8, lost on di9), no losses. Selfval 400: **122** (di9 121). Provenance unchanged in kind: teacher tiles.

## R-0109 · 2026-12-27 · selftrain on di10
742 selftrain tasks: **343 solved** (di8: 244). The gap-targeted tiles were seeded by selftrain failures, so most of
this +99 is expected; the held-out selfval moved only 116 → 122. Gap targeting transfers weakly to unseen tasks.
gap1 stopped at call 500 (3,525 kept); gap2 started on the 399 tasks still unsolved on di10 (3 variants each).

## R-0110 · 2026-12-27 · matcher fine-tuned on hard negatives (selftrain fits that fail hidden tests)
enc1 + MLP-only fine-tune on 126 selftrain tasks with both right and wrong fits (embeddings frozen, 30 epochs):
train loss → 0 (memorised), selfval choice encoder-only 78 (enc1 82), agreement-then-encoder 86, hybrid 89.
Refuted: too few hard-negative tasks to learn the fine distinctions; more labeled choice data would be needed.

## R-0111 · 2026-12-27 · E5 with 1,136 teacher plans (plans_2), store di10, selfval
**123/400** (di10 122): the same single gain as R-0105 (self/258, PLANFIT replaced=0: recall of a related plan).
The plan route fired on only 2 of ~160 tasks with no fitting tile; the one fit with replaced steps (self/16, 1–2
steps swapped) matched the 3 examples but failed hidden tests (chance fit). Prediction (≥ +10 on uncovered tasks)
failed. Reading: a teacher plan is the skeleton of one specific task; unseen tasks rarely share both the skeleton and
the arity, and swapping steps by description words mostly produces example-fitting accidents. Plan generation keeps
running only because its helpers are verified step-level tiles with one-line descriptions (to be tested as store
additions), not for the plan route.

## R-0112 · 2026-12-27 · store di11 (di10 + 1,089 gap2 tiles + 4,312 plan tiles: helpers and rewritten mains)
Runs 52156645944 (HE), 52156647934 (MBPP): **HE+ 22/85 (25.9%, reaches the dev bar 25.6%), MBPP+ 67/183 (36.6%;
bar 88)**. HE gain HumanEval/7 from `corpus_plan1/plan_filter_titles…:filter_by_substring`, a one-line helper the
teacher wrote when decomposing an accent-insensitive title filter (seed corpus_invent5/filter_titles); token
similarity to the canonical solution 0.11; the helper's generic name equals the HE entry point (noted, not removed:
no benchmark text was shown to the teacher; the task is trivial). MBPP gains Mbpp/629 (even numbers), Mbpp/118
(split on spaces), loss Mbpp/297. Selfval: **125/400** (di10 122). Reading: plan decomposition pays off as a source
of verified step-level tiles with one-line descriptions, not as a plan route (R-0111).
M2 status: HE dev bar met, MBPP dev 67/88; the test half is not touched until both dev bars are met.

## R-0113 · 2026-12-27 · MBPP dev oracle on di11 (analysis only; local, bubblewrap)
Rerun of R-0112 settings with `--oracle 40` (GitHub reruns 52159436552 / 52159438517 reproduce HE+ 22, MBPP+ 67).
MBPP dev: 135 tasks with ≥ 1 fitting tile, **80 with a fit that passes base+plus**, 2,589 fits dumped, 588 correct.
Chosen: 67 (incl. expression-search solves). Choice loses ≈ 13; 55 tasks have only wrong fits; 48 have no fit.
Even perfect choice stays below the bar (88): coverage is still the main gap for MBPP.

## R-0114 · 2026-12-27 · store di12 (di11 + 4,313 tiles: more gap2 and plan files)
Runs 52165411331 (HE), 52165413534 (MBPP): **HE+ 21, MBPP+ 65** (di11: 22 / 67); losses HumanEval/96 (no answer
within budget), Mbpp/629 and Mbpp/118 (a new near-miss tile now outranks the right one). Selfval **127/400** (di11 125).
Prediction (selfval +2..+5, MBPP +0..+3) half met: the held-out self-made set improves while dev drops by 1–2 per
dataset. Dev default stays di11. Next: sleep phase (behaviour merge, m2sleep.py) over di12 so that duplicates add
agreement instead of crowding the top-1,200 window.

## R-0115 · 2026-12-27 · sleep merge over di12 (m2sleep.py): 63,796 → 50,330 tiles (13,466 merged)
Runs 52170286433 (HE), 52170288308 (MBPP): **HE+ 19, MBPP+ 51** (di11 22 / 67; 4 HE and 17 MBPP losses). Merging by
behaviour on generic probes (only 25,334 tiles ran on ≥ 3 probes) keeps the shortest code and pools words; it removes
the distinct variants that handled the benchmark's edge cases and shifts word ranks. Refuted for dev; selfval run
stopped. The merge would need task-type probes (edge cases) before it can be trusted. di11 stays the default.

## R-0116 · 2026-12-27 · di12g: di11 + 2,176 more gap2 tiles only (no new plan files)
Runs 52171570360 (HE), 52171572574 (MBPP): HE+ 21, MBPP+ 66 — 0 gains, losses HumanEval/96 and Mbpp/629. The
losses of di12 come from the gap tiles, not the plan files. More teacher tiles of the same kind no longer help dev:
the store route is saturated at about HE+ 22 / MBPP+ 67. di11 stays default.

## R-0117 · 2026-12-27 · learned choice at scale: 2,965 new self-made tasks (1,042 with fits dumped before a
memory error, 504 with both right and wrong fits) + selftrain = 630 hard-negative tasks
Feature-listwise chooser (m2choice.py, choice_w2): selfval 169 tasks with fits — hybrid 89, **learned 91**.
Matcher fine-tuned on the same 630 tasks (enc3): encoder-only 74, agreement-then-encoder 85. Dev confirmation of
choice_w2 (runs 52186076393 / 52186078483): **HE+ 20, MBPP+ 65** (hybrid 22 / 67). Pre-registered rule (selfval
< 91 → drop) was met only at the floor, and dev falls again, as in R-0083: choosers learned on teacher exercises do
not transfer to benchmark prompts (different example counts and output shapes). Learned choice is dropped.

## R-0118 · 2026-12-28 · description constants (--text_consts / --const_first), store di11
Dev (runs 52187398244 / 52187400153, and a rerun with 400 collected matches): HE+ 22, MBPP+ 67; no task gained or
lost. Prediction (+1..+4 MBPP) missed. Not adopted.

## R-0119 · 2026-12-28 · KHẢM-S1: accumulator-loop synthesis (m2fold.py, --fold 8), store di11
Dev (runs 52189843753 / 52189845546): **HE+ 23/85 (27.1%)**, MBPP+ 67/183. Gain HumanEval/60 (sum 1..n), built by
the loop synthesizer — `acc = n; for x in range(n): acc = acc + x` — not retrieved (FOLDFIT log); canonical is
`sum(range(n + 1))`, so not a copy. MBPP: loop route fired on no task (tiles fit first on almost every task).
Selfval: 125 (= di11). FOLDFIT on 3 tasks, all 3 wrong on the hidden checks (loops fitted 3 examples by chance).
First benchmark task solved by synthesis rather than lookup. Kept as default (--fold 8); next: stronger
generalisation checks on synthesized loops and richer loop shapes.

## R-0120 · 2026-12-28 · KHẢM-S1b: early-exit, pair/substring and digit loop shapes + Occam ranking, store di11
Dev (runs 52192679211 / 52192681215): HE+ 23 (same gain HumanEval/60 by synthesis), MBPP+ 67, no new gain or loss.
Selfval 125 (= baseline); synthesis fired on 3 tasks, all 3 wrong on hidden checks.
Diagnosis: the synthesis route only runs when no tile fits, and on MBPP a tile fits almost every task (1 example
each, so many programs fit). The open problem is ambiguity from too few examples, not the size of the search space:
the description must be read to pick among programs that fit. Next: use the description to constrain synthesis.

## R-0121 · 2026-12-28 · KHẢM-L1: description-word ↔ code-piece relations (m2wordop.py, PMI over 51,405 teacher
exercises, selfval/selftrain excluded) used for tile choice — offline on labeled fit dumps
Selfval (169 tasks with fits): hybrid 89; tie-break by description score 88; description only 88; agree + desc 89;
agree + desc + rank 91. Large self-made set (1,042 tasks): hybrid 672; all description variants lower (630–658).
Refuted: bag-of-pieces word relations are too weak to resolve which fitting program the text means. Not run on dev.

## R-0122 · 2026-12-28 · KHẢM-S2: template filling with abstracted constants (m2tfill.py, --tfill 6), di11 + --fold 8
Dev (runs 52196014353 / 52196016601): HE+ 23/85, **MBPP+ 68/183** (+1). Gain Mbpp/273 (subtract tuples element-wise)
by template filling: a teacher one-line template `tuple(e - s for s, e in zip(H0, H1))` reused with its holes in
the other order — the tile route cannot reorder arguments. Provenance: teacher template + KHẢM's argument binding.
Second fill (Mbpp/128) was wrong; no losses. Selfval 127 (+2 over 125; one TFILLFIT self/259).
Adopted: default is now di11 + --fold 8 --tfill 6.

## R-0123 · 2026-12-28 · KHẢM-S2b: two-step template plans T2(T1(..)) (--tcompose 1), di11 + --fold 8 --tfill 6
Dev (runs 52199533323 / 52199535312): HE+ 23, MBPP+ 68 — no change. Selfval 126 (127 without). Offline the plans
added 21 fits with 1 correct (≈5% precision): composition of learned steps mostly makes chance fits on 3 examples.
Not adopted. Lesson repeated across R-0119..R-0123: with 1–3 examples, any wider search adds chance fits faster
than right answers; the binding constraint is reading the task, not search breadth.

## R-0124 · 2026-12-28 · MDL tile choice (--tile_pick mdl: agreement − ½·log tokens − ½·literals − 0.15·log rank)
Offline: large self-made set 672 → 678, selfval 89 → 89. Dev (runs 52202929819 / 52202931599): HE+ 20, **MBPP+ 66 (−2)**.
Refuted by the pre-registered rule. Fourth choice rule in a row (R-0083, R-0117, R-0121, R-0124) that gains on
teacher-made tasks and loses on benchmark prompts: choice rules do not transfer from self-made data. Hybrid stays.

## R-0125 · 2026-12-28 · two-tier store: di12's 4,313 newer tiles as a fallback store (--funcs_fb funcs_fb12)
Dev (runs 52204341663 / 52204344067): HE+ 23, MBPP+ 68 (base 88 → 89), no plus change. Selfval 127 (=), fallback
fired on 1 task. Reason: tasks the system gets wrong almost always already have a (wrong) fit in the main store,
so a store that only runs when nothing fits reaches very few tasks. Used as the only store, fb12 fits 9 of 40
unsolved selfval tasks — the problem is choosing between fits, not finding one. Not adopted (no gain).

## R-0126 · 2026-12-28 · learned choice trained on one-example self-made tasks (benchmark shape)
Dumps with --n_ex 1: 782 training tasks (12,257 fits, 3,215 right), selfval 296 tasks with fits (oracle 153).
Selfval (1 example): hybrid 109, **learned on 1-ex data 116**, old choice_w2 117. Dev (runs 52211321608 /
52211323551): **HE+ 21, MBPP+ 66** (hybrid 23 / 68). Refuted. The example-count hypothesis is wrong: even the old
chooser gains +8 on one-example self-made tasks and still loses on benchmarks, so the shift is in task content and
wording, not in shape. Per the pre-registered rule, learned tile choice is closed for M2 (D-023).

## R-0127 · 2026-12-28 · KHẢM-S1c: comprehension shape + sub-goal splitting (--fold_split 1), template filling first
Dev, final order (runs 52213877937 / 52213879954): **HE+ 24/85 (28.2%)**, MBPP+ 68/183. Gain HumanEval/8
(sum_product): the tuple output was split into two sub-goals, each solved on its own (a comprehension sum and a
product loop) and joined — built by KHẢM, not retrieved; canonical uses one loop with two accumulators.
First ordering (synthesis before template filling, runs 52212614630 / 52212616665) lost Mbpp/273 to a wrong
synthesized program, so template filling now runs first. Selfval 127 (=); synthesis fired on 5 tasks.
Adopted: default di11 + --tfill 6 --fold 8 --fold_split 1. Self-built dev passes: HE/60, HE/8, Mbpp/273 (template).

## R-0128 · 2026-12-28 · richer comprehension conditions (digit-wise all/any, palindromes) and empty-safe posts
Dev (runs 52216277781 / 52216279793): HE+ 24, MBPP+ 68 — no change, because of the bug found in R-0129.

## R-0129 · 2026-12-28 · fix: later routes get a clean copy of the examples (in-place mutation bug)
Dev (runs 52221607735 / 52221609876): **HE+ 26/85 (30.6%)**, MBPP+ 68/183. Gains HumanEval/104 (unique_digits:
`sorted([x for x in xs if all(int(d) % 2 == 1 for d in str(abs(x)))])`) and HumanEval/62 (derivative:
`[i * x for i, x in enumerate(xs)][1:]`), both built by synthesis. Selfval 127 (gain self/188, loss self/331).
**Honesty note (rule 7.3 risk):** the toy checks for R-0127/R-0128 used tasks from the list of HumanEval dev
tasks with no answer (sum/product, derivative, unique digits), and the digit-wise conditions were added after
reading that list. The mechanisms are generic, but their selection is dev-informed, so HE/8, HE/62 and HE/104
count as dev-informed gains. Selfval did not rise (127), which says these shapes help little on other tasks.
The untouched test half is the real check. From now on toy checks for new shapes come from self-made tasks only.

## R-0130 · 2026-12-28 · mutation-safe expression search (mutating candidates run on deep copies)
Dev (runs 52225394574 / 52225396619): HE+ 26, MBPP+ 68 — no task gained or lost. Kept as a correctness fix.

## R-0131 · 2026-12-28 · KHẢM-R1: own minGRU as a task reader (mean log P(body | def + description)), MBPP dev
Offline on the 135 MBPP dev tasks that have fitting tiles (di11 oracle labels, R-0113; right fit exists for 80):
current pipeline 63 right; minGRU s7 reader: lm_only 36, agree_then_lm 45; s6: lm_only 38, agree_then_lm 46.
Refuted, by a wide margin. The small from-scratch model (~30M params, ≈0.5B tokens) cannot tell from the English
text which fitting program is meant; it prefers programs that look common, not the ones the text describes.
Not run on HE. Selfval for R-0130: 127 (=).

## R-0132 · 2026-12-28 · Synthesis-only benchmark (800 self-made tasks, no tiles, 3 examples, hidden checks)
plain (Occam order): fit 238, correct 30 (3.8% of tasks; precision 12.6%). prior (fits reordered by description
word↔code relations): fit 238, correct 30 — same total, 8 gains / 8 losses. Refuted: the text relation is noise
for choosing among synthesized programs. Main finding: 87% of what KHẢM builds from 3 examples is a chance fit.
Benchmark bug found and fixed on the way: a synthesized candidate used ~7 GB and was OOM-killed silently; shards
now run with a 2.5 GB address-space cap.

## R-0133 · 2026-12-28 · Behaviour voting over synthesized programs (benchmark, offline)
Same 235 tasks with a fit, same hidden checks: plain order 29 correct → voting 34 (6 gains, 1 loss).
Below the predicted 36..45 but a clear positive sign. Most tasks have many fitting programs (100 of 235 have ≥10).
Next: the same rule in the full pipeline (--vote 1) on dev and selfval.

### R-0133 correction (same day, before any dev result)
Audit of the gains: most came from degenerate tasks whose only examples and hidden checks use empty inputs
(e.g. a "pairs" program judged correct for a filter task because every check was on []). On the 217 tasks with
≥2 non-trivial examples and ≥2 non-trivial hidden checks: plain 24, voting 25. Voting is null on meaningful tasks.
The benchmark is restricted to those 217 tasks from now on. The earlier "+5" line is withdrawn.
R-0133 dev (runs 52261663870 / 52261667032, --vote 1): HE+ 26, MBPP+ 68 — no task gained or lost. Voting is not
adopted as default (null on dev and on meaningful benchmark tasks).

## R-0134 · 2026-12-28 · KHAM-F2 learned task reader (fastText-style, 49k teacher pairs, 322 piece labels)
Held-out pairwise (3,000 each): true code vs random code — reader 84.6%, PMI 93.0%; vs code of the most similar
description (hard) — reader 66.3%, PMI 76.1%. Refuted as pre-registered (predicted reader ≥90/≥70 and above PMI).
Likely cause: the score is a raw log-likelihood over all 322 labels, so it rewards code whose pieces are common
rather than code the text explains. Variant pre-registered next: likelihood ratio against the label prior.
R-0134b (variant, pre-registered in R-0134): score = log-likelihood ratio of the code's piece pattern against the
label prior. Same 3,000 held-out pairs: random 95.2% (PMI 93.0%), hard 80.2% (PMI 76.1%). First learned reader
that beats PMI on held-out matching. Next: offline choice tests (ct_labeled, R-0131 MBPP dumps) before any dev run.

## R-0135 · 2026-12-28 · Reader (R-0134b) as a chooser, offline
ct_labeled (1,042 tasks, oracle 790): hybrid 672, agree→reader 657, reader alone 603.
MBPP dev dumps (135 tasks, oracle 80): current 63, agree→reader 52, reader alone 50. Refuted; no dev run.
Reading: the reader tells a task's code from other tasks' code (R-0134b, 80% on hard pairs) but not among the
programs that already fit the examples — those differ in small details (< vs <=, first vs last, any vs all) that a
bag-of-words frame does not see. This is the minimal-pair gap the research note (reading-at-scale) ranks first.
Next: KHAM-R3 minimal-pair reader, trained on sandbox-checked mutant pairs of verified teacher programs.

## R-0137 · 2026-12-28 · KHAM-KL v0 on Reasoning Gym (number slots + full M2 search)
32 train-derived groups (6 examples, 60 hidden train items), m2search dream with the dev default (di11, fold,
tfill). Programs found: count_bits `bin(a1)[2:].count(str(a0))`, products `a0 * a1`. Held-out eval (seed 1,
1,200 items, reasoning_gym verifier): count_bits 40/40, products 40/40, total 80/1200 (6.7%), 2 of 30 task types.
Prediction 15–25% / 4–8 types: refuted (below). A first attempt with synthesis only (no tiles) gave 0/1200; it
also had a slot bug (numbers before a full stop were dropped), fixed in rg_dream.py.
Reading: number slots cover few tasks; the rest need words as data (animal names, letters, names, operators in
basic_arithmetic). gcd/lcm were not found although gcd tiles exist — to check (retrieval vs example fit).
Next: v1 slots = numbers + quoted/listed words + the operator tokens, typed; gcd/lcm diagnosis.

## R-0138 · 2026-12-28 · Reasoning Gym reading v1 (template slots) · supports R-0137's diagnosis
Template = tokens in ≥ 90% of a task's training questions; slots = other token runs, typed (rg_dream1.py).
47 groups searched with the dev default; programs: `a0[::-1]` (spell_backward), `a1.count(a0)` (letter_counting),
`pow(a0, a1)` (power_function), count_bits, products, and one for isomorphic_strings (see below).
Held-out eval with the reasoning_gym verifier: count_bits 40/40, products 40/40, spell_backward 40/40,
power_function 34/40, isomorphic_strings 21/40, letter_counting 15/40 → 190/1200 (15.8%), 6 of 30 task types.
Prediction 160–280: met. Caveats: isomorphic_strings 21/40 is near the base rate of its answer (≈ chance);
letter_counting fails when the text slot is split by template words ("the", "with"). gcd/lcm: the hand-written
math sketches are only in --sketch 1; the dev default (--sketch 4, mined templates) has no gcd — not changed here.
Next: slot v2 (never split inside quotes; numbers inside words stay), and the KL planner for multi-step tasks
(basic_arithmetic, chain_sum need an evaluator built from pieces, not one expression).

## R-0136 · 2026-12-28 · KHAM-R3 minimal-pair reader (m2pairread.py) · mixed
Data: 146,822 sandbox-checked minimal pairs from teacher exercises (132,286 train / 14,536 held out by file;
selfval/choicetrain sources excluded). Held-out pairwise accuracy (orig vs one-site mutant):
code-only control 0.862 (call 0.716, cmp 0.753, meth 0.817, bool 0.822); reader 0.916 (call 0.863, cmp 0.857,
meth 0.913, bool 0.889). Reading adds +0.054 overall, +0.10–0.15 on min/max-any/all, comparisons and methods.
Prediction (≥ control + 0.08): not met; refutation bar (< +0.03): not hit. The description does carry the detail.
As a chooser (offline, R-0135 sets): ct_labeled hybrid 672 vs agree→R3 599, R3 479, code-only 457 (oracle 790);
MBPP dumps current 63 vs R3 38, agree→R3 42 (oracle 80). Refuted as a chooser; no dev run. Whole-program scores
add up every token, so programs of different size and style are not comparable; the reader is only valid between
near-identical programs. Next use: repair — mutate the picked tile at one site and let examples + R3 choose
among the variants (the setting it was trained for). Model file: 15.5 MB (compressed float32, 2×4M).

## R-0139 · 2026-12-28 · R3 as a one-site repair chooser on selfval · refuted
217 of 400 selfval solutions call a tile; one-site mutants that still pass the 3 visible examples, switched when
R3 prefers them by > margin. Margin 1.0: 49 changed, 0 gains, 5 losses (127 → 122). Margin 3.0: 43 changed,
0 gains, 4 losses (127 → 123). Prediction (net +1..+3): refuted; R3 is dropped from the pipeline.
Reading: a tile that passes the visible examples is rarely wrong at one site that a description word decides;
when R3 is confident it is mostly confident about style (it was trained on teacher code, tiles are library code).

## R-0140 · 2026-12-28 · word meaning from 76.6B words in tile retrieval · refuted
Vectors: FineWeb-Edu 100BT (74.5B words on 20 runners) + Gutenberg part, pruned, PPMI, SVD 256; SimLex-999
0.205 → 0.345 (assets/lang_en_big.npz, 11 MB). Swapped into --expand 3 (same threshold).
Runs 52282380044 (HE), 52282382818 (MBPP): **HE+ 24, MBPP+ 66** (default 26 / 68). Selfval 128 (127).
Prediction (dev sum ≥ 95): refuted; not adopted. Reading: general-English neighbours are wrong for task text —
largest → populous, richest; even → but, seem; first → coincidentally. The old small asset was built from
code-adjacent text and gives largest → smallest, list → iterable, number → integer. Better English similarity
(SimLex) is not better task reading. Next: R-0140b, concatenate both spaces (domain + general).

## R-0140b · 2026-12-28 · concatenated word spaces (code-adjacent + 76.6B general) · refuted
Runs 52287298653 (HE), 52287301079 (MBPP): **HE+ 24, MBPP+ 65**; selfval 127. SimLex 0.309. Not adopted.
A control rerun of the unchanged default (same commit) is dispatched to rule out drift from other changes.

## R-0138b · 2026-12-28 · Reasoning Gym reading v2 (quoted text is one slot)
letter_counting 15/40 → 40/40 (program `[x.lower() for x in a1].count(a0)`); others unchanged.
Total 190 → **215/1200 (17.9%)**; 5 task types fully solved + power_function 34/40; isomorphic_strings 21/40 is
chance level. Remaining 24 task types need either multi-step plans (arithmetic strings, dates, sorting with
formats) or knowledge tables (animal legs, family relations) — KHAM-KL planner work.
Control (same commit, default asset): runs 52291892731 / 52291895455 reproduce **HE+ 26, MBPP+ 68** — the R-0140
and R-0140b drops are caused by the vectors, not by drift.

## R-0142 · 2026-12-28 · Reasoning Gym reading v3 + --sketch 5 · prediction met
gcd 0 → 40/40 (`math.gcd(a0, a1)`), lcm 0 → 40/40 (`a0 * a1 // math.gcd(a0, a1)`) — both via the hand-written math
sketches. Total 215 → **301/1200 (25.1%)**. isomorphic_strings 27/40 is a nonsense program scoring near the
majority-answer rate (not counted as understanding). Expression spans did not help: no tile or primitive evaluates
an arithmetic string (basic_arithmetic, chain_sum, decimal, bitwise all 0) — this needs a built multi-step
procedure (tokenise → precedence → fold), i.e. KHAM-KL planning, not a lookup.
Reader per task chosen on train items only.

## R-0141 · 2026-12-28 · --sketch 5 (hand-written math sketches + mined) on M2 dev · refuted for M2
Runs 52295331831 (HE), 52295334754 (MBPP): **HE+ 26, MBPP+ 67** (default 26 / 68). Not adopted as the M2 default;
kept for Reasoning Gym (R-0142: gcd, lcm). Selfval pending.

## R-0143 · 2026-12-28 · --recalias (self-recursive tiles keep their name) · neutral, not adopted
Runs 52298589806 (HE), 52298592271 (MBPP): HE+ 26, MBPP+ 67; selfval 128 (+1); Reasoning Gym 301/1200 (no change).
Dev sum 93 < 95 → not adopted; kept as an option. The expression-evaluator tiles still do not fit RG arithmetic
(their input formats differ: token lists, Lisp syntax).

## R-0145 · 2026-12-28 · leave-one-example-out check on synthesized fits (offline, 238 benchmark fits) · refuted
Accept a fit only if synthesis on 2 examples predicts the 3rd (k of 3 left-out predictions):
| rule | accepted | correct | precision |
|---|---|---|---|
| none (R-0132) | 238 | 30 | 12.6% |
| k ≥ 1 | 168 | 24 | 14.3% |
| k ≥ 2 | 95 | 15 | 15.8% |
| k = 3 | 24 | 7 | 29.2% |
Pre-registered bar (≥ 40% keeping ≥ 20 correct) missed by far. Finding: the wrong programs are not over-fitted
search artefacts — they are simple programs that genuinely agree with every example (they also predict left-out
examples). The 3 examples under-determine the task; the missing information can only come from the description
(or from more examples). Gate not adopted.

## R-0144 · 2026-12-28 · store di13 (+29,057 tiles: Stack Overflow, Python docs, invent8), dev
Runs 52309271627 (HE), 52309274690 (MBPP): **HE+ 25, MBPP+ 68** (base: HE 29, MBPP 92 vs 30 / 88). More MBPP tasks
pass the base tests (+4) but not the plus tests; HE −1. Selfval **131/400** (default 127, +4).
Pre-registered adoption rule (dev sum ≥ 95 and selfval ≥ 127): dev sum 93 → **not adopted as default**; kept as
the base store for KHAM-LL rounds (more verified pieces help self-made tasks, not the benchmark prompts).

## R-0146 · 2026-12-28 · behaviour-only choice (survey method 2; Ellis & Gulwani 2017), offline · refuted
14 features computed only from what each fit outputs on 18 probe inputs (crash, constant, distinct ratio, output
equals/subset/permutation/same length as an input, ignores an argument, none rate, behaviour-group size, first rank,
code length); softmax trained on 458 self-made tasks where choice matters (behav_choice.py / behav_fit.py, bubblewrap).
| set | oracle | first | agree→first | behaviour |
|---|---|---|---|---|
| self-made (train) | 790 | 699 | 694 | 711 |
| MBPP dev (131 tasks with fits) | 80 | 66 | 67 | **65** |
Gains on self-made tasks do not transfer to MBPP even with output-only features. Together with R-0145: neither
the examples nor the behaviour of the candidates carries the missing information; it is in the task text.

## R-0147 · 2026-12-28 · whole-store execution scan on Reasoning Gym (survey §3) · bar met
With 6 examples per family chance fits are rare, so retrieval was skipped: every one of the 88,540 di13 tiles was run
on every RG family (store_scan.py in bubblewrap, 2 GB cap, a watchdog skips 13 tiles that hang in C code), with 4
input adapters (identity, no spaces, unary-minus normalise, split into tokens). Tiles that call eval/exec are
excluded (Python evaluating the string is not KHẢM's work). First matching tile in store order is used; scored with
rg_eval.py on the held-out items, reader chosen on train items.
New families: chain_sum 0 → 40/40 (LeetCode 224 calculator), products → 40/40 (LeetCode 772 calculator),
count_primes 0 → 40/40 (teacher tile count_primes_between). **Total 301 → 381/1200 (31.8%)**; the survey's bar
(≥ 380) is met. decimal_arithmetic and bitwise_arithmetic matched only eval-based tiles → still 0.
Honest reading: this is retrieval by execution, not new reasoning — the stored procedures (a precedence calculator)
existed; KHẢM's IDF retrieval did not surface them from RG wording. Lesson for M2: when a task has enough checks,
scanning the whole store beats retrieval. Next: use the scan as a fallback where retrieval finds nothing and the
task has ≥ 4 checks (self-made tasks, RG); not applicable to 1-example benchmark prompts.

## R-0148 · 2026-12-28 · whole-store scan as a fallback on selfval misses · bar met (after a leakage catch)
First count: 127/161 correct — treated as a bug (protocol 6.8). Cause: the scan did not hide each self-made task's
own tile (the baseline hides tiles with the task's own function name, `--exclude_own`). With the same exclusion
(154 own-name hits removed; a stricter same-file rule changes nothing): 161 tasks with no program → 29 fits →
**8 correct** on hidden pairs (precision 28%; 11 if the best of the first 20 fits were chosen). Selfval effectively
131 → 139 (+8; pre-registered +5..+15 met; fit rate 18% below the predicted 30–50%). Nothing displaced.
Next: port the fallback to MBPP dev, where 1 visible example makes chance fits likelier.

## R-0149 · 2026-12-28 · whole-store fallback on MBPP dev (default di11 + --scan_file) · below the adoption bar
Scan of the 41 MBPP dev tasks with no retrieved fit (visible example only, di13 store, eval/exec tiles excluded):
19 tasks got whole-store fits (96 fits). Run 52327067965: **MBPP+ 69** (default 68), base 90 (88). HE unaffected by
construction (no HE task scanned). Prediction 69–73 met at its low end, but the adoption rule (dev sum +2) is not:
+1 → not adopted as default. With one visible example most whole-store fits are chance fits (+2 base, +1 plus).

## R-0150 · 2026-12-28 · KHAM-LL round 1 (library learning by wide search on train tasks with hidden checks) · refuted
Dream run 52309268859 on selftrain (742 tasks, 3 visible examples; wide routes on: fold, tfill, tcompose, sketch 5,
recalias), 5 of 6 shards finished (618 tasks; shard 3 still running after 4 h). Scored locally on hidden checks:
308/618 solved. Harvest (ll_harvest.py): **7 new composed skills**, 301 relabels of existing tiles.
Pre-registered ≥ 40 composed → refuted. The 7 are short arithmetic one-liners (1/comb(n,k), mean of digits,
a + b·c); some are right only on this exercise's checks (e.g. perimeter = 8r written as a0*(10-2)).
Wide search on 3 examples mostly re-finds stored tiles; it rarely builds new multi-step programs that survive
hidden checks — the same wall as R-0132. Store not rebuilt with them (too few to move selfval).

## R-0151 · 2026-12-28 · C0 whole-store coverage census (D-026 step 0; analysis only, dev halves)
Every di13 tile (88,540; eval/exec excluded; 50 tiles skipped by the hang watchdog) run on the visible examples of
the 250 dev tasks that have examples (MBPP 176/183, HE 74/85), sandboxed (bwrap, cwd on tmpfs); 60,447 distinct fits
on 199 tasks, each checked on base+plus hidden inputs (m2oracle_eval.py): 2,651 fits pass.
MBPP dev: **89 tasks have a right tile somewhere in the store** (default run right: 68; both: 58; right in default
only: 10). Union = **99 ≥ 88**: with perfect choice the M2 bar is reachable from today's store plus today's routes.
31 tasks have a right tile but the default answer is wrong. Versus the di11 tile oracle (R-0113, 80): 13 right only in
the whole di13 store, 4 only in di11 (different stores, so retrieval and store size are mixed here; the same-store
retrieval column R is still to measure). The 115 wrong tasks by first cause: right tile reached the di11 chooser 20,
right tile in store not reached 11, only wrong fits 55, no fit 22, no examples 7.
Choice is hard: median 61 fits per task that has a right one, median right share 25%. Coverage curve (nested random
tile samples, 3 seeds): 25% → 64/74/70, 50% → 75/81/82, 100% → 89; still rising. 18 tasks are covered by a single
source family; without the largest family (teacher corpus_invent) 80 remain.
HE dev: 28 tasks with a right tile (default 26, both 22), union 32.
Prediction (80–86; ≤ 6 more than retrieval) **refuted upward**; agent 2's success line (≥ 6 new) met. Lower bound:
fits matched through output conversion (int/str) were checked without that conversion.
Consequence: the agents' "perfect choice only reaches ~81" held for di11's 40-fit window, not for the store. The
main gap is choosing among many fits (31 tasks), then reaching stored tiles (11), then missing programs (22+).

## R-0152 · 2026-12-28 · blocked routes: same dev settings with tiles off (Core v2 C, analysis only)
Runs 52344173859 (MBPP), 52344170416 (HE), retr 0: routes that a fitting tile blocks today run on every task.
Rescued (default wrong, no-tile right): MBPP 4 (Mbpp/161, 250, 474, 600), HE 3 (HumanEval/16, 27, 35). Prediction
3–8 MBPP met; pre-registered gate for building challenge_fit (≥ 5 MBPP) **not met** (4). Kept as a candidate source
for the chooser work, not built as a route change on its own.

## R-0153 · 2026-12-28 · same-store retrieval columns on di13 (analysis only, dev halves)
Runs 52349212103/52349214803 (--oracle 24 = V, fits passed to the chooser) and 52349217550/52349220651 (--oracle 1200
= R, all fitting tiles of the top-1200 retrieval), di13, default settings; dumps checked on hidden inputs in bwrap.
MBPP dev: S (whole store, R-0151) 89, R 86, V 82. Lost to retrieval S−R 8 (of them wrong today: 7); lost to the
24-fit cap R−V 4 (all wrong today); R−S 5 (census lower bound: per-call 0.05 s limit and output conversion).
Of the 115 wrong MBPP tasks: **21 have a right tile among the fits the chooser sees**, 4 lose it to the cap,
7 to retrieval, 83 have no right tile in any column. HE dev: S 28, R 22, V 22; wrong with right tile at the
chooser 2, lost to retrieval 4.
Predictions S−R 5–12 (8) and R−V 2–6 (4) met. Retrieval gate (S−R ≥ 6) met but worth ≤ 7+4 tasks; the chooser is
worth 21 MBPP. Order: M-B (choice) first, cap/retrieval fixes (raise cap, family-diverse retrieval) as a cheap
second step.

## R-0154 · 2026-12-28 · 0a reading ceiling (diagnostic only; outputs in /mnt/data/kham/diag, never used by KHẢM)
67 self-made tasks whose fits include right and wrong ones; teacher (DeepSeek-V4.1-Flash, MIT, AMD endpoint after the
free endpoint rate-limited) picks among ≤ 8 shuffled candidates. With description + examples: **57/67 (85%)**.
Examples only: **53/67 (79%)**. Random: 42.2/67 (63%). Text-only wins 7, examples-only wins 3.
Pre-registration: (a) 75–90% met; (b) "within 10 points of random" refuted (+16: a strong reader picks the
intended program from the code itself); (a) − (b) = 6 points < 10 → on self-made tasks **the text decides few
cases; most of the choice comes from what the code looks like** (plausibility / naturalness), consistent with
R-0136 (code-only 0.862). KHẢM's own pipeline (di10 run) is right on 52 of these 67 already.
Caveat: self-made tasks are the teacher's own style, so code plausibility favours its own code and selfval is
close to saturated for choice; the 21 dev choice failures (R-0153) are not reproduced here. Consequence: build 0b
(human-worded tasks outside the store) before investing in choice; on 0b, test a code-naturalness prior learned
by counting (KHẢM-native) against the reader.
Also (m2probe.py, sandboxed): on these 67 tasks, probes made from the visible inputs separate the right fit from
every wrong one in 46; a majority vote on probe behaviour is at chance (33 vs 33.6).

## R-0155 · 2026-12-28 · fit cap 24 → 48 (di13) · refuted
Selfval 131/400 (= R-0144). Dev runs 52361223044 (MBPP), 52361226464 (HE), paired with R-0144's di13 runs:
MBPP+ 68 → 67 (lost Mbpp/224, no gain), HE+ 25 → 25. The 4 tasks whose right tile sits past the cap (R-0153) are
not rescued: with more fits the chooser still picks a wrong one. Cap stays 24. Note: the --oracle runs of R-0153
score lower than default (HE 21 vs 25; time spent dumping), so they are not used as paired baselines.

## R-0156 · 2026-12-28 · 0b screening set built; 0a on human-worded tasks (diagnostics)
0b dev (D-027): 300 full-MBPP tasks outside MbppPlus + 34 Exercism tasks. Plus-style hidden tests added
(ob_plus.py: type-aware mutations of the task's own test inputs, expected outputs from the MBPP reference code,
sandboxed; 7,951 extra cases on dev). Runs 52363963306/…67310/…71066/…74283 (tiles first, exercism tiles hidden):
weak tests (original asserts): di11 hybrid 112+9, di13 115+10, di13 cap 48 115+10, di11 mdl 116+9; strong tests:
67 / 70 / 70 / 70. On dev the same pairs moved −1 (di13), −1 (cap 48), −2 (mdl): **0b does not reproduce dev's
small differences** (both are ±3 noisy), so 0b screens only for large effects.
Every fitting tile on 0b dumped (run 52365751730, di13) and labelled with the strong tests: 234 tasks with fits,
86 with right and wrong fits (median 24 fits). On these 86: random 32.9, first by word rank 38, **KHẢM 44**.
0a (diagnostic only) on the 86, teacher sees ≤ 8 shuffled candidates incl. ≥ 1 right (subset random 51.8):
with description **74**, examples only **65**; text-only wins 11, examples-only wins 2. On human-worded tasks the
text decides about 10% of ambiguous tasks beyond what the code shows (self-made: 6%). Code plausibility alone
(65) is still the larger part of the gap between KHẢM (44 of 86) and the teacher.
Also: on dev MBPP (di13, 63 ambiguous tasks) random is 28.0 and the default chooser 43 — far above random, while
on 0b it is 44 vs 32.9; part of the dev margin may come from 100+ dev-tuned runs (rules kept because they won on
dev). Recorded as a caution for every dev number since R-0050.

## R-0157 · 2026-12-28 · learned chooser on human-worded 0b fits (5-fold CV, offline) · no gain
234 0b tasks with fits (oracle 106). Self-made weights (assets/choice_w.json): 68 vs hybrid 72 (transfer fails
again). Trained on 0b with 5-fold CV: m2choice features 71, + source-family indicators 74, hybrid 72. Surface
features (agreement, rank, size, overlap, source family, code length) cannot close the gap to the oracle (106) or
to the teacher's code-only reading (R-0156); the missing signal is what the code means.

## R-0158 · 2026-12-28 · M-A v0 element-level map/filter deduction (m2ma.py) · below the bar
Runs 52371806063/…12573 (0b), …09229/…15214/…35054 (selfval, same-setting baseline 131). --ma 1 (after tiles):
0b strong 70 → 71 (+1/−0), weak 125 → 126, selfval 131 → 131. --ma 2 (before tiles): 0b 70 → 68 (+3/−5), selfval
131. Predictions met (ma1 +0..+3, ma2 ≤ 0); dev gate (0b net ≥ +2) not met, so no dev run. The comprehension pools
of the expression search already cover most simple map/filter tasks; on 1-example tasks the extra element pairs
mostly produce chance fits (v[0], odd filters) that beat right tiles when tried first. Kept behind the flag, off.

## R-0159 · 2026-12-28 · agreement cap 3 → 6 / uncapped (di13) · refuted
| set | cap 3 | cap 6 | uncapped |
|---|---|---|---|
| 0b strong (paired) | 70 | 73 (+7/−4) | 73 (+9/−6) |
| selfval | 131 | 128 | 123 |
| dev MBPP+ (paired vs R-0144) | 68 | 65 (+0/−3) | 60 (+0/−8) |
| dev HE+ | 25 | 23 (−2) | 23 (−2) |
Runs: 0b 52376687307/52376700718, selfval 52376690939/52376704344, dev 52380221517/…24453/…26993/…29392.
Prediction (0b +2..+5 met; dev −2..+3) refuted on dev. **0b pointed the wrong way, selfval pointed the right way**
(on this rule). With R-0156 (0b also disagreed on di13 and mdl), 0b in its current form is not a usable screen for
choice rules; probable reasons: one visible example per task (different fit sets), mutation-made hidden tests that
follow quirks of the MBPP reference code, and ±3 noise. Kept for diagnostics (0a), not as an adoption screen until
it agrees with dev on known pairs. Cap stays 3.

## R-0160 · 2026-12-28 · M-C v0 spec-anchored one-site repair (--mc 1) · no effect
Runs 52382238068 (selfval), 52382241042 (MBPP), 52382244038 (HE). Fired on 0 MBPP dev tasks and 1 HE task
(HumanEval/37, a constant, answer unchanged); selfval 131 (=), MBPP+ 68 (=), HE+ 25 (=). Prediction "fires on
3–10%" refuted: an edit that the text names AND still fits the visible examples AND changes behaviour is rare;
wrong fits are wrong in ways the text does not name as a comparator or a number. Off.

## R-0161 · 2026-12-28 · APPS (778 human-worded dev tasks) as a screen · valid by the pre-registered rule
Runs 52406249148 (di13 default), …51899 (di11), …54380 (cap 99), …56649 (mdl); selfval check 52406260482 (131 =,
new per-task fork runner). Solved (3 visible cases, human-written hidden cases): **di13 176/778 = 22.6%**,
di11 170 (+3/−9), cap 99 173 (+3/−6), mdl 175 (+3/−4). Dev directions: cap 99 −10 (agree), mdl −2 (agree),
di11 +1 (disagree, within noise). Rule (sign matches on cap 99 and one other): met. APPS becomes the human-text
screen for choice and route changes (with selfval); 0b stays diagnostic only. Note: APPS loss counts per change
are small next to 778 tasks, so a gate of net ≥ +4 is used (≈ the run-to-run spread seen: 3 gains even for
changes that are worse overall).

## R-0162 · 2026-12-29 · store di14 = di13 + 2,138 APPS human tiles · not adopted
Runs 52411082711 (MBPP), 52411085271 (HE), 52411087886 (selfval), 52411090675 (APPS). Paired with the di13 run:
MBPP+ 68 → 68 (+1 Mbpp/89 / −1 Mbpp/777), HE+ 25 → 25 (=), selfval 131 → 133, APPS 176 → 174.
Prediction (MBPP 68–71, HE 25–26, selfval ±2) met at its low end; adoption rule (dev net ≥ +2) not met.
Human Codewars-style solutions do not cover what MBPP dev misses, and on APPS itself (held problems excluded) they
add chance fits as often as right ones. The coverage gap is not closed by more task-shaped tiles of this kind;
di14 stays available (selfval +2) but the default is unchanged.

## R-0163 · 2026-12-29 · split bank (A6 #8) · refuted
Runs 52414378362 (APPS, arm 1), 52414380858 (selfval, arm 1), 52414385500 (selfval, arm 2 control),
52414383188 (APPS, arm 2). Arm 1 (probe-split extra representative): APPS 176 → 175, selfval 131 → 131; control
selfval 131. Bar (APPS ≥ +4 and ≥ control + 2) not met; prediction 0..+3 held at its low end. The merged-away
sub-programs are not what the search lacks on these sets: expression search rarely runs (a tile fits first) and,
when it runs, the extra representatives do not lead to new right programs. Off.

## R-0164 · 2026-12-29 · A6 #10 gold-field test on Reasoning Gym · solving limits more than reading
Runs 52417468498 (arm R, reading v3), 52417471044 (arm G, generator fields stated in the question). Same items,
same search. All 60 hidden items pass: R 7/24 types, G 10/27; on the 23 shared types **R 7, G 8**.
G gains chain_sum, products (the evaluator tile is retrieved because the slot is NAMED "expression"; arm R had the
same input string '6 * 5' but template words that do not retrieve it) and prime_factorization (suspect: its stated
`factors` field nearly gives the answer); G loses count_primes and letter_counting (format of the gold fields:
an extra field, a word list instead of a string). Types only G covers: string_manipulation, group_anagrams.
Pre-registered rule (G ≤ R + 1 on shared types → solver/coverage first): met. Lesson kept: knowing what a slot IS
(its name/role) matters more than cutting it out exactly; a slot-role guess from the template words is a cheap
reader feature to try later.

## R-0166 · 2026-12-29 · agent 6 experiment A: switch only on a text-decided disagreement (m2rel.py) · refuted
Step 0: 28 APPS dev tasks are changeable (default wrong, right fit among chooser-visible fits; di13, 273 tasks with
fits); stop rule (< 4) not hit.
Training: 60,000 relations from teacher minimal pairs p1–p4 (orig vs one-site mutant on the exercise's own assert
inputs, first differing input; bwrap, 4 workers, ~40 min). Phrase × relation logistic table + relation bias.
Held-out pairs (10% of exercise files): text with bias dropped 0.640, relation bias alone 0.652; a smoothed count
model gives the same picture (text-only 0.639, prior 0.653, text+prior 0.645). Precision rises with margin (77% at
36% coverage) but never reaches the pre-registered 90%: τ = 22.5 covers 2% of held-out pairs.
APPS (pre-registered τ): 0 switches, net 0, shuffled control 0 → refuted (no effect).
Exploratory only (τ lowered, not adoptable): τ 3: net −7 (shuffled −4); τ 8: −4 (shuffled −1); τ 15: 0 (shuffled −1).
Real descriptions do no better than descriptions shuffled among same-output-type tasks.
Reading: the teacher pairs teach which relation a one-site BUG produces (the relation prior), and the phrase signal
learned there (64%) does not transfer to choosing between two different human-solution-like programs on APPS.
Not retried with tuned thresholds. Next: R-0167 (experiment B).

## R-0167 · 2026-12-29 · agent 6 experiment B: one typed operator hole (--tfill_ops 6, di13) · refuted
Runs 52428129981 (APPS), 52428131783 (selfval), control 52428133830 / 52428135919. Substitutions learned from the
teacher templates: 32 operators, 108 swaps (pairs seen in ≥ 2 frames across different exercise families).
APPS: ops 177/778, control 176, di13 baseline 176 (+1 / −0: apps/train3121, sum(set(a0))). Selfval: ops 132/400,
control 131, baseline 131.
Predictions (selfval 131–136, APPS 175–181) held. Gate (APPS net ≥ +4 and ≥ +2 over control) not met → refuted;
dev not run; flag stays off.
