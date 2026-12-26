# Research note: how far memory-based LMs go, and how they scale (2026-12-26)

Only what was actually opened is reported. Numbers are as stated in the source. R-levels as read from DESIGN/DECISIONS:
R0 = counts, hashes, HDC only; R1 = a few fitted scalars or tables (mixing weights, calibration), no neural model;
R2 = gradient-trained helper (≤ 50M params, ≤ 20% of train compute).

Correction to the brief: per R-0016/R-0017, KHẢM v0.3 (doc-only) beat the CPU-starved 60-min transformer in all four
domains (test code 1.246 vs 2.372 bpb). "Counts plateau and fail on unseen contexts" is still the expected limit, but
it has not been measured yet; proposals below say how.

## Sources

| Source | Opened | Key idea | Reported numbers | For KHẢM |
|---|---|---|---|---|
| kNN-LM, Khandelwal et al. 2020, https://arxiv.org/abs/1911.00172 (ar5iv full text) | Yes | Interpolate LM with kNN over (context vector → next token) for every training token. | WT-103 test ppl 18.65 → 16.12 (15.79 + cache); 103M keys, k=1024, λ=0.25. 100M-token LM + 3B datastore 13.73 beats LM trained on 3B (15.17); not saturated at 3B; optimal λ grows with datastore. Domain: 34.84 → 20.47 by swapping datastore. **n-gram interpolation gave only ~0.2 ppl**: the similarity function is what matters. Build 2 h on one CPU. | Memory scales without training if keys capture similarity. Our XOR keys do not. |
| Why kNN-LMs work, Xu et al. 2023, https://arxiv.org/abs/2301.02828 (ar5iv) | Yes | Ablate kNN-LM. | Base 21.75; kNN (attention-input key) 19.10; same key as the LM's own softmax 21.10 (no gain); overfit LM interpolated 21.73. Approximate search beat exact (~2.6% rel.). | Gain comes from a *second, different view* of the data, not from memorising. Approximate (LSH) search is not a handicap. |
| ∞-gram / Infini-gram, Liu et al. 2024, https://arxiv.org/abs/2401.17377 (HTML v4) | Yes | Suffix array, back off only when context count is 0. | 7 B/token index; ∞-gram prob 90–135 ms. Next-token agreement 47% (5-gram 29%), >75% when effective n ≥ 16. Interpolation ppl: GPT-2 117M 22.86 → 13.58 (−42%), Llama-2 70B −12%; with more reference data Llama-2 70B −19%. Random-forest λ beat fixed λ on time-shifted data (≤6% → 17–20%). Hurts open-ended generation. | Gain is largest for *small* neural models: small learned part + big exact memory is the efficient regime. λ should depend on match statistics (we already bin by match length). |
| RETRO, Borgeaud et al. 2022, https://arxiv.org/abs/2112.04426 (ar5iv) | Yes | Retrieve 64-token chunks by frozen-BERT similarity; cross-attention. | 7.5B ≈ GPT-3 on Pile, 25× fewer params; WT-103 test 22.96 → 18.97 (4B db) → 10.23 (C4 db); gain ≈ 10× params; holds at low overlap. | Database size is a scaling axis; leakage control matters. |
| Product-key memory, Lample et al. 2019, https://arxiv.org/abs/1907.05242 (ar5iv) | Yes | Keys = Cartesian product of two half-key sets; exact top-k over N keys at cost √N. | 12 layers + memory 15.62 ppl beats 24 layers 16.02; speed flat (≈36k words/s) from 16k to 1M slots while flat keys fall to 1.2k; usage 26% → 80% with query BatchNorm. | O(√N) lookup; watch slot-usage collapse in any growing vector memory. |
| Memory Layers at Scale, Berges et al. 2024, https://arxiv.org/abs/2412.09764 (HTML v2) | Yes | PKM shared by 3 layers, SiLU gate. | 1.3B base: TQA 32.6 → 62.1 with 64M slots (Llama-2 7B: 64.0). 8B + 16M slots beats dense 8B on NQ/TQA/MMLU, loses on MBPP (42.2 vs 44.2). | Memory buys facts, much less code/reasoning. |
| Engram (conditional memory), 2026, https://arxiv.org/abs/2601.07372 (HTML) | Yes | Hashed 2–3-gram embedding tables (multi-head, canonicalised tokens: −23% vocab), gated by the hidden state. | Engram-27B vs MoE-27B iso-FLOPs: val loss 1.768 → 1.634, MMLU 57.4 → 60.4, HumanEval 37.8 → 40.8. Best with 20–25% of sparse params in memory; loss log-linear in slots; 100B table in host RAM: −2 to −3% throughput. | Strongest current evidence that cheap n-gram lookup + small learned reader scales. Canonicalisation is a free R0 trick. |
| NgramRes, Li et al. 2022, https://arxiv.org/abs/2210.14431 (ar5iv) | Yes | Neural net learns residual: softmax(φ(h) + α·log Q_5gram). | WT-103 247M: 18.9 → 18.2. Domain adaptation by swapping the KenLM 5-gram only: avg 40.86 → 35.28 (per-domain fine-tune 34.44). | Continual learning by updating counts, not weights, recovers most of fine-tuning. |
| Context mixing: Mahoney, *Data Compression Explained*, https://mattmahoney.net/dc/dce.html; cmix https://www.byronknoll.com/cmix.html; NNCP https://bellard.org/nncp/ | Yes | Many cheap models (order-n, word, sparse/skip, indirect, match) mixed by p = squash(Σ wᵢ·stretch(pᵢ)), w += λ(y−p)·stretch(pᵢ), weight set chosen by a small context; SSE/APM refines. | Calgary bytes: CTW 997k, ppmd 805k, durilca (PPM) 666k, paq8l (CM) 596k; PAQ4→PAQ7 (→ logistic mixing) 672k → 612k. cmix v21: 2,077 models, enwik9 0.864 bpb, 173 h. NNCP (online transformer) enwik9 0.853 vs cmix v19 0.892. | Strength comes from *diversity of contexts* + *context-selected logistic mixing* + calibration, not from any single model. PPM is 10–35% worse than CM. At 1 GB the small online neural model overtakes CM. |

## What the evidence says
1. Exact memory keeps paying with more data (kNN-LM unsaturated at 3B; RETRO to 1.75T; Engram log-linear), but
   mainly with a **learned similarity or reader**; 5-gram interpolation gave kNN-LM's base only 0.2 ppl.
2. Pure count systems top out at PPM/CM level. CM's edge over PPM is many context *axes* and good mixing.
3. Memory helps facts most, code/reasoning least.

## Three proposals

### P1 (conservative, R1): token-level context mixing
**Build.** (a) New count tiles, same KN/hash code: skip contexts (t−2,t−3), (t−1,t−3), (t−2,t−4); canonical
contexts (lowercase/NFKC/strip leading space, Engram map) for orders 2–4; word-level contexts (last 1–2 whole
words); an indirect tile: order-3 context → the last 2 tokens seen after it (h), then counts over (h, t−1) → next.
(b) Replace the linear EM mixture with a log-linear mixture p(y) ∝ exp(Σᵢ w_{s,i}·log pᵢ(y)), weight set s chosen
by (∞-match-length bin × highest KN order hit × cache hit) ≈ 128 sets × ~14 experts, online update
w += η(log pᵢ(y) − E_p[log pᵢ]). Normalise over the union of observed continuations (top orders, caches) plus one
back-off bucket. (c) APM: table indexed by (bin, quantised p_top1, 33 levels), interpolated, rate 1/64.
**Effect.** KN backs off only by dropping the oldest token; the new tiles back off along other axes, so an unseen
context still hits a seen one. In PAQ history logistic context-selected mixing was a large step.
Expect −0.03 to −0.08 bpb doc-only, largest on vi_news/en_wiki.
**CPU.** Each tile ≈ a KN3/KN4 build (~1 min, 8 cores); fixed-size hashed tables (2²⁴ × 8 B) to fit 5.5 GB RAM.
Mixing ≈ 10⁴ ops/token.
**Scaling.** Tiles grow sublinearly with data and merge by adding counts; weights are fixed-size. Gains from
skip/canonical tiles should *shrink* as data grows (more long matches): report the trend at 25/50/100% of data.
**Refuted if** doc-only dev gain < 0.02 bpb on 2 folds, or the gain on positions with ∞-match ≤ 2 is no larger
than on matched positions.

### P2 (from literature, R0): kNN-LM with count-derived similarity
**Build.** Token vectors without gradients: random indexing (each token a sparse ±1 seed, 4096-dim; vector = sum of
seeds of neighbours in a ±4 window, PPMI-weighted), then SimHash to 256 bits. Context key = majority bundle of
permute^k(vec(t−k)), k = 1..8, decay 0.7. Store (key, next token) for training positions where KN5 entropy > 3 bits
(≈ 25%). Search: multi-index hashing (8 × 32-bit chunks, Hamming ≤ 40) or knn_gpu.py. p_knn(y) ∝ Σ exp(−d/T);
interpolate with λ per match-length bin (λ = 0 when ∞-match ≥ 8). Same vectors also give k-means ids
(256/2048 clusters) for a cheap class-n-gram tile → exact next token.
**Effect.** M0 HDC keys (XOR of token identities) give no similarity between different tokens, a likely cause of
"no gain on prose"; distributional vectors make "ăn cơm lúc" close to "ăn phở lúc". kNN-LM gains are on rare contexts. Expect −0.02 to −0.06 bpb, concentrated in
match ≤ 2 bins; caveat: kNN-LM's similarity came from a trained LM, ours is much weaker.
**CPU.** Vectors: one co-occurrence pass (minutes). Datastore 34 B/position → ≈ 270 MB at 25% of 31.8M. Query
≈ 0.1–1 ms on CPU with MIH.
**Scaling.** Datastore linear in data, append-only, no retraining; kNN-LM saw larger optimal λ with larger stores.
**Refuted if** gain at match ≤ 2 < 0.02 nats over P1, or the class-n-gram tile alone gets ≥ 80% of the kNN gain
(then drop the datastore).

### P3 (bold, R2): count-sketch memory + small residual reader (Engram-style, memory not trained)
**Build.** For each looked-up tile c (KN orders 1–5, canonical and skip tiles, ∞-gram longest match), a value vector
v_c = R·count_c / (n_c + 1), R a fixed random ±1 matrix (256 × V); computed on the fly from the top-32
continuations, never stored. Reader: 2-layer minGRU, d = 512 (≈ 12M params incl. embeddings), input = token
embedding ⊕ gated v_c per tile (Engram gate σ(norm(h)·norm(Wv_c))) ⊕ match stats. Output, NgramRes form:
logits = Wh + α·log p_P1. Train ≤ 20% of compute on CPU runners.
**Effect.** The reader learns similarity over *continuation distributions*, which is the learned view kNN-LM says
counts lack; memorisation stays in counts, so the net stays tiny (∞-gram: the small-model regime gains most).
Continual learning: new counts change v_c instantly, reader frozen (NgramRes recovered most of fine-tuning by
swapping the n-gram). Expect −0.10 to −0.25 bpb over P1.
**CPU.** ≈ 12M-param GRU at ~6M tokens/h measured → ≈ 1 h for one pass over a 6M-token subset; lookups are
existing count queries.
**Scaling.** Memory grows with data at zero training cost; reader fixed. Engram's log-linear slot curve is the
target shape: plot bpb vs data at fixed reader.
**Refuted if** (a) reader + sketches beats reader + plain interpolation with p_P1 by < 0.05 bpb (memory not used),
or (b) adding a held-out domain's counts with the reader frozen recovers < 50% of the gain from retraining the
reader on it, or (c) its share of compute exceeds 20%.
