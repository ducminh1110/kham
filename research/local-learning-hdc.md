# Research note: learning without end-to-end backprop, and HDC/VSA learning (2026-12-26)

Question: which non-backprop rules work at scale, and what could help KHẢM read loose task text (M2, R-0021..R-0029)?
"Opened" = full text or official code read.

## Sources

| Source | Opened? | Key idea | Reported numbers (scale) | Relevance to KHẢM |
|---|---|---|---|---|
| Hinton, Forward-Forward, https://arxiv.org/abs/2212.13345 | Yes (PDF text) | Per-layer goodness: high on positive, low on negative data | MNIST 1.36% error vs BP 1.4%; CIFAR-10 (2–3 layers) 41–46% vs BP 37–39%; "does not generalize quite as well" | Small scale; negatives ≈ failed candidates |
| Li, Teh, Pascanu, NoProp, https://arxiv.org/html/2503.24322v2 | Yes (HTML) | Blocks denoise a noisy label embedding; backprop only inside a block | ~1M params: CIFAR-10 80.5 vs BP 79.9; CIFAR-100 46.1 vs 47.8; memory ~0.5×; no text | R2; small classifiers only |
| μPC, https://arxiv.org/html/2505.13124v2 | Yes (HTML) | Predictive coding + Depth-μP | 128 layers, width 512; MNIST ~98%, Fashion ~89%; no LMs | Still MNIST scale |
| Sarkar et al., EGGROLL, https://arxiv.org/html/2511.16652v2 | Yes (HTML) | ES with rank-r perturbations AB^T/√r; workers exchange seeds + rewards | Population to 2^20. Int8 RNN (6×256) char LM 3.40 vs 3.58 bits/byte (fp32 transformer, SGD) at ~180× GPU-hours. RWKV-7 fine-tune: 1.5B Countdown 35% vs GRPO 23%; 14B AIME25 7→33% | Only gradient-free method at billion scale; int weights, fits runners; too costly to pretrain |
| Greedy local learning for LM pretraining, https://arxiv.org/html/2610.04867v1 | Yes (HTML) | K blocks, each with an auxiliary loss | 125M/400M: NLL gap K=2 +0.017..+0.046, K=4 +0.062..+0.132 nats; later blocks barely improve | Gap doubles K=2→4 |
| SOLO, https://arxiv.org/html/2609.35440 | Yes (HTML) | Local losses through a shared read-only copy of the final readout | 340M–2B, 15B tokens; 2B ppl BP 20.93, K=2 21.57 (+3.1%), K=4 22.21 (+6.1%); zero-shot within 0.5–0.9 | Best local LM result, but transformer + in-block backprop (R3); shared readout matters |
| Locality and redundancy, https://arxiv.org/abs/2612.09117 | Abstract | Several local schemes | Greedy ViT 37% vs 60% (ImageNet-100), saturates after 3–4 blocks | Local stacking does not deepen |
| SoftHebb, https://arxiv.org/abs/2209.11883 | Abstract | Soft-WTA Hebbian, no feedback | MNIST 99.4, CIFAR-10 80.3, ImageNet 27.3% | Best Hebbian result; vision only |
| Hernández-Cano et al., OnlineHD (DATE 2021), PDF + https://github.com/BIASLab-UCI/onlinehd | Yes (PDF text + code) | Prototypes updated by (1−cos), so known patterns are not re-added | Code: `m[y] += lr(1−cos_y)h; m[ŷ] −= lr(1−cos_ŷ)h` (cancel if ŷ=y). One pass +12.1% vs older HDC, 1.2% above iterative HDC; small sensor datasets | Local, mistake-driven; fits "write on surprise" |
| Laplace-HDC, https://arxiv.org/html/2404.10759v2 | Yes (HTML) | The encoder sets the similarity kernel | N≈10^4; MNIST vanilla 82.1, OnlineHD 93.3, Laplace 95.2 (DNN >99.5); classifier uses Adam, 3 epochs | Random word vectors give no paraphrase tolerance |
| Kent, Frady, Sommer, Olshausen, Resonator networks, https://arxiv.org/html/1906.11684v4 (+ 2007.03748) | Yes (HTML, first half) | Factor a bound vector into codebook entries, in superposition | Capacity ~quadratic in N, ~100× ALS/gradient; N=1500, F=3, 40 codes: always solved vs ~70% | Decodes unseen field combinations |
| Karunaratne et al., https://arxiv.org/abs/2207.06810 | Abstract | Frozen net + growing superposed HDC memory | +40 classes (5 shots) on 60, within 1.3–2.5% of software | "Add pieces" works for few-shot continual learning |
| Bricken et al., https://arxiv.org/abs/2303.11934 | Abstract (PDF unreadable) | SDM-derived MLP resists forgetting without replay | Not read | Supports SDM addressing; unverified |

## What the literature says

1. No backprop-free rule has trained a competitive LM. Local-loss LMs (SOLO, greedy-local) keep backprop inside
   blocks and lose ~3% perplexity at K=2, 6–11% at K=4. FF, predictive coding and Hebbian stop at MNIST/CIFAR.
2. ES is the exception at scale, but it costs about 180× backprop for pretraining. Its real strength is optimising a
   **non-differentiable reward** with integer weights and almost no communication between workers.
3. HDC learning works for **small discriminative decisions** (classes, slots): OnlineHD mistake-driven updates,
   and encoders that set the similarity kernel. It does not work as a language model, consistent with our X1/v0.2.
4. Consequence for KHẢM: do not try to learn English with a local rule. Learn the **small decision M2 actually
   faces**: which mined templates, ops and fields a docstring calls for. Keep the counting/symbol features, and add
   local, mistake-driven tiles on top.

## Three proposals

Shared data: the 44k licensed, decontaminated documented functions (DATA.md), 10% held out by file. Labels come from
the mined library (D-008): template ids (return and comprehension) plus head ops (calls, methods, comparisons) in the
body, about 5k symbols. Offline metric: **recall@20** of a held-out function's body symbols. This metric needs no
benchmark data.

### P1 · Conservative · R1 · Mistake-driven intent prototypes (OnlineHD, multi-label)
- **Build:** the input is x = an integer bundle (D=4096) of hashed bipolar vectors for docstring words, bigrams
  ρ(w1)⊗w2, name/param subwords, and roles ARG_i⊗type and RET⊗type (types from annotations or the prompt's examples).
  Each symbol c owns one prototype tile P_c (int32). For each function, compute s_c = cos(x, P_c). For c∈Y ranked
  below K=20: P_c += lr·(1−s_c)·x. For c∉Y in the top 20: P_c −= lr·(1−s_c)·x. Run one pass, then ≤5 retraining
  passes, and report both. A new mined symbol gets a new row, bootstrapped by summing the x of the functions that
  use it.
- **Use:** (a) replace PMI in `--rank prior` with Σ s_c over the expression's symbols; (b) **order the search
  queue** by s_c, so the 5 s budget reaches likely templates first. This targets the budget starvation in R-0025.
- **Why:** PMI counts co-occurrence. A mistake-driven update learns which words *discriminate* between symbols,
  which addresses the noisy associations seen in R-0020.
- **Cost:** about 20M MAC per function, so about 1 T MAC per pass. That is 10–30 s on 8 cores with BLAS. The model
  is 80 MB and inference takes about 1 ms per task.
- **Scaling:** linear in data; new symbols = new rows; updates touch only involved rows.
- **Control:** a sparse perceptron on the same features (a linear bundle is its random projection); keep the smaller
  if equal.
- **Refuted if:** held-out recall@20 is not at least 5 points above PMI, or dev HE+ + MBPP+ does not gain at least
  2 tasks over R-0029 (8.2% / 9.8%). Prediction: MBPP+ 11–13%, HE+ 9–11%.

### P2 · From literature · R1 · Grounded word codebook + SDM + resonator decoding of sketch fields
- **Encoder (Laplace-HDC lesson: the encoder sets the kernel):** each word gets
  g_w = sign(Σ_{f∋w} idf_w·T(f)), where T(f) is the bundle of f's code symbols, and then w = majority(r_w, g_w, g_w)
  with r_w a fixed random seed vector. Words used with the same code ("remove", "drop", "exclude") end up sharing bits,
  and rare words stay distinct. This is Random Indexing grounded in code (Kanerva/Sahlgren; cited from memory, not
  opened).
- **Target:** S(f) = SHAPE⊗shape ⊕ HEAD⊗op ⊕ PRED⊗predicate/aggregator, with field values from the anti-unified
  mined templates. F=3 and ≤100 values per field keep the space at ~10^6, near the resonator capacity measured at
  N≈1500–4096.
- **Memory:** a Kanerva SDM with 2^15 random hard addresses (D=4096, int8 counters, 128 MB). Write S to the 64
  nearest addresses of x, OnlineHD-style: only when the decode is wrong, weighted by (1−sim). Read: sum the counters,
  take the sign, and factor with a resonator (≤100 iterations) into the top 20 (shape, op, predicate) triples. Pass
  these as sketches to the existing hole-filling search and the verifier.
- **Why:** the triples are composed in the output space, so combinations never seen together in one docstring can
  be proposed. This addresses "no candidate" in 47/69 tasks (D-007). The grounded codebook targets paraphrase.
- **Cost:** about 1 ms per write (2^15 × 4096-bit XOR-popcount), so ~1 min for 44k functions. Decoding is under 10 ms.
- **Scaling:** capacity grows by adding hard locations, and old locations are untouched by new writes.
- **Refuted if:** on held-out functions whose docstring has a word never seen with their sketch, the grounded
  codebook gains less than 3 recall@20 points over random word vectors; or the resonator's top 20 does not beat
  nearest-neighbour retrieval of whole sketches (then compositionality adds nothing); or dev pass is not above P1.

### P3 · Bold · R1 (no gradient), compute-heavy · EGGROLL-style ES on the verifier's reward
- **Build:** start from P1 prototypes, quantised to int8. Training tasks are made from the corpus: docstring plus 3
  I/O pairs obtained by running the licensed function on mined inputs, with other I/O held back as hidden tests.
  Cache once, on the runners, each task's candidate pool and which candidates pass the hidden I/O. Fitness of a
  member = mean over 256 tasks of 1/(1 + rank of the first passing candidate) under the node budget. Perturbations
  are rank 1 (E = a·bᵀ, antithetic ±σ). Update: W += α/(Nσ)·Σ R_i E_i, then round and clip to int8.
- **Why:** this optimises the measured failure directly, i.e. spurious matches outranking correct ones
  (R-0025/R-0028). PMI and the perceptron cannot see this because it depends on what the search produces.
- **Cost:** a rank-1 member's score is x·Pᵀ + σ(x·a)b, so O(D + C) per task on top of a shared base. A population of
  4096 × 256 tasks ≈ 10^10 operations per generation, which is seconds. 500 generations take about 1 h on 4 cores.
  Pool caching (execution) is the real cost: one-time, parallel over 20 runners. Only seeds and rewards are exchanged.
- **Scaling:** linear in cached tasks. New rows join the perturbation between generations.
- **Ceiling:** the oracle rate (a passing candidate exists in the pool). Report it first: if it is ~12%, P3 can at
  most reach it.
- **Refuted if:** held-out task reward is not above the P1 initialisation after 500 generations (σ ∈ {0.5, 1, 2}
  int steps), or dev pass is not at least P1 + 2 tasks.

Order: P1 first (hours, gives the features and init), then P2 (attacks "no candidate"), then P3 (attacks ranking).
None needs end-to-end backprop or a GPU.
