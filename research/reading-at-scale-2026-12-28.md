# Reading at scale without a transformer: what is practical for KHẢM (2026-12-28)

Question. How can a non-transformer system, trained from scratch with no one else's weights, (a) learn from very
large text corpora cheaply and (b) read a short task description ("return the names whose mtime is strictly less
than cutoff, preserving order") well enough to know which operations the solution needs?

Where KHẢM stands (from RESULTS.md, STATE.md, DECISIONS.md):
- R-0131: our minGRU language model (s6/s7: 30M on T4, then 166M on MI300X, about 0.5B tokens) used as a reader
  (log P(body | def + description)) picks the right fit on 36–38 of 135 MBPP dev tasks. The current pipeline picks
  63, and the oracle reaches 80.
- R-0121 and R-0132: counting word↔code-piece relations (PMI) is noise for choosing among fits.
- R-0106: a bag-level dual encoder learns the relation (53.5% top-1 of 1,000 on held-out teacher pairs) but cannot
  separate fits that share almost all tokens ("any duplicate" vs "adjacent duplicate").
- R-0132: 87% of what KHẢM builds from 3 examples is a chance fit.
- D-021 and D-022 allow learned representations and GPU, and allow studying transformers but not using them in the
  core. D-017 allows data-only distillation from an MIT-licensed teacher. D-023 closed learned tile choice for M2.

Rule for this note: every claim comes from a URL opened today and is cited inline. Anything from memory is marked
**[memory]**. Derived numbers (my arithmetic) are marked **[derived]**.

---

## 1. Count-based scaling: infini-gram and ∞-gram

| Fact | Number | Source |
|---|---|---|
| Suffix-array index size | 7 bytes per token: 5-byte pointer plus 2-byte token id, 3.5× the token array | https://arxiv.org/html/2401.17377v4 |
| Scale indexed | 5T tokens in total (Dolma 3T, RedPajama 1.4T, Pile 380B, C4 200B) | same |
| Build cost | RedPajama 1.4T took about 48 h on one node with 128 CPUs and 1 TiB RAM, using 10 TB of disk | same |
| Query latency (8-core node, SSD) | count 7–20 ms; ∞-gram probability 135 ms; full ∞-gram next-token distribution 180 ms | same |
| Next-token agreement with human text | ∞-gram 47% overall (5-gram 29%); above 75% when the effective n is 16 or more; median effective n is 7 | same |
| Limit stated by the authors | Interpolation "might not be helpful, and even harmful, to open-ended text generation". ∞-gram can predict "totally irrelevant tokens", and is "not ready to replace neural LMs" | same |
| FM-index version (infini-gram mini) | index is 0.44× the corpus bytes (about 7% of a suffix array); 83 TB of text gives a 36.9 TB index; 99 node-days at 128 vCPU and 2 TiB RAM | https://arxiv.org/html/2506.12229v5 |
| Build RAM (mini) | 23.7 GB peak to index one 8.7 GB file; queries memory-map from disk using about 30 MB of RAM | same |
| Query latency (mini, from disk) | count of a query of 10 or fewer tokens takes under 0.4 s; retrieving 100 bytes takes under 2 s | same |
| Public API | indexes up to 4.6T tokens (OLMo-2 mix, DCLM 4.3T, Dolma 2.6T, RedPajama 1.4T, Pile 383B); query types count, prob, ntd, infgram_prob, find, find_cnf; Llama-2 tokenizer; no rate limit documented | https://infini-gram.readthedocs.io/en/latest/api.html |

What this means for KHẢM:
- **Learning from trillions of tokens cheaply** is real for counting. "Training" is sorting, and querying needs
  almost no RAM. The public API puts 4.6T tokens of counts behind an HTTP call at no cost.
- **Locally**, the 58 GB free on /mnt/data holds a suffix array of about 8B tokens at most **[derived]**: 58e9 / 7.
  With 5–6 GB of free RAM, the build must be sharded into pieces under ~1–2 GB of text, going by the 23.7 GB peak
  for 8.7 GB in the mini paper **[derived]**. The licensed code already on disk (github-code-clean subset, ~450M
  tokens) would need about 3.2 GB of index, which is easy **[derived]**.
- **For comprehension, counts do not help.** ∞-gram is an exact-match model. A description KHẢM has never seen has
  effective n of about 2–7, where agreement is low. It cannot bind "strictly" to `<` or "preserving order" to "no
  sort" unless that exact phrase sits next to that exact code somewhere. That is the PMI route R-0121 and R-0132
  already refuted, only with longer n-grams. The kNN-LM / RETRO / Engram evidence in research/memory-lm-scaling.md
  says the same thing: big memories pay off only with a learned similarity or reader on top.
- **Rule question for the owner.** The public indexes are built over web corpora (Dolma, DCLM, …) with the Llama-2
  tokenizer. Counts are not weights, but the licence status of using counts from those corpora under KHẢM's
  "licensed data only" rule is not settled. Do not use them without a DECISIONS entry.

## 2. Non-attention sequence models at scale

Smallest sizes known to reach "basic comprehension". Proxies used: LAMBADA (predict the last word, which needs the
paragraph), ARC-Easy, and HellaSwag. Zero-shot, from the papers' own tables.

| Model | Params | Training tokens | LAMBADA acc | HellaSwag | ARC-E | Source |
|---|---|---|---|---|---|---|
| Mamba | 130M | 300B (Pile) | 44.3 | 35.3 | 48.0 | https://arxiv.org/html/2312.00752 |
| Pythia (transformer, same data) | 160M | 300B | 33.0 | 30.2 | 43.2 | same |
| Mamba | 370M | 300B | 55.6 | 46.5 | 55.1 | same |
| Mamba | 1.4B | 300B | 64.9 | 59.1 | 65.5 | same |
| RWKV (v4) | 1.5B | 300B | 56.4 | 52.5 | 60.5 | same |
| RWKV-7 | 0.1B | 1.6T | 48.1 | 42.1 | 59.3 | https://arxiv.org/html/2503.14456v2 |
| RWKV-7 | 0.4B | 3.1T | 58.6 | 56.8 | 68.7 | same |
| SmolLM2 (transformer) | 135M | 2.0T | 42.9 | 43.1 | 64.4 | same |
| xLSTM | 7B | 2.3T (DCLM), 128 H100 | – | 71.4 | ARC-C 57.4, MMLU 57.8 | https://arxiv.org/html/2503.13427v1 |

Other facts:
- **minGRU / minLSTM**: 175× (minGRU) and 235× (minLSTM) faster per step than plain GRU/LSTM at length 512. The
  only language-modelling test is character-level Shakespeare (1.0M training tokens, 3 layers). Test loss: minGRU
  1.548, Transformer 1.547, Mamba 1.575. The authors say hardware limits "impacted our ability to perform
  large-scale experiments". **There is no published evidence of minGRU at LM scale.**
  https://arxiv.org/html/2410.01201
- **Hyena**: "Transformer quality with a 20% reduction in training compute required at sequence length 2K"
  (abstract only). https://arxiv.org/abs/2302.10866
- **RetNet**: "favorable scaling results", with O(1) recurrent inference (abstract only).
  https://arxiv.org/abs/2307.08621 **[memory]**: the paper claims RetNet beats Transformers only above about 2B
  parameters.
- **Recall is the known weakness.**
  - Zoology (abstract): gated-convolution models trail attention by up to 2.1 perplexity on the Pile, and "82% of
    the gap is explained by each model's ability to recall information" from context. "A 70M parameter attention
    model outperforms a 1.4 billion parameter gated-convolution model on associative recall."
    https://arxiv.org/abs/2312.04927
  - Repeat After Me (abstract): transformers "dramatically outperform state space models at copying and retrieving
    information from context", because SSMs have a fixed-size state. https://arxiv.org/abs/2402.01032
- **Small-data recurrent models.** In BabyLM 2024, an RNN (HGRN, a gated recurrent model) was among the top
  backbones, and RNN performance was "roughly equivalent to that of many Transformers". Backbone type had no
  significant effect; training FLOPs did (β = 2.7, p < 0.01). https://arxiv.org/html/2412.05149v1

Reading for KHAM:
- The smallest non-attention models that clear "basic comprehension" proxies are ~100–130M parameters trained on
  300B–1.6T tokens.
- Compute for that, using C ≈ 6·N·D **[memory: Kaplan/Chinchilla rule of thumb]**:
  - Mamba-130M on 300B tokens: about 2.3e20 FLOPs **[derived]**.
  - RWKV-7 0.1B on 1.6T tokens: about 1e21 FLOPs **[derived]**.
- KHẢM's own MI300X throughput is ~7.5M tokens/min at 166M params (RESULTS.md R-0089). That is ~1.25e14 FLOP/s
  effective, ~10% of the 1,307 TFLOPS dense BF16 peak (https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300.html).
  One 29-minute session yields about 1.5e17 FLOPs **[derived]**.
- So Mamba-130M-level pretraining needs **about 1,500 MI300X sessions** **[derived]**. Our R-0131 model (~5e17
  FLOPs) sits about 500× below that line. Its failure matches the literature and is not a minGRU-specific bug.
- Data volume is also out of reach: 300B tokens is over 1 TB of text, against an 80 GB disk.
- KHẢM's descriptions are short (20–80 tokens), so the long-context recall weakness of recurrent models matters
  little here. Binding ("which field is compared with which argument") is recall-like, though. A bidirectional pass
  over a short input, or explicit structural features, is cheaper than hoping a small state learns it.

## 3. Data efficiency: synthetic curricula, textbook data, BabyLM, teacher-written data

| Work | What was trained | Data | Result | Source |
|---|---|---|---|---|
| TinyStories | GPT-style 1M–80M params (1-layer 21M, 2–4-layer 33M) | 2.14M synthetic stories (HF card), ~1,500-word child vocabulary, written by GPT-3.5/4 | Models "below 10 million parameters" write fluent stories. Consistency emerges as hidden size goes from 64 to 128. Two layers give "a certain extent of instruction-following", one layer struggles. Depth matters for context tracking, width for facts. All trained on one V100 in ≤ 30 h | https://ar5iv.labs.arxiv.org/html/2305.07759 ; https://huggingface.co/datasets/roneneldan/TinyStories |
| phi-1 | 1.3B (and 350M phi-1-small) | <7B tokens: ~6B filtered web code (GPT-4 labelled ~100k samples, then a classifier) + <1B GPT-3.5 textbooks; ~180M-token exercises for fine-tuning; ~8 passes (~51B tokens seen), 770 GPU-hours | HumanEval: phi-1-base 29%, phi-1 50.6% (MBPP 55.5%), phi-1-small 45%. Filtering alone: 350M model 17.68% vs 12.19% on unfiltered data | https://ar5iv.labs.arxiv.org/html/2306.11644 |
| TinyGSM | 125M–1.3B | 12.3M GPT-3.5 math problems with Python solutions, ~1.8B tokens | GSM8K: 125M **from random init 53.1%** (63.3% from a pretrained checkpoint). 1.3B with a 1.3B verifier: 81.5%. "the verifier size seems to play a bigger role than the generation model size": a 125M generator with a 1.3B verifier reaches 76.1 | https://arxiv.org/html/2312.09241 |
| BabyLM 2024 | 10M / 100M words | developmentally plausible corpus | Winner GPT-BERT, text average 70.4 (10M words; BLiMP 81.2, GLUE 76.5, EWoK 54.6) and 75.7 (100M). Curriculum learning did not help on average (β = −3.6). Winners used many epochs | https://arxiv.org/html/2412.05149v1 |
| BabyLM 2025 | ≤100M word exposures (strict-small), ≤1B (strict), epochs counted | same, plus an interaction track | Best strict-small NLP score 58.3 (AMLM-Hard-Decay, adaptive masking), baselines 49.1–57.3. The interaction-track winner (BLM) used a Llama teacher that scored student completions, with the scores fed back by RL. "effective interactive approaches could be deployed using open-source teacher models". FLOPs vs score: weak relation | https://aclanthology.org/2025.babylm-main.28.pdf |
| Distilling BERT into a BiLSTM | 1-layer BiLSTM, 0.96M params (word2vec init, not BERT weights) | task data + teacher-labelled augmentations (masking, POS swap, n-gram sampling; 10–20× per example) | SST-2 86.7 → 90.7, MNLI 68.7 → 73.0, QQP accuracy 86.2 → 88.1. Beats ELMo on SST-2 and QQP with ~98× fewer params | https://ar5iv.labs.arxiv.org/html/1903.12136 |
| Data-constrained scaling | up to 9B params / 900B tokens | repeated data | "up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data"; beyond that, the value of compute "eventually decays to zero" | https://arxiv.org/abs/2305.16264 |

Reading for KHẢM:
1. Small models gain reading skill in a **narrow domain** when the data is narrow, clean and written for the task:
   TinyStories (child vocabulary), phi-1 (textbook code), TinyGSM (grade-school maths). The most relevant number is
   TinyGSM: a **125M model from random init reaches 53% on GSM8K** after training only on ~1.8B tokens of
   teacher-written problems with solutions. That is task-reading in English, learned from teacher data, with no
   general pretraining.
2. TinyGSM's verifier result points the same way as KHẢM's design: a **discriminative judge** buys more than a
   bigger generator.
3. The distilled-BiLSTM result shows that a ~1M-param recurrent model, trained on teacher-labelled *perturbed*
   inputs, closes much of the gap to a model ~100× larger on sentence-level tasks. Caveat: it used word2vec
   vectors trained by Google. KHẢM would have to train its own embeddings.
4. **Licence constraint.** TinyStories, phi-1's synthetic data and TinyGSM were generated by GPT-3.5/4, so under
   D-017 their *datasets* are excluded. Only their *recipes* can be reused, with the MIT DeepSeek teacher.
5. KHẢM's teacher pace limits size. Measured ~40 verified exercises/min on AMD Token Lab (RESULTS.md, before
   R-0089) gives ~55k/day, so ~0.4M in a week. TinyGSM's 12.3M problems are out of reach. A ~0.3–1M-example narrow
   corpus is reachable only if description-only calls (no code, no sandbox) run several times faster. That has not
   been measured.

## 4. Task-specific readers instead of general LMs

| Work | Setup | Result | Source |
|---|---|---|---|
| CodeSearchNet | contrastive (docstring, function) dual encoders, 2.33M documented functions (503,502 Python), embedding 128, in-batch negatives | Python MRR: NBoW 0.58, 1D-CNN 0.57, biRNN 0.32, SelfAtt 0.69. On expert relevance (NDCG): **NBoW is best** (0.574 within, 0.340 all); biRNN worst (0.145) | https://ar5iv.labs.arxiv.org/html/1909.09436 |
| Cambronero et al. 2019 | unsupervised NCS vs supervised UNIF (bag of embeddings, attention-weighted code tokens) vs CODEnn/SCS (sequence nets) | UNIF ≥ CODEnn ≥ SCS. "simple networks for supervision can be more effective" than sequence networks. Training on query-like pairs (StackOverflow titles) instead of docstrings: Android top-1 25 → 104 of 287 | https://ar5iv.labs.arxiv.org/html/1905.03813 |
| DeepCoder | feed-forward net predicts, from 5 IO examples, which of 34 DSL functions appear; predictions order the search | Length-5 programs, 20% solved: DFS 163 s → 24 s (6.8×); sort-and-add 8,181 s → 9 s (907×) | https://ar5iv.labs.arxiv.org/html/1611.01989 |
| LAPS | IBM Model 4 word↔primitive alignment + trigram model of descriptions + a **bidirectional GRU (64 units, random-init embeddings)** that outputs bigram weights over primitives to guide search; 200–1,000 training tasks | % held-out solved, DreamCoder without language → LAPS: strings 33.4 → 54.6, graphics 49.55 → 98.19 (best), scenes 67.8 → 95.6. **Human-written language is much harder**: graphics with human train and test 58.55 vs 98.19 with synthetic language | https://ar5iv.labs.arxiv.org/html/2106.11053 ; Table 1 read from https://arxiv.org/pdf/2106.11053 |
| SketchAdapt | LSTM (128) reads an AlgoLisp description and predicts a sketch; enumeration fills the holes; 2k–8k training programs in the data-efficiency runs | AlgoLisp test 90.0% (filtered 95.8%) vs synthesizer alone 7.3% and IO only 8.3%. With small training sets it "significantly outperforms" the generator-only RNN | https://ar5iv.labs.arxiv.org/html/1902.06349 |
| AlgoLisp | semi-synthetic descriptions + tests + programs; search guided by a Seq2Tree model | beats seq2seq with attention (abstract only) | https://arxiv.org/abs/1802.04335 |
| TRANX | BiLSTM encoder + grammar-constrained LSTM decoder | Django (18,805 lines) 73.7% exact match; GEO 87.7; ATIS 86.2 | https://ar5iv.labs.arxiv.org/html/1810.02720 |
| Contrast sets | small manual edits to test inputs that change the gold label | models score "significantly lower", with drops of up to 25% across 10 datasets | https://arxiv.org/abs/2004.02709 |

Reading for KHẢM:
1. **Operation prediction from the spec is the proven non-transformer route** (DeepCoder, LAPS, SketchAdapt). A small
   recurrent or feed-forward reader does not generate code. It predicts *which primitives or sketch* the solution
   needs, and search does the rest. The gains are large: 7–900× search speedup, and 33 → 55% and 50 → 98% solved.
   They are large only when the language is narrow; with human-written text LAPS fell from 98 to 59. KHẢM's dev
   prompts are human-written: expect the low end.
2. **Bag-level encoders are strong for retrieval but blind to minimal differences.** CodeSearchNet and Cambronero
   say NBoW is hard to beat for *finding* the right code. KHẢM's R-0106 encoder matches that (53.5% top-1 of 1,000).
   But choice among fits is a *contrast-set* problem: right and wrong fits differ by one token (`<` vs `<=`,
   `sorted` or not, adjacent vs any). Models never trained on minimal pairs fail there, and contrast sets measure
   exactly this failure. **None of KHẢM's learned readers so far saw minimal-pair negatives built on purpose.** The
   hard negatives in R-0110 were 126 tasks: too few, and not minimal.
3. **Distinguishing inputs.** **[memory]** Oracle-guided synthesis (Jha et al., ICSE 2010) resolves ambiguity by
   finding an input on which candidate programs disagree and asking an oracle for the output. KHẢM can find such
   inputs by itself: it already mutates inputs and runs candidates in the sandbox. What is missing is a reader that
   answers a *concrete* question ("cutoff = 5, item mtime = 5: is its name in the output?") instead of scoring a
   whole program. That is a far easier reading problem, it is grounded in behaviour, and the labels can be made
   with no teacher calls.

## 5. Compute: what the needed level costs, and what one week buys

Hardware as measured or stated:

| Resource | Throughput | Basis |
|---|---|---|
| Local CPU, 8× Neoverse-N1, 15 GB (≈5–6 GB free), 58 GB free disk | ~97 GFLOPS fp32 on a 2048² matmul (36 GFLOPS at 1024²); realistic training ~30–50 GFLOPS | measured today with torch 2.16 (shared box) |
| GitHub ARM runners (20 × 4 vCPU, 16 GB, 6 h) | unmeasured; assume ~40–60 GFLOPS each **[assumption]** | user brief; R-0034: weight-averaged data-parallel training failed, so use runners for parallel *jobs*, not one shared model |
| MI300X, 29-min sessions | ~7.5M tokens/min at 166M params ≈ 1.25e14 FLOP/s effective; ~1.5e17 FLOPs per session | RESULTS.md R-0089; peak 1,307.4 TFLOPS BF16 dense, https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300.html |
| Teacher (DeepSeek-V4.1-Flash, AMD Token Lab) | ~40 verified exercises/min (~55k/day) | RESULTS.md, line before R-0089 |

Cost of each route **[derived]**:

| Route | Compute | On our hardware | Verdict |
|---|---|---|---|
| General non-attention LM to Mamba-130M level (300B tokens) | ~2.3e20 FLOPs, >1 TB of text | ~1,500 MI300X sessions; ~75 years on the local CPU | **out of reach** |
| Same at RWKV-7 0.1B level (1.6T tokens) | ~1e21 | ~6,700 sessions | out of reach |
| Chinchilla-style 30M model (~0.6B tokens; what R-0131 roughly was) | ~1e17 | 1 session | done; refuted as a reader |
| Local ∞-gram index over all licensed code and docstrings on disk (~0.5B tokens) | sort-bound; hours on CPU | ~3.5 GB index | cheap, but cannot read (section 1) |
| Narrow TinySpec corpus (0.3M teacher descriptions × ~120 tokens ≈ 36M tokens), 30M minGRU, 10 epochs | ~6.5e16 | under 1 MI300X session; ~2–3 weeks on CPU | feasible on GPU; the teacher is the bottleneck (~1 week) |
| Minimal-pair reader, ~5M params, 0.5M examples × 80 tokens × 10 epochs | ~1.2e16 | minutes on MI300X; ~3–5 days on CPU; a hashed n-gram + MLP version in < 1 h on CPU | feasible this week |
| Operation predictor (multi-label) on ~100k existing verified pairs | ~1e15 or less | < 1 h on CPU | feasible today |
| Mutant generation and behaviour labelling (sandbox) | ~0.5–1M executions | hours on 8 cores; split over runners if needed | feasible today |

What one week can buy, honestly: **not** a general reader of English. It can buy a **narrow reader** trained on
data built for the exact distinctions that decide KHẢM's choices, made mostly from KHẢM's own verified corpus and
sandbox, plus a few hundred thousand teacher calls. The open risk, shown five times (R-0083, R-0117, R-0121, R-0124,
R-0126), is the shift from self-made wording to benchmark wording. Every experiment below therefore has a
falsifier on the offline MBPP dev dumps used in R-0131 (135 tasks; pipeline 63 right, oracle 80) before any dev run.

---

## 6. Ranked experiments for KHẢM

### Rank 1 · KHẢM-R3: minimal-pair behaviour reader (contrast-set training, distinguishing inputs)
- **What to build.**
  1. For every verified teacher exercise and description-carrying tile (~51k exercises from R-0121 plus di11 tiles),
     make AST mutants that stay plausible: `<`↔`<=`, `>`↔`>=`, drop or add `sorted`/`reversed`/`set`, first↔last,
     `any`↔`all`, keep↔drop in filters, inclusive↔exclusive range ends, return the item vs its field.
  2. Run the original and each mutant on KHẢM's input mutator. Keep mutants that disagree on some input. That input
     is a *distinguishing input*.
  3. Each training item: (description, distinguishing input, output A, output B). The label is which output the
     description implies, known from the original program, so **no teacher call is needed for labels**.
  4. To stop the model learning "the more natural program is right", spend ~50k teacher calls on **descriptions of
     the mutants**. A mutant then becomes the positive for its own description, giving pairs like "strictly less" /
     "at most". Ask for several generic styles (one-line imperative, docstring, short spec), chosen without looking
     at dev prompts.
  5. Model: no attention, from scratch. Own subword vocabulary; bidirectional minGRU (2 layers, d=256, ~3–5M params)
     over the description, plus small encoders for the input/output values; a bilinear scorer. Baseline: the same
     with hashed word/bigram/trigram bags (enc1-style), to see whether order-sensitive reading is needed.
- **Data.** Own corpora: ~0.3–0.5M behaviour pairs, plus ~50k teacher descriptions of mutants (~1 day at the
  measured teacher rate).
- **Compute.** Mutation and execution: a few CPU-hours locally (or split over runners). Training: one MI300X session,
  or the bag version in < 1 h on CPU. Evaluation: offline on the existing fit dumps, CPU-minutes.
- **Falsifiable prediction (pre-register).**
  1. On a held-out minimal-pair set built from **selfval** tasks: pairwise accuracy of the minGRU reader ≥ 75%, and
     ≥ 10 points above the bag baseline and above the R-0131 LM reader.
  2. In use: when the top fits disagree on a distinguishing input, choose by the reader only if its confidence
     clears a threshold set on selfval. On the R-0131 offline MBPP dev dumps this gives ≥ 66 right (pipeline 63,
     oracle 80), and selfval ≥ 130 (127 now).
  3. Refuted if accuracy < 65% on held-out pairs, or ≤ 63 on the MBPP dumps.
  My prior on (2) is ~30%, because of the self-made → benchmark shift.
- **How it plugs in.**
  - It replaces "choose among fits" with "ask one concrete question where fits disagree". This keeps D-023's spirit:
    it changes picks only where candidates conflict, behind a confidence gate.
  - It also serves synthesis: a synthesized program that contradicts the reader's answer on a distinguishing input
    is rejected. That attacks R-0132's 87% chance fits directly.

### Rank 2 · KHẢM-G1: operation/sketch predictor to guide synthesis (DeepCoder / LAPS style)
- **What to build.**
  1. Multi-label targets extracted by AST from every verified (description, code) pair; no teacher calls. Examples:
     comparison kind and strictness, filter / map / reduce / sort / reverse / dedupe, keeps order, returns a field vs
     the item, early exit, string methods used, output type.
  2. Reader: bidirectional minGRU over the description, compared with a hashed n-gram MLP. Optionally add
     LAPS-style IBM-model alignment counts as extra features (R0-compatible counting).
  3. Use the predicted probabilities to order the operators and templates in m2fold / m2tfill, as DeepCoder's
     sort-and-add does, and to drop fits whose operations contradict high-confidence predictions.
- **Data.** ~100k existing verified pairs; optional teacher paraphrases (×3) for robustness.
- **Compute.** < 1 h CPU for the bag version; one MI300X session (or a ~1–2-day CPU run) for the minGRU version.
- **Falsifiable prediction.**
  - On the R-0132 synthesis benchmark, restricted to the 217 meaningful tasks (plain order 24 correct):
    op-guided ordering and filtering gives ≥ 30 correct, and fit precision ≥ 20% (from ~12.6%).
  - Refuted if ≤ 26 correct, or if precision does not rise.
  - Then dev: no loss on HE+/MBPP+ and ≥ +1 self-built pass.
- **How it plugs in.** Synthesis guidance: m2fold, m2tfill, template choice. Tile choice is touched only through the
  contradiction filter. Expected gain is modest, since LAPS dropped from 98% to 59% with human text, but it is
  cheap and reuses existing data.

### Rank 3 · KHẢM-T1: "TinySpec" narrow corpus + small minGRU reader pretraining
- **What to build.** A TinyStories/TinyGSM-style corpus written by the MIT teacher: 0.3M short task specs in a
  controlled vocabulary of data operations (filter by field, compare strictly or not, keep order, group, count,
  first/last, …), each with a program, run in the sandbox. Pretrain a 20–30M bidirectional minGRU on it (both
  directions of description↔code), then put the R3 and G1 heads on top.
- **Data.** ~36M tokens of new teacher data, plus existing verified pairs. Teacher time ~1 week at the measured
  rate. **This is the bottleneck.**
- **Compute.** < 1 MI300X session per 10 epochs (~6.5e16 FLOPs).
- **Falsifiable prediction.** R3's held-out minimal-pair accuracy rises by ≥ 5 points over R3 trained from scratch,
  and the R-0131 protocol (lm_only) rises from 36 to ≥ 50 of 135. Refuted otherwise. Run only if R3 shows the
  reading signal is real but data-limited (accuracy rising with data size).
- **How it plugs in.** A better encoder for R3 and G1, not a generator. D-020's pause on free-text generation stays.

### Rank 4 · KHẢM-C1: local ∞-gram index as a retrieval and feature source (cheap diagnostic)
- **What to build.** A suffix array (infini-gram style) over all licensed text on disk: docstrings, teacher
  descriptions, licensed code. ~0.5B tokens, ~3.5 GB. Use it for (a) retrieval of solved exercises whose
  descriptions share the longest n-grams with the task, and (b) ∞-gram features (counts of description phrases
  next to operation tokens) fed to the G1 predictor.
- **Compute.** Hours on CPU; well inside disk and RAM limits if sharded.
- **Falsifiable prediction.** G1 with ∞-gram features gains ≤ 1 point over G1 without them (I expect this null,
  since R-0121 and R-0132 already refuted PMI). Longest-n-gram retrieval adds ≥ 1 selfval task that IDF word
  retrieval misses; refuted if 0.
- **How it plugs in.** Retrieval only (tile candidates). Do **not** use the public 4.6T indexes without an owner
  decision on data licence (section 1).

### Out of reach, stated plainly
- Training any non-attention LM to the level where general English reading appears (Mamba-130M / RWKV-7-0.1B
  class) needs ~2e20–1e21 FLOPs and 300B–1.6T tokens. That is ~1,500–6,700 MI300X sessions, and the data does not
  fit on the 80 GB disk.
- Counting models at the trillion-token scale are affordable through a public API but cannot read. They are exact
  memories.
- Reaching TinyGSM-scale teacher data (12M problems) is ~7 months at the measured teacher rate.
- The realistic target this week is a narrow, contrast-trained reader that decides the specific distinctions where
  KHẢM's candidates conflict. It is not general comprehension.

## Sources opened today
- infini-gram: https://arxiv.org/html/2401.17377v4 · infini-gram mini: https://arxiv.org/html/2506.12229v5 · API:
  https://infini-gram.readthedocs.io/en/latest/api.html
- Mamba: https://arxiv.org/html/2312.00752 · RWKV-7: https://arxiv.org/html/2503.14456v2 · xLSTM 7B:
  https://arxiv.org/html/2503.13427v1 · minGRU: https://arxiv.org/html/2410.01201 · Hyena (abstract):
  https://arxiv.org/abs/2302.10866 · RetNet (abstract): https://arxiv.org/abs/2307.08621 · Zoology (abstract):
  https://arxiv.org/abs/2312.04927 · Repeat After Me (abstract): https://arxiv.org/abs/2402.01032
- TinyStories: https://ar5iv.labs.arxiv.org/html/2305.07759 , https://huggingface.co/datasets/roneneldan/TinyStories
  · phi-1: https://ar5iv.labs.arxiv.org/html/2306.11644 · TinyGSM: https://arxiv.org/html/2312.09241 · BabyLM 2024:
  https://arxiv.org/html/2412.05149v1 · BabyLM 2025: https://aclanthology.org/2025.babylm-main.28.pdf · BERT→BiLSTM:
  https://ar5iv.labs.arxiv.org/html/1903.12136 · data-constrained scaling (abstract): https://arxiv.org/abs/2305.16264
  · Chinchilla (abstract): https://arxiv.org/abs/2203.15556
- CodeSearchNet: https://ar5iv.labs.arxiv.org/html/1909.09436 · Cambronero et al.:
  https://ar5iv.labs.arxiv.org/html/1905.03813 · DeepCoder: https://ar5iv.labs.arxiv.org/html/1611.01989 · LAPS:
  https://ar5iv.labs.arxiv.org/html/2106.11053 , https://arxiv.org/pdf/2106.11053 · SketchAdapt:
  https://ar5iv.labs.arxiv.org/html/1902.06349 · AlgoLisp (abstract): https://arxiv.org/abs/1802.04335 · TRANX:
  https://ar5iv.labs.arxiv.org/html/1810.02720 · Contrast sets (abstract): https://arxiv.org/abs/2004.02709
- MI300X peak: https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300.html
- From memory, not opened: the C ≈ 6ND rule of thumb; RetNet's "> 2B" crossover claim; Jha et al. 2010
  (distinguishing inputs in oracle-guided synthesis). GitHub runner FLOPs are an assumption.
