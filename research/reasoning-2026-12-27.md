# Research note: how KHẢM could synthesise solutions its store does not hold (2026-12-27)

Question (owner): how could KHẢM synthesise new solutions "like a big model", under its rules? Earlier notes are
not repeated; this one adds sources and one design. Numbers are the authors'.

## 1. Starting point, plus one new measurement

- Dev: HE+ 20/85, MBPP+ 65/183. Oracle over fitting tiles: HE 22, MBPP 86 (R-0096). Choice loses 2 HE / 21 MBPP.
- Every gain since R-0067 came from more verified tiles. Search budget ×3 bought one task (R-0061). Composing the
  top tiles gave chance fits (R-0059, R-0082). The 166M minGRU added nothing (R-0094..R-0099).
- **New (measured today, reference solutions in selftrain/selfval, AST nodes in the body):** the median is 62 nodes
  (selftrain) and 71 (selfval). For the 498 selftrain exercises KHẢM (di8) does *not* solve, the median is 66 nodes:
  only 8% have ≤ 25 nodes and 23% ≤ 40. 55% contain a loop and 20% two or more. Teacher code is verbose, but the gap is still clear. **Plain
  enumeration (about 10–20 nodes in reach) can cover only a small slice of what is missing.** What helps must make
  programs *shorter in KHẢM's own terms*: a library, or decomposition into tile-sized parts.

**Evaluation protocol for every experiment below.** Use selftrain (742) for building and tuning and selfval (400) for
the decision. Add a **strict isolation** flag: hide every tile whose outputs equal the reference on the hidden inputs,
not only tiles with the same name. Under the current `--exclude_own`, behavioural near-duplicates from the same
teacher process can supply the answer (R-0095 caveat). Define **U** as the selfval tasks with no correct fitting tile
under strict isolation. U is the "store does not cover it" set, and gains are counted on U. Budget is 30 s per task,
as in the benchmark runs. After a pass on selfval, confirm once on dev with nothing tuned on dev.

## 2. Methods

### 2.1 Library learning and compression (DreamCoder, Stitch, babble, LILO)
Evidence. DreamCoder's wake/sleep library learning took text editing from 3.7% to 79.6% solved [1]. Stitch finds
the same kind of abstractions 3–4 orders of magnitude faster [2]. babble adds equational theories through e-graphs
and anti-unification, so syntactic variants of the same pattern merge, and it compresses better, faster [3]. In LILO
the library alone lifted REGEX from 22.0% to 64.3% with no language guidance [4]. Against this, "Library Learning
Doesn't" found that learned functions are rarely reused in LLM math systems; the gains there came from
self-consistency [5].
For KHẢM. Convert the 51k tiles to s-expressions (Leroy recipe), run Stitch (arity ≤ 3, 300 iterations) and keep
abstractions that Python can express. Each abstraction becomes a search primitive with a type and a cost. Babble's
equational rewriting can follow later.
Gain. This is the only method on the list that directly shortens the 66-node programs. Expected: it raises the share
of missing programs within reach from about 8% to perhaps 20–30% (an estimate to measure). CPU: 3–10 h for Stitch,
done once per sleep.
**E2 (reach test, no search).** Rewrite the 498 unsolved selftrain references with the library and count how many
come down to ≤ 20 nodes. Pass: at least 2× the count under today's primitives. Fail: under 1.5×, in which case drop
library work for synthesis. If it passes, rerun E1 with the library. Pass: ≥ +5 on U over E1.

### 2.2 Bottom-up search guided by a learned grammar (Probe, HYSYNTH, DeepCoder, Bee Search)
Evidence. HYSYNTH fits a PCFG (add-1 smoothing) to 100 LLM samples per task and runs weighted bottom-up search with
observational equivalence. It solves 58% of tasks, against 40% for unguided search and 6% for the LLM sampling
directly. With only 10 samples the results barely change [6]. Probe updates rule costs during search from partial
solutions and solves 91 of 140 SyGuS tasks, against 44 for plain bottom-up search; its first matches generalise
better [7]. DeepCoder predicts from I/O which functions appear in the program and gets an order-of-magnitude speedup
[8]. Property signatures let a baseline synthesiser solve about twice as many programs in under a tenth of the time
[9].
For KHẢM. HYSYNTH's key point: a generator that rarely solves the task (6%) is still a good *grammar prior* once
reduced to rule counts. KHẢM has a free stand-in for the samples (untested): the top-20 word-retrieved tiles, fitting
or not, are on-topic programs. Fit a task PCFG from their ASTs, mixed with global counts and word-conditioned counts from the
51k (docstring, code) pairs. Order m2search by Probe cost and add Probe's reweighting during search. All of this is
counting, R0/R1.
Gain. A few percent of U, limited by reach (§1). CPU: counting takes minutes; search stays at 30 s per task.
**E1.** Compare `--grammar task` with today's search at the same number of evaluations. Pass: ≥ +8 on U, with at least
40% of new fits correct on hidden tests and ≤ 1 task lost elsewhere. Fail: < +3.

### 2.3 Neural-guided bottom-up search (BUSTLE, CrossBeam, LambdaBeam)
Evidence. CrossBeam trains a policy on its own search traces over generated tasks and solves 62% more tasks than
BUSTLE with far fewer candidates (earlier note). LambdaBeam extends this to lambdas and higher-order functions,
encoding lambdas by their behaviour rather than their text [10].
For KHẢM. R1 first: a logistic model over (property signature, task words, partial-value features) that reweights
rules during search, trained on hindsight traces (§2.5). An R2 MLP (≤ 5M parameters) only if R1 saturates.
**E3 (after E1).** Same budget, policy on vs off. Pass: ≥ 25% more U solves than E1, or the same solves with ≤ 1/3 of
the evaluations. Fail: neither.

### 2.4 Execution-guided synthesis and repair
Evidence. Conditioning on the state after running partial programs took Karel from about 77% to over 90% [11].
ExeDec predicts intermediate execution states as subgoals and generalises better compositionally, but needs
ground-truth decompositions for training [12]. Self-repair gains are "often modest" once its cost is counted [13]. REx
picks which candidate to refine by Thompson sampling and solves more with fewer calls [14].
For KHẢM. R-0101 (single AST edits) is pre-registered and untested. Extensions: (a) *edit tiles* mined from pairs of
store tiles one edit apart (I3), applied to depth 2, with the near-miss to refine chosen by Thompson sampling on its
example-pass fraction; (b) meet in the middle, the cheap ExeDec analogue: for top tiles g, find bank values v with
g(v) = expected output.
**E4.** Pass: ≥ +5 on U over R-0101. Fail: < +2. With 1–3 examples every edit is a new hypothesis; watch chance fits.

### 2.5 Decomposition with verification (Parsel-style)
Evidence. Parsel writes a function graph, implements each node k times and searches the combinations under
generated tests: HumanEval pass@1 rose from 67% to 85% [15]. That result relies on GPT-4 for the decomposition itself.
For KHẢM. KHẢM cannot decompose English, but the teacher can do it **offline, on selftrain only**. Ask it to rewrite
each exercise as 2–4 helper functions with docstrings plus glue. The helpers become tiles. The (task words → helper
descriptions + glue shape) records become a **plan store**. At solve time KHẢM retrieves a plan by words, retrieves
candidate tiles for each helper description (k each), fills the glue, and runs the whole program on the examples.
Long programs become several tile-sized lookups (KHẢM's strength), and R-0059's failure (composing pieces never
retrieved for the right sub-goal) is addressed directly.
Cost: 742 teacher calls, about 30 min on AMD. Search: k^n combinations, kept under 200 per task.
**E5.** Pass: ≥ +10 on U. Fail: < +3. Hindsight bonus (SOAR [16]): every program assembled from a plan, right or
wrong, is a correct solution to its *own* I/O. Logging those as dream tasks feeds the grammar counts (§2.2) and the
policy (§2.3).

### 2.6 Test-time search and test-time training (ARC-AGI prize)
Evidence. Test-time training of an 8B model on each task's examples reached 53% on ARC public validation, 61.9%
ensembled with program synthesis [17]. The ARC Prize 2025 report names the per-task **refinement loop** as the theme
of the year (top ARC-AGI-2 Kaggle score: NVARC 24%, test-time training plus synthetic data) and notes these loops
still need knowledge coverage of the domain [18]. TRM, a 7M-parameter
two-layer network that recursively refines its answer, scored 45% on ARC-AGI-1 and 8% on ARC-AGI-2 [19]. CompressARC
(76K parameters, no pretraining, minimises description length per puzzle) scored about 20% on ARC-AGI-1 evaluation,
at about 20 min per puzzle on a GPU [20]. SOAR fine-tunes on its own search traces with hindsight relabelling and
reached 52% on the ARC-AGI-1 public test [16]. Test-time training on about 20 retrieved neighbours narrows the gap
between GPT-2 and a model more than 10× larger [21].
For KHẢM. The transferable idea is the per-task loop, not the networks: ARC grids give TRM and CompressARC strong
built-in priors that Python from 1–3 examples lacks. Test-time training of the minGRU is the wrong target (minutes per
task on CPU, base loss too high). The counting form is almost free: refit the task grammar on retrieved neighbours
(E1) and reweight during search (Probe); with repair (E4) that is KHẢM's refinement loop. Experiment: E1 ablation,
Probe reweighting on vs off. Pass: ≥ +3 on U.

### 2.7 Small non-transformer sequence models for code
Evidence. Codestral Mamba 7B (Mamba-2, Apache-2.0) reports HumanEval 75.0% and MBPP 68.5% [22], so state-space
models can write code at 7B scale on large data. SSMs trail transformers on copying and retrieval from context, even
at lower perplexity [23]. The minGRU paper reports no code results [24]. RWKV-7 reaches 3B-class state of the art on
multilingual tasks [25]. On scale, from transformers since no small SSM code result was found: TinyCodeLM-150M
pretrained on 72B tokens gets HumanEval pass@1 9.1–12.8% and pass@10 13.5–20.6% [26]. phi-1-small (350M) gets 45%
after about 7B tokens of filtered and textbook-quality synthetic data [27].
For KHẢM. Our 166M minGRU saw 508M tokens, about 140× less than TinyCodeLM, so zero solves was expected. phi-1's
route would need about 1B teacher tokens (~5M exercises at ~30/min): not reachable. **Keep the generator paused.**
The only sequence model worth building is a small policy over *library calls* (§2.3).
**E7 (cheap closing check, optional).** In one MI300X session, sample 100 programs per U task with ck_s7. Pass:
coverage (any sample passes hidden tests) ≥ 2% of U. Otherwise retire the token-level generator for M2.

### 2.8 Sample-then-verify at small scale
Evidence. AlphaCode, CodeT and MBR-exec filter samples on examples and rank by behavioural agreement (earlier
notes). Repeated sampling raises coverage log-linearly with sample count, but only with an automatic verifier;
majority vote and reward models plateau after a few hundred samples [28].
For KHẢM. The sampler is KHẢM's own search (E1, E4, E5), so agreement must count independent *routes* (tile, grammar,
plan, repair), never rewrites of one idea (R-0028). Choice is still the largest verified gap (21 MBPP dev tasks).
**E8.** On selfval tasks with ≥ 2 behaviour clusters among fits from different routes, pick the route-agreement
winner. Pass: ≥ +5 solved. Fail: < +2.

## 3. Proposed architecture: KHẢM-R ("mosaic search")

One loop that combines §2.1, 2.2, 2.4, 2.5 and 2.8. It is R0/R1 throughout, with one optional R2 policy.

**Data structures** (all append-only and rebuildable from logs, per the compact-file rules)
- *Tile store* (as now) with behaviour fingerprints on shared probe banks.
- *Library L*: typed primitives = Python builtins + Stitch/babble abstractions over tiles + tiles as callable units.
  Each entry has a type, an arity, a cost, and provenance.
- *Grammar counts G*: `n(rule | parent, slot)` global; `n(rule | word)` from 51k docstring/code pairs;
  `n(rule | property-signature bucket)` from hindsight dream tasks. These are sparse count tables, a few MB.
- *Plan store P*: (task words → helper descriptions + glue skeleton), built by the teacher offline on selftrain only.
- *Edit tiles E*: (AST edit, context) → count of successful repairs.
- *Value bank B* per task: values keyed by their outputs on (examples + 16 probe inputs) for observational
  equivalence. This bank is the "working memory" of the search.

**Search loop per task (30 s CPU)**
1. *System 1.* Word retrieval, fit, and the hybrid pick, as now. Stop if a robust fit has independent support.
2. *Task grammar.* G_t = mixture of global counts, word-conditioned counts, property-bucket counts, and the ASTs of the
   top-20 retrieved tiles (HYSYNTH). There are three mixture weights, tuned on selftrain only.
3. *Plan route.* If a plan matches (word score above a threshold), fill each helper with its top-k tiles and the glue
   from G_t, then run end to end.
4. *Bottom-up enumeration* over L by cost under G_t (Probe order), with statement combinators (loop with accumulator,
   filter/map/fold, guard-return) and observational-equivalence pruning in B. Every 2 s, reweight rules that occur in
   partial fits (Probe). Meet in the middle: test g(v) = y for top tiles g against bank values v.
5. *Repair.* Near-misses (all examples but one, or high output similarity) go to a depth-2 edit-tile beam. Which
   candidate to refine is chosen by Thompson sampling on its pass fraction.
6. *Choose.* Among fits: robustness probes, then the number of independent routes that agree, then MDL cost under G_t
   (Probe's evidence: likelihood-first matches generalise), then abstain if support is 1 and coverage is weak.

**Learning (sleep, offline, CPU)**
- Recount G from all solutions after each batch (minutes). Hindsight relabelling: every enumerated or assembled
  program, run on random inputs, becomes a dream task with its own I/O (adds `n(rule | property bucket)`, no teacher).
- Re-run Stitch every ~5k new solutions (hours); keep abstractions only if total description length drops (DESIGN).
- Edit-tile counts from successful repairs (seconds). Teacher, offline only: exercises and plans where KHẢM-R fails
  on selftrain.
- Optional R2 policy (≤ 5M MLP, minutes on CPU), adopted only if it beats the counting version under E3's rule.

Build order: E1 (base for the rest) → E2 → E5 → E4 → E3/E8.

## 4. Honest assessment

What KHẢM-R can do: write *new* programs of roughly 10–25 library-level nodes from store pieces, a mined library and
a plan skeleton, checked by execution: DreamCoder/Probe-class synthesis on a large verified memory. Estimate (not a
result): +10–30 on the 400-task selfval, mostly from E5 and E2; on dev perhaps +3–8 MBPP+ and +0–3 HE+. The MBPP bar
(88) needs 23 more tasks, so most of them would still have to come from choice (21 lost), which has resisted tuning.

What it cannot do, and why:
- **Read long or loose specifications.** Big models map prose to intent through knowledge compressed from billions of
  tokens. KHẢM-R maps words to rules by counts and to plans by retrieval. A HumanEval-style story with a twist that is
  not in its words will be missed.
- **Invent algorithms.** Dynamic programming, graph search or a clever invariant that is in no tile and no plan stays
  out of reach. Search depth grows exponentially, and 1–3 examples leave long programs badly under-specified (Probe
  and AlphaCode both show fits that are wrong).
- **Generalise its own knowledge.** Every new skill still comes from a tile, a teacher exercise or a mined
  abstraction. KHẢM-R recombines and repairs; it does not learn new concepts from text. The ARC report says the same
  of refinement loops: they need knowledge coverage first [18].

In short, KHẢM-R closes part of the gap between "has it stored" and "can build it from parts", not the gap to
"understands the problem"; under these constraints only more teacher-made knowledge narrows that one.

## 5. Priority

1. **E1**: task grammar from retrieved tiles + Probe-ordered bottom-up search (1–2 days, R0/R1, base for the rest).
2. **E5**: teacher-made plan store and plan-guided composition (largest upside; matches the 66-node gap).
3. **E2**: Stitch library over tiles, with the reach test first (decides whether library work pays).

## Sources (opened for this note unless marked "earlier note")
[1] DreamCoder https://arxiv.org/abs/2006.08381 (earlier note) · [2] Stitch https://arxiv.org/abs/2211.16605 (earlier
note) · [3] babble https://arxiv.org/abs/2212.04596 · [4] LILO https://arxiv.org/abs/2310.19791 (numbers from earlier
note) · [5] Library Learning Doesn't https://arxiv.org/abs/2410.20274 · [6] HYSYNTH https://arxiv.org/abs/2405.15880 ·
[7] Probe https://arxiv.org/abs/2010.08663 · [8] DeepCoder https://arxiv.org/abs/1611.01989 · [9] Property signatures
https://arxiv.org/abs/2002.09030 · [10] LambdaBeam https://arxiv.org/abs/2306.02049 (CrossBeam
https://arxiv.org/abs/2203.10452, numbers from earlier note) · [11] Execution-guided synthesis (ICLR 2019)
https://iclr.cc/virtual/2019/poster/760 · [12] ExeDec https://arxiv.org/abs/2307.13883 · [13] Self-repair
https://arxiv.org/abs/2306.09896 · [14] REx https://arxiv.org/abs/2405.17503 · [15] Parsel
https://arxiv.org/abs/2212.10561 · [16] SOAR https://arxiv.org/abs/2507.14172 · [17] TTT for few-shot / ARC
https://arxiv.org/abs/2411.07279 · [18] ARC Prize 2025 report https://arxiv.org/abs/2601.10904 (2024 report:
https://arxiv.org/abs/2412.04604) · [19] TRM https://arxiv.org/abs/2510.04871 · [20] CompressARC
https://arxiv.org/abs/2512.06104 · [21] TTT on nearest neighbours https://arxiv.org/abs/2305.18466 · [22] Codestral
Mamba model card https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1 (via search snippet) · [23] Repeat After Me
https://arxiv.org/abs/2402.01032 · [24] minGRU https://arxiv.org/abs/2410.01201 · [25] RWKV-7
https://arxiv.org/abs/2503.14456 · [26] TinyCodeLM / LintSeq https://arxiv.org/abs/2410.02749 · [27] phi-1
https://arxiv.org/abs/2306.11644 · [28] Large Language Monkeys https://arxiv.org/abs/2407.21787
