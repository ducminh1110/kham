# Research note: library learning and search-based synthesis with little or no neural compute (2026-12-26)

Scope: what KHẢM M2 (dev HE+/MBPP+ best honest 8.2 / 9.8%) can take from library learning and enumerative search.

## Sources (links: 1 arxiv.org/abs/2006.08381 · 2 arxiv.org/abs/2211.16605 · 3 arxiv.org/abs/2310.19791 ·
4 arxiv.org/abs/2410.06438 · 5 arxiv.org/abs/2007.14381 · 6 arxiv.org/abs/2203.10452 · 7 arxiv.org/abs/2010.08663 ·
8 arxiv.org/abs/2310.04327 · 9 github.com/Solankineeraj03/nonet-coder). Full text read for 1, 2, 5–8; HTML for 3
(first half) and 4; README for 9. HySynth (arxiv.org/abs/2405.15880) seen as abstract only, not used.

**1 DreamCoder (PLDI 2021).** Wake: search under a PCFG over the current library, guided by a recognition model.
Sleep: refactor the solutions and add the abstractions that minimise description length (library + solutions); train
the recognition model on replayed and "dreamed" tasks. Text editing (108 SyGuS problems): 3.7% solved before learning,
79.6% after (10 min per task), 84.3% at 1 h × 8 CPUs (CVC4: 82.4%). List processing: 218 tasks with 15 examples each,
about 20 routines learned (filter → max → nth-largest → sort). About a day on 20–100 CPUs. **Relevance:** the full
KHẢM sleep phase. Library *and* search prior are learned from solved tasks; mining the raw corpus (R-0025..29) is
half of it. Loops are written as fold/map, so they stay inside expression search.

**2 Stitch (POPL 2023).** Top-down branch-and-bound search for abstractions with holes. Utility = corpus compression;
the bound is the subtree size at each match. 3–4 orders of magnitude faster than DreamCoder's compressor, 2 orders
less memory; seconds to minutes on a few hundred programs of 76–189 symbols. **Relevance:** replaces m2mine's one-step
frequency templates with iterated MDL abstractions (several holes, nested bodies). Open-source tool, no weights.

**3 LILO (ICLR 2024).** Codex proposals + enumerative search + Stitch + LLM docstrings, so not usable under KHẢM
rules. Numbers that transfer: with no language guidance, the learned library alone lifts the base DSL from 22.0% to
64.3% (REGEX) and 0.9% to 41.1% (LOGO). Removing enumerative search drops LILO from 77.1% to 62.9% (REGEX).
**Relevance:** the library matters as much as the proposer.

**4 Leroy (HATRA 2024).** Python AST → Lisp form → Stitch → drop abstractions Python cannot express → liveness
analysis adds return values and parameters. On 122 short programs: 1.04× compression, 6 abstractions
(assignment/print), no loops. **Relevance:** the recipe for statement-level abstractions in Python. Small corpora give
little; KHẢM has 188k licensed functions.

**5 BUSTLE (ICLR 2021).** Bottom-up search by integer weight. A classifier on property signatures (each property is
AllTrue/AllFalse/Mixed over the examples) predicts whether a value is part of a solution and sets w′ = w + 5 − δ
(δ ∈ 0..5). At 50k candidates: 15 of 38 string tasks, 44 of 89 SyGuS (figures as quoted by CrossBeam). Premise
selection once at the start did not solve more tasks; guidance during search did. **Relevance:** property signatures
are model-free features; a counting classifier over them is R1.

**6 CrossBeam (ICLR 2022).** A policy picks which values to combine, trained on-policy on its own search traces over
random tasks: 62% more tasks than BUSTLE, 15.9× / 25.5× fewer candidates to match it. **Relevance:** the useful part is
the training signal (own traces on generated tasks), not the network.

**7 Probe (OOPSLA 2020).** Costs = rounded −log p of PCFG rules; bottom-up search by cost level with observational
equivalence. The PCFG is updated during search from partial solutions: p(R) ∝ p_u(R)^(1−Fit), where Fit is the
largest fraction of examples met by a shortest partial solution using R. 91 of 140 SyGuS problems in 10 min, vs 44
(plain bottom-up) and 50 (EuPhony, pretrained). CVC4 solves more, but its solutions are 9× larger and reach 68% on
held-out examples, vs 100% for Probe. **Relevance:** direct evidence on under-specification: the first match under a
likelihood order generalises far better than an arbitrary one.

**8 Bee Search (JAIR 2023).** Best-first bottom-up search over cost tuples that keeps observational equivalence and
real-valued costs. Cost w_u(p) = 1 + Σ(w_u(p_i) − log2 P(p_i)): 184 / 132 SyGuS tasks (small/large DSL) vs BUSTLE's
180 / 117; the gain grows with DSL size. **Relevance:** KHẢM's DSL (3,000 templates) is in that regime.

**9 nonet-coder (README, not peer reviewed).** No weights: cost-ordered bottom-up search, observational equivalence,
a word→component prior counted from 974 MBPP solutions, TF-IDF retrieval over MBPP, probe inputs that penalise crashes
and type changes. HumanEval (base, not HE+) pass@1: 23.2% dev, **17.1% held-out** (one run), vs 9.8% for SmolLM2-360M.
Of 62 failed dev tasks, 27 match the examples but fail hidden tests and 32 find no match, the same profile as KHẢM.
**Relevance:** about 15–20% base HE looks reachable without a network. Its MBPP-derived prior would be leakage for
KHẢM's MBPP+, so the same counts must come from the licensed corpus.

**Statement-level programs.** No opened source synthesises Python loops directly. DreamCoder uses fold/map; Leroy
abstracts statements on a toy corpus. The route is combinators that print as statements, or statement sketches whose
holes are filled by expression search.

## Three proposals

### P1 (conservative, R0): corpus PCFG costs + best-first order + probe-input rejection
- **Build.** (a) Count AST bigrams over the 188k licensed functions: P(child production | parent production, argument
  slot), Kneser-Ney smoothed. Mined templates count as productions. (b) Cost of a program =
  Σ −log2 P(rule | parent, slot) − β·PMI(rule, docstring words). The PMI comes from the existing prior_wide. (c) Change
  m2search from size levels to Probe cost levels (round to 0.5 bit), keeping observational equivalence. (d) Before
  ranking, run each match on 16 type-preserving mutated inputs (m2search.mutate). Reject crashes, output-type changes,
  unused parameters, and constants copied from expected outputs but absent from the prompt prose. (e) Return the cheapest
  match that survives.
- **Effect.** Dev HE+ 7→9–11 of 85, MBPP+ 18→21–26 of 183. Why: likelihood order reaches more solutions per budget and
  its first matches generalise (Probe, Bee Search); the filters cut the "matches but wrong" group (16 of 22 matches wrong on HE dev, R-0021).
- **Cost.** About 0.5 CPU-h of counting and about 5 min of runner time per evaluation.
- **Scaling.** The counts grow additively with the corpus, and new code is merged without retraining.
- **Refuted if** dev is ≤ 7 / 18 at equal budget, or the precision of matches (right/found) does not rise above
  R-0029's.

### P2 (from literature, R0): Stitch abstractions over statement-level Python + scoped hole filling
- **Build.** (a) Leroy pipeline: convert function bodies of ≤ 80 AST nodes (all 188k, or a stratified 30k first) to
  s-expressions that include For, If, Assign, AugAssign and early Return. Rename variables to canonical slots.
  (b) Run stitch_core for 300 iterations, arity ≤ 3. Keep the abstractions that pass liveness closure. (c) Treat each
  abstraction as a sketch whose holes know their scope (params, loop variable, accumulator). Fill the holes bottom-up
  with P1's costs and a size cap of 5 per hole. Prune equivalent hole fillers by running them on 8 sampled scope
  states. (d) Rank sketches by Stitch usage count × P1's docstring PMI, and give them their own budget after the plain
  search (as in --sketch 3).
- **Effect.** MBPP+ +5–12 tasks (accumulator and early-exit loops are common there), HE+ +2–4. The hand-written
  statement sketches gained +5 / +4 over the plain search (R-0024). Mined expression-only templates gained +1 / +3.
  MDL abstractions over statements should close part of that gap without the benchmark-familiarity bias.
- **Cost.** 3–10 CPU-h for Stitch (extrapolated; shard by root production if needed) and about 10 min of runners per evaluation.
- **Scaling.** Compression finds more and deeper abstractions as the corpus grows, but more sketches widen the search,
  so P1's prior is a prerequisite.
- **Refuted if** the found-rate rises while dev passes stay ≤ R-0029, or if the abstractions do not beat the 3,000
  frequency templates at equal budget.

### P3 (bold, R1; R2 optional): full DreamCoder loop on self-generated licensed tasks with a count-based recognition model
- **Build.** (a) Tasks: for each of the 44k documented licensed functions, draw type-directed random inputs, run the
  real function sandboxed, and keep 3 I/O pairs plus the docstring. These tasks are already 13-gram decontaminated.
  (b) Wake: P1+P2 search, 5 s per task. (c) Sleep-abstraction: Stitch over the *solutions* (not the raw corpus), with
  utility = compression. (d) Sleep-recognition: count P(production | docstring word n-gram, property-signature bucket
  of the I/O) with naive Bayes / logistic regression on hashed features (R1); optionally an MLP of ≤ 5M parameters
  (R2). The output is a task-conditioned PCFG, as in DreamCoder and LILO. (e) Iterate 3–5 times. On test tasks, use
  the conditioned PCFG for both the search order and the match ranking.
- **Effect.** Dev HE+ 12–18%, MBPP+ 15–25%, with high uncertainty. This is the only proposal that attacks bottleneck 3:
  word→structure statistics are learned from (docstring, program found by *this* search) pairs, in the search's own
  vocabulary, instead of raw PMI. DreamCoder went from 3.7% to 79.6% on text editing this way.
- **Cost.** About 60 CPU-h per wake iteration (≈45 min on 20 runners × 4 vCPU). 3–5 iterations ≈ 200–300 CPU-h.
- **Scaling.** More licensed functions give more tasks, a larger library and sharper counts. Each component updates
  incrementally: append tasks, recount, re-compress.
- **Refuted if** the solve rate on held-out licensed tasks rises over iterations while dev HE+/MBPP+ stays within
  ±2 tasks of P1+P2, or if the recognition-conditioned PCFG is no better than the unconditioned P1 PCFG at equal budget.
