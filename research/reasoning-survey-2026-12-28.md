# Survey: multi-step composition from 1–3 examples without a transformer (2026-12-28)

Question: how can KHẢM compose several steps (loops, two-step plans, templates) from a short description and 1–3
examples without the extra search producing more chance fits than right answers? And how can it learn multi-step
procedures, such as the Reasoning Gym (RG) families that score 0 today?

Scope: methods usable under KHẢM's rules (no transformer core, no outside weights at inference, CPU first, no
benchmark data in training, sandboxed execution). This note builds on three earlier notes and does not repeat them:
`synthesis-library-learning.md` (DreamCoder, Stitch, LILO, BUSTLE, CrossBeam, Probe, Bee Search),
`verification-ranking.md` (CodeT, MBR-exec, LEVER, AlphaCode, PG-TD, EvalPlus) and `reasoning-2026-12-27.md`.
It also takes into account what KHẢM has already refuted: coarse property checks (R-0107), behaviour voting (R-0133),
learned and MDL choosers (R-0117, R-0124, R-0126), word↔code PMI (R-0121, R-0132), minGRU and fastText readers
(R-0131, R-0134/5), minimal-pair reader (R-0136, R-0139) and two-step template plans (R-0123).

Evidence labels: **strong** = several peer-reviewed results with ablations in a setting close to ours;
**moderate** = one solid peer-reviewed result, or several in a different domain; **weak** = abstract-level claim,
toy domain, README, or my own inference. When a number comes from a secondary summary rather than the paper,
I say so.

---

## 0. What the literature says about the regime KHẢM is in

These results are the most important finding of this survey, because they set expectations for every method below.

- **Few examples and a wide space overfit, as a theorem and in practice.** Padhi et al. prove no-free-lunch theorems
  for syntax-guided synthesis: as the grammar gets more expressive, a CEGIS synthesizer degrades, partly because
  of overfitting and not only because the space is larger. Their fix, *hybrid enumeration*, works through
  (grammar, size) pairs from the least expressive grammar upward
  ([CAV 2019, arXiv 1905.07457](https://arxiv.org/abs/1905.07457)). KHẢM's lesson from R-0119…R-0123 is this
  theorem seen in practice.
- **Even a good symbolic synthesizer needs more than 3 random examples.** λ² (typed, deductive, Occam-ordered) solved
  all of its ~40 list/tree benchmarks with expert-chosen examples (75% needed ≤ 5). With *random* examples it needed
  a **median of 8** to find the right program in 90% of trials, and some tasks needed far more
  ([Feser et al., PLDI 2015](https://www.cs.utexas.edu/~swarat/pubs/pldi15.pdf); read in full). SynGuar, which
  bounds generalisation error, reports that "a few hundred examples" are often needed for error < 5% at 98%
  confidence on string tasks ([arXiv 2106.11610](https://arxiv.org/abs/2106.11610), abstract only).
- **Systems that do work from 1 example do so because something other than the examples narrows the space.**
  FlashFill went from 4.17 to 1.48 examples per task only after a *learned ranking* over a narrow DSL (74% of 175
  tasks from one example; [Singh & Gulwani, CAV 2015](https://people.csail.mit.edu/rishabh/papers/cav15-ranking.pdf),
  read). Regel gets 80% from text plus about 9 examples, against 26% from the examples alone (§4). Raza et al. get
  42/48 with user-given sub-examples, against 7/48 without them (§4).

What follows for KHẢM: in a broad Python space, a 1–3 example check only works when the hypothesis space *for this
task* is small. That is why lookup works (the space is ~300 retrieved tiles) and why uniform wide search fails.
"Wider" search has to mean wider but *conditioned per task*, and each route has to know how many hypotheses it
tried. Every method below is ranked with this in mind.

---

## Ranked methods (expected hidden-test gain per unit of effort)

### 1. Hypothesis-count gate ("evidence bits") with a held-out-example check

**Mechanism.** By Occam's razor in its PAC form, a hypothesis that fits m examples generalises only if
log|H| is small compared with the information those examples carry. In practice, for each route r on a task,
record N_r, the number of distinct behaviour classes it evaluated (KHẢM already merges by observational
equivalence, so this is a counter). For each example i, record q_i, the fraction of those classes whose output on
input i equals the expected output. Under the route's own output distribution, the expected number of chance fits is
about E_r = N_r · Π q_i (or count it directly: the number of classes that fit). A fit from route r counts as
*evidence* only if E_r is small (for example < 0.3) or the fit is unique among many near-misses. When a task has ≥ 3
examples, add a leave-one-out check: synthesise on 2 examples and see whether the top-ranked fit predicts the third.
Do this for every left-out example. Fits from routes that fail either test drop below tile fits and plain-search fits,
and are marked "under-determined" in the log. Padhi's hybrid enumeration is the ordering version of the same idea:
grow expressiveness only while the smaller space has no fit.

**Papers.** Padhi et al. (above); SynGuar ([arXiv 2106.11610](https://arxiv.org/abs/2106.11610)); Blumer et al.,
"Occam's razor", IPL 1987 (theory, standard); λ² example counts (above).

**Evidence: moderate (theory strong; PBE evidence indirect).** Padhi: LoopInvGen+HE beats the 2018 SyGuS Inv-track
winner, with a 5× mean speedup and 2 extra problems solved (invariants, not Python functions). I found no paper that
measures this gate on HumanEval/MBPP-style tasks.

**Fit with KHẢM.** Excellent. Nothing is learned, so the transfer failure behind R-0083/R-0117/R-0124/R-0126 cannot
happen. It works on every route, including library-learning tiles, and it is cheap (counters already exist).
It **does not create correct programs**. Its value is that wide routes (tcompose, more fold shapes, library
abstractions) can be switched on without displacing correct tile picks, as happened to Mbpp/273 in R-0127's first
ordering. It also tells you which tasks are under-determined, which is the right input for the reader work.

**First experiment (< 1 day, CPU).** On the R-0132 synthesis benchmark (217 meaningful tasks, 3 examples, hidden
checks) and selfval: log N_r, q_i and the fit count per route. Then compare (a) today's order with (b) the gate plus
leave-one-out, with tcompose and all fold shapes on in both. *Success:* precision of accepted synthesised fits
≥ 40% (today 12.6%), keeping ≥ 20 of the 24 correct ones; selfval ≥ 127 with tcompose on (R-0123 had 126).
*Refuted:* if fits that pass the gate are no more accurate than the rest (precision gain < 10 points). Then dev:
pre-registered as no loss with tcompose on (HE+ ≥ 26, MBPP+ ≥ 68).

---

### 2. Behaviour-based choice: output-descriptor and trace features, plus a store-wide behaviour prior

**Mechanism.** Ellis & Gulwani rank the programs consistent with the examples by *what they compute* on unlabelled
inputs instead of *how they look*. For each candidate they fit a "descriptor" (a small mixture of token regexes) to
its outputs on all inputs. Features of that descriptor feed a log-linear model: number of clusters (outliers),
empty outputs, constant outputs, common-sense dictionary tokens, and the likelihood of the labelled outputs under
the descriptor. Execution-trace features are added too (overlapping or repeated substring extraction). Programs
that give the same outputs are summed before the argmax, which is ensemble marginalisation, not a vote. Training
maximises the expected number of tasks solved and needs no ground-truth programs. Singh & Gulwani's loss is the same
in spirit: rank *any* correct program above *all* incorrect ones, using training tasks that have enough examples to
label candidates.

For KHẢM the analogue would be about 15–25 behaviour features per behaviour group, computed on the type-aware probe
inputs KHẢM already generates:
- output type stable across probes;
- distinct-output ratio; constant across probes; None/empty rate;
- sensitivity to each argument (does changing argument k change the output?);
- relational shape: output ⊆ input, output a permutation of the input, output a prefix of the input,
  len(out) = len(in), output equals an input;
- crash rate on valid probes;
- **store frequency**: how many of the ~60k verified tiles share this group's behaviour signature on canonical
  probes for its type. This is a corpus prior over *semantics*, the "what do intended programs compute" question,
  and it ignores the description words.

**Papers.** [Ellis & Gulwani, IJCAI 2017](https://ijcai.org/Proceedings/2017/0227.pdf) (read in full);
[Singh & Gulwani, CAV 2015](https://people.csail.mit.edu/rishabh/papers/cav15-ranking.pdf) (read in part).

**Evidence: moderate.** 447 string-transformation and 488 extraction problems, 91% with one example, 10-fold
cross-validation. String transformation, test accuracy: All features 83.5%, output features alone 66.5%, program
features alone 57.9%, random pick from frontier 13.7%; the hand-tuned PROSE ranker scored 76.4% on its own tuning
data. **The finding most relevant to KHẢM** is the train→test gap: program-structure features fell from 77.9%
(train) to 57.9% (test), while output features fell only from 68.2% to 66.5%. The paper's explanation: "output
features are lower dimensional … predicting based on outputs is less prone to overfitting." This matches KHẢM's
repeated failure, where choosers using word and code features gained on self-made tasks and lost on benchmark
prompts.

**Fit with KHẢM.** Good. Learning is a logistic model with 15–25 weights on CPU. Caveat: `m2choice.py` already uses
crash, type-change and constant flags, so part of this has been tried. The new parts are the descriptor/relational
features, argument sensitivity, the store-frequency prior and the any-correct-above-all-incorrect loss. Gains are
capped by oracle headroom (MBPP dumps: 63 now, 80 oracle; ct_labeled: 672 now, 790 oracle). R-0107 showed that
competing fits often share *coarse* properties, so expect most of the gain on synthesised fits, which are often
"unnatural", and less on tile-vs-tile choices.

**First experiment (< 1 day, CPU).** (a) Compute canonical-probe signatures for all store tiles (the R-0115 code
does this for 25k tiles), giving a hash map from signature to count. (b) Compute the features for every group in the
ct_labeled, selfval and R-0132 dumps. (c) Train on selftrain/ct_labeled only, evaluate offline on selfval, R-0132
and the MBPP/HE dev dumps. Pre-register two rules: *behaviour-only* features, and *hybrid then behaviour as
tie-break*. *Success:* MBPP dumps ≥ 66 (from 63), HE dumps no loss, R-0132 precision ≥ 20%. *Refuted:* no gain on
the dumps, or a loss on any dev dump, in which case close it as D-023 did. One quick sub-test on its own: on R-0132,
are synthesised fits whose behaviour matches ≥ 1 store tile more often correct than those that match none? If not,
drop the store prior.

---

### 3. Reasoning Gym: one program per task family, using many examples, with top-down composition around tile roots

**Mechanism.** RG is a different regime from HumanEval: every family has a generator, so KHAM can see 50–500
verified examples per family. Chance fits then nearly vanish (with 60 examples, an expected-chance-fit gate like §1
passes almost everything that fits). The real bottleneck in R-0142 is *reach*: the arithmetic families need an
evaluator, the date families need parse → timedelta → format, and existing evaluator tiles expect different input
formats (R-0143). Two literature methods fit:

- **Duet-style composition** ([Lee, POPL 2021](https://dl.acm.org/doi/10.1145/3434335)): bottom-up enumeration
  builds a pool of small components, and top-down propagation tries to assemble a solution from them. For RG the
  top-down root is a *tile* (an evaluator or date tile). The pool holds *input adapters* (span extraction,
  operator-symbol normalisation such as ×→*, ÷→/, "minus"→-, token-list conversion, strptime with inferred format)
  and *output adapters* (rounding, formatting). Search adapter ∘ tile ∘ adapter at depth ≤ 3 and accept with 60
  examples.
- **Witness functions** ([FlashMeta, Polozov & Gulwani, OOPSLA 2015](https://alexpolozov.com/papers/oopsla2015-flashmeta.pdf);
  λ² deduction rules for map/filter/fold): when the root operator can be inverted, compute the intermediate values
  it needs and turn one search into two independent searches with their own examples. Date formatting is the
  textbook case. FlashFill-family systems infer date/number formats from output strings
  ([Singh & Gulwani, VLDB 2012](https://arxiv.org/abs/1204.6079)).

Curriculum: RG generators have difficulty settings. Solve the lowest setting first (2-term arithmetic, single-unit
date shifts), keep the program as a tile, then raise difficulty and test the same program before searching again.
This is DreamCoder's curriculum with a verifier.

**Evidence: moderate for the methods, none for RG specifically.** Duet reports large gains over EUSolver, CVC4 and
Euphony on SyGuS (abstract-level here). NGDS (PROSE deduction plus a learned branch scorer) reaches the intended
program from one example in ~60% of real tasks against 16% for neural systems, with up to 12× speedups
([Kalyan et al., ICLR 2018](https://arxiv.org/abs/1804.01186), abstract). λ² solves its benchmarks in a median of
0.43 s. I found no published non-LLM result on Reasoning Gym. The RG paper ([arXiv 2505.24760](https://arxiv.org/abs/2505.24760))
reports only LLM RLVR.

**Honest caveat.** No method in the literature synthesises an operator-precedence parser from examples at this scale.
For `basic_arithmetic`, the realistic route is *adapter + existing evaluator tile*, or a sandboxed `ast`-based
evaluator primitive added like the math sketches of R-0142. Count it as tooling, not reasoning, and say so in the
results.

**Fit with KHẢM.** Good. CPU, symbolic, reuses tiles and the RG verifier. It does not touch the HE/MBPP chance-fit
problem.

**First experiment (< 1 day, CPU).** Choose 4 zero-score families (basic_arithmetic, chain_sum, one date family, one
string-rewrite family). Write about 12 adapters by hand as generic string-to-structure functions, not per family.
Then run adapter ∘ tile ∘ adapter over the top-50 retrieved tiles on 60 training items per family and evaluate on
held-out seeds with the RG verifier. *Success:* ≥ 2 of the 4 families at ≥ 80% held-out (RG total 301 → ≥ 380/1200).
*Refuted:* < 1 family above 50%. If it succeeds, add the gate (§1) and test whether the same adapters solve
HE/MBPP format-conversion tasks without losses.

---

### 4. Description → structural sketch with a small semantic parser (Regel / SketchAdapt / Anycode)

**Mechanism.** Regel parses the English description into a *hierarchical sketch*: an unordered "hole" that must
contain certain components, nested where the grammar says so. It then runs PBE only inside the sketches, best-ranked
first. The parser is SEMPRE-style: a context-free grammar with *lexical rules* (word → DSL concept) and
*compositional rules* (combine concepts into sketches), plus a log-linear model that scores derivations. It is not a
seq2seq model; the authors chose it "because it does not require as much labeled training data". Training pairs are
cheap: for the simpler dataset they made the training sketch automatically by replacing the target program's root
operator with a hole. SketchAdapt (an RNN sketch generator plus enumerative hole filling) and Anycode (corpus PCFG
plus word-to-API unigram model for Java expressions) follow the same idea. Raza et al. split the task at the noun
phrases the description names.

The key difference from what KHẢM has refuted: R-0121/R-0132 used word↔code scores to *re-rank programs that already
fit*. Regel uses the text to *decide which hypothesis space is searched*, so per-task |H| shrinks before fitting. By
§0 this is the lever that matters.

**Papers.** [Regel, Chen et al., PLDI 2020](https://arxiv.org/abs/1908.03316) (read: parser and results sections);
[SketchAdapt, Nye et al., ICML 2019](https://arxiv.org/abs/1902.06349);
[Anycode, Gvero & Kuncak, OOPSLA 2015](http://lara.epfl.ch/~kuncak/papers/GveroKuncak15SynthesizingJavaExpressionsFreeFormQueries.pdf);
[Raza, Gulwani & Milic-Frayling, IJCAI 2015](https://www.ijcai.org/Proceedings/15/Papers/117.pdf) (read: method and
evaluation); [Desai et al., ICSE 2016](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/icse16.pdf)
(NL→DSL with keyword translation plus learned ranking; numbers not checked).

**Evidence: strong for the idea, moderate for transfer to Python.**
- Regel: 322 regex tasks, **80% vs 43% (seq2seq NL-only) vs 26% (PBE-only)**. Its failures came from concepts the
  lexicon lacked ("date", "range").
- Raza: 42/48 forum tasks with constituent examples; 7/48 with examples only; 35/48 with constituents but a
  smallest-program ranking. The sub-examples came from a user, so this shows what decomposition is worth, not that
  it can be done automatically.
- Anycode: expected expression in the top 10 for 37/45 (82%), top 1 for 20/45 (44%); 8/45 without its two models
  (figures from the paper via search summary).
- SketchAdapt on AlgoLisp: the paper says the sketch and generator systems far exceed the previous state of the art
  and the "synthesizer only" baseline does poorly. The figures 90.0% vs 7.3% come from a secondary summary and were
  not checked.

All of these are DSLs much narrower than KHẢM's Python.

**Fit with KHẢM.** CPU, no transformer, and training pairs already exist (49k teacher description–code pairs; the
R-0136 minimal pairs). The risk is KHẢM's own record: four text-based methods have failed. The full parser takes
3–5 days. Only the lexical layer fits in a day.

**First experiment (< 1 day, CPU).** Lexical-only sketches.
1. From the teacher pairs, mine high-precision word/phrase → code-construct rules: "strictly"→`<`/`>`,
   "at least"→`>=`, "first/last"→index/`next`/reversed, "all/any", "unique/distinct"→`set`/dedup, "even/odd"→`% 2`,
   "count"→`len`/`sum(1 …)`, "vowel"→`'aeiou'`, and so on. Keep only rules with precision ≥ 0.9 on held-out files
   (R-0107's validation recipe).
2. Use the fired rules as *hard requirements inside the synthesis routes only* (fold, tfill, tcompose): a candidate
   must contain each required construct.
3. Measure on R-0132.

*Success:* fits per task fall ≥ 3× and the correct count stays ≥ 23/24, or rises. *Refuted:* the correct count
falls by ≥ 3, meaning the rules exclude right programs. If it passes, build the compositional layer (spans → nested
holes) as the multi-day follow-up.

---

### 5. Library learning with a learned prior and a reuse audit (the current DreamCoder-style work)

**Mechanism.** Covered in `synthesis-library-learning.md` (DreamCoder wake–sleep, Stitch top-down compression,
Probe just-in-time PCFG updates). This survey adds three points.
1. **Measure reuse.** Berlot-Attwell et al. found that in two LLM library-learning systems (LEGO-Prover, TroVE)
   learned functions were almost never reused; the accuracy gains came from self-correction and self-consistency
   ([arXiv 2410.20274](https://arxiv.org/abs/2410.20274), NeurIPS'24 MATH-AI workshop, abstract read). Log how often
   each new abstraction is part of a *correct* solution on held-out tasks, not only how much it compresses.
2. **Every abstraction adds hypotheses.** Without a prior, a larger library makes chance fits more likely (§0). Give
   abstractions Probe/DreamCoder-style costs from their usage counts on training tasks with hidden checks, and run
   them behind the gate in §1.
3. **DreamDecompiler** builds the library from what the search policy has learned rather than from compression
   alone, and reports the largest gains when few solutions are available
   ([Palmarini et al., ICML 2024](https://arxiv.org/abs/2306.07856), abstract). This only matters once a learned
   policy exists (§7).

**Evidence: strong in DreamCoder's own domains, weak for Python functions.** Stitch is 3–4 orders of magnitude faster
than DreamCoder's compressor at similar compression
([Bowers et al., POPL 2023](https://arxiv.org/abs/2211.16605)). Probe: 48/82 SyGuS string tasks vs 42 for size-based
and 9 for height-based enumeration ([OOPSLA 2020](https://arxiv.org/abs/2010.08663)).

**First experiment.** Already running. Add two logged numbers: the reuse rate of new tiles in correct held-out
solutions, and the §1 precision of fits that use a learned abstraction. *Success:* reuse ≥ 10% of new abstractions
on held-out selfval, and their fits pass the gate at a precision ≥ that of tile fits.

---

### 6. λ²-style deduction inside loop and comprehension synthesis

**Mechanism.** For a hypothesis such as `foldl(f, init, xs)`, map or filter, λ² deduces input/output examples for
the missing lambda from the examples of the whole call. For map, element-wise pairs come straight from
input/output lists of equal length. For filter, the output must be a subsequence, and that labels each element
keep/drop. For fold, the pair (accumulator before, element) → accumulator after can be recovered when the
intermediate values are fixed by the example, for instance a prefix-consistent fold. It also refutes hypotheses
early: filter is impossible if the output is not a subsequence. KHẢM's fold synthesiser (m2fold) now enumerates
bodies end-to-end. Deduction would turn one search over bodies into a search with *many element-level examples*
(a 6-element list gives 6 examples for the body), which is exactly the extra evidence KHẢM lacks.

**Papers.** [λ², PLDI 2015](https://www.cs.utexas.edu/~swarat/pubs/pldi15.pdf) (read);
[Myth, Osera & Zdancewic, PLDI 2015](https://dl.acm.org/doi/10.1145/2737924.2738007) and SMyth (type- and
example-directed, needs trace-complete examples); [Burst, Miltner et al., POPL 2022](https://dl.acm.org/doi/10.1145/3498682)
(bottom-up recursion via angelic semantics); [Hoogle+, James et al., OOPSLA 2020](https://dl.acm.org/doi/10.1145/3428273)
(infers likely type specifications from tests, filters candidates with QuickCheck; users solved 50% more tasks).

**Evidence: moderate.** λ²: with deduction and types, median 0.43 s; without type-aware generalisation, > 60% of
benchmarks time out. But λ² still needed a median of 8 random examples (§0), so deduction helps *reach* and
per-element *evidence* but does not remove ambiguity.

**Fit with KHẢM.** Good (CPU, symbolic) and complementary to §1. Element-level examples raise the bits of evidence
for the body. Map and filter hypotheses are where the gain is most plausible. Fold deduction only works for
prefix-consistent folds.

**First experiment (< 1 day).** Add map/filter deduction to m2fold. When the output list is element-aligned
(map), or is a subsequence (filter), derive per-element examples and search bodies against those. Measure on R-0132
and selfval. *Success:* ≥ +3 correct on R-0132 with fit precision not below today's 12.6%. *Refuted:* no new
correct fits (the reachable comprehension bodies are already found end-to-end).

---

### 7. Neural-guided bottom-up search without a transformer (BUSTLE / CrossBeam / LambdaBeam)

**Mechanism.** In the earlier note. New detail checked for this survey: LambdaBeam's policy uses no attention. It is
two ReLU MLPs (I/O module and value module over property signatures) plus operator-specific 3-layer LSTMs that pick
arguments with a pointer mechanism, about 13M parameters, trained on-policy on ~6.5M synthetic tasks from exhaustive
enumeration (about a week on 8 V100s). Property signatures — vectors of simple boolean checks on input/output
behaviour — are the representation
([Odena & Sutton, ICLR 2020](https://arxiv.org/abs/2002.09030): over twice as many programs synthesised in less than
a tenth of the time).

**Evidence: strong for reach on DSLs; does not address overfitting.** LambdaBeam with restarts: 67.2/100 handwritten
tasks, 24% more than the next best (λ²); it also beat RobustFill and a 62B-parameter LLM
([NeurIPS 2023](https://arxiv.org/abs/2306.02049), HTML read). Its paper reports false positives directly: among
neural methods LambdaBeam had the fewest, but *symbolic methods had fewer still*, and the LLM hard-coded example
inputs. CrossBeam solved 95.4/127 vs BUSTLE's 59/127 at 50k candidates (secondary summary; the earlier note read
the paper).

**Fit with KHẢM.** Allowed (no transformer, own weights, GPU for training only, CPU inference possible). But it
mainly buys *reach*, and KHẢM's binding constraint on HE/MBPP is choice. It is worth doing after §1–§3, when the gate
can make the extra reach safe. Training data would come from KHẢM's own search traces on self-made tasks with hidden
checks (on-policy, as CrossBeam does).

**First experiment.** Not a 1-day CPU experiment. The cheap precursor is to train a logistic model on property
signatures of intermediate values from KHẢM's existing search logs (was this value part of a correct solution?) and
use it only for ordering, BUSTLE-style. *Success:* same solves at ≤ 1/3 of the evaluations on R-0132.

---

### 8. Pragmatic (cooperative-speaker) ranking

**Mechanism.** Docstring examples are chosen by a person to *illustrate* the function. Rational-speech-act synthesis
scores a hypothesis h by L1(h|E) ∝ S1(E|h) · P(h), where S1(E|h) is high when E is an unusually *informative* choice
of examples for h, compared with other examples h could have produced. Cheap version for KHẢM: for each fitting
group, sample alternative example sets from the probe inputs with h's own outputs, and see how many other groups the
real examples rule out compared with the alternatives. Prefer groups for which the given examples are
distinguishing. Example: if the examples include a list where first ≠ max, "first" is a better reading than "max",
because a teacher meaning "max" would rarely pick that example.

**Papers.** [Pu et al., NeurIPS 2020](https://arxiv.org/abs/2007.05060);
[Vaduguru, Ellis & Pu 2022](https://arxiv.org/abs/2204.02495) (read in part);
[Vaduguru, Fried & Pu, ICLR 2024](https://arxiv.org/abs/2311.05740).

**Evidence: weak for KHẢM.** Toy grid and regex domains. The 2022 paper shows pragmatic listeners help only when
specifications are pragmatic (human-chosen), and humans appear to assume a factored hypothesis space. HE/MBPP
docstring examples are human-chosen, so the premise holds, but nothing has been measured on code.

**First experiment (half a day).** Offline, on the HE and MBPP dev dumps plus selfval: use pragmatic scoring as a
tie-break only. *Success:* ≥ +2 on the dumps, no loss. *Refuted:* any net loss. It is cheap enough to try once.

---

### 9. Relational (metamorphic) checks mined from neighbour tiles

**Mechanism.** R-0107's unary output properties (sorted, unique, non-negative) could not separate competing fits.
*Relational* checks often can, for example:
- permutation invariance, f(shuffle(x)) = f(x), separates "max" from "first";
- monotonicity under appending an element separates "any" from "all";
- prefix or concatenation homomorphism;
- boundary behaviour at equality separates `<` from `<=`.

For a task, take the top-k retrieved tiles with high description similarity and compute which of ~10 generic
relations hold for most of them. Then prefer fits that share that profile. Kanewala & Bieman predict such relations
from code features with SVMs ([STVR 2016](https://onlinelibrary.wiley.com/doi/abs/10.1002/stvr.1594)), so the idea
has precedent in testing, but not in synthesis.

**Evidence: weak (my inference).** Note also that R-0133 found voting among fits null. Neighbour tiles are a
different source, but the same caution applies.

**First experiment (half a day).** On R-0132 and selfval, count how often competing fit groups differ on at least
one of the 10 relations. Only if that is ≥ 30% of choice tasks, test whether the neighbour majority picks the right
group in ≥ 60% of those cases.

---

### 10. Lower priority, or already ruled out by KHẢM's own results

- **CodeT / MBR-exec / AlphaCode clustering.** These need independent samples from a generator that knows the intent;
  enumeration is not that. R-0133 was null on meaningful tasks. Do not repeat unless the candidates come from truly
  independent routes.
- **ExeDec** ([ICLR 2024](https://arxiv.org/abs/2307.13883)). It predicts intermediate execution states (subgoals),
  then synthesises each step, and improves compositional generalisation for transformers trained from scratch. It
  needs ground-truth decompositions and a strong subgoal model; KHẢM's version of the idea is §3 and §6 (deduced
  subgoals instead of predicted ones).
- **Abstract-interpretation pruning** (Blaze; [Absynthe, PLDI 2023](https://arxiv.org/abs/2302.13145), which matches
  AutoPandas with simple abstract domains). It buys speed, not generalisation. Useful only if §6/§7 make search the
  bottleneck again.
- **Interactive disambiguation** (SampleSy, [PLDI 2020](https://dl.acm.org/doi/10.1145/3385412.3386025); Socrates,
  [2026](https://arxiv.org/html/2604.08792), 100% vs 77.5% for SampleSy with a simulated oracle). It needs an oracle
  to answer distinguishing questions. KHẢM has none at test time; the R3 reader as oracle was refuted (R-0139).
- **Hindsight relabelling / expert iteration** ([CodeIt, ICML 2024](https://arxiv.org/abs/2402.04858): 59/400 ARC
  eval with a small transformer). The non-transformer equivalent is DreamCoder "dreams" plus Probe-style count
  updates, already part of §5.
- **Inductive logic programming** ([Popper, MLJ 2021](https://arxiv.org/abs/2005.02259)). It learns recursive
  programs by learning constraints from failures, but would mean a second language and system. Not recommended.

---

## 1–3 examples: what is new in 2024–2026

I found **no 2024–2026 peer-reviewed result** of a non-transformer system doing few-example, multi-step program
synthesis on HumanEval/MBPP-style tasks. The closest items:
- **nonet-coder** (GitHub README, not reviewed): no weights; cost-ordered enumeration, observational equivalence,
  MBPP-derived prior, TF-IDF retrieval. 14/82 (17.1%) on a held-out HumanEval half (base tests, not HE+). On its dev
  half, 27 of 62 failures fit the examples but fail hidden tests. Same failure profile as KHẢM.
- **LambdaBeam** (2023, above): the strongest non-attention neural-guided result, on a list DSL.
- **TRM** ([arXiv 2510.04871](https://arxiv.org/abs/2510.04871)): a 7M-parameter recursive network, 44.6% ARC-AGI-1
  and 7.8% ARC-AGI-2, but the ARC version uses self-attention, it predicts outputs rather than programs, and a
  reviewer notes heavy reliance on augmentation. Not transferable to KHẢM.
- **"Beyond the Training Distribution"** ([arXiv 2604.27551](https://arxiv.org/html/2604.27551v1), 2026): small
  transformers trained for PBE on arithmetic expressions lose about 30% pass@1 when they must produce syntactically
  novel programs, and the gap persists across sizes. The authors point to hybrid neural/symbolic search. This
  indirectly supports keeping search symbolic.
- **HySynth** ([NeurIPS 2024](https://arxiv.org/abs/2405.15880)) shows that a *PCFG* fitted to a few samples guides
  bottom-up search well (e.g. 96% on a tensor domain where the sampler alone solved none). KHẢM cannot use the LLM
  sampler at inference, but the same PCFG can be fitted to retrieved tiles, which is E1 in the earlier note.

---

## Top 3 recommendations

1. **Hypothesis-count gate with a leave-one-example-out check (§1).** Half a day to a day. Nothing is learned, so
   nothing can fail to transfer. It turns "wider search adds chance fits" into "wider search cannot displace a
   better fit", and it labels under-determined tasks. It is the precondition for adding tcompose, larger loop shapes
   or library abstractions safely. Success test: R-0132 precision ≥ 40% while keeping ≥ 20 of 24 correct, and no dev
   loss with tcompose on.
2. **Behaviour-only choice features plus a store-wide behaviour prior (§2, Ellis & Gulwani 2017).** About a day.
   This is the one choice approach whose published evidence speaks directly to KHẢM's transfer failure: output
   features lost 1.7 points train→test, program features 20. Success test: MBPP dev dumps 63 → ≥ 66 offline with no
   HE loss; close it if not.
3. **Reasoning Gym per family: adapter ∘ tile ∘ adapter with many examples and a difficulty curriculum (§3,
   Duet/FlashMeta style).** About a day. RG gives unlimited examples, so chance fits are not the issue and reach is.
   Success test: ≥ 2 of 4 zero-score families at ≥ 80% held-out (RG 301 → ≥ 380/1200). Report evaluator and date
   adapters honestly as tooling.

Next in line: the Regel-style lexical sketch constraint (§4). It has the strongest literature support for NL plus
examples, but KHẢM's own record with text methods is poor, so it ranks after the three above. Run its lexical-only
version on R-0132 next, and build the full compositional parser only if that passes.

## Sources opened for this note

Read in full or in the relevant sections: Ellis & Gulwani IJCAI 2017; Singh & Gulwani CAV 2015 (abstract and
setup); Regel PLDI 2020 (parser, training, results); Raza et al. IJCAI 2015 (method and evaluation); λ² PLDI 2015
(evaluation and deduction); Padhi et al. CAV 2019 (abstract); LambdaBeam NeurIPS 2023 (HTML); Vaduguru et al. 2022
(abstract and results text); nonet-coder README; Socrates 2026 (HTML, first half).
Abstract or search-summary level only: SynGuar, NGDS, Duet, FlashMeta, Euphony, Anycode, SketchAdapt, Hoogle+,
Absynthe, ExeDec, Reasoning Gym, Library Learning Doesn't, DreamDecompiler, CodeIt, Popper, TRM, Kanewala & Bieman,
Pu et al. 2020, Beyond the Training Distribution 2026, HySynth, BUSTLE, CrossBeam, property signatures, Stitch,
Probe.
