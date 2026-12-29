# JOURNAL (append only)

## 2026-12-25 16:50 UTC · round 1 · M0
State: E0 and X1 done (RESULTS.md). X1 failed: KHẢM A+ 4.26 vs 4-gram 3.44 nats. Owner wrote v0.2.
The counting core is now built: interpolated modified Kneser-Ney (kn.py). Sanity checks:
probabilities over the whole vocabulary sum to 1.00000 at 3 positions; KN4 at 2.44M tokens gives 3.234 nats
vs 3.444 for the plain absolute-discounting 4-gram from X1, so the smoothing works as expected.
KN5 at 2.44M: 3.212. KN5 at 25M: 2.714 (≈ the 60-minute transformer, 2.711).

Known before running X1b: on the scored positions KN5 backs off to order ≤ 2 on only 6.5% of positions
(1.5% at 25M tokens). So even a large local gain is diluted: to move the total by 0.05 nats the fallback must
gain ≈ 0.77 nats on those positions.

### Pre-registration: X1b on the Vietnamese chat set (exploratory, dev only)
Hypothesis: an HDC fallback (weighted bundle keys, 64×12-bit LSH, θ = 2000) lowers loss on positions where KN5
backs off to order ≤ 2.
Prediction: on back-off positions, gain 0.05–0.40 nats; overall gain 0.00–0.03 nats, i.e. **below the 0.05 gate**.
Pass/fail: overall gain ≥ 0.05 nats on dev-B (val tokens 0–100k), λ fitted on dev-A (val tokens 100k–200k).
What would refute "HDC is useless": overall gain ≥ 0.05, or a gain on back-off positions ≥ 0.77 nats.
Note: this is not the M0 measurement. M0 is defined on held-out Python code (protocol section 5), run next.

## 2026-12-25 17:05 UTC · round 1, continued
Smoke run (Vietnamese, 200k train tokens, seed 1): gain 0.0009 nats; on back-off positions (21.5% at this size)
0.004 nats. HDC nearest-tile hit rate within θ: T2 72%, T3 12.6%, T4 0.8%. A first implementation was too slow
(0.85 ms per lookup: 1536 full 1 KB comparisons, cache-bound). Fixed with the design's hot tier (1024-bit sketch in
RAM, full check only for the best 32) and one core per level: ≈0.5 ms per token for all 3 levels.

M0 data built (prep_code.py, DATA.md): CPython stdlib, 447/53/56 files train/dev/test, 2.08M/0.32M/0.29M tokens
after removing 12.9% of train lines that shared a 13-gram with dev/test (overlap 11.2% → 0.002%).

### Pre-registration: M0 = X1b on Python code (written after launch, before any result was seen)
Hypothesis: the HDC fallback lowers KN5 loss on held-out Python files by ≥ 0.05 nats/token.
Setup: train on all 2.08M train tokens; λ fitted on dev second half; scored on dev first half; seeds 1, 2, 3.
Prediction: gain 0.00–0.03 nats (mean of 3 seeds) → M0 **fails**. Reason: the smoke run shows HDC evidence is
weak where KN backs off, and code adds many unseen identifiers that no fuzzy match can predict.
Refutation of the prediction: mean gain ≥ 0.05 with all three seeds ≥ 0.04.
If M0 fails: per protocol section 8, diagnose (Step A/B), then consider the design's own fallback: drop HDC,
keep the counting core, move on to M1 with better counting (∞-gram, PPM, CTW) as the R0 path.

## 2026-12-25 ~18:15 UTC · M0 attempt 1, seed 1 in; failure procedure started
X1b on Python, seed 1: KN5 3.4231 → KN5+HDC (gated ≤ 2) 3.4200, gain 0.0031 (pre-registered prediction 0.00–0.03: hit).
On back-off positions (10.0%): gain 0.031. HDC everywhere: gain 0.0025 (λ fitted on the other half, slight overfit).
Run cost: wake 17.8 min for 2.08M tokens (≈0.5 ms/token, 3 cores), 1.27M tiles (T2 197k, T3 1.03M, T4 42k), eval 1.7 min.
(Earlier attempt with the keys memory-mapped on disk thrashed the page cache at 1.3–1.8 ms/token and was stopped;
the store now lives in RAM during the run and is saved to /mnt/data at the end.)

Step A (rule out a bug), toy task with a known answer (blocks [a, noise, b, y], y = f(a, b)):
KN5 3.4223 → KN5+HDC everywhere 1.7195 (gain 1.70). The implementation does fuzzy matching as intended.
Side finding: on the toy, KN never backs off below order 3, so the v0.2 trigger "only when back-off ≤ 2" never
fires there (gated gain 0.0). The trigger is a poor proxy for "the exact context has lost information".

Step B (measure the suspect directly): exact brute-force top-8 neighbours instead of LSH, seed 1 store, 2000
scored + 2000 fit positions. Hit rate within θ: T2 0.915 / T3 0.489 / T4 0.662 (LSH: 0.793 / 0.105 / 0.552).
Gains with exact neighbours: gated 0.008, everywhere 0.027 (on back-off positions 0.081).
Diagnosis: the LSH index loses most T3 neighbours (≈5× fewer found), but even a perfect index leaves the gain
far below 0.05. Root cause: on real code, fuzzy neighbours of the context carry little information that exact
counts of the 1–4 previous tokens do not already have. This is the representation, not the index.

## 2026-12-25 19:15 UTC · M0 attempt 2 (D-003 option B) · pre-registration
Hypothesis: used as the design intends (writing while it reads, never frozen), the HDC memory acts as a fuzzy
per-file memory and adds information beyond an exact per-file cache.
Setup: start from the seed-1 store trained on the 2.08M train tokens; read the dev scored half in order with the
wake phase on (evidence recorded before each write); then the fit half the same way. Exact cache as in R-0006
(unigram + bigram, per file). Mixtures fitted on the fit half, scored on the scored half.
Prediction: KN5+HDC-online beats KN5 by 0.15–0.50 nats (it re-learns local repetition); KN5+cache+HDC beats
KN5+cache by 0.00–0.04 → **fail** under the strict rule.
Pass: KN5+cache+HDC ≤ KN5+cache − 0.05 (and KN5+HDC ≤ KN5 − 0.05). Seeds: 1 first; 3 if within 0.02 of the gate.

## 2026-12-25 19:40 UTC · M0 attempt 2, seed 1 result → self-critique
Result (x1c, seed 1): KN5 3.4231; KN5+HDC-online 2.8036; KN5+cache 2.7230; KN5+cache+HDC 2.6145.
HDC adds 0.1085 over KN5+cache → passes the strict rule. My prediction (0.00–0.04) is refuted.
Self-critique (protocol 6.8), what could make this fake:
1. The exact cache baseline is weak: unigram+bigram, reset at each file. The HDC memory has 4–12 token contexts
   and keeps memory across files of the dev stream. A stronger exact cache could take most of the 0.11.
2. Leakage check: evidence is recorded before the write at t (wake_levels_out), keys use only tokens < t, the
   scored half is read before the fit half, mixture weights are fitted on the fit half. No leak found in the code.
### Pre-registration: attempt 2b (same run, stronger exact baseline)
Strong exact cache: dynamic n-gram (orders 1–4) over everything read so far, Witten-Bell recursion on top of the
static KN5, variants per-file and whole-stream; the best on the fit half is the baseline.
Prediction: the strong cache gets 2.62–2.70; HDC adds 0.01–0.06 on top. Pass only if ≥ 0.05 in all 3 seeds' mean
and no seed below 0.04.

## 2026-12-25 20:05 UTC · M0 attempt 2b, seed 1
Pre-registered strong-cache rule: the exact cache variant best on the fit half was per-file (fit 3.035 vs 3.141),
and HDC added 0.0638 over it on the scored half → formally a pass.
But on the scored half the whole-stream exact cache was better (2.5197 vs 2.5788), and HDC added only 0.018 over it.
The halves disagree because they hold different files. Disclosed deviation (decided after seeing this): use the
strongest exact baseline, all exact caches mixed together, weights fitted on one half, scored on the other, both
directions (x1c_check.py). Seed 1: base 2.4940 → 2.4799 (gain 0.014), reverse direction 3.0312 → 3.0056 (gain 0.026);
mean 0.020 < 0.05. Reading: against a fair exact baseline the online HDC memory adds ≈ 0.02 nats. The 0.11 seen at
first came mostly from a weak baseline. Waiting for seeds 2–3 before concluding.

## 2026-12-26 · Vietnamese X1b exploratory run done (R-0011)
Gain 0.0007 nats. Consistent with R-0007 on code. No change to the M0 plan.
Owner feedback: run autonomously end to end and do not stop to ask; only protocol section 9 stops the work.
Proceeding with D-004: attempt 3 (option C).

## 2026-12-26 · M0 attempt 3 · pre-registration (option C, AST / data-flow keys) · R0
What I know: token-window HDC keys add ≤ 0.027 (exact neighbours, frozen) and 0.020 (online) over exact counting.
The original design's claim for code is that T2 (syntax tree) and T3 (data flow) give context that token n-grams
lack. Untested so far.
Hypothesis (refutable): an HDC key bundling causal syntactic state (statement kind, open-bracket stack with what
opened each bracket, enclosing blocks, last tokens' categories, binding class of the last name, line position)
with the last two tokens lets similarity-weighted neighbours predict the next token better than any exact counting
model given the same information.
Causality rule: features at position t come only from text before the start of token t. A Python token that ends
exactly at that offset counts as complete only if its end cannot move (newline, string end, brackets , ; ~);
otherwise it is "partial" and only its class is used. Unit test: features from the full-file tokenizer must equal
features from tokenizing the truncated prefix, on random positions.
Fairness rule (fixed now, before any number): the HDC model must beat the strongest exact baseline **plus an exact
count model on the same syntactic state** (static + online, Witten-Bell back-off state+prev-token → state). Weights
by EM on one dev half, loss on the other, both directions. Upper bound first: exact (brute-force) neighbours over
train + already-read dev positions.
Prediction: syntactic count model adds 0.03–0.12 over the R-0010 baseline; HDC-AST adds 0.00–0.03 on top of that.
Pass (M0): HDC-AST gain ≥ 0.05 over baseline + syntactic count model, mean of 3 codebook seeds, both folds.
If the upper bound is < 0.05: option D (drop HDC from the LM path, ESCALATION.md for M0, counting line to M1).

## 2026-12-26 · M0 attempt 3, seed 1 (x1d.py)
Causality: astfeat.py features match re-tokenized prefixes on 3,000 random dev positions (0 mismatches) after two
leaks were found and fixed by the test: a partial token's class read from the full file ('f' becoming an f-string)
and a partial INDENT (whether the line will be indented deeper). Sketch shortlist found the exact nearest neighbour
in 300/300 recall queries.
Seed 1 (2-fold, EM weights): S over base 0.103; H over base 0.101; **H over base+S 0.040** (0.038 / 0.042).
Best dev loss: 2.494 → 2.339 (scored half). Prediction "H adds 0.00–0.03 over base+S" refuted on the high side;
prediction "S adds 0.03–0.12" held. Still below the 0.05 gate; seeds 2–3 running, no conclusion yet.
First time an HDC component adds information the exact models lack: syntactic state with partial matching.
Owner messages meanwhile: wants the long-run structure tuned toward frontier with very fast training, and asked
whether GPU helps. Answered honestly (no structure guarantees frontier; HDC search is GPU-friendly; compare on equal
hardware). Plan: decide the v0.3 structure from M0 + M1 evidence, not from hope.

## 2026-12-26 · M0 attempt 4 · pre-registration (runs only if attempt 3 fails after 3 seeds) · R0
Same direction as attempt 3 (allowed: attempt 3 improved the best dev score, protocol 6.9). One change: key v2.
Hypothesis: what HDC can do and an exact count table cannot is condition on a *set* and on partial matches of a
longer history. Key v2 = attempt 3's key + tokens t-4..t-6 (votes 4,3,2,2,1,1 for t-1..t-6) + the set of up to 8
latest bound names in the innermost scope (data flow, design level T3), each name one vote, no position.
The exact count model S stays as it was (it cannot use a set), so the comparison is still against everything the
exact side has: base + S. The names feature passed the same causality test (1,500 positions, 0 mismatches).
Prediction: H-v2 over base+S 0.035–0.065 (attempt 3 seed 1: 0.040).
Pass: ≥ 0.05 mean over 3 codebook seeds, both folds, same harness. If it passes, M0 is confirmed per protocol 6.1
with a new seed on the untouched test set (logged in TEST_LOG.md) before it counts.
Guard against the garden of forking paths: v2 is the only variant that will be tried in attempt 4.

## 2026-12-26 · M0 attempt 4, seed 1: unusually good → treated as a bug until shown otherwise (protocol 6.8)
x1e seed 1: H-v2 over base+S = 0.1555 (F→S) / 0.0920 (S→F), mean 0.124. Prediction was 0.035–0.065: refuted high.
Both new features passed the causality test, so the first suspect is fairness, not leakage: key v2 sees 6 tokens of
history while the exact dynamic caches in "base" stop at order 4 (3 tokens), and the dev stream holds near-duplicate
files (e.g. encodings/cp*.py) where any longer-context copy model wins. Exact counting can do that too.
### Pre-registration of the check (before running it)
Stronger exact side with at least the same context: dynamic caches order 7 (per file and whole stream, Witten-Bell on
KN5), static ∞-gram on train (longest match), plus the old components and S. Same EM 2-fold harness.
Rule: attempt 4 counts only if H-v2 still adds ≥ 0.05 over this exact side (mean of seeds), and the gain is not
concentrated in a handful of near-duplicate files (report the share of the gain from the top 5 files).
Prediction: H-v2 over the stronger exact side 0.02–0.08.

## 2026-12-26 · Attempt 4 seed 1 fairness check result (x1e_check.py)
Strong exact side (KN5, bigram cache, dynamic caches order 4 and 7 per file + whole stream, static ∞-gram, S):
2.3166 / 2.9211. + H-v2: 2.2188 / 2.8393. **H adds 0.0978 / 0.0818 (mean 0.090)**. Prediction 0.02–0.08: refuted high.
Top-5 files carry 50–57% of the summed gain, but they are large files; without them the per-token gain is
0.0952 / 0.0734. Top files include encodings/cp866/cp864/cp437 (near duplicates, 0.09–0.20 per token) and ordinary
modules (statistics, traceback, shutil, re/_parser: 0.08–0.12). So the gain is broad, not a duplicate artefact.
Seed 1 passes the pre-registered check. Waiting for seeds 2–3, then the test-set confirmation (protocol 6.1).

## 2026-12-26 · Pre-registration: M0 test confirmation (protocol 6.1), to run after seeds 2–3 if they hold
Script x1t.py, fixed before seeing any test number: key v2, new codebook seed 4, k = 32, τ = 128; weights fitted by EM
on all dev positions (seed-1 HDC arrays) for the strong exact side and for strong exact + H, applied unchanged to
test (positions 48..end of test.bin, 285,825 tokens). Memory for HDC and S = train + test read so far.
Pass: H adds ≥ 0.05 nats on test. Prediction: 0.05–0.11. This is test run 1 of at most 2 for M0.

## 2026-12-26 · Owner direction: compact files
Recorded in research/compact-files.md (rules, techniques, C0–C4). It fits what M1 already measures: m1eval will
report model size per block next to bits/byte from now on, so C0 is free once M1 runs. No change to M0.

## 2026-12-26 · dedup fix
First prep run stalled in the LSH bucket loop on Vietnamese Wikipedia: bot-made species stubs fill buckets with
thousands of members and the pairwise Python loop is quadratic. Fix: vectorised check against at most 256 earlier
kept members per bucket. 60k vi wiki docs now take 23 s; 35% are flagged near-duplicate (sampled: template stubs
"X là một loài thực vật có hoa trong họ ..."), 34% of characters. Removing them is the intended anti-bloat effect.

## 2026-12-26 · M1 dev eval: memory
First run OOM-killed at KN5 (numpy build, 5.6 GB RSS). KN2 rewritten with numba hash tables (tests pass, same loss).
Second run: KN4 50 s, KN5 81 s, then KN6 pushed available RAM under 700 MB and the guard (memguard.sh) stopped it.
The owner's other services hold ≈ 9.6 GB, leaving ≈ 5.5 GB. Decision: M1 dev uses KN4/KN5; longer contexts come from
the ∞-gram. KN6 is noted as limited by this machine's RAM, not by the method.

## 2026-12-26 · Accelerator attempt (owner asked for Colab TPU)
colab-cli: v5e1 503, v6e1 not entitled, T4 503. Colab web on the owner's Chrome: "no TPU backend available".
Colab web on winbox (HumanInput): "cannot connect to TPU/GPU due to usage limits". Free quota is used up on both
accounts; paid options not used (CLOUD_BUDGET 0). knn_gpu.shortlist_jax is ready (matches torch 300/300 on CPU);
x1d --device jax runs it. colab_retry.sh keeps trying v5e1/T4 every 15 min for 8 h.

## 2026-12-26 · Pre-registration: M1 test confirmation (test run 1 of 2)
Same scripts, no change: m1eval.py --split test --orders 4,5; m1_tfeval.py on tf5.pt and tf60.pt with --split test.
Pass: KHAM v0.3 doc-only below the best n-gram/∞-gram in all four domains. Prediction: gains 0.05–0.6 bits/byte,
code largest. Transformer gap reported as measured.

## 2026-12-26 · M2 start: where we stand
The M1 model is a next-token scorer trained on 2.1M tokens of Python stdlib (code part). Writing a function that
passes hidden tests needs: (1) a generator (sampling from KHAM conditioned on the prompt), (2) a sandbox runner,
(3) search with verification against the examples written in the prompt's docstring (part of the input, allowed),
(4) far more licensed code data, decontaminated against HumanEval/MBPP at 13-grams.
First step (measure before improving): build the EvalPlus harness + sandbox, run the plain KHAM sampler, get the
honest starting pass@1. Prediction: 0–2% HumanEval+.

## 2026-12-26 · M2 process fix
I scored full HumanEval+ three times without a dev split (TEST_LOG). Split now: sha1(task_id) % 2 == 0 → dev,
else test. All further development runs use --split dev only.

## 2026-12-26 · GitHub macOS runner
The owner asked for a new repo + GitHub-hosted macOS runners for compute, then asked for it to be public (public repos
get unlimited standard runner minutes). Repo: github.com/ducminh1110/kham (public; scanned for secrets and private
details before). This changes the earlier "proprietary runtime" direction: the code and records are now visible.
Workflow .github/workflows/m2.yml (switched to ubuntu-24.04-arm on the owner's request: 4 vCPU, 16 GB): M2 search under bubblewrap (no network, writes only to out/), scored with
EvalPlus, dev half by default. Priors shipped gzipped in assets/ (built from permissively licensed code, DATA.md).

## 2026-12-26 · MBPP+ scoring OOM on the local machine
Scoring m2_mbpp_dev_prior locally: one evaluated solution grew to ~2.4 GB, the kernel OOM killer killed it (and a
user-session dbus-daemon); EvalPlus aborted with BrokenProcessPool, no score. The owner's services (gpu-host) stayed up.
From now on M2 search + scoring run on the GitHub ARM64 runner (16 GB, isolated from this machine's services).

## 2026-12-26 · Compute check on D-009 (owner asked "is this still KHẢM?")
Honest accounting: KHẢM's own learning for M2 (KN counts, PMI prior, sketch mining) costs ~1 CPU-hour in total.
The minGRU plan (16 runners × 50 min × 6 rounds ≈ 80 runner-hours) would make the gradient part > 95% of training
compute, far over the R2 cap (≤ 20%). That is R3-scale compute, not R2. Correction: round 1 (already running) finishes
and is measured as a probe; automatic chaining is stopped. The neural part continues only if round 1 shows it adds
verified solutions on dev, and then sized so KHẢM stays the core (counted in RESULTS with compute shares).

## 2026-12-26 · Pre-registered prediction for R-0051 (48k GitHub tiles + skills tiles, then sleep phase)
Same settings as R-0050. Prediction: base tests +3 to +8 tasks per dataset, plus tests +0 to +3 (HE+ 12–15/85,
MBPP+ 40–44/183). Reason: R-0048 showed that more tiles mostly add chance fits; the 400 repos are general software
(web back ends, tools), less task-like than the algorithm corpora, so few new right answers. Risk: retrieval top-300
from 4× more tiles can push the right tile out (score could drop). Refuted if plus rises by ≥ 5 on either dataset
(more than predicted) or falls by ≥ 3.

## 2026-12-26 · Leakage caught (R-0051)
A jump from 14% to 61% HE+ was treated as a bug first (protocol 6.8). Source audit showed a skills collection that
ships another system's HumanEval answers. Lesson: broad crawling makes leakage likely; decontaminate by provenance
(paths, ids, entry-point names), not only by n-gram overlap with canonical solutions, and audit sources of every pass.

## 2026-12-26 · D-014 start: task understanding, pre-registered (R-0053)
Failure audit of R-0052 MBPP: 20 base-only passes, 18 from tiles: right shape, wrong meaning (Fibonacci tile for
"jacobsthal" though the text lists the sequence; XOR tile for "appears only once"; all() tile for "any value").
Two generic changes: (a) seq_ex: a sequence listed in the text becomes extra examples when its index offset agrees
with the given asserts; (b) tile_pick text: among fitting robust tiles take the best word match to the task instead of
the most-agreed behaviour. Prediction vs R-0050 (12/40): (a) +0..+2 MBPP, 0 HE; (b) −2..+3 each. Refuted if (b)
moves either set by ≥ 4.

## 2026-12-26 · D-015 composing pieces, pre-registered (R-0059)
Tiles retrieved for the task (top K per arity) become primitives T0../B0.. in the enumerative search: direct calls,
element maps/filters/aggregates over list parameters, and as unary steps in deeper levels. Solutions carry the tile
definitions as closed factories. Prediction vs R-0056 (11/43): MBPP +0..+4, HE 0..+2; risk: chance fits from the
bigger search space (−2). Refuted if either moves by ≥ 5.

## 2026-12-26 · Next: search depth (R-0061)
With choice near its ceiling and coverage not closable by harvesting, test whether the enumerative half is
budget-bound: 3× evaluations (360k, wall cap 60 s). Prediction: +0..+3 tasks per set (enumeration finds short
expressions; deeper levels add mostly chance fits).

## 2026-12-27 · Pre-registered prediction for R-0065 (KHAM-R2 v1 samples as last fallback, dev)
Samples: 64 per task, 66% parse. Prediction: HE+ 11 → 11–13, MBPP+ 43 → 43–46 (the generator is small and
trained ~2 epochs; most samples are syntactically plausible but semantically wrong). Fail: any drop (the fallback
only runs when tiles and enumeration found nothing, so a drop would mean a bug).

## 2026-12-27 · R-0065 result and R-0066 pre-registration
R-0065 (KHAM-R2 v1 samples as fallback): HE+ 11, MBPP+ 43, unchanged. Samples are mostly not valid bodies
(HumanEval/72: 0/64 parse; the model continues the docstring). The generator is too weak to add solutions.
R-0066: 919 distilled tiles (D-017, first ~2,300 tasks) merged into the R-0050 store (11,918 tiles). Prediction:
HE+ 11 → 11–14, MBPP+ 43 → 44–50 (the distilled tasks are generic utility functions; MBPP is closer to them).
Fail: no change on both; then tile retrieval of distilled tiles must be checked before distilling further.

## 2026-12-27 · R-0067 pre-registration (invented exercises, interim)
Store: R-0050 + 1,168 docstring-distilled + 4,035 invented-exercise tiles (16,202; builder dropped 140 functions
for 13-gram overlap with canonical benchmark solutions). Prediction: HE+ 11 → 12–16, MBPP+ 43 → 46–55.
Audit must show the new passes come from corpus_invent files whose descriptions are not benchmark paraphrases
(spot-check every passing invented tile by hand against the task text).

## 2026-12-27 · R-0068 pre-registration (invented exercises, 17k tiles)
Store funcs_di2: R-0050 + 1,168 docstring + 14,218 invented (135 topics) + 2,793 invented (30 rule-based topics) =
29,178 tiles; builder dropped 501 teacher functions for 13-gram overlap with canonical solutions.
Prediction: MBPP+ 55 → 56–66; HE+ 10 → 10–14. Risk: more near-duplicate tiles crowd the 600-candidate window
(R-0052 showed a bigger store can score lower). Fail = MBPP+ below 55.

## 2026-12-27 · R-0071 recorded; R-0072 pre-registration (agreement across distilled samples)
R-0071 (tile_pick agree, di3, window 1200): HE+ 19/85 (22.4%), MBPP+ 55/183. vs hybrid (R-0070): HE +1 (HumanEval/25),
MBPP −3 (129, 131, 605). Found: repo() treats all of corpus_invent as ONE source, so agreement between independently
generated and separately verified distilled functions is ignored. R-0072: --agree_files 1 (each distilled file its
own source) with hybrid caps 2 and 3. Prediction: HE 18–21, MBPP 58–62. Fail: both below R-0070.

## 2026-12-27 · R-0075 pre-registration: --max_fit 24 / 48 (agreement over more fitting tiles)
Prediction: MBPP+ 58 → 60–66, HE+ 19 → 19–21. Fail: both ≤ R-0072.

## 2026-12-27 · R-0081 pre-registration: store di4 = di3 + 3,660 tiles from invention run 3 (403 teacher topics)
Prediction: HE+ 19 → 19–21, MBPP+ 59 → 59–63 (R-0069 showed saturation from more invented tiles on old topics;
new topics may add a little). Fail: both lower than R-0075.

## 2026-12-27 · R-0083 pre-registration: learned tile choice (m2choice.py, self-made training only)
Train: 338 self-made tasks with fits (123 where choice matters); 2-fold CV inside train: hybrid 165 → learned 174.
Predictions: self-made val (400): 93 → 95–100. Benchmark dev: HE+ 20 → 19–21, MBPP+ 57 → 58–63.
Fail: val ≤ 93 or MBPP+ < 57.

## 2026-12-27 · AMD Token Lab limit: at most 4 concurrent requests per key
invent5 (10 workers) + invent6 (15 workers) stalled on HTTP 429 ("at most 4 concurrent requests per key") with long
backoffs. Both stopped; one run restarted (invent5b, snippets from 2420, 4 workers): ~21 verified exercises/min.
Budget so far 0.43 of 5 points for ~3,000 exercises → room for ~30k more. Next store rebuild at +3,000 exercises.
MI300X: next session waits until teacher exercises reach ~15k (a third of the generator's data), then sample first,
resume from /mnt/data/kham/m2/gen/amd/ck_s2.pt.

## 2026-12-27 · Teacher seeds widened
The 3,000-seed pool (snippets.jsonl) was being cycled a second time. New pool snippets2.jsonl: 20,000 other licensed
functions (funcs.txt, 120–1500 chars, not in the first pool). AMD run → corpus_invent7 (4 workers, ~30 verified/min),
tokenrouter run → corpus_invent8 (second half of the pool). Next store rebuild at +4k exercises.

## 2026-12-27 · Gap-targeted teacher (active curriculum, no benchmark data)
KHẢM (di8) solves 244/742 of the self-made TRAIN exercises (selftrain.jsonl; selfval untouched). The 498 failures'
reference functions become teacher seeds (gap_snippets.jsonl), 3 calls each (1,494 calls) → corpus_gap1, AMD key.
The general AMD run (corpus_invent7) is paused at call 375 (restart with --start 375). Prediction: gap tiles raise the
self-made VAL score more per tile than general tiles did (di3 93 → di8 116 on val, from about 12k general tiles); effect on
HumanEval+/MBPP+ dev: 0..+3. Validation stays on selfval (different exercises) and dev.

## 2026-12-27 · Pre-registered: tile repair (R-0101)
Owner: "why can't KHẢM think up solutions itself?" First own-synthesis step in KHẢM style: when no tile fits the
examples, try single-site AST edits (operator swaps, int ±1, 0↔-1 index, min/max-type swaps, sorted reverse
toggle, `not` on return) of the top-30 word-ranked tiles; a mutant that fits all examples (and is robust) is used.
Prediction: +0..+2 HE, +1..+4 MBPP on dev; risk: chance fits on 1–3 examples (watch losses: should be 0 because
repair only runs when nothing fitted). Reports will count "solved by repair" separately.

## 2026-12-27 night · Plans as a tile source
R-0112: plan helpers (verified step-level functions with one-line docstrings) gave the HE gain that met the dev bar;
the plan route itself (R-0111) did not. Scaling plan generation: corpus_plan1 (AMD, seeds 0–5999) and corpus_plan2
(tokenrouter, seeds 6000–11999). Next store di12 when ~2k more plans and the rest of gap2 are in; prediction for di12:
selfval +2..+5, MBPP+ +0..+3, HE+ ±1.

## 2026-12-27 late · Pre-registered: choice learned at scale (R-0117)
Store route saturated (R-0116). The verified choice gap on MBPP dev is ≈ 13 tasks (R-0113). R-0110 failed with 126
hard-negative tasks. Plan: ~5,000 self-made tasks from teacher exercises (selfval sources excluded) → fit dumps on
di11 → sandbox labels → retrain the matcher (m2enc.py) with hard negatives at scale → evaluate choice on sv_labeled.
Prediction: hybrid 89 → 92..96 on selfval tasks with fits; if < 91, drop learned choice for good.

## 2026-12-27 night · Pre-registered R-0118: description constants
MBPP dev has 55 tasks with only wrong fits; many are yes/no with one example ("divisible by 11", "length is odd").
--text_consts 1 adds integers written in the description to the search constants; --const_first 1 lets a yes/no task
with ≤ 2 examples take an expression that uses such a constant before tiles. Generic (rule 7.3: any number in any
description). Prediction: MBPP+ +1..+4, HE+ ±0, selfval ±1.

## 2026-12-27 night · Pre-registered R-0119: KHẢM-S1 loop synthesis (owner: "make it think up solutions")
m2fold.py builds accumulator loops (init / for x in seq / optional if / acc = step / post) from small expressions,
pruned by behaviour, simplest first, checked on the examples — no store lookup. Toy checks: counts vowels, factorial,
sum of elements > k, reverse found in < 5 s. Used only when tiles and expressions fail (--fold 8). Reported apart:
FOLDFIT tasks are solved by synthesis, not retrieval. Prediction: selfval +2..+6, MBPP+ +1..+3, HE+ ±1.

## 2026-12-28 · Pre-registered R-0120: KHẢM-S1b loop shapes (early exit, pairs/substrings, digits) + Occam ranking
Self-discipline (owner asked "are we teaching it by rote?"): two conditions first written after reading MBPP dev
failures (alternating digits, digit-sum of substring) were removed before any run; only generic shapes remain.
Rule from now on: a new mechanism must not lose on selfval before it is counted on dev. Prediction: selfval +1..+5,
HE+ 23 ±1, MBPP+ +1..+4.

## 2026-12-28 · Pre-registered R-0122: KHẢM-S2 template filling with abstracted constants (--tfill 6)
Offline on the 275 selfval tasks still unsolved: 32 fits, 2 correct on hidden checks (fallback only, so the 30
wrong fits cost nothing). Prediction: selfval +1..+3; HE+/MBPP+ +0..+2.

## 2026-12-28 · Pre-registered R-0123: two-step template plans (--tcompose 1)
Offline on 273 unsolved selfval tasks: 53 fits (+21 over single fill), 1 new correct (self/113,
`sorted(list(a)+list(b), key=str.lower)`-like). Low precision, fallback only. Prediction: selfval +0..+2, dev +0..+1.

## 2026-12-28 · Pre-registered R-0124: MDL tile choice (--tile_pick mdl)
MBPP dev has 19 tasks with a right fit not chosen; chosen tiles there are often long and full of domain literals.
Offline: large self-made set 672 → 678, selfval 89 → 89 (weights set once by hand, not tuned on dev).
Prediction: MBPP+ 68 → 68..71, HE+ 23 ±1. Adopt only if neither dev number falls.

## 2026-12-28 · Pre-registered R-0125: two-tier store (--funcs_fb funcs_fb12: 4,313 tiles of di12 not in di11)
di12 lost tasks because new tiles displaced right picks; as a fallback they cannot. Prediction: HE+ 23..24,
MBPP+ 68..70, selfval ≥ 127. Adopt if no dev number falls.

## 2026-12-28 · Why choice rules do not transfer, and the next test (R-0126)
Four choice rules gained on self-made tasks and lost on dev (R-0083/0117/0121/0124). Self-made tasks give 3
examples; MBPP gives 1. With one example the set of fitting tiles and the kinds of chance fits differ. Next:
re-dump fits for 1,000 self-made tasks with --n_ex 1 (benchmark shape, no benchmark content), label on hidden
checks, retrain the chooser there, check on selfval with --n_ex 1, then dev. Prediction: learned choice beats
hybrid by ≥ 3 on selfval n_ex 1 and MBPP+ ≥ 69; otherwise learned choice is closed for M2.

## 2026-12-28 · Pre-registered R-0127: KHẢM-S1c — comprehension shape + sub-goal splitting (--fold_split 1)
Toy checks: sum-and-product (tuple split into two folds), derivative `[i*x for i,x in enumerate(xs)][1:]`, vowel
count found in < 2 s. HumanEval prompts carry several docstring examples, so synthesis is less ambiguous there than
on MBPP. Prediction: HE+ 23 → 24..26; MBPP+ 68 ±1; selfval ≥ 127.

## 2026-12-28 · Pre-registered R-0128: comprehension shape + digit-wise conditions (all/any over digits,
palindromes) and empty-safe posts (max/min … if … else None, mean). Toy: unique-odd-digits filter found.
Prediction: HE+ 24..25, MBPP+ 68 ±1, selfval ≥ 127.

## 2026-12-28 · Bug found (R-0129): example inputs mutated in place
Debugging why HumanEval/104 and /62 got no answer although the comprehension route solves them in 3 s: candidate
expressions run in-process during the expression search (e.g. list.pop) mutated the parsed example inputs, so the
later template and synthesis routes saw wrong examples ([15, 33] instead of [15, 33, 1422, 1]). Fix: a deep copy
of the examples is taken once and restored before each later route. Locally both tasks now get answers.
Prediction: HE+ 24 → 25..28, MBPP+ 68..70, selfval ≥ 127.

## 2026-12-28 · Pre-registered R-0130: mutation-safe expression search
The same in-place mutation also hits the expression search itself: after a mutating candidate (pop/sort/…) every
later candidate is judged on changed inputs. Candidates whose text contains a mutating call now run on deep copies.
Prediction: small gains (+0..+3) on both dev halves; selfval ≥ 127.

## 2026-12-28 · Pre-registered R-0131: KHẢM-R1, the own minGRU model as a task reader (m2lmscore.py)
Owner asks for real task understanding. The from-scratch minGRU (no transformer, no borrowed weights; R-0099 it
failed as a writer) is used as a reader: among programs that fit the examples, prefer the one whose body the
model finds most likely after `def name(params): """description"""`. Measured offline on MBPP dev with the stored
oracle labels (di11 dump R-0113), two fixed rules, no tuning: lm_only, agree_then_lm. Checkpoints s6 (general
code) and s7 (teacher exercises). Prediction: agree_then_lm beats current by +2..+6 on MBPP; lm_only ±.
If it gains, the same rule is run on both dev halves through the normal pipeline before adoption.

## 2026-12-28 · Pre-registered R-0132: a synthesis-only benchmark, and the text as a guide for synthesis
New measuring stick that never touches dev: 800 self-made tasks (choicetrain sources, not selfval), tiles off,
only KHẢM's own synthesis (split / comprehension / shapes / loops), 3 examples, first program checked on hidden
pairs. Two runs: plain (Occam order) and prior (fits reordered by the description's word↔code relations, PMI from
R-0121). Here the text decides what to build, not which stored tile to take. Prediction: plain correct ≈ 3–6% of
tasks with precision ≈ 20–35%; prior +10..+30% relative on correct at equal fits.

## 2026-12-28 · Pre-registered R-0133: behaviour voting (KHAM-V1)
Chance fits are the problem (R-0132). Idea from AlphaCode clustering / CodeT, done KHẢM-style by running code:
collect every program from all synthesis routes, run them on inputs made by perturbing the example inputs, group
by behaviour, take the biggest group. A chance fit is idiosyncratic; the intended behaviour is reached by many
different programs. Measured on the 238 benchmark tasks with a fit (same tasks, same hidden checks).
Prediction: correct 30 → 36..45.

## 2026-12-28 · Pre-registered R-0134: KHAM-F2, a learned task reader (requirement frame)
Owner: make KHẢM understand the task the way big models do. PMI word↔piece counting failed (R-0121, R-0132).
Next step up, still no transformer: a fastText-style reader (hashed words + word pairs → 128-d bag → 256 hidden →
one sigmoid per code piece), trained from scratch on ~50k verified teacher exercises (selfval/choicetrain sources
excluded, 10% held out by file). It reads a description and predicts the solution's frame: which operations,
methods, comparisons, loop / comprehension / dict / set shapes it should contain.
Test 1 (held out): true code vs a random other code and vs the code of the most similar description; predicted
accuracy frame ≥ 0.90 random, ≥ 0.70 hard; PMI clearly lower on hard. Test 2: use it to choose among behaviour
groups on ct_labeled (no dev).

## 2026-12-28 · Pre-registered R-0135: the reader as a chooser, offline first
R-0134b beat PMI on held-out matching. Offline, before any dev run: (1) ct_labeled behaviour groups — hybrid vs
agree-cap-3-then-reader vs reader alone; (2) R-0131 MBPP dev dumps (135 tasks, current 63, oracle 80).
Prediction: agree_reader ≥ hybrid + 2% on ct; MBPP agree_reader 63 → 65..70. A dev run only if (2) ≥ 66.

## 2026-12-28 · R-0136 started: English wake phase at scale on GitHub runners
FineWeb-Edu sample/100BT (140 files, 286 GB parquet, ~100B GPT-2 tokens) split over 20 runners × 3 processes;
each process counts target(30k) × context(4k) co-occurrences (±5 words) for up to 300 minutes and uploads only the
count matrix. Local speed test: ~0.4M words/s per process. Expectation: tens of billions of words read in one run.
Merged counts → PPMI → SVD word vectors, measured by their use in the task readers (R-0134b, R3), not by themselves.

## 2026-12-28 · Wake-phase queue (owner: "DẦN DẦN MÀ TẢI CẢ VỀ MÀ TRAIN")
After FineWeb-Edu 100BT: English-PD (78B words of public-domain books), Pile-uncopyrighted, FineWeb-Edu 350BT,
Common Corpus parts 1–2 (English rows only). Each run: 20 runners, counts only, raw text never stored.
Local: Wikipedia + Gutenberg parquet counted on this machine, raw files deleted after each count file is saved.
Disk overflow goes to private repo kham-data (stash.sh).

## 2026-12-28 · R-0136 pre-registration: KHAM-R3 minimal-pair reader (m2pairread.py)
Data: sandbox-checked one-site mutants of verified teacher solutions (m2pairs.py; selfval/choicetrain sources
excluded; held out by exercise file). Control: code-only table (habits, no reading). Prediction: control ~0.60–0.70
held-out pairwise accuracy (habits like `<` over `<=`); reader ≥ control + 0.08, largest gains on call (min/max,
any/all), drop:not and cmp. If reader − control < 0.03 the description adds nothing and R3 is refuted.
Then offline choice on ct_labeled and the MBPP dumps as in R-0135 (dev run only if MBPP ≥ 66).
D-025 (D-023 overlap): pairs are built only from teacher exercises, never from benchmark tasks; benchmark text is
only read at scoring time.

## 2026-12-28 · R-0137 pre-registration: KHAM-KL v0 on Reasoning Gym (rg_solve.py)
30 task types, eval 1,200 items (seed 1), train ~11.9k (other seeds, exact duplicates removed). Reading v0 =
numbers as slots; learning = KHẢM synthesis on 6 train items, kept if ≥ 95% on 60 more; verifier = score_answer.
Prediction: 4–8 of 30 task types mostly solved (gcd, lcm, basic sums, leg counting needs a word table → fails),
total 15–25% of eval. Tasks needing word reading (letters, names, relations) fail in v0 — that gap is the point.

## 2026-12-28 · R-0138 pre-registration: Reasoning Gym reading v1 (template slots, rg_dream1.py)
Template = tokens in ≥ 90% of a task's training questions; slots = the other token runs, typed. 47 groups.
Prediction: 80/1200 → 160–280 (adds spell_backward, chain_sum/basic_arithmetic via eval-like sketches if any,
letter_counting, gcd/lcm, fraction_simplification maybe). Failure mode to watch: slots that mix template words.

## 2026-12-28 · R-0139 pre-registration: R3 as a repair chooser
For each task where the picked program passes the visible examples, make one-site mutants (m2pairs sites), keep
the ones that also pass the visible examples, and replace the pick only if R3 prefers a mutant by margin > 1.0.
Offline on the R-0131 MBPP dumps (oracle labels need hidden tests: run the label step in the sandbox).
Prediction: few changes (≤ 10 of 135 tasks), net +1..+3. Below 0 → drop.

## 2026-12-28 · R-0140 pre-registration: word meaning from 76.6B words in retrieval
en_merge.py: FineWeb-Edu 100BT (74.5B words, 20 runners) + Gutenberg part (2.1B), pruned (< 5), PPMI, SVD 256.
SimLex-999: 0.205 (old lang_en, small corpus) → 0.345. Swap only the asset (--langfile lang_en_big.npz), same
--expand 3 / --expand_min 0.45. Prediction: selfval 127 → 127–131; dev HE+ 26 ± 1, MBPP+ 68 → 68–71.
Adopt if selfval ≥ 127 and dev sum ≥ 94 + 1.

## 2026-12-28 · R-0140b pre-registration: concatenated spaces (code-adjacent + general), SimLex 0.309
Prediction: dev back to ≥ 94 (old neighbours dominate where they exist) and +0..+2 from rare words; adopt only if
dev sum ≥ 95 and selfval ≥ 127.

## 2026-12-28 · R-0141 pre-registration: --sketch 5 (hand-written math sketches + mined subset)
Why: the gcd/lcm/comb kinds of task fail because the hand-written math sketches live only in --sketch 1, which drops
the mined templates. Mode 5 runs both. Prediction: dev HE+ 26 → 26–27, MBPP+ 68 → 68–71; selfval 127 → 127–130.
Adopt if dev sum ≥ 95 and selfval ≥ 127. Risk: the extra L0 pool eats budget and loses 1–2 tasks.

## 2026-12-28 · R-0142 pre-registration: RG reading v3 (expression and number-list spans) + --sketch 5
Generic span rules (rg_dream3.py); reader family per task chosen on train items only. Prediction: 215 → 215–300;
gcd/lcm from sketch 5 (+40..80); arithmetic only if a tile or primitive evaluates an expression string (uncertain).

## 2026-12-28 · Owner's websites + archive.org books counted (wake phase)
Snapshot of the polite crawls (28,043 pages from ~18 sites with text: wordnik, newsela, commonlit, britishcouncil,
englio, engligo, ozdic, ldoceonline, writing centres, …) + 455 archive.org public-domain books → 45.9M words,
3,014 duplicate docs skipped (cross-corpus fingerprints). counts/snap_sites_archive.npz; fps added to seen list.
Several seeds still give 0 pages (JS-rendered sites); crawls keep running, later pages get counted in the next snapshot.

## 2026-12-28 · R-0143 pre-registration: --recalias (recursive tiles keep working after renaming)
1,105 of 59,483 tiles call their own original name; renamed to _tile they always fail. Prediction: dev +0..+2 (few
benchmark tasks need recursion from a tile), RG basic_arithmetic/chain_sum may gain if an evaluator tile fits.
Adopt if dev sum ≥ 95 and selfval ≥ 127.

## 2026-12-28 · KHAM-LL (library learning) pre-registration — owner: "train it to reason, compose many steps"
Lesson of R-0119..R-0123: wide composition (fold, tfill, tcompose) makes chance fits on 1–3 examples. Fix the setting,
not the search: run the WIDE search only on training tasks that have hidden checks (742 selftrain tasks; RG train),
keep only programs that pass the hidden checks, and add each as a new tile carrying its task's words (a learned skill).
At test time KHẢM retrieves these verified compositions by meaning instead of searching wide on 1 example.
Round 1 = selftrain with --tcompose 1 --fold 8 --tfill 6 --sketch 5 --recalias 1, budget 20, exclude_own.
Prediction: ≥ 40 new verified compositions (not existing tiles); selfval +2..+6; dev +0..+2. Refuted if selfval ≤ 128.

## 2026-12-28 · Store di13 and R-0144 pre-registration
di13 = di11 (59,483) + 29,057 new tiles from Stack Overflow (CC BY-SA, Python answers), Python 3.15 docs (PSF) and
invent8 continued; 203 benchmark-overlap functions dropped by the 13-gram check. Total 88,540.
Prediction: dev HE+ 26 → 26–28, MBPP+ 68 → 68–72 (most MBPP failures have no fitting tile); selfval 127 → 127–132.
Adopt if dev sum ≥ 95 and selfval ≥ 127. Risk: more tiles = more chance fits on 1 example (choice gets harder).

## 2026-12-28 · Research survey (research/reasoning-survey-2026-12-28.md) and R-0145 pre-registration
Owner asked for more ways to make KHẢM reason; a web survey ranked methods. Literature agrees with R-0132: with 1–3
examples a wider grammar overfits (Padhi et al. CAV 2019; λ² needs a median of 8 examples); systems that work from ~1
example shrink the space per task. Top 3 to try: (1) hypothesis-count gate + leave-one-example-out (LOO),
(2) behaviour-only choice features (Ellis & Gulwani 2017), (3) RG input/output adapters around existing tiles.
R-0145 (offline, first): on the 238 synthesis-benchmark fits, accept a fit only if synthesis on each 2-example
subset predicts the left-out example. Success: precision of accepted fits ≥ 40% (now 12.6%) keeping ≥ 20 of the 30
correct (survey said 24; the table has 30). Refuted if precision gain < 10 points.

## 2026-12-28 · Pre-registered R-0148: whole-store scan as a fallback where retrieval finds nothing
R-0147 showed retrieval misses stored procedures. On selfval tasks where the di13 run found no program, run every
tile on the 3 visible examples (same scan, same adapters, eval/exec tiles excluded), take the first fit in store
order, check on hidden pairs. Nothing is displaced (those tasks had no answer). Prediction: fits on 30–50% of those
tasks, correct on 15–35% of the fits → selfval +5..+15. If net ≥ +5, port the fallback to M2 dev (MBPP coverage).

## 2026-12-28 · Pre-registered R-0149: whole-store fallback on M2 dev (default di11 pipeline + --scan_file)
Fits precomputed once by store_scan.py from each dev task's visible examples only (never the hidden tests), store
di13, eval/exec tiles excluded, top 200 per task in store order. Used only where the default pipeline finds nothing.
MBPP has 1 visible example per task, so chance fits are likely. Prediction: MBPP+ 68 → 69–73, HE+ 26 → 26–27
(R-0148 precision 28% at 3 examples; expect lower here). Adopt if dev sum rises by ≥ 2 with no task lost.

## 2026-12-28 · Pre-registered C0: whole-store coverage census (D-026 step 0)
Run every di13 tile (88,540, eval/exec excluded) on the visible examples of all 183 MBPP dev and 85 HE dev tasks
(sbx/store_scan.py, adapters as R-0147), then check every fit on base+plus hidden inputs (oracle, analysis only).
Compare with R-0113 (di11 pipeline: 80 MBPP tasks with a correct fit). Coverage curve: tasks with a correct fit
when only a random 25/50/100% of tiles is kept (3 seeds).
Prediction: MBPP tasks with a correct fit anywhere in the store 80–86, i.e. ≤ 6 more than retrieval finds;
retrieval is not the main bottleneck. Agent 2's lines: success ≥ 6 new tasks with a correct fit; refuted < 3.
Curve: still rising at 100% (missing programs, not missing retrieval).

## 2026-12-28 · Pre-registered R-0152: blocked routes (agent 6, Core v2 C; analysis only)
Same default dev settings but tiles off (retr 0): expression search, template filling, fold and sketches run on
every task, including the ones where a (wrong) tile fits and blocks them today. Per task, compare with the default
run (R-0129 settings): tasks where the default is wrong and the no-tile run is right = right answers the blocked
routes would have produced. Prediction: 3–8 such MBPP dev tasks, 0–2 HE. Gate for building challenge_fit: ≥ 5 MBPP.

## 2026-12-28 · Pre-registered R-0153 (same-store retrieval columns) and R-0154 (0a reading ceiling)
R-0153: di13 store, MBPP+HE dev, default settings with --oracle 24 (V: right tile among the fits passed to the
chooser) and --oracle 1200 (R: right tile among all fitting tiles of the top-1200 retrieval). With R-0151's S:
prediction S−R (lost to retrieval) 5–12 MBPP tasks; R−V (lost to the 24-fit cap) 2–6. If S−R ≥ 6, retrieval work
is justified on the same store; if < 3, it is not (agent 2 lines, now same store).
R-0154 (diagnostic only, D-026 0a; outputs never enter KHẢM, its stores or training data): the 67 self-made tasks
whose fits include right and wrong ones (sv_labeled). Teacher (DeepSeek-V4.1-Flash, MIT) is shown up to 8 shuffled
candidates (sources hidden, ≥ 1 right) with (a) description + examples, (b) examples only, and picks one.
Prediction: (a) 75–90% right; (b) within 10 points of the random baseline (share of right among shown).
Reading: if (a) − (b) ≥ 25 points, the text decides most ambiguous cases and reading is worth building; if < 10,
the information is mostly not in the text and choice must come from elsewhere (probes, priors).

## 2026-12-28 · Pre-registered R-0155: fit cap 24 → 48 (R-0153: 4 wrong MBPP tasks lose the right tile to the cap)
Selfval first (di13 settings of R-0144, only --max_fit 48). Prediction: selfval 129–134 (R-0144: 131); dev MBPP
+0..+3. Run on dev only if selfval ≥ 131; adopt only with paired net ≥ +3 on dev and no HE loss.

## 2026-12-28 · Pre-registered R-0158: M-A v0 (m2ma.py, --ma 1 after tiles / --ma 2 before tiles)
Smoke on the 75 list→list 0b tasks: --ma 2 +3/−4 (chance fits on 1-example tasks override right tiles), --ma 1
+1/−0. Full runs: 0b dev and selfval for both modes. Prediction: --ma 1 0b +0..+3, selfval +0..+3, no losses > 1;
--ma 2 net ≤ 0 on 0b. Dev runs only for a mode with 0b net ≥ +2 and selfval ≥ 131; adoption needs dev paired
net ≥ +3 with no HE loss.

## 2026-12-28 · Pre-registered R-0159: agreement cap 3 → 6 / uncapped (di13)
Offline on the 86 ambiguous 0b tasks: hybrid (cap 3) 45, uncapped agreement 49 (+4). Cap 3 was chosen on store
di3 (R-0072, 8× smaller); teacher files now count as separate sources. Runs: 0b, selfval, dev for cap 6 and 99.
Prediction: 0b +2..+5 for 99; dev MBPP −2..+3. Adoption: dev paired net ≥ +3, no HE loss, 0b ≥ baseline.

## 2026-12-28 · Pre-registered R-0160: M-C v0 spec-anchored one-site repair (m2mc.py, --mc 1)
Edits only what the text names: comparator inclusiveness (at least / or equal / strictly …) and an integer from
the description replacing a different literal; kept only if the edited tile still fits the visible examples and
behaves differently on probe inputs. Prediction: fires on 3–10% of tasks; selfval −1..+3; dev MBPP+ 0..+3,
HE 0..+1. Adoption: dev paired net ≥ +3, no HE loss, selfval ≥ 131.

## 2026-12-28 · Pre-registered R-0161: APPS as a screen (validity check on known pairs)
808 human-worded APPS function tasks (3 visible cases, human-written hidden cases). Runs: default di13, di11,
di13 cap 99, di13 mdl. Known dev directions: di11 vs di13 +1, cap 99 −10 (MBPP+HE), mdl −2 (on di11).
APPS counts as a valid screen if its sign matches dev on cap 99 and on at least one of the other two.

## 2026-12-28 · Search runner: one fork per task (hang fix)
APPS runs stalled on GitHub. Two causes: (1) template fill and loop search ran candidate code in the worker,
where C-level work (big ints, huge repeats) ignores SIGALRM → now each runs in a forked child with a hard kill
(in_child); (2) Pool(maxtasksperchild=8) re-forks workers from its handler thread → a new worker can deadlock
on a lock held by another thread (futex wait seen) → default is now one fork per task from the main thread
(run_forked, --forked 1), stores pre-loaded in the parent. Local check on 60 selfval tasks: same wall time,
44 = 44 found, 57/60 identical answers (3 differ through time-based budgets).

## 2026-12-28 · Pre-registered R-0162: store di14 = di13 + 2,138 APPS human tiles
Coverage is the largest loss (83 MBPP dev tasks with no right tile; 505/778 APPS tasks with no fitting tile).
APPS solutions are human-written, task-shaped functions with a problem statement as words. Prediction: dev MBPP+
68 → 68–71, HE+ 25 → 25–26 (vs the di13 run); selfval 131 ± 2. APPS screen is reported but not trusted for this
change (Codewars has near-duplicate katas under different ids). Adopt as base store if dev paired net ≥ +2 with
no HE loss and selfval ≥ 129.

## 2026-12-29 · Pre-registered R-0163: split bank (A6 #8), probe-split vs random control
Expression search merges candidates with equal outputs on the visible examples; --split_bank 1 keeps one extra
representative per merged value when it differs from the kept one on up to 3 probe inputs; --split_bank 2 keeps the
first duplicate (control). Screens: APPS (di13 176) and selfval (131). Agent 6's bar adapted: arm 1 ≥ base + 4 on
APPS and ≥ arm 2 + 2, selfval ≥ 131; only then dev. Prediction: 0..+3 on APPS (expression search runs only where
no tile fits; 60-task smoke test changed no answer).

## 2026-12-29 · Pre-registered R-0164: A6 #10 gold-field test on Reasoning Gym
Same RG training items (seed 1000, regenerated with metadata, train_md.jsonl), one group per task type, 6 visible /
60 hidden. Arm R = reading v3 slots (rg_read3md.py); arm G = generator fields stated in the question (whole-token,
ordered; values equal to the answer dropped; rg_gold.py). Same search (dev default, --sketch 5). Metric: task types
whose 60 hidden items all pass, on the 23 types both arms cover. Prediction: G = R + 1..3 (solving, not reading,
limits RG: arithmetic strings need a built procedure either way). If G ≥ R + 4, reading is the main limit and a
reader (M-B / KL slots) goes before more solver work; if G ≤ R + 1, solver/coverage work goes first.

## 2026-12-29 · Pre-registered R-0165: invent9, teacher exercises seeded by APPS problem ideas
R-0164 says solving/coverage first; C0 says 55 MBPP dev tasks have only wrong fits and 22 none; the coverage curve
still rises from 50% to 100% of the store (75–82 → 89 tasks with a right tile). Built-in invention topics (160) are
saturated (R-0116). New seeds: 8,213 distinct APPS problem openings (MIT; screen problems excluded) as topics,
teacher DeepSeek-V4.1-Flash (MIT) on Token Lab, same sandbox and benchmark-likeness filters (m2invent.py).
Running in the background (/mnt/data/kham/corpus_invent9, log invent9.txt). Checkpoints at ~10k and ~25k kept
files: store di15 = di13 + invent9 → selfval, APPS, dev. Prediction at 10k: MBPP+ 68 → 68–72, HE 25–27,
APPS 176 → 176–182. Adopt if dev paired net ≥ +3 with no HE loss.

## 2026-12-29 · Pre-registration R-0166 (agent 6 experiment A: switch only on a text-decided disagreement)
Hypothesis: a table learned on teacher minimal pairs that links description phrases to RELATIONS between two outputs
on the same input (longer/shorter, order kept/sorted, boundary included/excluded, duplicates kept/removed, off by one,
case kept/changed, …) transfers to human-worded tasks better than whole-program scores did (R-0136/0139).
Training data: corpus pairs p1–p4 only (teacher exercises; never benchmark or screen tasks). The relation is read from
the two programs' outputs on the exercise's own failing assert input, run in bwrap. A relation-only bias (no text) is
subtracted.
Use: keep the default pick c; for each competitor behaviour group k, run both on probe inputs where they differ;
switch to k only if the text-relation margin over all disagreements exceeds τ (τ fixed on held-out training pairs at
90% precision) and k is the only group that wins against c. Otherwise keep c.
Control: same rule with descriptions shuffled among tasks with the same output type; same candidates, probes, cost.
Step 0 (stop rule): if fewer than 4 APPS dev tasks are "changeable" (default wrong, right fit among chooser-visible
fits), stop: even perfect switching cannot pass the R-0161 gate.
Predictions vs di13: selfval 130–134 (131), APPS 176–182 (176), MBPP+ 68–72, HE+ 24–26.
Accept: APPS net ≥ +4 and ≥ +2 over the shuffled control, selfval not below 131; then dev MBPP+ net ≥ +3 with no HE
loss. Otherwise refuted; thresholds are not re-tuned. Budget: 8 CPU-core hours.

## 2026-12-29 · Pre-registration R-0167 (agent 6 experiment B: frames with one typed operator hole), after R-0166
Frames from m2tfill templates whose AST differs at one operator site across independent source families; the hole
accepts only operators of the same type seen at that site in another family. Used only when earlier routes found
nothing; total attempts capped as the control (constant-only frames, same budget).
Predictions: selfval 131–136, APPS 175–181, MBPP+ 67–71, HE+ 24–26. Accept: same gate as R-0166, ≥ +2 APPS over the
control, and at least one right answer whose AST is new (not a store tile). Budget: 24 CPU-core hours.
