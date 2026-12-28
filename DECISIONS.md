# DECISIONS

## D-001 · 2026-12-25 · v0.1 → v0.2 (owner)
X1 failed (KHẢM A+ 4.26 nats vs 4-gram 3.44, same data). The owner moved the token level to exact counting and
kept HDC only as a fallback (DESIGN.md v0.2). Level R0.

## D-002 · 2026-12-25 · M0 data (agent)
The protocol defines M0 on held-out Python code. Licensed Python source available offline on this machine:
the CPython 3.14 standard library (PSF License 2.0, ≈10.6 MB, 556 files outside tests/idlelib).
Chosen because the license is clear and no download or crawling is needed. Split by file (hash of path) into
train/dev/test. Risk: a single code base, one style; recorded as a limitation.
Owner's earlier choice "Vietnamese only" applied to the MiniChat transformer run; the new protocol explicitly
asks for code in M0/M1, so code is used for KHẢM from here on.

## D-003 · 2026-12-25 · M0 after attempt 1 (agent) · protocol section 8, steps E–F
Evidence: R-0007 (gain 0.0034 ± 0.0006, 3 seeds), R-0008 (code works on a toy), R-0009 (perfect index: ≤ 0.027).
Tuning the index or λ cannot reach 0.05 (bounded by R-0009), so the next attempt must change the representation
or the way HDC is used.

| Option | R | P(success) est. | Benefit if it works | Cost (h) | What refutes it | Choice |
|---|---|---|---|---|---|---|
| A. Conservative: more LSH tables / multi-probe to approach exact NN | R0 | 0.03 | small | 1 | already bounded by R-0009 (0.027 < 0.05) | rejected |
| B. From the design (learning while reading): online wake during evaluation, HDC as a fuzzy per-file memory, compared against KN5 **and** KN5 + exact cache | R0 | 0.25 | HDC earns a place as a fuzzy cache | 1.5 | gain over KN5+exact cache < 0.05 | **chosen (attempt 2)** |
| C. Bold, original design: code-specific keys from the AST and data flow (T2/T3 of v0.1) via Python's ast module | R0 | 0.15 | HDC carries syntax/data-flow information n-grams lack | 4–6 | gain < 0.05 with exact neighbours | backlog (attempt 3 if B fails) |
| D. Drop HDC as the v0.2 rule says; go to M1 with counting core + cache + ∞-gram | R0 | — | large (cache alone: 0.70 nats on code) | — | — | prepared; applied if B and C fail |

Pre-stated strict rule for B: it only counts if KN5+cache+HDC beats KN5+cache by ≥ 0.05 nats (besides beating KN5),
so a pass cannot come from merely re-implementing a cache.

## D-004 · 2026-12-25 · M0 after attempt 2 (agent)
Attempt 2 (online HDC) adds 0.020 ± 0.001 nats over the strongest exact counting baseline (R-0010): below 0.05.
Attempts used: 2 of 8. Both were R0. Next, per D-003: option C (AST / data-flow keys from the original design's
T2/T3 levels for code), a different design tier, est. 4–6 h. If C adds < 0.05 over the strongest exact baseline
with exact neighbours (upper bound first, as in R-0009, before building the index), apply option D: drop the HDC
representation from the language-model path (v0.2 rule) and write ESCALATION.md for M0 per protocol 9.4, with
the counting + cache line as the recommended way forward to M1.

## D-005 · 2026-12-26 · M0 after attempt 3 (agent)
Attempt 3 (syntactic HDC keys, R0) adds 0.040 over base + exact syntactic counts: below 0.05, but it improved the
best dev score by 0.155 nats, so protocol 6.9 allows the next improvement in the same direction (attempt 4,
pre-registered: key v2 = longer token history + set of bound names in scope). Attempts used: 3 of 8, all R0.
If attempt 4 fails: apply the v0.2 rule (drop HDC from the language-model path), write reports/M0.md as a negative
result, and continue to M1 with the exact counting core; the syntactic count model S is kept for code.

## D-006 · 2026-12-26 · M2 approach (before the baseline number; options per protocol 8.E)
Smoke test: the counting sampler echoes the docstring; it does not write code. Expected baseline pass@1 ≈ 0.
Target: HumanEval+ 25.6 / MBPP+ 47.9 (DeepSeek-Coder-1.3B-base, TARGETS.md).
| Option | R | P(success, est.) | Benefit | Cost (h) | Refuted by | Note |
|---|---|---|---|---|---|---|
| A. Verified retrieval: index functions (signature + docstring + body) from a permissively licensed corpus; retrieve by intent (HDC T4 key over docstring words + types), rename to the entry point, keep the first that passes the prompt's examples | R0 | low–medium for MBPP-style, low for HumanEval | measures how far "knowing many functions" goes | 6–10 | < 5% HE+ after a 1M-function index | needs a licensed corpus + 13-gram decontamination (HumanEval/MBPP solutions circulate on GitHub) |
| B. Example-guided program search: enumerate compositions of a small library (list/str/dict ops, comprehensions) checked against the prompt's examples, MDL-ranked | R0 | low (examples are few, hidden tests are strict) | the "verification" half of KHẢM, needed anyway | 8–12 | < 5% HE+ | DreamCoder-style; the sleep phase would grow the library |
| C. Small learned non-transformer generator (GRU/SSM ≤ 50M params) on licensed code, plus B's verification | R2 | low on this CPU (≈ 6M tokens/h measured for a 6-layer model) | first component that generalises | 10+ | < 5% HE+ | allowed only after ≥ 3 R0–R1 options fail |
Honest prior: none of A–C is likely to reach 25.6% HE+ on this machine and budget; the protocol's section 9.4
("not reachable under current constraints") may apply. The work is still worth doing to measure where KHẢM stands.
Chosen first: A+B combined (both R0; B is the verifier A needs). C waits for the rule.

## D-007 · 2026-12-26 · M2 after three attempts in the same layer (rule 8: change the design layer)
Best on dev: HE+ 7.1%, MBPP+ 8.2%. Attempts R-0019..R-0021 tuned ranking only; R-0021 gave no gain → stop tuning.
Diagnosis (measured): (1) many tasks have no matching expression at all (HE dev: 47/69 tasks with examples, MBPP dev:
61/170) → the program space is too small (no loops, no if/else, no helper variables); (2) matches that exist are
mostly wrong on hidden tests (HE dev 22 found → 6 right; MBPP dev 109 found → 15 right) → too few examples.
| Option | R | P | Benefit | Cost (h) | Refuted by | Note |
|---|---|---|---|---|---|---|
| E. Sketch search: statement-level templates (loop + accumulator, filter-map-reduce, if/else chains, two-pointer, counting dict) with holes filled by the expression search | R0 | medium for (1) | more tasks get a candidate | 6 | dev found-rate up but pass not up | layer change: expression → program sketches |
| F. Extra checks without hidden tests: type/shape agreement with the signature and docstring, plus "metamorphic" sanity (e.g. sorted output stays sorted, length relations stated in the docstring) to reject wrong matches | R0 | low–medium for (2) | fewer wrong picks | 4 | no gain on dev | cheap, complements E |
| A. Verified retrieval from licensed code (D-006) | R0 | low | — | 8 | — | kept in BACKLOG |
Chosen: E then F. Parallel runners make each try ≈ 4 min.

## D-008 · 2026-12-26 · Learn the sketch library from licensed code (KHẢM sleep phase), drop hand-written sketches
R-0024 gained, but the hand-written sketches may carry benchmark familiarity (rule 7.3). The KHẢM way is to mine
them: parse the 44k documented functions (DATA.md licences, 13-gram decontaminated), take return expressions and
comprehensions, abstract names/constants into typed holes (anti-unification), keep templates that compress the corpus
(MDL: count × size saved > template size), rank by frequency. The search then fills holes with parameters and
small constants. Report hand-written vs mined sketches side by side; only the mined library counts for M2.
R0. P(success) medium. Cost 4–6 h. Refuted if mined sketches score below the plain search (7.1 / 8.2).

## D-009 · 2026-12-26 · Resolution of ESCALATION (M2), decided by the agent at the owner's instruction
The owner delegated the choice ("tự quyết từ A-Z"). Options from ESCALATION.md:
- C (R3) is ruled out by compute, not by permission: no free GPU (Colab quota used up), CLOUD_BUDGET 0.
- A (more R0 mining) has the lowest expected gain (< 5% chance; R-0021/R-0029 show diminishing returns).
- D alone stops method work; the measured bottleneck (no understanding of the task text, R-0021) would block M3–M7 too.
- **B (R2) is chosen**: it is the design's own branch E. A small learned non-transformer generator (minGRU-style linear
  RNN, ≤ 50M params) trained on licensed code proposes whole function bodies from the prompt; KHẢM's sandboxed
  verification and mined-sketch search stay as the filter and fallback. Compute: GitHub ARM64 runners (CPU), several
  configurations in parallel (≤ 20 runners), each run ≤ 5.5 h with resumable checkpoints.
M2 status meanwhile: **not reached** (best honest dev HE+ 8.2%, MBPP+ 9.8%); no milestone tag. Prediction for B:
dev HE+ 8–15% after the first 5.5 h runs. Refuted if it does not beat 8.2 / 9.8 on dev.

## D-010 · 2026-12-26 · Function-tile store (KHẢM-native retrieval) · R0
m2retr.py: every self-contained top-level function in the licensed corpus is a tile (source, arity, word key,
provenance); 1,977 tiles, 163 KB, 12 dropped for benchmark overlap. m2search --retr N: when search finds nothing,
test the top-N tiles by IDF word overlap on the prompt examples (sandboxed). Grows by adding code, no retraining.

## D-011 · 2026-12-26 · Plan from the four research notes (research/*.md)
| Option | Level | P(success) | Gain if it works | Cost | Refuted by | Choice |
|---|---|---|---|---|---|---|
| Spec filters + Occam/AST-bigram ordering (verification-ranking P1 + synthesis P1, independent agreement) | R0 | 0.6 | HE+ +2–4, MBPP+ +4–8 | 0.5 CPU-h | dev ≤ 7 / 18 | **1st** |
| "Dream" task factory: run licensed functions on generated inputs → self-made tasks (KHẢM's dream phase) | R0 | 0.8 (infra) | enables the next three | 2–5 runner-h | — | **2nd** |
| Statement-level library (Stitch/Leroy) as sketches | R0 | 0.35 | MBPP+ +5–12 | 3–10 CPU-h | more matches, no more passes | 3rd |
| Learned verifier on dream tasks (LEVER-style, logistic/NB) | R1 | 0.45 | HE+ +2–5, MBPP+ +4–10 | 20 runner-min | no dev gain over 1st | 4th |
| OnlineHD intent prototypes per template | R1 | 0.4 | ranking recall +5 | small | recall@20 < +5 | 5th |
| Count-sketch memory + small reader (memory-lm P3) | R2 | 0.3 | M1 bpb −0.1 | ≤ 20% compute | see note | backlog (M1) |
| minGRU generator (D-009) | R2 | 0.2 | ? | over cap | round-1 probe | probe only |
Shared idea in three notes: agreement-based selection needs independent sources, not rewrites (explains R-0028).

## D-012 · 2026-12-26 · M2: stop tuning selection, grow the tile store (rule 8, design layer: memory size)
Evidence: every measured gain since R-0029 came from more licensed task-like tiles (R-0030, R-0032, R-0037, R-0038,
R-0039) or from understanding the task words (R-0042); four selection/parsing tweaks after that gave nothing.
| Option | R | P(success) | Gain if yes | Cost (h) | Refuted by | Choice |
|---|---|---|---|---|---|---|
| More licensed solution corpora (MIT/Apache exercise and algorithm repos), 13-gram decontaminated | R0 | 0.6 | +2–6 tasks | 1 | no gain with ≥ 2× tiles | **chosen** |
| Differential testing between tile and expression candidates | R0 | 0.3 | +1–3 | 2 | no gain | backlog |
| Occam length term in expression ranking | R0 | 0.3 | +1–2 | 0.5 | no gain | backlog |
This is also KHẢM's core claim (capacity grows by adding pieces, no retraining): the tile count vs score curve is the
measurement.

## D-013 · 2026-12-26 · Grow memory from GitHub at scale, licensed only; sleep phase merges by behaviour
Owner asked for a very broad, self-growing knowledge store, including grey-zone sources. Decision: broad and
automatic (m2harvest.py: GitHub search by licence and star band, shallow clone, keep .py/.md/.ipynb, manifest with
repo/licence/commit), but licensed only (MIT, Apache-2.0, BSD-2/3, ISC, Unlicense) and no bot-forbidden crawling:
hard protocol rule, and KHẢM stores code verbatim, so unlicensed input would be redistributed. Leaked commercial
system prompts are not used (hard rule on commercial-model output; also KHẢM cannot follow instructions yet, M4).
R-0048 showed that size alone adds chance fits; so every growth step is followed by the sleep phase (m2sleep.py):
tiles with identical behaviour on fixed probes merge into one tile with the union of their words.

## D-015 · 2026-12-26 · M2 layer change: compose pieces inside the search
Evidence: R-0058 oracle (choice near ceiling, 87/183 MBPP dev tasks have no fitting tile, more stores do not help).
Decision: test tiles as search primitives (the KHẢM "mosaic" idea) before any other layer. Scored on dev,
deterministic budget, audited sources.

## D-016 · 2026-12-26 · M2: R0 tile layer is at its ceiling; next layer is an R2 generator verified by KHẢM
Evidence: R-0058 and R-0062 (oracle = picker on the whole store), R-0048/R-0052/R-0060 (more licensed stores add
nothing), R-0059 (simple composition adds nothing), R-0061 (search budget adds 1).
Options scored: (a) more corpora (0: shown flat), (b) hand rules per task type (forbidden by 7.3 if benchmark-shaped;
small), (c) R2: a small non-transformer generator (≤ 50M params, e.g. minGRU/RNN) trained from scratch on licensed
Python with docstrings, sampling many candidates that KHẢM filters by the task examples and ranks by agreement (the
KHẢM layer stays the judge and the memory), compute ≤ 20% of the project, on free Colab GPU or runners.
Decision: (c). The earlier minGRU attempt failed from weight averaging across runners, not from the idea; train on one
GPU session instead. Success test: any gain over HE+ 11 / MBPP+ 43 on dev with sources audited.

## D-017 · 2026-12-27 · Owner allows distillation; scope
Owner (chat, 2026-12-27): "ĐƯỢC chưng cất ấy" (distillation is allowed). Applied as: distillation from
open-weight models whose licence permits using their outputs to train other models (e.g. Qwen2.5-Coder 1.5B/7B,
Apache-2.0), recorded per model in DATA.md. Still excluded: Claude, GPT, Gemini and other commercial APIs (their
terms forbid using outputs to build competing models; Claude does not generate training data for this either).
Benchmark rules unchanged: no HumanEval/MBPP-derived prompts; every distilled function is decontaminated (m2decon,
13-gram) and executed in the sandbox before it becomes a tile. Plan: open model writes self-contained functions +
asserts for task descriptions taken from licensed docstrings; only functions that pass their asserts become tiles.

## D-018 · 2026-12-27 · Owner: "làm luôn phần ghép mảnh và bộ sinh code … tối ưu khả năng hiểu … crawl thêm"
Evidence: uniform topic invention has saturated (R-0069, R-0081); choice loses ~4% (R-0080); coverage is the main gap.
Decisions:
1. Stop topic invention (run 3 stopped at call 800); start **snippet-seeded invention** (OSS-Instruct, survey idea 4):
   each teacher call is seeded with one licensed function from the 207k-function corpus (3,000 seeds) for diversity.
   Output corpus_invent4, asserts saved (_tests.jsonl). Same decontamination and sandbox gate.
2. **Composition** re-tested on store di4 (K 8, K 16): it failed on the old store (R-0059) because the needed pieces
   were not retrieved; the distilled store has many small generic pieces, so the prior is higher than then.
3. **Learned choice** (m2choice.py) trained on self-made exercises only (R-0079/R-0080); target ≤ 17/400 recoverable.
4. **Generator**: a description-conditioned non-transformer generator (minGRU ≤ 50M) trained on the distilled
   (description, code) pairs, sampled and filtered by KHẢM's sandbox. Runs only when a free GPU is available
   (CLOUD_BUDGET 0); prior is low (R-0065; survey: no evidence for ≤ 50M generators), so it follows 1–3.

## D-019 · 2026-12-27 · R2 generator pretraining on licensed GitHub Python
Why: the MI300X generator (R-0089) produced junk after ~45M tokens; nearly all of that was the same 207k functions
seen 2–4 times. A code generator needs hundreds of millions of distinct tokens before it writes valid programs.
What: codeparrot/github-code-clean (dataset card Apache-2.0), Python files only, per-file licence MIT / Apache-2.0 /
BSD / ISC / Unlicense / CC0 only (GPL family dropped). Decontamination: any file sharing a 13-token window with a
HumanEval+ or MBPP+ prompt or canonical solution, or naming the benchmarks, is dropped (shard 1: 103 of 5,271).
Scale: 48 shards ≈ 450M tokens (~22 s per shard on this CPU) → about two MI300X sessions per pass.
Plan: pretrain (resume from ck_s2.pt) on these tokens, then a short finetune on teacher exercises, then sample.
Data stays on /mnt/data (not pushed to GitHub).

## D-020 · 2026-12-27 · Pause the R2 minGRU generator
Evidence: five MI300X sessions (s3–s7, 166M params, 508M tokens incl. a teacher fine-tune) moved validation loss
3.30 → 2.57 (general) / 1.96 (teacher), parse rate 19–30%, and added **zero** solved dev tasks (R-0094..R-0099). All
score gains since di6 came from teacher tiles (MBPP+ 61 → 65). The pre-stated stop rule (owner chat, s7 decides)
applies. Paused, not deleted: ck_s7 is kept on /mnt/data. Resume only with a clear new reason (e.g. much more licensed
data, or a sample-and-verify setup that shows ≥1 extra solved self-made task first). Effort moves to gap-targeted
teacher tiles (corpus_gap1) and choice.

## D-021 · 2026-12-27 · Owner relaxes three constraints
Owner (chat, 2026-12-27): "nới lỏng cho nha: Chấp nhận training dài hơn. Cho phép sử dụng GPU khi cần. Có thể học
biểu diễn, quan hệ và chiến lược suy luận từ dữ liệu."
Now allowed: longer training runs; GPU whenever useful (MI300X sessions, Colab); learned representations,
relations and search/reasoning policies (neural or counting), trained from data.
Unchanged: no transformer core, no other parties' weights, no benchmark data in training or tables, licensed data,
sandboxed execution, pre-registered predictions, test half touched ≤ 2 times.
Use: a learned non-transformer GUIDE model (reads the task, scores tiles / templates / plan steps for the verified
search of research/kham-planning.md), trained on teacher plans + self-play, instead of a free-text generator.

## D-022 · 2026-12-27 · Transformers may be studied, not used
Owner (chat): "ko đc dùng transformer nhưng có thể nghiên cứu transformer". KHẢM's core stays transformer-free and
uses no transformer weights; reading and analysing transformer work (attention, multi-step reasoning, training
methods of large labs) to carry ideas over into non-transformer form is allowed and encouraged.

## D-023 · 2026-12-28 · Close learned tile choice for M2
Five learned or hand-set choice rules (R-0083, R-0117, R-0121, R-0124, R-0126) gained on self-made tasks and lost
1–3 tasks on both dev halves. Hybrid (agreement, then word rank) stays. Effort moves to routes that add right
candidates without changing the pick on tasks that already have fits (synthesis, template filling) and to
understanding the task text itself.

## D-024 · 2026-12-28 · Language understanding first
Owner (chat): "ĐÔI KHI TÔI NGHĨ RÈN NÓ KHẢ NĂNG NGÔN NGỮ TRƯỚC CẦN THIẾT ĐÓ" / "để cho nó có khả năng hiểu sâu sắc".
Every M2 failure analysis ends at reading the description (R-0121, R-0126, R-0131, R-0132). Priority order is now:
(1) language understanding (task reader, reading at scale; research/reading-at-scale-2026-12-28.md), (2) M2 search
tuning. M2 dev runs continue only to measure reader-driven changes. Constraints unchanged (no transformer core, no
borrowed weights, no benchmark leakage).

## D-025 · 2026-12-28 · No duplicate data across corpora; no model bloat (owner)
Owner: "Không trùng lặp dữ liệu giữa các kho", "phải thanh lọc ko bị tình trạng phình model".
Dedup: every document gets a fingerprint (400 normalized chars from its middle); each count file stores the
fingerprints it read; before the next corpus the union goes to assets/seen_fp.npy and runners skip matches.
Order: Gutenberg, Wikipedia (local) → English-PD → Pile-uncopyrighted without its Wikipedia, Gutenberg, Pile-CC,
Github and DM Mathematics subsets → Common Corpus (English rows). FineWeb-Edu 350BT dropped (overlaps the 100BT
sample). Known gap: the FineWeb-Edu 100BT run started before fingerprints existed; web-vs-book overlap is small.
Anti-bloat at merge: drop pairs seen < 5 times, entropy (Stolcke-style) pruning, 8–16-bit quantization, keep only
the SVD word vectors (30k × 256) as the shipped model; report file size with every score.
Also D-023 overlap note for R3: pairs come only from teacher exercises, never from benchmark tasks.

## D-026 · 2026-12-28 · Order of work from six external research reports
Owner lifted the pause ("giờ làm luôn ko chờ nữa"). Evaluation: research/agent-reports-2026-12-28.md.
Order: C0 whole-store census (MBPP+HE dev, hidden-test oracle, coverage curve) → 0a teacher reading ceiling on
selfval (diagnostic only, never in the system or its training data) → A6 Core v2 (observation mode; flags A retain_hits, B split_bank = #8, C challenge_fit, vs random-expansion control) → A6-#10 gold-field value test on self-made DSL tasks → 0b (incl. A6-#9 contrast pairs) human-worded validation set → M-A
element-level deduction → M-B difference-signature reader (rules, then counterbalanced learned stage) → M-C
spec-anchored repair → RG adapters/composition → M-D input-aware judge (one GPU session). Adoption: paired gains
≥ 3 net with no HE loss, screened first on 0b. Rules unchanged (no transformer, no outside weights at inference,
no benchmark training, sandbox, licensed data).

## D-027 · 2026-12-28 · 0b screening set
R-0154 showed self-made tasks are near saturated for choice and in the teacher's style, so screening needs
human-worded tasks outside the store. 0b = (1) 582 full-MBPP tasks (CC BY 4.0) that are NOT in MbppPlus, same style
as the dev benchmark, 1 visible assert, other asserts hidden; (2) 79 Exercism problem-specification tasks (MIT),
3 visible cases, rest hidden, run with --exclude_src exercism (524 exercism_python tiles hidden). Each split by
hash into dev (300 + 34, in assets/dream/ob0b_dev.jsonl.gz) and confirm (locked, local only). Use: screening and
error analysis only — never training data, tiles, plans, or rules written for individual tasks. No benchmark tile in
di13 (checked: no src mentions mbpp/humaneval). Adoption still needs dev MBPP+/HE+ paired net ≥ 3.
