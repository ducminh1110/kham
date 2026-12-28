# BACKLOG (ideas not tried yet)

Language modelling (M0–M1)
- High-order KN/PPM with exact counts; ∞-gram with a suffix array; Context Tree Weighting style mixing.
- HDC fallback with weighted bundle keys; keys learned by evolution instead of fixed.
- Sleep phase as "BPE on syntax trees": library symbols become new tokens so n-grams see further.
- Session cache model for local variable names (code).
- Byte-level PPM-C/PPMd as a strong counting baseline for bits-per-byte (M1).

Code (M2, M5, M6)
- Verified program search (beam, MCTS) over library symbols; traceback-driven repair from an experience memory.
- Self-made tasks: plant-a-bug-then-fix, and "dreams".
- Retrieval of verified functions from licensed code.

Maths (M3)
- Program-aided solving; algebra rewrite library; checking by substitution; SymPy, Lean/SMT.

Vietnamese/English (M1, M4)
- Syllable-level encoding with the tone mark as its own role.
- Bilingual analogy via binding. R2 fallback: small non-transformer language encoder.

Infrastructure
- Rust + SIMD core, mmap tile store (store already mmap on /mnt/data); parallel sleep; quantised count tables.

## Owner direction 2026-12-26: proprietary runtime (note: repo made public on the owner's request the same day)
- KHẢM may become a proprietary system with its own runtime, optimised for train/inference speed and cost.
- Plan: Rust core (SIMD hashing/counting, mmap'd suffix array and count tables, zero-copy load), Python bindings,
  GPU only where it pays (HDC neighbour search as an fp16 matrix product, any small learned part), CPU elsewhere.
- Start after M0/M1 decide which components stay, so no effort goes into parts about to be dropped.
- Licence note (told to the owner): the code can be closed. Count tables and the ∞-gram store contain training
  text verbatim, so distributing a trained model carries the data licences (Wikipedia CC BY-SA: attribution +
  share-alike; FineWeb page text: publishers' copyright). Internal use is fine; for a distributed model, train on
  data with clear rights.
- Optional interoperability: export the KN core to ARPA format (runs in KenLM).

## Owner criterion 2026-12-26: very compact model files at unchanged quality
Measured from M1 on: every report gives the model file size next to bits/byte (MDL: L(model) + L(data | model)).
Lossless first:
- HDC keys are never stored: rebuilt from the data and the seed (≈6 s for 2.4M positions on 8 cores).
- Training text for the ∞-gram as an FM-index / compressed suffix array (size ≈ compressed text) instead of a raw
  suffix array (8 bytes per token).
- Count tables as succinct structures: Elias-Fano for sorted hash keys, entropy-coded counts.
Then lossy with a measured budget: MDL / entropy pruning of n-gram entries (drop an entry when the bits it saves in
prediction are fewer than the bits it costs to store), with a stated loss cap (e.g. ≤ 0.5% bits/byte on dev).
Limit stated to the owner: nothing compresses below the information it holds, so "much smaller, same quality" holds
only down to that floor.
- Owner note 2026-12-26 recorded in research/compact-files.md; experiments C0–C4 run after the M1 decision.

## Owner criterion 2026-12-28: "trillions of parameters, still fits 80 GB"
Owner: "khảm mới đặc biệt: chứa hàng nghìn tỷ tham số nhưng vẫn fit 80gb". Interpretation recorded honestly:
nominal parameters can be made arbitrarily many (seed-generated tiles / SeedLM-style weights, hashed tables,
regenerable HDC keys: compact doc rule 1), but stored information is bounded by the bytes (80 GB ≤ 6.4e11 bits).
Every report gives both: nominal parameter count and real stored bits, plus quality at that size (MDL).
Design direction: tiles whose bulk is regenerated from seeds + small residuals; counts and ∞-gram stores
compressed near entropy (C1–C4 in the compact-files plan).
Owner criterion 2026-12-28 (same day): "train cpu cũng siêu nhanh ko càn đè cổ mi300x ra đâu nhưng train vẫn
reasoning được" — prefer CPU-trainable components (counting, tiles, fastText-style readers, search); GPU optional.

## Reasoning sources (owner, 2026-12-28) — order and rules
1. Reasoning Gym (Apache-2.0): procedural generators + verifiers, adjustable difficulty → self-play loop for
   KHAM-KL (make task, search, verifier decides; keep passing traces). Start first.
2. CodeContests / CodeContests+ (CC BY 4.0): tests + checkers + correct and wrong human solutions → minimal pairs
   and repair data at scale (fits R3). Benchmarks such as LiveCodeBench: evaluation only.
3. MuSiQue (CC BY 4.0), HotpotQA (CC BY-SA): question decomposition into sub-questions → planner data for KL.
4. GSM8K train split only (MIT); test split kept for M3 evaluation.
5. MiniF2F / VeriSoftBench: needs a Lean checker; later.
6. Mixture-of-Thoughts: DeepSeek-R1 traces (MIT) — allowed under D-017; read as data, verified before use.
Excluded: PRM800K step texts are GPT-4 outputs (owner rule: never distill GPT); its human step labels could only
be used without the GPT text, which leaves nothing usable. OpenR1: reference for the verifier-reward loop only.
Rule kept: never let KHẢM grade itself; only independent verifiers (tests, checkers, exact arithmetic).

## Owner's reasoning stack list (2026-12-28, second message) — triage
Train-usable (problems, tests, checkers; text by humans or allowed models):
- Reasoning Gym (installed, 106 task types, verifiers) — layer 4 self-play, first.
- CodeContests (CC BY 4.0), APPS train split (MIT), GSM8K train, MATH train (MIT), RLVR-Math-16k (problems + answers).
- MuSiQue, 2WikiMultiHopQA, HotpotQA, QASC, StrategyQA, MoreHopQA (decomposition / evidence paths).
- Lean 4 + Mathlib, MiniF2F, ProofNet(-Verified), VeriSoftBench — a proof checker as independent verifier
  (needs a Lean toolchain download; no C compiler here).
- Nemotron-Math-Proofs-v1: only if the generating models are permissive; Lean-checked proofs only.
Evaluation only, never trained on: HumanEval(+), MBPP(+), LiveCodeBench, BigCodeBench, CRUXEval, MultiPL-E,
DS-1000, SWE-bench (Verified, Multi), MATH/GSM8K test splits.
Excluded text (owner rule: never distill GPT/Claude/Gemini; Meta models not used): PRM800K steps (GPT-4),
PathFinder-600K and MetaMathQA (GPT-written), Math-Shepherd (LLaMA/Mistral-generated steps), NuminaMath CoT
(GPT-4o rewritten; its problems and final answers are fine).
Later (M5+): AgentBench, WebArena, BrowserGym, ALFWorld, ScienceWorld, InterCode, TheAgentCompany.
Frameworks used only as reference (TRL, verl, OpenRLHF, OpenR1, verifiers): they train transformers.
Rules: independent verifier only; store trace + verifier version + task source + errors; failed traces go to an
error store; train/eval never mixed.

## Owner request 2026-12-28: "live vision" branch
Owner: "train cho khảm 1 khả năng nhìn ... khác với các model AI bình thường phải gửi ảnh suy luận mới trả lời khảm có
cơ chế live vision tức là xem live hình ảnh bình luận hay phản ứng trực tiếp được như người luôn".
Design sketch (KHẢM style, no transformer): (1) per-frame code = small learned/fixed patch features → binary HDC
vector (cheap, constant time per frame); (2) event gate: react only when the frame code moves past a threshold from
the running scene code (scene change, new object, motion burst); (3) recognition = nearest stored tiles (label ↔
frame-code pairs learned from licensed captioned images/video); (4) reaction = short templated comment from the
language branch. Order: after D-024 language (comments need words). First measurable step: event detection +
labelling on a licensed video set, latency per frame on CPU, precision of "something changed" vs human marks.

## Owner request 2026-12-28: artistic taste ("gu nghệ thuật")
Owner: "train cho khảm có 'gu' nghệ thuật nha". Plan, KHẢM-style (verified parts + learned preferences, no borrowed
weights):
1. Hard, checkable craft first: Vietnamese verse forms (lục bát 6–8 syllables, tone pattern bằng/trắc at positions
   2/4/6/8, rhyme of syllable 6 of the 8-line with syllable 6 of the next 6-line; thất ngôn rules), English metre and
   rhyme. These are verifiers, like hidden tests for code.
2. Taste as learned preference from licensed human judgements (pairwise "which is better"): count-based ranker over
   features (rhythm, imagery word classes, repetition, surprise = low n-gram probability under the language counts
   but high meaning coherence). Sources to check for licences: public-domain anthologies (choice by editors =
   implicit preference), open aesthetic-rating sets.
3. Visual taste joins the live-vision branch later (composition/colour statistics), after language.
Order: after D-024 language work; verse verifiers are small and can start early.
Clarified by owner 2026-12-28: "design á" — the taste wanted is DESIGN taste (layout, typography, colour, UI/graphic
design), not only verse. Plan for design taste:
1. Checkable craft rules as verifiers: colour contrast (WCAG ratios), alignment to a grid, consistent spacing scale,
   type-scale ratios, max fonts/colours per page, visual hierarchy (size/weight order matches importance).
   These can be measured on HTML/CSS or SVG that KHẢM writes, without vision.
2. Preference learning from licensed rated designs (pairwise "which looks better") once a licensed source is found;
   counts over layout/colour features.
3. Pixel-level taste needs the live-vision branch (after language).
First concrete step when this branch starts: a design checker on HTML/CSS (contrast, grid, spacing, type scale).

## Agent track (agent 6, document 3, 2026-12-28): long tasks, commitments, grounded answers
Assessed: sound and honestly bounded; outside current M2 work. Facts checked from memory, consistent: Voyager
ablation (no self-verification ≈ −73% items; GPT-4 ≈ 5.7× GPT-3.5), METR 80% horizon ≈ 4–6× shorter than 50%,
GTPyhop (Nau), Pyperplan GPLv3 (design reference only). Parts to take:
- Versioned commitment graph (open/blocked/running/verified/stale/failed) with user constraints enforced by the
  orchestrator, dependency invalidation on changed inputs, intent journal before every action. Engineering, not
  research; build when KHẢM first does multi-step tasks (M5+).
- Counterexample memory (minimal failing condition per skill version) and harvesting 2–5-step repair fragments seen
  in ≥ 3 independent tasks (screen 19/20 valid variants, 10/10 rejections). Relevant now as a variant of KHAM-LL
  (R-0150 harvested only from complete solutions).
- Measure task length by the longest dependency chain met, 60 private tasks at 4/8/16 steps; report H80 internally,
  never as human-time equivalence.
Order: after D-026 M2 work; first slice = table reconciliation with restart and a mid-task file change.
