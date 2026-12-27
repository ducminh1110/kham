# KHẢM v1 proposal: concept memory with behavioural identity (agent, 2026-12-27)

Status: proposal. Nothing here is a result until the experiments below are run and recorded in RESULTS.md.
Owner request (2026-12-27): KHẢM may grow into its own research architecture beyond the original documents, if
that gives the best results.

## What the evidence so far says (inputs to this design)
1. Adding verified pieces works; adding parameters was never needed (R-0067…R-0072: HE+ 11 → 19, MBPP+ 43 → 58).
2. Coverage is no longer the only limit: among tasks where some fitting tile is correct, the choice loses ~14 MBPP
   and ~2 HE tasks (R-0074).
3. Word matching between task text and one tile's docstring is weak (R-0056 sentence vectors: no gain); agreement
   across independent sources is strong (R-0072).
4. The original HDC token memory lost to exact counting (X1); HDC only helps as a fallback for code (M0).
5. A small generator trained from scratch does not produce usable code at this budget (R-0065).

## Core idea: the unit of knowledge is a *concept*, not a tile
A **concept** is a behaviour class: all tiles (from any source) that give the same outputs on a fixed probe set for
their signature. A concept carries
- **support**: number of independent sources that implement it (teacher samples, repositories, verified dreams);
- **meaning profile**: the union of all member descriptions (names, docstrings, task texts that it solved), weighted
  by how many sources used each word: many independent wordings of the same behaviour;
- **canonical code**: the shortest member (MDL), so the store holds one code per behaviour;
- **provenance**: every member file, for audit and removal.
The sleep phase already merges equal-behaviour tiles (m2sleep.py); v1 makes the merged class the first-class object
and stores what the merge currently throws away (the other members' words and sources).

## Choosing among concepts that fit a task
1. **Fit**: run candidates on the task's examples (as now).
2. **Disagreement probes**: among fitting concepts, find inputs (mutations of the example inputs) where they
   disagree. If all fitting concepts agree on all probes, the choice does not matter.
3. **Decide by meaning, not by one docstring**: score each disagreeing concept by its meaning profile against the
   task text (IDF-weighted overlap over many wordings, plus support). Hypothesis: a profile built from 5–20
   independent descriptions separates "any duplicate" from "adjacent duplicates" where one docstring cannot.
4. **Abstain** when the best concept has support 1 and a weak profile match (link to X5, calibration).

## Learning loop: failure-driven distillation ("sleeping with a teacher")
The teacher (open MIT model, outside the runtime) is asked only where KHẢM is weak, never on benchmark tasks:
1. KHẢM solves a stream of **self-made** exercises (invented by the teacher on generic topics, kept out of eval).
2. Where KHẢM fails or abstains, the exercise text goes back to the teacher, which writes 3–5 independent solutions +
   asserts; the sandbox keeps the verified ones; they join or create concepts.
3. Where two concepts are confused (fit the same examples, differ on probes), the teacher is asked for a one-line
   description of the probe input that separates them; that text joins the right concept's meaning profile.
This targets distillation compute at gaps instead of uniform topic sweeps (current invention runs).

## Composition (later)
Concepts with typed signatures become search primitives (as --compose tried with raw tiles, R-0059). With concepts,
the branching factor drops (one primitive per behaviour, not per file), which is what composition needs.

## Size and speed (keeps the owner's compact-file criterion)
One canonical code per concept + a sparse word profile + a source list. Expected store size: proportional to the
number of distinct behaviours, not to the number of teacher samples. Lookup stays word-index + sandbox runs on CPU.

## Experiments (pre-registered, run in this order)
| Code | Question | Setup | Pass if | Refuted if |
|---|---|---|---|---|
| V1 | Does a multi-description meaning profile choose better than one docstring? | Build concepts from store di3 (sleep merge, keep all member words); choice by profile + support among fitting concepts; dev HE+/MBPP+ | +3 tasks on MBPP+ dev or +1 on HE+ with no drop on the other | no gain on both |
| V2 | Does failure-driven distillation beat uniform topic sweeps per teacher call? | Equal teacher calls: (a) uniform topics (current), (b) failure-driven on self-made exercises; measure dev gain per 1,000 calls | (b) ≥ 1.5× gain of (a) | (b) ≤ (a) |
| V3 | Can KHẢM tell when it does not know? | Abstention by support × profile score on dev; ECE on solved/unsolved | ECE < 0.10 | ECE ≥ 0.2 |
| V4 | Do concepts make composition work? | --compose over concept primitives (depth 2) | ≥ +2 tasks over V1 | no gain |

## Honest limits
- Concepts come from the teacher and from licensed code; KHẢM v1 still does not invent new algorithms by itself.
  V2 makes it ask for what it lacks; it does not remove the need for a source of knowledge.
- Understanding long natural-language specifications (HumanEval-style stories) is still word-level; V1 helps only
  when the distinction is visible in words. Deeper language understanding is M4 territory.
