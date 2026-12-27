# KHẢM-KL: understanding a task and reasoning in several steps (design, 2026-12-27)

Status: proposal by Claude, written after research/reasoning-2026-12-27.md. Nothing here is measured yet.
Constraints kept: no transformer core, no borrowed weights, counting/search on CPU, every answer verified by
running it, no benchmark data in any table.

## Why the current system cannot "reason"
KHẢM maps a description to one stored function. The unsolved self-made references have a median of 66 AST nodes
and 55% contain a loop (survey, item 1). A big model gets there by writing a plan in its head: "split into words →
keep the long ones → count". KHẢM has no notion of an intermediate step, and checks a candidate only against the
1–3 given examples, so it cannot tell a plan that is right from one that fits by chance.

## Three parts

### 1. Frames: what the description asks for (understanding)
A description is read as a small frame: OPERATION (count, filter, sort, find, transform, check, combine…),
OBJECT (words, digits, pairs, characters, sublists…), CONDITION (longer than k, even, vowel…), OUTPUT form
(int, bool, list, string, dict). The lexicon is learned by counting, not written by hand:
- Teacher plans (part 2) give pairs (phrase of the description, helper step). Phrase→step co-occurrence counts with
  PMI give P(step | phrase), like word alignment in old statistical translation.
- Output form and properties come from the verified asserts already stored with every teacher exercise
  (`_tests.jsonl`, ~45k exercises).

### 2. Plans: several verified steps (multi-step reasoning)
- Plan store: the teacher (DeepSeek, MIT) splits training exercises (selftrain + invented ones, never benchmark
  tasks) into 2–4 helpers, each with a one-line description, plus glue code. Each helper is verified alone in the
  sandbox and stored as a tile; the plan shape (types and data flow) is stored as a plan template.
- Solving: retrieve plan templates by frame/words → for each step retrieve tiles by the step's phrase → assemble →
  run on the examples. Beam search over (plan, tile per step); types prune; the final program must pass the
  examples and the property checks of part 3.
- What is new versus retrieving one tile: a task never seen whole can be solved when its steps were seen
  separately. This is the part that looks like "thinking in steps".

### 3. Properties: checking the answer beyond the examples (self-verification)
From the 45k verified exercises, count which generic output properties hold given description words: output is
sorted, has no duplicates, is a subset of the input, length ≤ input length, non-negative, boolean, same type as
input, monotone in an int argument, etc. A word→property table with confidence (e.g. "unique" → no duplicates
98%). At choice time every fitting candidate is run on mutated inputs; candidates that break a high-confidence
property implied by the words are dropped. This attacks the 21 MBPP tasks (and 1 HE) where the right tile was
found but a wrong one was chosen (R-0096), without any benchmark knowledge.

### Self-play (learning without the teacher)
The sleep phase composes 2–3 verified tiles into a new program, writes its description from the steps' phrases
(frames in reverse), generates examples by running it, and asks KHẢM to solve it from description + examples.
Solved/failed outcomes update the phrase→step counts. This is how understanding improves from KHẢM's own store.

## Experiments, in order (pass/fail written before running)
- P1 properties (cheapest, directly on the choice loss): build the word→property table from _tests.jsonl; add
  `--props` to tile choice. Pass: selfval +4 or more with ≤1 loss, then dev MBPP+ +2 or more. Fail: < +2 on selfval.
- P2 plan store (E5 in the survey): teacher plans for the 742 selftrain exercises, ~30 min of AMD calls; solve by
  plan + per-step retrieval. Pass: ≥ +10 on the uncovered part of selfval. Fail: < +3.
- P3 self-play lexicon: only after P2 works; measure phrase→step accuracy on held-out plans.

## Honest limits
This reaches short multi-step programs whose steps exist somewhere in the store, and checks them better. It does
not give open-ended understanding of loose text, invent new algorithms (dynamic programming, graph search) that
were never stored, or match a large model's reasoning. Each part is reported separately: solved by retrieval,
by plans, rescued by properties.
