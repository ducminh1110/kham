# KHẢM inventions (agent, 2026-12-27): new mechanisms, not taken from the survey

Status: proposals. Each has a hypothesis and an experiment with a pass rule fixed before it runs. As far as the
survey (research/survey-2026-12-27.md) found, none of these is published in this form; that claim is about our
reading, not a full prior-art search.

## I1 · Behaviour hypervectors: retrieval by what a function does, not by what it is called
Every concept gets a fingerprint: for each input in a shared probe bank of its signature type, bind
H(input) ⊗ H(output) and bundle the pairs into one 8,192-bit vector (HDC, the part of the original design that
still has a job). A task's examples are a *partial* fingerprint built the same way. Retrieval = Hamming nearest
concepts in behaviour space, so a concept is found even when no word in the task matches its description, and
near-misses (right on 2 of 3 examples) rank high instead of being dropped.
- Hypothesis: on tasks where the word index finds no fitting tile, behaviour retrieval finds a fitting one often.
- Experiment I1: dev tasks with 0 fitting tiles under the word index; count tasks where the behaviour index puts a
  fitting concept in its top 200. Pass: ≥ 10% of those tasks; then score end-to-end. Fail: < 3%.

## I2 · Grounded lexicon from minimal behavioural pairs
When two concepts fit the same examples but differ on probes, the pair is a *minimal behavioural pair* (e.g. any
duplicate vs adjacent duplicate). KHẢM records which words appear in one concept's descriptions and not the
other's (from the meaning profiles), and links each such word to the probe on which they differ. Over thousands of
pairs this builds a lexicon in which words like "adjacent", "consecutive", "unique", "inclusive" are grounded in
behaviour (a probe type and an expected direction), learned by counting, no gradient. At solve time, a task word
that is in the lexicon votes for the concept that behaves its way on the linked probe.
- Hypothesis: grounded words fix part of the base→plus loss (fits the examples, wrong semantics).
- Experiment I2: mine pairs from the store (sandbox), build the lexicon, use it as a tie-break among fitting
  concepts. Pass: +2 tasks on MBPP+ dev with no HE+ drop. Fail: no change.

## I3 · Edit tiles mined from the store (near-miss repair)
Pairs of concepts whose code differs by one small AST edit (off-by-one bound, < vs <=, reversed order, sorted, abs,
return a list vs a tuple, strip/lower) are collected; each recurring edit becomes an *edit tile* with a count.
When no concept fits but one is close in behaviour (I1), KHẢM applies the most frequent edit tiles to it and checks
the examples again in the sandbox. Edits are learned from the data, not hand-written (rule 7.3).
- Hypothesis: many unsolved tasks are one edit away from a concept in the store.
- Experiment I3: on dev tasks with a near-miss concept, apply the top-20 edit tiles. Pass: +2 tasks on either
  dataset. Fail: < 1.

## I4 · Self-play curriculum with a teacher only at the frontier
KHẢM writes its own exercises by mutating solved ones (change a constant, a boundary, a type), predicts its answer
(the concept it would choose), and runs the teacher only where its own confidence (support × profile, from V3) is
low. Verified answers become concepts. This spends teacher calls where KHẢM is unsure, and keeps a running measure
of "known / unknown" per topic, which is the original design's curiosity signal made measurable.
- Experiment I4 (after V2): equal teacher calls vs V2's failure-driven run. Pass: ≥ 1.3× dev gain per call.

Order: I2 (cheapest, attacks the measured loss), then I1+I3 together (they share the behaviour index), then I4.
