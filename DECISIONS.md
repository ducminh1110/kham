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
