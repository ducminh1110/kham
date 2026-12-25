# STATE (one page, overwritten each round)

Updated: 2026-12-25 20:45 UTC

- Current milestone: **M0**: is HDC worth keeping? Attempts 2 of 8, both failed under the fair comparison.
  - Attempt 1 (frozen HDC fallback, v0.2): +0.0034 ± 0.0006 nats (3 seeds). Perfect index bound: ≤ 0.027.
  - Attempt 2 (HDC writing while reading): +0.020 ± 0.001 over the strongest exact baseline (+0.065 over the
    pre-registered per-file cache; disclosed deviation, see R-0010).
- Next: attempt 3 = AST / data-flow keys (D-003 option C), exact-neighbour upper bound first. Else option D + ESCALATION.
- Best dev results, Python stdlib: KN5 3.4231 → KN5 + exact dynamic caches 2.494 (scored half), 3.031 (other half).
- Best dev results, Vietnamese chat (dev-B): KN5 3.2121; KN5 + cache 3.1141.
- Test sets touched: none.
- Running: X1b Vietnamese exploratory run (seed 1).
