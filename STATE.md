# STATE (one page, overwritten each round)

Updated: 2026-12-25 19:10 UTC

- Current milestone: **M0**: is HDC worth keeping? Attempt 1 of 8 failed (gain 0.0034 ± 0.0006, gate 0.05).
- Diagnosis: implementation correct (toy gain 1.70); a perfect index would still give ≤ 0.027 → representation limit.
- Next: attempt 2 = online HDC memory during evaluation vs KN5 + exact cache (D-003, option B). Then option C (AST keys).
- Best dev results, Python stdlib (dev scored half): KN5 3.4231; KN5 + file cache 2.7230 (R-0006).
- Best dev results, Vietnamese chat (dev-B): KN5 3.2121; KN5 + cache 3.1141.
- Test sets touched: none (TEST_LOG.md).
- Running: X1b Vietnamese exploratory run (seed 1). Colab GPU released.
