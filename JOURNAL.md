# JOURNAL (append only)

## 2026-12-25 17:30 UTC · round 1 · M0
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
