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
