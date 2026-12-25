# STATE (one page, overwritten each round)

Updated: 2026-12-25 ~17:30 UTC

- Current milestone: **M0**: is HDC worth keeping? (X1b)
- Design version: v0.2 (counting core + HDC fallback)
- Best dev result so far: KN 5-gram, Vietnamese chat set, 2.44M train tokens: 3.212 nats/token (assistant tokens)
- Direction: X1b on Vietnamese chat (dev-only, exploratory) → X1b on held-out Python code, 3 seeds (the M0 gate)
- Attempts used in M0: 0 of 8
- Budget (section 4): see TARGETS.md "Resources"
- Running jobs: X1b smoke test (200k tokens); MiniChat transformer on Colab T4 (separate project line, not KHẢM)
