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
