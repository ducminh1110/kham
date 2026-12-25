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
