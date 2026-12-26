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

## Owner direction 2026-12-26: proprietary runtime
- KHẢM may become a proprietary system with its own runtime, optimised for train/inference speed and cost.
- Plan: Rust core (SIMD hashing/counting, mmap'd suffix array and count tables, zero-copy load), Python bindings,
  GPU only where it pays (HDC neighbour search as an fp16 matrix product, any small learned part), CPU elsewhere.
- Start after M0/M1 decide which components stay, so no effort goes into parts about to be dropped.
- Licence note (told to the owner): the code can be closed. Count tables and the ∞-gram store contain training
  text verbatim, so distributing a trained model carries the data licences (Wikipedia CC BY-SA: attribution +
  share-alike; FineWeb page text: publishers' copyright). Internal use is fine; for a distributed model, train on
  data with clear rights.
- Optional interoperability: export the KN core to ARPA format (runs in KenLM).
