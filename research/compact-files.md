# Compact model files (owner direction, 2026-12-26)

Source: the owner's note "KHẢM — file model siêu gọn" (Dec 26, 2026), pasted in the session. Summary in English.

## Claim and limit
The smallest file is bounded by the information the model holds, not by its parameter count (Shannon).
Reference points quoted by the owner (to re-check before use in a report):
- enwik9 Hutter Prize record ≈ 100.4 MB (≈0.80 bit/char, ~50 h one core, <10 GB RAM); LTCB unrestricted ≈ 88.9 MB.
- Shannon estimate for human text 0.6–1.3 bit/char.
- ~2 bits of knowledge per parameter at most (Allen-Zhu & Li 2024, Physics of LMs 3.3).
- DFloat11: lossless BF16 at ~70% size; SeedLM: weights from PRNG seeds at 3–4 bit/weight.

## Four rules
1. Store nothing that can be rebuilt (HDC keys, codebooks, LSH/hash indexes: seed + algorithm version).
2. Store skills as short programs (sleep-phase library symbols: rule + exception list replaces many facts, accepted only if MDL drops).
3. Store each fact once, entropy-coded with the model's own predictor.
4. Every report gives file size next to quality: L(model) + L(data | model).

## Byte classes
Rebuildable (seed + version) · skills (short programs) · facts (once, entropy-coded) · redundancy (never stored).

## Techniques
Lossless, verified bit-identical output: drop HDC keys (rebuild ≈6 s / 2.4M positions on 8 cores, measured);
FM-index / compressed suffix array instead of a raw suffix array; r-index for highly repetitive code;
Elias-Fano for sorted hash keys; entropy-coded counts; drop n-gram entries whose back-off already gives the same
probability; delta packages between versions.
Lossy, budgeted (≤ 0.5% bits/byte on dev, checked separately for vi, en, code; a step that hurts one language
beyond budget is refused even if the mean passes): Stolcke entropy pruning, MDL pruning, log-scale counts,
class-merging of rare contexts. After every lossy step re-run task benchmarks, not only bits/byte.

## New ideas
1. Self-compressing model: the file holds algorithm version + seed + selected data arithmetic-coded by KHẢM itself;
   loading decodes the data and rebuilds the counts at the same time. |file| ≈ L(algorithm) + L(data | model).
2. Seed → tree: distribute the seed file; first run grows the full runtime form on local SSD, checked by a hash.
3. Three packagings with bit-identical output: seed (smallest), weak machine (succinct core in RAM, knowledge on
   SSD via mmap with deterministic prefetch), server (prebuilt tables, fastest).
4. Shared base + delta updates; domain packs as deltas.
5. Prune by usefulness: tiles on verified solution paths are protected even if rare.
Weak-machine target (not measured): core RAM ≤ 4 GB.

## Experiments (after M0/M1 decide which components stay)
| Id | Question | Pass |
|---|---|---|
| C0 | Where are the bytes? per-block sizes of the best M1 model | byte table; blocks holding ≥ 80% known |
| C1 | Lossless gain per technique | bit-identical output; ratio per technique |
| C2 | ∞-gram store size: raw SA vs FM-index vs r-index | size near compressed text, lookup latency in budget |
| C3 | Size–quality curve: Stolcke and MDL pruning at many thresholds | smallest point with ≤ 0.5% bpb rise in vi, en and code |
| C4 | Seed file: algorithm + self-compressed data vs zstd and xz | smaller than xz; grows bit-identical; grow time recorded |

## Risks
Files contain training text verbatim (licences travel with the model; CC BY-SA attribution/share-alike; web text
copyright). Personal data must be filtered before training. Slow grow on weak machines. Hidden losses in rare
areas. The file format is an attack surface (bounds checks, signed packs, fuzzing the Rust decoder). Seeds are tied
to the algorithm version.
