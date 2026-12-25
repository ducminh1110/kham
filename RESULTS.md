# KHẢM: P0 + P1 prototype, E0 and X1 results (25/12/2026)

Prototype in Python + Numba on one CPU core (ARM Neoverse-N1, no AVX-512). Data: the Vietnamese chat set
(data/train.bin, 8k BPE). Scored on the first 100k tokens of data/val.bin, positions ≥ 48, assistant tokens only:
the same positions for every model. Loss in nats per token (lower is better).

## E0 (/mnt/data/kham/logs/kham_e0.txt)
- Capacity: one 8192-bit vector holds about 129 bundled items with 99% read-back, 257 items with 93%.
- Hamming distance: 77 ns per 8192-bit comparison.
- Lookup among 1M tiles (16 tables × 24 bits): about 25 µs. The design's rule is: under 10 µs go, over 100 µs change the index.
- **XOR keys (design T0/T1) do not keep similarity:** contexts that differ by 1 token are about 4100 bits apart,
  as far apart as random vectors. Majority (bundle) keys do keep it: 1 of 4 tokens different gives 1542 bits.
- **The LSH and θ_near settings contradict each other:** 24-bit LSH finds 71% of tiles at 10% distance, 9% at 20%,
  and 0% at 3500 bits (θ_near). So "near but not equal" tiles are never retrieved.

## X1 (/mnt/data/kham/logs/kham_x1_*.json, kham_baselines.json)
| model | data | train time | nats |
|---|---|---|---|
| transformer (own arch, CPU) | 2.44M tok | 60 min, 8 cores | **2.71** |
| transformer | 0.39M tok | 15 min | 4.14 |
| 4-gram, absolute discounting | 25M tok | 15 s | 2.90 |
| 4-gram | 2.44M tok | 1 s | 3.44 |
| 3-gram | 1M tok | <1 s | 3.71 |
| KHẢM A: design as written (XOR, LSH 24 bit, plain Hedge) | 1.95M tok (store full) | 2.4 min, 1 core | 4.73 |
| KHẢM A+: XOR, fixed-share Hedge + hit-aware context | 1.9M tok (store full) | 2.3 min | 4.26 |
| KHẢM B: majority keys, LSH 12 bit, A+ mixing | 1M tok | 3.8 min | 4.65 |

Findings
1. Plain Hedge puts all weight on the 1-token level, because Hedge tracks the best single expert, not the best
   mixture. Fixed-share plus hit-aware context fixed most of this (4.73 → 4.26).
2. Writing only on surprise (s > 6 bits) throws away the statistics of contexts that were predicted fairly well
   but not stored. A count model keeps all of them, which is a large part of why 4-gram counting wins.
3. With XOR keys every new 6-token context is a new tile: about 0.5–0.7 tiles per token, so the 600k-per-level
   RAM cap filled at about 2M tokens.
4. Majority keys merge different contexts into one tile, so predictions blur: fewer tiles, worse loss.

## Gate
The design says KHẢM must beat its nearest competitor, n-gram counting: "if KHẢM does not beat them, the HDC part
and the sleep phase are not worth it." It does not. It is about 0.8 nats behind 4-gram on the same data, and the
4-gram trains in seconds. X1 = **fix the level encoding before going on** (design: "Kém xa: sửa mã hóa tầng").
At short time budgets KHẢM does beat the transformer (4.26 after 2.3 min vs 4.14 after 15 min), but
counting beats both by a wide margin.
