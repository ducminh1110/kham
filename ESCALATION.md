# ESCALATION · M2 · 2026-12-26 (resolved: D-009, option B)

Protocol 8 ("8 attempts per milestone") → section 9.1. Work on M2 is paused until the owner picks an option.

## Where M2 stands (dev halves, official EvalPlus, sandboxed)
| Attempt | HE+ dev | MBPP+ dev | Note |
|---|---|---|---|
| R-0018 KN5 sampler | 0% (full set) | – | counting model echoes the docstring |
| R-0019/20/21 example-guided search + intent prior | 7.1% | 8.2% | ranking tuned 3×, no further gain |
| R-0024 hand-written sketches | 12.9% | 12.0% | **not counted**: may carry benchmark familiarity (rule 7.3) |
| R-0025/27 sketches mined from licensed code | 3.5% → 8.2% | 5.5% → 9.3% | had to run after the plain search |
| R-0028 behavioural clustering | 5.9% | 6.6% | refuted |
| R-0029 comprehension library (11.9k templates) | **8.2%** | **9.8%** | best honest result |
Target (TARGETS.md): DeepSeek-Coder-1.3B-base HE+ 25.6%, MBPP+ 47.9%. Gap: ~3× on HE+, ~5× on MBPP+.

## Why it stalls (measured)
1. The prompt gives 1–3 examples; many enumerated programs fit them and are wrong (MBPP dev: 109 matches → 15 right).
2. The program space needs statements (loops with state, early returns, helper functions); expression search with
   mined idioms reaches few of them within seconds.
3. Nothing in R0 reads the English task text with real understanding; the PMI prior is the only link, and a wider
   prior gave no gain (R-0021). This is the "ambiguous human language" weakness the design itself names.

## Options
| # | Option | Level | Cost | Chance to reach 25.6% HE+ (my estimate) |
|---|---|---|---|---|
| A | Keep R0: mine a much larger licensed corpus (e.g. permissive-licence code from HF datasets), mine statement-level templates, longer search on 20 runners | R0 | 1–2 days | < 5% |
| B | R2: train a small non-transformer generator (GRU or SSM, ≤ 50M params) on licensed code, ≤ 20% of compute, sample candidates and keep the verified search as filter | R2 (allowed now: ≥ 3 R0–R1 options failed) | 2–4 days on CPU runners (no free GPU right now) | ~5–10% |
| C | R3: larger non-transformer core (Mamba/RWKV-style, 100M–1B) or distillation from a permissively licensed open-weight code model | R3, needs your approval | GPU days; free Colab quota is used up | 20–40% |
| D | Record M2 as "not reached under the current constraints" with these numbers, and move on to M3 (math by writing programs, where search + verification fits KHẢM better) | – | none | – |

## Recommendation
B is the honest next step inside the rules, and I can start it right away. But 25.6% HE+ is very unlikely without
C. If the goal stays "beat a 1B model at code", only C has a real chance, and it needs your approval and GPU time.
If the goal is "show what KHẢM can do", D and then M3 are the better use of the next two days.
