# Research note: test-time verification and choosing among under-specified programs (2026-12-26)

Problem: programs fit 1–3 prompt examples but are mostly wrong. Sources read in full (arXiv HTML/ar5iv) unless marked.

## Sources

| Source | Key idea | Reported numbers | Relevance to KHẢM |
|---|---|---|---|
| CodeT, Chen et al. 2022, https://arxiv.org/abs/2207.10397 | Same model writes tests; group programs into consensus sets (same outputs on the generated tests); score = √(#programs) × #tests passed (dual agreement). | 100 programs, up to 500 tests. HE pass@1 code-davinci-002 47.0→65.8; CodeGen-16B 29.7→36.7; InCoder-6B 16.4→20.6. MBPP: 58.1→67.7, 42.4→49.5, 21.3→34.4. Ablation (davinci-002): programs-only 55.9, tests-only 58.4, both 65.8. | Agreement only helps when programs are independent samples. Our R-0028 failure fits this: enumeration gives many rewrites of one wrong idea. |
| MBR-exec, Shi et al. 2022, https://arxiv.org/abs/2204.11454 | Pick the program with the least total disagreement with other samples on test inputs; needs inputs only, no expected outputs. | MBPP (Codex, 3-shot): greedy 47.3, sampling 47.7, MBR-exec 58.2 (25 samples). | Shows input-only execution can rank, but again assumes independent samples. |
| LEVER, Ni et al. ICML 2023, https://arxiv.org/abs/2302.08468 | Small verifier reads (NL, program, execution result) → P(correct); final score = P_LM(y) × P_ver, summed over programs with identical execution results. | Verifier ≈0.5% of generator size (T5-large for MBPP). MBPP test 62.0 (greedy) → 68.9; MBR-exec 63.0. Removing execution info costs 5.6 pts on MBPP. Gains of 1.7–10.0 pts with only 250 training tasks. | Strongest fit: a cheap learned ranker that uses execution features. Labels can be self-made (B). |
| AlphaCode, Li et al. 2022, https://ar5iv.labs.arxiv.org/html/2203.07814 | Sample up to 1M programs, filter on example tests (removes >99%), cluster by behaviour on inputs from a separate input-generator, submit one per cluster, largest first. | 41B val 10@1K: filter 16.9 → +cluster 21.0; 10@1M 31.8→34.2. Example tests alone have false-positive rate 30% on HumanEval, 60% on APPS. | Confirms our gap: matching the examples is weak evidence. Clustering pays mainly at large, diverse sample counts. |
| PG-TD, Zhang et al. ICLR 2023, https://arxiv.org/abs/2303.05510 | MCTS over tokens; P-UCB uses the model's token probabilities; rollout = beam completion; reward = public-test pass rate. | APPS intro pass rate, 256 programs, GPT-2: beam 11.95, sample+filter 25.19, PG-TD 26.70; CodeContests 20.40→24.05. 1 public test already 13.6→23.3 pass rate. | Search guided by a weak policy plus execution reward beats sampling at equal budget; the policy regularises against overfitting few tests. |
| Self-Debugging, Chen et al. 2023, https://arxiv.org/abs/2304.05128 | Model repairs its program from execution feedback (unit-test results, explanation, trace). | MBPP: StarCoder 47.2 → 53.2 (UT+trace); Codex 61.4 → 70.8. | Repair of near misses works even for weak models; KHẢM's analogue is edit operators on programs that fail one example. |
| Parsel, Zelikman et al. 2022, https://arxiv.org/abs/2212.10561 | Decompose into a function graph; k implementations per function; search combinations per strongly connected component; CodeT-score when only generated tests exist. | HE pass@1 (GPT-4, generated tests) 67→85.1 (<32 programs); direct CodeT 81.1. APPS comp. 14.5→25.5 at 8×16. | Decomposition multiplies coverage (n^k combinations from n·k pieces). KHẢM's function tiles are ready-made sub-functions. |
| EvalPlus, Liu et al. 2023, https://arxiv.org/abs/2305.01210 | LLM seeds + type-aware mutation (int ±1; list remove/repeat/insert/replace; str remove/repeat/mutate substring; dict ops); input contracts as asserts. | HE tests per task 9.6 → 764; pass@k drops 19.3–28.9%; 83/164 tasks need contracts. | Our grader. Type-aware mutation is exactly what a probe-input generator needs; contracts show that input *validity* must be inferred (from the docstring) or probes mislead. |
| nonet-coder, https://github.com/Solankineeraj03/nonet-coder (README only) | No neural nets: cost-ordered bottom-up search, observational equivalence, docstring↔code co-occurrence prior, TF-IDF retrieval; ranks matches by probe crashes/type changes, cost, and "uses every argument" first. | HE (base tests, not HE+) dev 20/82 (24.4%), held-out 14/82 (17.1%). Dev failures: 27 fit examples but wrong, 32 no match, 3 no examples. No ablations. Prior learned from MBPP solutions (would be leakage for MBPP). | Closest system to KHẢM; suggests a pure symbolic ceiling around 15–25% on HE with this design, and the same two failure modes. |
| PBT papers, https://arxiv.org/abs/2506.18315 and https://arxiv.org/abs/2510.25297 (abstracts only) | Properties instead of exact I/O pairs. | On 16 HE tasks where HE+ catches bugs: PBT alone 68.75% detection, with examples 81.25%. | Properties need spec understanding; only a few generic ones (type, length, order, idempotence) are extractable without an LM. |

Not found: a controlled study of Occam/MDL or naming-consistency priors on HumanEval/MBPP. nonet-coder uses
"all arguments used" but gives no ablation. Ours: length+PMI gave +1 task (R-0020).

## What this means for KHẢM

1. Agreement methods assume independent samples from an intent-aware generator. Enumeration is not that, so votes
must count *independent sources* (generator families, distinct corpus files), never rewrites.
2. Execution features help a ranker most (LEVER −5.6 pts without them), and a few hundred labelled tasks suffice.
3. Search helps when guided by a policy; with few examples the policy is the regulariser (PG-TD).
4. The headroom of any ranker is bounded by oracle@K, which we have not measured. Measure it first.

## Proposals

### A (conservative). Spec filters + family-deduplicated Occam ranking — R0

Build (m2search.py, new `--select spec`):
- `search(..., k=K)` keeps all matches up to K=100 plus 30 "near misses" (fit all but one example).
- `probe_inputs(params, ex, prompt)`: 32 inputs by EvalPlus-style type-aware mutation of the example arguments (replace current `mutate`), plus boundary values ([] , "", 0, 1, one-element list), filtered by contracts parsed from the docstring/annotations with fixed regexes ("positive"→>0, "non-empty", "list of int", "sorted"); no benchmark-specific rules.
- Reject a match if: it ignores a parameter (AST name check); it returns a type differing from the annotation or from the example outputs on ≥ 25% of probes; it raises on ≥ 50% of valid probes; it is constant on all probes while outputs differ in the examples; it contains a literal that appears only in the expected outputs (hard-coding).
- Rank survivors by `prior_score` + MDL term counting *distinct AST node types* rather than characters; dedupe by probe-behaviour signature before ranking so one family occupies one slot.
- Log oracle@K on dev (any match passes HE+) — diagnostic only.

Expected: HE+ dev +0–3 tasks (8.2 → ≤ 11.8%), MBPP+ dev +2–6 tasks (9.8 → ≤ 13.1%). MBPP gains more because
one example lets many parameter-ignoring/constant expressions through. CPU: +32 probes × ≤ 130 candidates × ~20 µs
≈ 0.1 s/task. Scales linearly with candidates. Refuted if oracle@K − current pass ≤ 2 tasks per dataset (no
headroom: stop ranking work), or if dev pass does not rise while the share of rejected-and-wrong is high.

### B (from literature). LEVER-style verifier trained on self-made tasks from licensed code — R1 (count-based) / small R2 (logistic, ~50 weights)

Build:
- `m2synth.py`: from the 44k documented licensed functions (already 13-gram decontaminated), keep pure functions with 1–3 args of simple types. For each, generate inputs by the same probe generator, run the true function, take 1–3 I/O pairs as "prompt examples" and the docstring as text. Target ≈ 20k synthetic tasks.
- Run `m2search` (plain + mined sketches + tiles) on each; label each match correct iff it agrees with the true function on 200 fresh inputs.
- Features per candidate: prior_score, length, AST depth, uses-all-params, probe crash/type-change rates, output-type match, source family, number of *independent families* in its behaviour cluster (MBR-exec/CodeT vote over families, not rewrites), docstring keyword ↔ operator PMI hits, near-miss flag.
- Fit naive Bayes over binned features (R1) or logistic regression (R2, tiny); pick argmax of verifier × cluster-summed score (LEVER aggregation). All thresholds of A are tuned here on synthetic data, not on HE dev.

Expected: HE+ dev +2–5 tasks, MBPP+ dev +4–10 tasks over A, capped by oracle@K. Reason: LEVER gets +7 on MBPP from a
small verifier; our synthetic tasks match the exact failure (few examples, many fits). Risk: corpus style ≠ benchmark style. CPU: 20k tasks × 5 s ≈ 28 CPU-h = ~20 min on 20 runners × 4 cores; fitting < 1 min; inference
cost as A. Scales with corpus: more licensed code → more labelled tasks, no retraining of anything else
(continual). Refuted if verifier AUC on held-out synthetic tasks < 0.7, or if dev pass@1 is not above A.

### C (bold). Policy-guided statement-level search with repair (PG-TD + Parsel + self-debug) — R2

Build:
- Grammar of programs as statement sequences: `v_i = E(params, v_<i)` (≤ 3 lines), one loop skeleton
  `acc=init; for x in it: if pred: acc=upd(acc,x)`, optional `if cond: return E` guard, `return E`. Holes are filled by the existing enumerator; tile calls (m2retr) are allowed as helpers (Parsel decomposition: a tile is a solved sub-function).
- MCTS over statements with P-UCB; prior = minGRU (D-009) next-statement probabilities × PMI prior; rollout = greedy hole filling; reward = fraction of examples passed + 0.5·verifier(B). Cache partial executions per prefix (PG-TD sequence cache; `bank` style observational equivalence on intermediate states).
- Repair: candidates passing all but one example get mined edit operators (off-by-one on ranges/constants, `<`↔`<=`, swap init 0/1/[], add empty-input guard), applied up to 3 rounds.

Expected: raises the found-rate (statement-level tasks now reachable): HE+ dev +3–8 tasks, MBPP+ dev +6–15 tasks
over B; wide range because it depends on the minGRU policy. CPU: ~2k rollouts × ~0.5 ms ≈ 1–5 s/task, same order
as today's budget; minGRU scoring ≤ 20% of compute. Scales with a better policy (fewer rollouts) and more tiles
(more helpers). Refuted if, at equal CPU, found-rate rises but pass@1 does not (overfitting, PG-TD's warning) or if
found-rate does not exceed the sketch+mined baseline (R-0029).

Order: A (cheap, gives oracle@K), then B (biggest expected gain per hour), C after D-009's generator exists.
