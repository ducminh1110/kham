# Published training methods of OpenAI / Anthropic (and DeepSeek-R1) adapted to KHẢM (2026-12-27)
Sub-agent survey of primary sources; methods only, no model outputs used. Numbers are the authors'.

| Method (source) | Key finding | Adapt to KHẢM |
|---|---|---|
| InstructGPT 2203.02155 | 1.3B with RLHF preferred over 175B | train the ranker on pairwise preferences from sandbox outcomes |
| GSM8K verifiers 2110.14168 | verifier ≈ 30× model size; overfits small sets; >400 samples hurts | expect R-0035-style overfit; report score vs candidate count (max_fit saturates, R-0075) |
| PRM800K 2305.20050 | process RM 78.2% vs outcome 72.4% vs vote 69.6%; 2.6× data-efficient with "convincing wrong" samples | score intermediate values in compositions; train on convincing wrong tiles |
| Constitutional AI 2212.08073; Rule-Based Rewards 2411.01111 | principles/rules replace human labels; RBR F1 97.1 vs 91.7 | constitution as executable property checks, kept only at ≥ 0.9 precision |
| Weak-to-strong 2312.09390 | strong model beats its weak labels with a confidence loss | regularise the ranker against noisy self-made labels |
| o1, o3 (2502.06807), Claude extended thinking | test-time compute + learned selection beats majority vote | selection is where gains are; spend search where KHẢM is unsure |
| DeepSeek-R1 / GRPO 2501.12948 | rule-based rewards only; neural RMs hackable; group-relative advantages | rewards = execution only; GRPO-style ranker update; guard against sys.exit/__eq__ hacks |
| Codex 2107.03374 | pass@1 28.8, oracle over samples 77.5 | report pass@k over fitting tiles; the oracle gap is the choice loss |
| CriticGPT 2407.00215; prover-verifier games 2407.13692 | inserted bugs as training data; sneaky provers harden verifiers | mutants of correct tiles that still fit the examples = hard negatives |
| Kaplan / Chinchilla | power laws in params/data/compute | fit KHẢM's own curve: dev solved vs verified concepts (flattening since R-0069) |
| Dictionary learning (Anthropic) | sparse features | speculative: sparse atoms over behaviour fingerprints as concept keys |
| cpt-text/code 2201.10005 | contrastive (docstring, function), big batch critical | ≤50M non-transformer dual encoder trained against real confusions |

New methods proposed (pre-registered pass rules, dev halves):
- **N1 sneaky-mutant verifier**: AST mutants of verified tiles that still fit the examples but fail hidden checks →
  pairwise ranker, hardest-negative rounds. Pass: MBPP+ dev ≥ +3, HE+ not lower. Refuted: < +1.
- **N2 constitution as executable properties**: teacher-written word-triggered properties (unique → no repeats, keep
  order → subsequence, no argument mutation) kept at ≥ 0.9 precision on ≥ 200 self-made exercises; violators demoted.
  Pass: MBPP+ dev ≥ +3 with no HE+ drop.
- **N3 process-supervised composition**: traced intermediate values as step labels for --compose. Pass: ≥ +2.
Order: N1 → N2 → N3 (after V4).
