# STATE (2026-12-26)
- **M0 passed** (R-0014), **M1 passed** (R-0017, reports/M1.md). Next milestone: **M2** (write correct functions:
  HumanEval+/MBPP+ via EvalPlus, pass@1 ≥ an open ~1B model; TARGETS.md to be filled from primary sources first).
- Engineering in parallel with M2 preparation: compact files C0–C4 (count tables 2.6 GB raw vs 27 MB xz text).
- Accelerators: Colab free TPU/GPU quota used up on both accounts; colab_retry.sh retries; JAX search ready.
- Machine limit: ≈ 5.5 GB free RAM (owner's other services); memguard.sh protects them.

## 2026-12-26 · M2 paused: ESCALATION.md (8 attempts used). Best honest dev: HE+ 8.2%, MBPP+ 9.8%. Waiting for the owner.
## 2026-12-26 · ESCALATION resolved by the agent (owner delegated): D-009, option B (R2 learned generator + KHẢM verification).

## 2026-12-26 evening · current state (supersedes the M2 lines above)
M2 method that works: **tile memory + verification** (D-010, D-011). Function tiles from licensed, task-like code
(TheAlgorithms, keon/algorithms, exercism, … + stdlib calls; 13-gram decontaminated), retrieved by task words,
checked on the prompt examples in a sandbox, chosen by generic robustness checks; expression search + mined
sketches as the second source; spec checks to choose among expression matches.
Best honest dev: HE+ 11.8% (R-0037), MBPP+ 20.8% (R-0038). Target 25.6 / 47.9.
Refuted today: behavioural clustering (R-0028), learned ranker from library dream tasks (R-0035), minGRU with
federated averaging (R-0034), 4× search budget (R-0036).
Next: better tile choice (R-0039 pending), more licensed task-like corpora, dream tasks from task-like tiles.
