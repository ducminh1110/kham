# Research note: n-gram counting and caches (2026-12-25)

Read by a fetch agent; only what was actually opened is reported.

| Source | Opened? | Notes |
|---|---|---|
| Tu, Su, Devanbu, "On the localness of software", FSE 2014, doi 10.1145/2635868.2635875 | No (ACM 403, metadata only) | Expected to support per-file caches for code. Not verified. |
| Hellendoorn & Devanbu, "Are deep neural networks the best choice for modeling source code?", FSE 2017, doi 10.1145/3106237.3106290 | No (ACM 403, metadata only) | The most relevant paper (cache n-grams vs neural on code). Not verified. Need an open PDF. |
| Liu, Min, Zettlemoyer, Choi, Hajishirzi, "Infini-gram", COLM 2024, https://arxiv.org/abs/2401.17377 | Yes (HTML v4) | ∞-gram: suffix array, back off only when the context count is 0. About 7 bytes per token of index. Next-token agreement with human text 47% vs 29% for n ≤ 5. Interpolating with neural LMs cuts perplexity by up to 73%. No code-specific results, no cache. |

Link to KHẢM:
- Our own measurement (R-0006) shows a per-file cache cutting KN5 loss on unseen Python files by 0.70 nats/token.
  This is the strongest R0 result so far and needs no HDC.
- ∞-gram is a natural next counting step for M1 (unbounded context, cheap index, fits the "learn by writing" idea:
  adding data = appending to the index). Its paper shows n-grams alone do not reach neural perplexity at scale.
- Still owed for protocol Step D: one more source actually opened (papers 1–2 above were not).
