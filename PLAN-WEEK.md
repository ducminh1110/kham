# Rolling plan from 2026-12-28 (owner: no one-week deadline; work 24/7 at full effort, never stop)
The dates below are an order of work, not a deadline. When the list is done, the loop continues with the next
best experiment from BACKLOG.md. The cron watcher resumes from STATE.md. Every step: pre-register, one RESULTS entry, honest numbers.

| Day | Language (D-024) | Reasoning (KHAM-KL) | Data |
|---|---|---|---|
| 12-28 | R3 minimal-pair reader + offline choice (R-0136) | Reasoning Gym sets built (30 tasks, eval seed 1) | FineWeb-Edu 100BT counts on 20 runners; Gutenberg/Wiki local; sites crawl |
| 12-29 | Merge counts → pruned PPMI → SVD vectors; plug into readers (R-0137) | RG solver v0: template slots + KHẢM program search, verifier = score_answer | English-PD run (dedup list) |
| 12-30 | Reader with vectors on rare-word tasks; dev run if offline gate passes | CodeContests + APPS-train: wrong/right human pairs → R3 pairs at scale | Pile-uncopyrighted run |
| 12-31 | Dictionary data (WordNet, Wiktionary) into the reader | GSM8K/MATH train → program-of-steps tiles, each step executed | Common Corpus EN 1 |
| 01-01 | MuSiQue/HotpotQA/2Wiki: decomposition planner data | KL planner: split task → sub-goals → tiles; self-play on RG with curriculum | Common Corpus EN 2 |
| 01-02 | Vietnamese side (vi corpora counts, PhoMT pairs) | Lean 4 toolchain + MiniF2F checker (if binaries run on ARM) | sites crawl finishes |
| 01-03 | Consolidated dev runs HE+/MBPP+; M3 maths eval (GSM8K test) | RG eval on held-out seed | stash overflow to kham-data |
| 01-04 | Report: what each source changed, model file sizes | | |
Evaluation-only sets (HumanEval, MBPP, LiveCodeBench, BigCodeBench, CRUXEval, SWE-bench, GSM8K/MATH test) are
never trained on. Agent environments (WebArena etc.) are likely after this week.
